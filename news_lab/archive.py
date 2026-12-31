"""Score real headlines and export daily and lagged weekly sentiment indices.

Run with --market to join the historical archive to the existing Coinbase BTC demo.
"""
from __future__ import annotations

import argparse
from itertools import combinations
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .data import unique_news
from .experiment import save_json
from .inference import atomic_parquet, common_options, load_and_score, score
from .resources import COINDESK_REV, MODEL_REV, digest, prepare
from .scoring import BASELINES, P_COLS, standard_predictions
from .transfer import TUNED, TUNED_COLS, score_later, transfer_window

MODELS = (*BASELINES, "phrase_vader")
RULE = "W-WED"
MARKET_START = "2023-01-01"
MARKET_END = "2024-12-31"


def load_local(path, *, within=False, before=None, timing="arrival"):
    """Discard supplied scores and enforce availability before assigning a historical day."""
    if timing not in ("arrival", "dated") or (timing == "dated" and (not within or before is None)):
        raise ValueError("Dated records require a cutoff and publisher-local deduplication")
    data = pd.read_csv(path, dtype={"id": str, "source": str}, usecols=lambda col: col in {
        "id", "title", "date", "timestamp", "source", "url", "source_url", "published_on",
        "first_seen", "ingested_at",
    })
    if "title" not in data or not ({"date", "timestamp", "published_on"} & set(data)):
        raise ValueError("Expected title and a timestamp, published_on or date column")
    if "timestamp" not in data:
        data["timestamp"] = data.published_on if "published_on" in data else data.date
    if within:
        fields = ["timestamp"] + [k for k in ("first_seen", "ingested_at") if k in data]
        times = data[fields].apply(pd.to_datetime, utc=True, format="mixed")
        if times.isna().any().any():
            raise ValueError("Missing publication or arrival time")
        available = times.max(axis=1)
        data["timestamp"] = times.timestamp if timing == "dated" else available
    if "id" not in data:
        data["id"] = np.arange(len(data)).astype(str)
    if "source_url" not in data:
        data["source_url"] = data.get("url", "")
    if before is not None:
        time = available if within else pd.to_datetime(data.timestamp, utc=True, errors="raise")
        if time.isna().any():
            raise ValueError("Missing local timestamps")
        data = data.loc[time < before].copy()
    if "source" not in data and not within:
        data["source"] = "local"
    return unique_news(data, within=within)


def daily_indices(frame, name):
    """One equal weight per article within a UTC day, on the legacy 0–100 scale."""
    scores = frame[name].astype(float)
    if not np.isfinite(scores).all() or not scores.between(-1, 1).all():
        raise ValueError(f"Invalid continuous scores for {name}")
    day = frame.timestamp.dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    index = pd.date_range(day.min(), day.max(), name="date")
    btc = frame.btc_title
    overall = scores.groupby(day).mean()
    subset = scores[btc].groupby(day[btc]).mean()
    table = pd.DataFrame({"Overall": 50 * (overall + 1), "BTC": 50 * (subset + 1)}, index=index)
    table["n"] = day.value_counts().reindex(index, fill_value=0)
    table["n_btc"] = day[btc].value_counts().reindex(index, fill_value=0)
    return table


def weekly_indices(daily):
    """At a Wednesday close, use only the previous Wednesday through Tuesday."""
    expected = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    if not daily.index.equals(expected):
        raise ValueError("A complete daily calendar is required. Represent gaps as missing values.")
    available = daily.shift(1, freq="D")
    weekly = available[["Overall", "BTC"]].resample(RULE).mean()
    daily_coverage = available[["Overall", "BTC"]].resample(RULE).count()
    # Drop partial boundary weeks, keep internal gaps explicit so that diff cannot skip a week.
    complete = available.resample(RULE).size().eq(7)
    weekly = weekly.where(daily_coverage.eq(7))
    weekly[["days", "btc_days"]] = daily_coverage
    weekly[["n", "n_btc"]] = available[["n", "n_btc"]].resample(RULE).sum()
    weekly["last_news_day"] = weekly.index - pd.Timedelta(days=1)
    weekly.index.name = "date"
    return weekly.loc[complete]


def archive_predictions(frame):
    predictions = standard_predictions(frame)
    if TUNED in frame:
        from .experiment import checked_probabilities
        probabilities = checked_probabilities(frame[TUNED_COLS], len(frame))
        predictions[TUNED] = probabilities.argmax(axis=1)
    return predictions


def archive_summary(frame, models=MODELS):
    predictions = archive_predictions(frame)
    rows, paired = [], []
    by_year = frame.timestamp.dt.year
    for period in ["all", *sorted(by_year.unique())]:
        mask = (by_year.eq(period).to_numpy() if period != "all" else np.ones(len(frame), dtype=bool))
        selected = frame.loc[mask]
        for name in models:
            counts = np.bincount(predictions[name][mask], minlength=3)
            rows.append(dict(period=period, model=name, headlines=len(selected), btc=int(selected.btc_title.sum()),
                             mean_score=selected[name].mean(), neutral=counts[0], negative=counts[1],
                             positive=counts[2], sources=selected.source.nunique()))
        for a, b in combinations(models, 2):
            equal = predictions[a][mask] == predictions[b][mask]
            variable = selected[a].nunique() > 1 and selected[b].nunique() > 1
            paired.append(dict(period=period, first=a, second=b, n=len(selected),
                               changed_labels=int((~equal).sum()), agreement=equal.mean(),
                               score_correlation=selected[a].corr(selected[b]) if variable else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(paired)


def write_series(frame, output):
    """Publish no raw article text or source URLs in the scored export."""
    output.mkdir(parents=True, exist_ok=True)
    cols = ["id", "timestamp", "source", "btc_title", *MODELS, *P_COLS, "phrase_hit",
            "tokens", "truncated"]
    predictions = archive_predictions(frame)
    if TUNED in predictions:
        cols.extend([TUNED, *TUNED_COLS])
    scores = frame[cols].copy()
    for name, labels in predictions.items():
        scores[name + "_class"] = labels
    atomic_parquet(scores, output / "scores.parquet")
    models = (*MODELS, TUNED) if TUNED in predictions else MODELS
    totals, agreement = archive_summary(frame, models)
    totals.to_csv(output / "distributions.csv", index=False)
    agreement.to_csv(output / "agreement.csv", index=False)
    for model in models:
        path = output / model
        path.mkdir(parents=True, exist_ok=True)
        daily = daily_indices(frame, model)
        weekly = weekly_indices(daily)
        daily.to_csv(path / "compound_timeseries_daily.csv")
        weekly.to_csv(path / "compound_timeseries_W-WED.csv")
    return totals, agreement


def cost_panel(weekly, basis_points=10):
    """Apply costs to the effective position change including entry and final liquidation."""
    if not np.isfinite(basis_points) or basis_points < 0:
        raise ValueError("A finite nonnegative cost in basis points is required")
    table = weekly.copy()
    if table.empty or not table.index.equals(pd.date_range(table.index.min(), table.index.max(), freq=RULE)):
        raise ValueError("Missing weekly return observations")
    for suffix in ("all", "btc"):
        col = f"pos_{suffix}"
        held = table[col].shift(1, fill_value=0.)
        expected = held * table.ret_btc
        if not np.allclose(table["ret_strat_" + suffix], expected):
            raise ValueError(f"Position and return lag mismatch for {suffix}")
        turnover = held.diff().abs()
        turnover.iloc[0] = abs(held.iloc[0])
        turnover.iloc[-1] += abs(held.iloc[-1])
        table["held_" + suffix] = held
        table["turnover_" + suffix] = turnover
        table["net_" + suffix] = expected - turnover * (basis_points / 10_000)
    return table


def market_replay(output, offline, basis_points=10, *, models=MODELS):
    """Check interoperability with the project's legacy strategy and diagnostics."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    from demo import extended_prices
    from news_pipeline import load_and_merge_sentiment_returns
    from sentiment_pipeline import build_btc_sentiment_strategies

    btc = extended_prices(offline, symbols=["BTC"]).xs("BTC")
    price = btc.loc[MARKET_START:MARKET_END, ["close"]]
    if not price.index.equals(pd.date_range(MARKET_START, MARKET_END)):
        raise ValueError("Incomplete BTC price history")
    rows = []
    for model in models:
        path = output / model
        strategies = build_btc_sentiment_strategies(price, {"data_dir": path, "fig_dir": path})
        merged = load_and_merge_sentiment_returns(path).set_index("date")
        if (not merged.index.equals(strategies.index) or
                not np.allclose(merged.ret_btc, strategies.ret_btc, atol=1e-6)):
            raise ValueError("Mismatch between strategy and diagnostic weeks")
        weekly = cost_panel(strategies, basis_points)
        weekly.to_csv(path / "btc_execution.csv")
        for suffix in ("all", "btc"):
            change = weekly[f"delta_{suffix}"].shift()
            gross = weekly[f"ret_strat_{suffix}"]
            net = weekly[f"net_{suffix}"]
            rows.append(dict(
                model=model, universe=suffix, weeks=len(weekly),
                first_return=weekly.index.min().date(), last_return=weekly.index.max().date(),
                nonflat=int(weekly[f"held_{suffix}"].ne(0).sum()),
                paired_weeks=int(change.notna().sum()), corr_next_week=change.corr(weekly.ret_btc),
                turnover=weekly[f"turnover_{suffix}"].sum(), cost_bps=basis_points,
                gross_return=(1 + gross).prod() - 1, net_return=(1 + net).prod() - 1,
                btc_return=(1 + weekly.ret_btc).prod() - 1,
            ))
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "market_replay.csv", index=False)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_options(parser)
    parser.add_argument("--input", type=Path, help="Local CSV with title and date or timestamp")
    parser.add_argument("--output", type=Path, default=Path("news_output"))
    parser.add_argument("--within-source", action="store_true",
                        help="Deduplicate a local CSV inside each publisher. Requires a source column.")
    parser.add_argument("--market", action="store_true", help="Also run the 2023–2024 BTC replay")
    parser.add_argument("--tuned", action="store_true",
                        help="Add the selected CryptoLin ensemble for later headlines")
    parser.add_argument("--selection", type=Path, help="Path to an existing CryptoLin selection.json")
    parser.add_argument("--cost-bps", type=float, default=10.)
    args = parser.parse_args()
    if args.within_source and args.input is None:
        parser.error("--within-source requires --input for local CSV scoring")
    if args.selection and not args.tuned:
        parser.error("--selection requires --tuned")
    selection = args.selection or args.output / "trained" / "cryptolin" / "title" / "selection.json"
    if args.tuned and not selection.is_file():
        parser.error("Run the CryptoLin sweep and --stage select --with-training first")
    common = dict(device=args.device, batch_size=args.batch_size, refresh=args.refresh)
    if args.input is None:
        source = "coindesk"
        frame = load_and_score(args.cache, source=source, offline=args.offline, **common)
        raw = args.cache / "coindesk.csv"
        output = args.output / source
    else:
        if args.market:
            parser.error("--market is limited to the pinned historical archive")
        source, raw = "local", args.input
        local = load_local(raw, within=args.within_source)
        prepare(args.cache, args.offline, source="local")
        source += "-" + digest(raw)[:12] + ("-within" if args.within_source else "")
        frame = score(local, source, "title", args.cache, **common)
        output = args.output / source
    models = MODELS
    if args.tuned:
        if args.input is None:
            frame = transfer_window(frame)
        output = output.with_name(output.name + "-tuned")
        frame = score_later(frame, args.cache, selection, **common)
        models = (*MODELS, TUNED)
    totals, agreement = write_series(frame, output)
    info = dict(source=source, sha256=digest(raw), model=MODEL_REV,
                revision=COINDESK_REV if args.input is None else None, n=len(frame),
                first=str(frame.timestamp.min()), last=str(frame.timestamp.max()),
                source_count=frame.source.nunique(), truncated=int(frame.truncated.sum()),
                phrase_hits=int(frame.phrase_hit.sum()),
                phrase_score_changes=int(frame.phrase_vader.ne(frame.custom_vader).sum()),
                buffer_days=1, neutral=0, negative=1, positive=2)
    if args.input is not None:
        info["deduplication"] = "within" if args.within_source else "global"
    if args.tuned:
        info["selection"] = digest(selection)
    save_json(output / "manifest.json", info)
    print(totals.loc[totals.period == "all"].to_string(index=False))
    print(agreement.loc[agreement.period == "all"].round(4).to_string(index=False))
    if args.market:
        print(market_replay(output, args.offline, args.cost_bps, models=models).round(4).to_string(index=False))
    print(f"Results in {output}")


if __name__ == "__main__":
    main()
