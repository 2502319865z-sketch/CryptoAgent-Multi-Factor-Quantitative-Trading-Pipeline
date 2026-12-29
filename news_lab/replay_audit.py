"""Rebuild BTC positions from the archived scores and verify the transfer replay offline."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .archive import MARKET_END, MARKET_START, MODELS
from .data import load_archive
from .experiment import checked_probabilities, read_json
from .resources import ASSETS, COINDESK_REV, MODEL_REV, digest, ensure
from .scoring import P_COLS, resolve_device
from .transfer import TUNED, TUNED_COLS, tone_recipe, transfer_chunks, transfer_window


def positions(scores, day, closes):
    """Wednesday close t earns the return ending at t+1 using news through Tuesday."""
    if len(closes) < 2 or not closes.equals(pd.date_range(closes[0], closes[-1], freq="W-WED")):
        raise ValueError("Expected consecutive Wednesday closes")
    if not scores.index.equals(day.index) or not np.isfinite(scores).all():
        raise ValueError("Missing or misaligned article scores")
    calendar = pd.date_range(closes[0] - pd.Timedelta(days=7), closes[-1] - pd.Timedelta(days=1))
    daily = scores.groupby(day).mean().reindex(calendar)
    # Form non-overlapping weeks independently of archive.weekly_indices. A gap invalidates a week.
    means = daily.to_numpy().reshape(-1, 7).mean(axis=1)
    change = pd.Series(means, index=closes).diff()
    return -np.sign(change.shift().iloc[1:]).fillna(0.)


def execute(btc, held, bps):
    """Apply linear turnover costs once per position change including the final exit."""
    if (btc.empty or not btc.index.equals(held.index) or not np.isfinite(btc).all()
            or not held.isin([-1, 0, 1]).all() or not np.isfinite(bps) or bps < 0):
        raise ValueError("Invalid BTC returns, holdings or cost assumption")
    changes = np.abs(np.diff(np.r_[0., held, 0.]))
    fees = changes[:-1].copy()
    fees[-1] += changes[-1]
    net = btc * held - fees * bps / 10_000
    if (net <= -1).any():
        raise ValueError("Replay exhausted capital")
    return pd.DataFrame({"held": held, "turnover": fees, "net": net})


def summarize(table):
    net = table.net
    wealth = np.r_[1., (1 + net).cumprod()]
    years = (1 + net).groupby(net.index.year).prod() - 1
    return dict(weeks=len(net), long_weeks=int(table.held.gt(0).sum()),
                short_weeks=int(table.held.lt(0).sum()), positive_weeks=int(net.gt(0).sum()),
                turnover=int(table.turnover.sum()), net_return=wealth[-1] - 1,
                max_drawdown=(wealth / np.maximum.accumulate(wealth)).min() - 1,
                **{f"net_{year}": value for year, value in years.items()})


def paired_gaps(weekly, draws=10_000, seed=20261229):
    """Descriptive sensitivity of mean weekly net gaps. Do not refit or retime trades."""
    n = len(weekly)
    if n < 8 or weekly.isna().any().any() or draws < 1:
        raise ValueError("Need complete weeks and at least one draw")
    results = []
    for block in (1, 2, 4, 8):
        starts = np.random.default_rng(seed).integers(0, n, (draws, (n + block - 1) // block))
        # Circular blocks give the same inclusion probability to the boundary weeks.
        index = ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
        for scope in ("all", "btc"):
            tuned = weekly[f"{TUNED}_{scope}_net"]
            for reference in ("buy_hold", f"finbert_{scope}"):
                gap = (tuned - weekly[reference + "_net"]).to_numpy() * 10_000
                low, high = np.quantile(gap[index].mean(axis=1), [.025, .975])
                results.append(dict(universe=scope, reference=reference, weeks=n, block_weeks=block,
                                    draws=draws, mean_gap_bps=gap.mean(), low_bps=low, high_bps=high))
    return pd.DataFrame(results)


def source_sensitivity(frame, day, closes, btc, bps, scope, reference):
    """Remove one source ID at a time from the fixed, deduplicated scored sample."""
    # Only the two seven-day windows before each decision can affect a live position.
    mask = day.between(closes[0] - pd.Timedelta(days=7), closes[-2] - pd.Timedelta(days=1))
    if scope == "btc":
        mask &= frame.btc_title
    sample = frame.loc[mask, ["source", TUNED]].assign(day=day[mask])
    if sample.source.isna().any() or sample.source.nunique() < 2:
        raise ValueError("Multiple identified sources required")
    grouped = sample.groupby(["day", "source"])[TUNED].agg(["sum", "size"])
    counts = grouped["size"].unstack(fill_value=0)
    scores = grouped["sum"].unstack(fill_value=0.)
    size, total = counts.sum(axis=1), scores.sum(axis=1)
    dates = size.index.to_series()
    full = positions(total / size, dates, closes)
    np.testing.assert_array_equal(full, reference)
    calendar = pd.date_range(closes[0] - pd.Timedelta(days=7), closes[-2] - pd.Timedelta(days=1))
    index = (50 * (1 + total / size)).reindex(calendar)
    variants = {}
    for source in counts:
        remaining = size - counts[source]
        valid = remaining.gt(0)
        average = (total - scores[source])[valid] / remaining[valid]
        # Missing days keep their place in the calendar and invalidate the affected differences.
        variants[source] = positions(average, dates[valid], closes)
    variants = pd.DataFrame(variants)
    moved = variants.ne(reference, axis=0)
    returns = variants.apply(lambda h: summarize(execute(btc, h, bps))["net_return"])
    stats = dict(universe=scope, articles=len(sample), sources=len(counts.columns),
                 sources_changing_any_position=int(moved.any().sum()),
                 weeks_with_any_change=int(moved.any(axis=1).sum()),
                 min_net=returns.min(), median_net=returns.median(), max_net=returns.max())
    # A source is eligible in a given week only if it contributed to that decision.
    rows = []
    for date in moved.index[moved.any(axis=1)]:
        end = date - pd.Timedelta(days=8)
        window = counts.loc[end - pd.Timedelta(days=13):end]
        recent = index.loc[end - pd.Timedelta(days=13):end].to_numpy().reshape(2, 7)
        points = recent[1].mean() - recent[0].mean()
        eligible = int(window.sum().gt(0).sum())
        changes = int(moved.loc[date].sum())
        flat = int((moved.loc[date] & variants.loc[date].eq(0)).sum())
        rows.append(dict(universe=scope, week_ending=date.date(), last_news_day=end.date(),
                         reference=int(reference.loc[date]), index_change=points, eligible_sources=eligible,
                         changed=changes, changed_to_flat=flat, btc_return=btc.loc[date]))
    return stats, rows


def load_scores(cache, output, device):
    """Check the pinned feed, every per-seed batch and the saved probability average."""
    folder = output / "coindesk-tuned"
    info = read_json(folder / "manifest.json")
    selection = output / "trained" / "cryptolin" / "title" / "selection.json"
    if (info["selection"] != digest(selection) or info["revision"] != COINDESK_REV
            or info["sha256"] != ASSETS["coindesk.csv"].sha256 or info["model"] != MODEL_REV
            or info["buffer_days"] != 1):
        raise ValueError("Archive or selection mismatch")
    params = tone_recipe(read_json(selection))
    frame = transfer_window(load_archive(ensure(cache, "coindesk.csv", True)))
    scores = pd.read_parquet(folder / "scores.parquet")
    keys = ["id", "timestamp", "source", "btc_title"]
    if len(frame) != info["n"] or not frame[keys].equals(scores[keys]):
        raise ValueError("Headline alignment changed")
    chunks = list(transfer_chunks(frame))
    path = cache / "transfer" / info["selection"] / resolve_device(device)
    replicates = {}
    for checkpoint in params["checkpoints"]:
        seed = str(checkpoint["seed"])
        parts = []
        for _, items, key in chunks:
            batch = pd.read_parquet(path / seed / f"{key}.parquet")
            if batch.id.tolist() != items.id.tolist():
                raise ValueError(f"Seed {seed} has different IDs")
            parts.append(checked_probabilities(batch[P_COLS], len(items)))
        probabilities = np.concatenate(parts).astype(float)
        replicates[seed] = probabilities
        scores[seed] = probabilities[:, 2] - probabilities[:, 1]
    average = np.mean(list(replicates.values()), axis=0)
    np.testing.assert_allclose(average, scores[TUNED_COLS], atol=1e-9, rtol=0)
    np.testing.assert_allclose(average[:, 2] - average[:, 1], scores[TUNED], atol=1e-9, rtol=0)
    return scores, list(replicates)


def audit(cache, output, target, device="auto"):
    from demo import extended_prices
    scores, seeds = load_scores(cache, output, device)
    day = scores.timestamp.dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    close = extended_prices(True, symbols=["BTC"]).xs("BTC").loc[MARKET_START:MARKET_END, "close"]
    if not close.index.equals(pd.date_range(MARKET_START, MARKET_END)) or not close.gt(0).all():
        raise ValueError("Incomplete daily BTC prices")
    weds = close.index[close.index.weekday == 2]
    btc = close.loc[weds].pct_change(fill_method=None).iloc[1:]
    folder = output / "coindesk-tuned"
    summary = pd.read_csv(folder / "market_replay.csv").set_index(["model", "universe"])
    bps, = summary.cost_bps.unique()
    stats, paths = [], {}
    weekly = pd.DataFrame(index=btc.index)
    for name in (*MODELS, TUNED, *seeds):
        if name not in seeds:
            saved = pd.read_csv(folder / name / "btc_execution.csv", index_col=0, parse_dates=True)
            if not saved.index.equals(btc.index):
                raise ValueError("Weekly dates changed")
            np.testing.assert_allclose(saved.ret_btc, btc, atol=1e-12, rtol=0)
        for scope in ("all", "btc"):
            mask = scores.btc_title if scope == "btc" else pd.Series(True, index=scores.index)
            held = positions(scores.loc[mask, name], day[mask], weds)
            replay = execute(btc, held, bps)
            result = summarize(replay)
            if name not in seeds:
                for column in replay:
                    np.testing.assert_allclose(replay[column], saved[f"{column}_{scope}"], atol=1e-12, rtol=0)
                row = summary.loc[(name, scope)]
                np.testing.assert_allclose(result["net_return"], row.net_return, atol=1e-12, rtol=0)
            if name in ("finbert", TUNED):
                weekly[f"{name}_{scope}_held"] = held.astype(int)
                weekly[f"{name}_{scope}_net"] = replay.net
            paths[name, scope] = held
            stats.append(dict(model=TUNED if name in seeds else name, universe=scope,
                              run=name if name in seeds else "ensemble" if name == TUNED else "fixed",
                              cost_bps=bps, **result))
    for name in ("buy_hold", "buy_hold_delayed"):
        held = pd.Series(1., index=btc.index)
        if name == "buy_hold_delayed":
            held.iloc[0] = 0.
        replay = execute(btc, held, bps)
        weekly[f"{name}_net"] = replay.net
        stats.append(dict(model=name, universe="none", run="benchmark", cost_bps=bps, **summarize(replay)))
    risk = pd.DataFrame(stats)
    risk["weeks_different_from_pretrained"] = pd.array([
        np.count_nonzero(paths[r.run if r.run in seeds else r.model, r.universe]
                         != paths["finbert", r.universe])
        if r.run != "benchmark" else None for r in risk.itertuples()], dtype="Int64")
    sensitivity, affected = [], []
    for scope in ("all", "btc"):
        result, changes = source_sensitivity(scores, day, weds, btc, bps, scope, paths[TUNED, scope])
        sensitivity.append(result)
        affected.extend(changes)
    target.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sensitivity).to_csv(target / "replay_sources.csv", index=False, float_format="%.9f")
    fields = ["universe", "week_ending", "last_news_day", "reference", "index_change", "eligible_sources",
              "changed", "changed_to_flat", "btc_return"]
    pd.DataFrame(affected, columns=fields).to_csv(target / "replay_source_weeks.csv",
                                                  index=False, float_format="%.9f")
    risk.to_csv(target / "replay_risk.csv", index=False, float_format="%.9f")
    weekly.to_csv(target / "replay_weekly.csv", index_label="week_ending", float_format="%.12f")
    paired_gaps(weekly).to_csv(target / "replay_gaps.csv", index=False, float_format="%.6f")
    return risk


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("news_cache"))
    parser.add_argument("--output", type=Path, default=Path("news_output"))
    parser.add_argument("--target", type=Path, default=Path("news_output/report"))
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    print(audit(**vars(parser.parse_args())).round(5).to_string(index=False))
