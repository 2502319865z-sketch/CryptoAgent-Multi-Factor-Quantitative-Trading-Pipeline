"""Offline source-deletion backtests. Reads verified scores, never loads a model."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .resources import digest
from .robust_feeds import WINDOWS, identity, read_scores, scored_path
from .robust_prices import read_prices
from .stability import (EPS, FEES, RULES, SOURCE_LIMIT, account, daily_panel, exclusions, path_metrics,
                        self_financing, signals, stress_metrics, temporary_outages)

CANDIDATES = ("guarded", "adaptive", "bounded")
MAIN = ("original", *CANDIDATES)
SCENARIOS = ("one", "pair", "10pct", "25pct", "temporary")


def matched(full):
    """Post-hoc diagnostics only. Compute once on the full feed, never per removal."""
    base = np.sum(abs(full["original"]))
    # A paired vote can survive an exact tie in the original article-weighted index.
    # Respect the unit limit if an exact exposure match would require leverage.
    return {"matched_" + k: min(1., np.sum(abs(full[k])) / base) if base > EPS else 0.
            for k in CANDIDATES}


def with_controls(positions, scales):
    result = {k: positions[k] for k in RULES}
    for control, scale in scales.items():
        result[control] = scale * positions["original"]
    return result


def tried(panel, full, kind):
    if kind == "temporary":
        return temporary_outages(panel, full), 1
    mask = exclusions(panel, kind)
    return signals(panel, mask), int(mask[0].sum())


def overlay(signal):
    """Constrain changes due to news. A missing signal leaves half exposure."""
    return .50 + .25 * signal


def coverage(full):
    """Count tradable inputs separately from realized positions and exposure."""
    valid = np.isfinite(full["delta"])
    lost = valid & ~np.isfinite(full["dispersion"])
    return dict(complete_weeks=int(valid.sum()), fragile_weeks=int(lost.sum()))


def friction_check(btc, full, variants):
    """Keep original fees in the main table and audit drifted weights separately."""
    for mode, transform, weight in (("signal", lambda x: x, 1.), ("overlay", overlay, .5)):
        for key in (*MAIN, "constant"):
            if key == "constant":
                held = np.full_like(btc, weight)
                others = held[None, :]
            else:
                held, others = transform(full[key]), transform(variants[key])
            net, trades = self_financing(btc, held)
            wealth = np.r_[1., np.cumprod(1 + net)]
            other = np.prod(1 + self_financing(btc, others)[0], axis=1)
            yield dict(mode=mode, rule=key, turnover=trades.sum(), net_return=wealth[-1] - 1,
                       drawdown=(wealth / np.maximum.accumulate(wealth)).min() - 1,
                       volatility=net.std(ddof=1) * np.sqrt(52),
                       worst_gap=np.max(abs(other / wealth[-1] - 1)))


def by_source(panel, btc, full, variants, scope):
    """Directional changes for every source ID, using the same costs as the headline results."""
    data = dict(scope=scope, source=panel.sources, articles=panel.counts.sum(axis=1))
    for key in MAIN:
        pos, other = full[key], variants[key]
        reference = np.prod(1 + account(btc, pos)[0])
        paths = np.prod(1 + account(btc, other)[0], axis=1)
        data[key + "_gap"] = paths / reference - 1
        overlay_ref = np.prod(1 + account(btc, overlay(pos))[0])
        overlay_paths = np.prod(1 + account(btc, overlay(other))[0], axis=1)
        data[key + "_overlay_gap"] = overlay_paths / overlay_ref - 1
        data[key + "_max_move"] = abs(other - pos).max(axis=1)
        data[key + "_reversals"] = (other * pos < 0).sum(axis=1)
    return pd.DataFrame(data).to_dict("records")


def sparse_paths(window, scope, panel, full, variants):
    """Changed weekly targets only. A one-based index addresses a week in that window."""
    for i, source in enumerate(panel.sources):
        changes = {}
        for key in MAIN:
            position = variants[key][i]
            different = np.where(abs(position - full[key]) > EPS)[0]
            changes[key] = " ".join(f"{j+1}={position[j]:.12g}" for j in different)
        yield dict(window=window, scope=scope, source=source, **changes)


def evaluate(panel, btc, window, scope, rows):
    common = dict(window=window, scope=scope)
    if len(btc) != len(panel.ends):
        raise ValueError("Price and decision calendars disagree")
    full = {k: a[0] for k, a in signals(panel).items()}
    scales = matched(full)
    base = with_controls(full, scales)
    base["buy_hold"] = np.ones_like(btc)
    summary, overlays = {}, {}
    constant = path_metrics(btc, np.full_like(btc, .5))
    for key in MAIN:
        held = overlay(full[key])
        metrics = path_metrics(btc, held)
        flat = path_metrics(btc, np.full_like(btc, metrics["exposure"]))
        overlays[key] = dict(**common, rule=key, **metrics,
                             half_net=constant["net_return"], half_drawdown=constant["drawdown"],
                             half_volatility=constant["volatility"],
                             contribution=metrics["net_return"] - constant["net_return"],
                             matched_net=flat["net_return"], matched_drawdown=flat["drawdown"],
                             matched_volatility=flat["volatility"])
        # Separate the effect of lower news risk from the effect of changing the signal.
        amplitude = scales.get("matched_" + key, 1.)
        neutral = overlay(amplitude * full["original"])
        overlays[key].update(news_scale=amplitude, scaled_original_net=path_metrics(btc, neutral)["net_return"])
        for cost in FEES:
            if cost != 10:
                net = account(btc, held, cost)[0]
                overlays[key][f"net_{cost}bps"] = np.prod(1 + net) - 1
    weekly = {**common, "week_ending": panel.ends, "btc_return": btc}
    for field in ("delta", "low", "high", "dispersion"):
        weekly[field] = full[field]
    for rule, held in base.items():
        tags = dict(**common, rule=rule)
        metrics = path_metrics(btc, held)
        summary[rule] = dict(**tags, **metrics)
        if rule in MAIN:
            summary[rule]["low_activity"] = int(metrics["exposure"] < .5 * abs(full["original"]).mean())
        for cost in FEES:
            if cost != 10:
                net = account(btc, held, cost)[0]
                summary[rule][f"net_{cost}bps"] = np.prod(1 + net) - 1
        if rule in MAIN:
            weekly[rule] = held
            weekly[rule + "_net"] = account(btc, held)[0]
        if window == "reference":
            net = account(btc, held)[0]
            for year in panel.ends.year.unique():
                keep = panel.ends.year == year
                rows["years"].append(dict(**tags, year=year, weeks=int(keep.sum()),
                                          exposure=np.mean(abs(held[keep])),
                                          net_return=np.prod(1 + net[keep]) - 1))

    for kind in SCENARIOS:
        variants, removed = tried(panel, full, kind)
        if kind == "one":
            rows["drift"].extend(dict(**common, **r) for r in friction_check(btc, full, variants))
            name = "sources_" + window
            rows.setdefault(name, []).extend(by_source(panel, btc, full, variants, scope))
            path_name = f"paths_{window}_{scope}" if window == "reference" else f"paths_checks_{scope}"
            rows.setdefault(path_name, []).extend(sparse_paths(window, scope, panel, full, variants))
        for rule, paths in with_controls(variants, scales).items():
            metrics = stress_metrics(btc, base[rule], paths)
            if rule == "bounded" and metrics["max_move"] > removed * SOURCE_LIMIT + EPS:
                raise AssertionError("Exceeded the target change limit")
            if rule in MAIN:
                stress = stress_metrics(btc, overlay(base[rule]), overlay(paths))
                if rule == "bounded" and stress["max_move"] > .25 * removed * SOURCE_LIMIT + EPS:
                    raise AssertionError("Exceeded the overlay limit")
                if kind == "one":
                    amplitude = overlays[rule]["news_scale"]
                    control = stress_metrics(btc, overlay(amplitude * full["original"]),
                                             overlay(amplitude * variants["original"]))
                    overlays[rule].update(stress, scaled_original_gap=control["worst_gap"])
                else:
                    rows["overlay_outages"].append(dict(**common, rule=rule, kind=kind,
                                                        removed=removed, **stress))
            if kind == "one":
                summary[rule].update(metrics)
                if rule == "guarded" and metrics["reversals"]:
                    raise AssertionError("Unexpected guarded reversal on single deletion")
                if rule in MAIN:
                    weekly[rule + "_reversals"] = ((paths * base[rule]) < 0).sum(axis=0)
                    weekly[rule + "_max_move"] = abs(paths - base[rule]).max(axis=0)
            else:
                table = "outages" if kind in ("pair", "temporary") else "group_outages"
                rows[table].append(dict(**common, rule=rule, kind=kind, removed=removed, **metrics))
    rows["overlay"].extend(overlays.values())
    rows["summary"].extend(summary.values())
    name = "weekly_reference" if window == "reference" else "weekly_checks"
    rows[name].extend(pd.DataFrame(weekly).to_dict("records"))
    return coverage(full)


def run(cache, output, target, periods):
    if not periods or len(set(periods)) != len(periods):
        raise ValueError("Specify distinct windows")
    if (target / "inputs.csv").is_file():
        previous = set(pd.read_csv(target / "inputs.csv").window)
        if not previous.issubset(periods):
            raise ValueError("Use a separate target for a partial run")
    rows = {k: [] for k in ("inputs", "drift", "summary", "years", "outages", "group_outages", "weekly_reference",
                              "weekly_checks", "overlay", "overlay_outages")}
    for key in periods:
        window = WINDOWS[key]
        frame = read_scores(output, key)
        prices, checksum = read_prices(cache, key)
        btc = prices.pct_change(fill_method=None).iloc[1:]
        info = identity(key, output / "trained/cryptolin/title/selection.json")
        scores = (output / "coindesk-tuned/scores.parquet" if key == "reference"
                  else scored_path(output, key))
        for scope in ("all", "btc"):
            panel = daily_panel(frame, window, scope)
            if not panel.ends.equals(btc.index):
                raise ValueError("Mismatched Wednesday closes")
            counts = panel.counts
            print(f"{key} / {scope}: {counts.sum():,} articles, {len(panel.sources)} sources, "
                  f"{len(btc)} returns", flush=True)
            rows["inputs"].append(dict(window=key, scope=scope, archive_feed=window.feed,
                                       start=window.start, end=window.end, returns=len(btc),
                                       first_news=info["first"], last_news=info["last"],
                                       days=len(panel.days), covered=int((counts.sum(axis=0) > 0).sum()),
                                       articles=int(counts.sum()), sources=len(panel.sources),
                                       top_share=counts.sum(axis=1).max() / counts.sum(),
                                       archive_sha256=info["archive"], selection_sha256=info["selection"],
                                       prices_sha256=checksum, scores_sha256=digest(scores)))
            rows["inputs"][-1].update(evaluate(panel, btc.to_numpy(), key, scope, rows))
    target.mkdir(exist_ok=True, parents=True)
    for name, records in rows.items():
        if records:
            pd.DataFrame(records).to_csv(target / (name + ".csv"), index=False,
                                         float_format="%.10f", date_format="%Y-%m-%d")
    print(f"Wrote aggregate results to {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("news_cache"))
    parser.add_argument("--output", type=Path, default=Path("news_output"),
                        help="Saved models' selections and predictions")
    parser.add_argument("--target", type=Path, default=Path("news_output/stability/report"))
    parser.add_argument("--periods", nargs="+", choices=list(WINDOWS), default=list(WINDOWS))
    run(**vars(parser.parse_args()))
