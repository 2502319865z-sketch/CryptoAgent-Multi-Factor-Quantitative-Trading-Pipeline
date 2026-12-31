"""Equal, fixed news allocations vs reallocating a lost feed. Offline diagnostic only."""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .robust_feeds import PERIODS, read_scores
from .robust_prices import read_prices
from .source_study import MAIN, overlay
from .stability import account, daily_panel, path_metrics, signals

VENDORS = ("coindesk", "dlt", "panic", "yahoo")


def combine(votes, missing=(), policy="reserve"):
    """Average independent feed targets. A feed with insufficient history contributes zero.

    Whole-vendor outages are experiment inputs. An individual missing day or a flat
    decision never triggers extra weight for other vendors, under either policy.
    """
    a = np.asarray(votes, dtype=float)
    if (a.ndim != 2 or a.shape[0] < 2 or not a.shape[1] or not np.isfinite(a).all()
            or (abs(a) > 1).any() or policy not in {"reserve", "redistribute"}
            or any(i < 0 or i >= len(a) for i in missing) or len(set(missing)) != len(missing)):
        raise ValueError("Invalid feed or outage")
    keep = np.ones(len(a), dtype=bool)
    keep[list(missing)] = False
    scale = len(a) if policy == "reserve" else max(1, int(keep.sum()))
    return a[keep].sum(axis=0) / scale


def feed_signals(output, period, scope):
    results = []
    for vendor in VENDORS:
        key = period if vendor == "coindesk" else f"{vendor}_{period}"
        panel = daily_panel(read_scores(output, key), PERIODS[key], scope)
        results.append(signals(panel))
    return {rule: np.vstack([s[rule][0] for s in results]) for rule in MAIN}


def compare(votes, btc, names=VENDORS):
    """One and two whole-vendor outages. Keep the unperturbed book identical."""
    if len(names) != len(votes) or len(set(names)) != len(names):
        raise ValueError("Expected distinct archive names matching the signal matrix")
    base = combine(votes)
    full = overlay(base)
    standard = path_metrics(btc, full)
    core = path_metrics(btc, np.full_like(full, .5))
    avg_news = np.mean(abs(base))
    control = path_metrics(btc, np.full_like(full, np.mean(full)))
    for count in (1, 2):
        for lost in combinations(range(len(votes)), count):
            for policy in ("reserve", "redistribute"):
                held = overlay(combine(votes, lost, policy))
                stats = path_metrics(btc, held)
                move = abs(held - full).max()
                if policy == "reserve" and move > .25 * count / len(votes) + 1e-12:
                    raise AssertionError("Exceeded allocation limit")
                yield dict(policy=policy, unavailable=count,
                           removed="+".join(names[k] for k in lost), weeks=len(btc),
                           avg_abs_news=avg_news, base_exposure=standard["exposure"],
                           base_net=standard["net_return"], base_drawdown=standard["drawdown"],
                           half_net=core["net_return"], matched_net=control["net_return"],
                           **stats, max_move=move, gap=(1+stats["net_return"])/(1+standard["net_return"])-1)


def run(cache, output, target):
    results, weekly = [], []
    for period in ("reference", "earlier"):
        prices, _ = read_prices(cache, period)
        ret = prices.pct_change(fill_method=None).iloc[1:]
        btc = ret.to_numpy()
        for scope in ("all", "btc"):
            for rule, votes in feed_signals(output, period, scope).items():
                tags = dict(window=period, scope=scope, rule=rule)
                results.extend(dict(**tags, **row) for row in compare(votes, btc))
                held = overlay(combine(votes))
                weekly.append(pd.DataFrame(dict(**tags, week_ending=ret.index,
                                                 **dict(zip(VENDORS, votes)), target=held,
                                                 net=account(btc, held)[0])))
    target.mkdir(parents=True, exist_ok=True)
    for period, group in pd.DataFrame(results).groupby("window"):
        group.to_csv(target / f"vendor_outages_{period}.csv", index=False, float_format="%.10f")
    for period, table in pd.concat(weekly).groupby("window"):
        for scope, part in table.groupby("scope"):
            part.to_csv(target / f"vendor_{period}_{scope}.csv", index=False,
                        date_format="%Y-%m-%d", float_format="%.10f")
    print(f"Wrote {len(results)} outages. All comparisons use the same four archives and fees.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("news_cache"))
    parser.add_argument("--output", type=Path, default=Path("news_output"))
    parser.add_argument("--target", type=Path, default=Path("news_output/stability/report"))
    run(**vars(parser.parse_args()))
