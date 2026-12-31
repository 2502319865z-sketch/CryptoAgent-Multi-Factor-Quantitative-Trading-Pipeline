"""Replay one observed Tuesday batch arriving 24h late. Never rewrite an earlier trade."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .observed_feeds import LONG, SHORT
from .observed_study import FEEDS
from .robust_feeds import WINDOWS
from .robust_prices import read_prices, window_prices
from .source_study import overlay
from .sparse_study import paths
from .stability import _bound, _changes, account, daily_panel, source_votes

RULES = ("original", "bounded")
POLICIES = ("arrival", "dated", "quarantine")
TOL = 1e-10


def delayed(panel, ids, days):
    """Move each incident to Wednesday in its own scenario. Recompute the entire path."""
    n = len(panel.ends)
    rows = np.arange(len(ids))
    source_count = panel.counts[ids]
    source_total = panel.totals[ids]

    def move(table):
        # Drop the final Tuesday when the catch-up lies outside the input window.
        result = table.copy()
        valid = days + 1 < table.shape[1]
        following = (rows[valid], days[valid]+1)
        result[following] += table[rows[valid], days[valid]]
        result[rows, days] = 0
        return result

    count, total = move(source_count), move(source_total)
    summed = panel.totals.sum(axis=0) + (total - source_total)
    issued = panel.counts.sum(axis=0) + (count - source_count)
    direction = -np.sign(np.nan_to_num(_changes(summed, issued, n)))
    covered = (panel.counts > 0).sum(axis=0) + (count > 0) - (source_count > 0)
    delta = source_votes(replace(panel, sources=tuple(panel.sources[i] for i in ids),
                                 totals=total, counts=count))
    votes = source_votes(panel)
    bounded = _bound(votes.sum(axis=0) + delta - votes[ids], covered, n)
    return dict(original=direction, bounded=bounded)


def scenarios(panel, batch=128):
    """Return targets for all nonempty publisher-Tuesdays, including harmless delays."""
    n, width = len(panel.ends), len(panel.days)
    if (batch < 1 or width not in (7*n, 7*(n+1)) or panel.days[0].weekday() != 2
            or not panel.days.equals(pd.date_range(panel.days[0], periods=width))
            or not panel.ends.equals(pd.date_range(end=panel.days[-1] + pd.Timedelta(days=8),
                                                   periods=n, freq="7D"))):
        raise ValueError("Expected a complete Wednesday-Tuesday news calendar and positive batch")
    ids, week = np.nonzero(panel.counts[:, 6::7])
    dates = week*7+6
    if not len(ids):
        raise ValueError("No nonempty Tuesday batch")
    # The first warm-up Tuesday can fall before the first portfolio decision.
    first = week + n - width//7
    active = np.flatnonzero(first >= 0)
    index = (active, first[active])
    masks = np.vstack([np.zeros(len(panel.sources), bool), np.eye(len(panel.sources), dtype=bool)])
    clean = paths(panel, masks)
    base = {rule: overlay(clean[rule][0]) for rule in RULES}
    variants = {rule: {k: np.tile(base[rule], (len(ids), 1)) for k in POLICIES} for rule in RULES}
    for start in range(0, len(ids), batch):
        step = slice(start, start+batch)
        changes = delayed(panel, ids[step], dates[step])
        for rule in RULES:
            variants[rule]["arrival"][step] = overlay(changes[rule])
    for rule, out in variants.items():
        # Original timestamps are usable only from the next decision onward.
        out["dated"][index] = out["arrival"][index]
        out["quarantine"][index] = overlay(clean[rule][ids[active]+1, first[active]])
        for policy, targets in out.items():
            r, w = np.nonzero(abs(targets - base[rule]) > TOL)
            last = 2 if policy == "arrival" else 0
            if (w < first[r]).any() or (w > first[r]+last).any():
                raise AssertionError("Effect outside the eligible decisions")
    return ids, dates, base, variants


def summarize(panel, market, tags):
    ids, days, clean, variants = scenarios(panel)
    if not market.index.equals(panel.ends):
        raise ValueError("Market and input clocks differ")
    prices = market.to_numpy()
    for rule, base in clean.items():
        reference = np.prod(1 + account(prices, base)[0])
        for policy, held in variants[rule].items():
            terminal = np.prod(1 + account(prices, held)[0], axis=1)
            gaps = terminal/reference - 1
            shift = abs(held - base)
            limit = .05 if policy == "quarantine" else .10
            if rule == "bounded" and shift.max() > limit + TOL:
                raise AssertionError("Publisher shift exceeded the policy limit")
            i, j = np.unravel_index(shift.argmax(), shift.shape)
            k = int(np.argmax(abs(gaps)))
            moved, differed = shift[i, j] > TOL, abs(gaps[k]) > TOL
            yield dict(**tags, rule=rule, policy=policy, weeks=len(prices), incidents=len(days),
                       articles=int(panel.counts[ids, days].sum()),
                       changed=int((shift.max(axis=1) > TOL).sum()),
                       changed_targets=int((shift > TOL).sum()),
                       above_five=int((shift.max(axis=1) > .05 + TOL).sum()),
                       max_affected=int((shift > TOL).sum(axis=1).max()),
                       max_move=shift[i, j], shift_source=panel.sources[ids[i]] if moved else "",
                       shift_tuesday=panel.days[days[i]].date() if moved else "",
                       week_ending=panel.ends[j].date() if moved else "",
                       before=base[j] if moved else None, after=held[i, j] if moved else None,
                       net_return=reference-1,
                       min_net=terminal.min()-1, max_net=terminal.max()-1,
                       mean_abs_gap=abs(gaps).mean(), p95_gap=np.quantile(abs(gaps), .95),
                       worst_gap=abs(gaps[k]), signed_gap=gaps[k],
                       gap_source=panel.sources[ids[k]] if differed else "",
                       gap_tuesday=panel.days[days[k]].date() if differed else "")


def inputs(cache, output):
    for name, period in WINDOWS.items():
        scores = pd.read_parquet(output / "stability" / "within" / f"{name}.parquet")
        yield name, period.feed, period, scores, read_prices(cache, name)[0]
    prices = window_prices(cache, LONG)[0]
    for name, period, feeds in [("long", LONG, ["gdelt"]), ("short", SHORT, FEEDS)]:
        for feed in feeds:
            scores = pd.read_parquet(output / "observed" / "inputs" / f"{name}_{feed}.parquet")
            yield name, feed, period, scores, prices


def run(cache, output, target):
    results = []
    for name, feed, period, scores, prices in inputs(cache, output):
        market = prices.loc[period.closes].pct_change(fill_method=None).iloc[1:]
        for scope in ("all", "btc"):
            panel = daily_panel(scores, period, scope)
            label = "theme" if scope == "all" and period in (LONG, SHORT) else scope
            tags = dict(window=name, feed=feed, scope=label)
            results.extend(summarize(panel, market, tags))
    target.parent.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(results).to_csv(target, index=False, float_format="%.10f")
    print(f"Wrote {len(results)} delay comparisons to {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("news_cache"))
    parser.add_argument("--output", type=Path, default=Path("news_output"))
    parser.add_argument("--target", type=Path, default=Path("news_output/stability/delays.csv"))
    run(**vars(parser.parse_args()))
