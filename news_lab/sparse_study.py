"""Post-hoc activity and cross-vendor diagnostics. Uses saved scores, never selects a rule."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd

from .observed_feeds import LONG, SHORT
from .observed_study import FEEDS
from .robust_feeds import WINDOWS, read_scores
from .robust_prices import read_prices, window_prices
from .source_study import overlay
from .stability import (EPS, SOURCE_LIMIT, _bound, _changes, account, daily_panel, path_metrics,
                        source_votes, stress_metrics)
from .vendor_stress import VENDORS, compare as vendor_outages

RULES = ("original", "bounded", "unsmoothed")


def paths(panel, masks):
    """Price-free ablation. The original and both paired variants share one calendar."""
    if masks.dtype != bool or masks.ndim != 2 or masks.shape[1] != len(panel.sources):
        raise ValueError("Expected a Boolean deletion mask per scenario")
    keep = ~masks
    n = len(panel.ends)
    d = _changes(keep @ panel.totals, keep @ panel.counts, n)
    counts = keep @ (panel.counts > 0).astype(np.int64)
    votes = source_votes(panel)
    ceiling = _bound(np.ones((len(keep), votes.shape[1])), counts, n)
    standard = _bound(keep @ votes, counts, n)
    raw = _bound(keep @ (SOURCE_LIMIT * np.sign(votes)), counts, n)
    return dict(original=-np.sign(np.nan_to_num(d, nan=0.)), bounded=standard,
                unsmoothed=raw, ceiling=ceiling)


def vote_rows(panel, tags):
    """Only weekly counts, 7-bit day masks and vote direction. No individual scores."""
    n = len(panel.sources)
    daily = panel.counts.reshape(n, -1, 7)
    issued = daily.sum(axis=2)
    bits = (daily > 0) @ (1 << np.arange(7))
    vote = np.pad(np.sign(source_votes(panel)).astype(int), ((0, 0), (1, 0)))
    for j, name in enumerate(panel.sources):
        tokens = [f"{i+1}:{issued[j,i]}:{bits[j,i]:02x}:{vote[j,i]}"
                  for i in np.flatnonzero(issued[j])]
        yield dict(**tags, source=name, weeks=" ".join(tokens))


def study(panel, btc, tags):
    """Expose the activity ceiling and compare each rule to an exposure-matched control."""
    size = len(panel.sources)
    masks = np.vstack([np.zeros((1, size), bool), np.eye(size, dtype=bool)])
    variants = paths(panel, masks)
    ceiling = variants["ceiling"][0]
    original = variants["original"]
    baseline = np.mean(abs(original[0]))
    for rule in RULES:
        full, other = variants[rule][0], variants[rule][1:]
        avg = np.mean(abs(full))
        ratio = avg / baseline if baseline > EPS else np.nan
        scale = min(1., ratio) if baseline > EPS else 0.
        control = overlay(scale * original)
        held, deleted = overlay(full), overlay(other)
        stress = stress_metrics(btc, held, deleted)
        if rule != "original":
            if stress["max_move"] > SOURCE_LIMIT/4 + EPS or (abs(full) > ceiling + EPS).any():
                raise AssertionError("Single deletion or coverage limit exceeded")
        fees = {f"net_{bps}bps": path_metrics(btc, held, bps)["net_return"] for bps in (0, 5, 25)}
        yield dict(**tags, rule=rule, weeks=len(btc), sources=size, articles=int(panel.counts.sum()),
                   active_signal=np.count_nonzero(full), avg_signal=avg, relative_signal=ratio,
                   mean_ceiling=ceiling.mean(), relative_ceiling=ceiling.mean()/baseline if baseline else np.nan,
                   low_activity=int(baseline <= EPS or ratio < .5),
                   matched_gap=stress_metrics(btc, control[0], control[1:])["worst_gap"],
                   matched_net=path_metrics(btc, control[0])["net_return"],
                   **path_metrics(btc, held), **stress, **fees)


def normalize(key):
    """Case and separator matching only. A shared string does not verify ownership."""
    result = re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", key).casefold())
    if not result:
        raise ValueError("An empty group would conflate unrelated source IDs")
    return result


def grouped(panels, names, btc, tags):
    """Delete all IDs of a shared spelling in all archives, including local collisions."""
    groups = defaultdict(list)
    for i, panel in enumerate(panels):
        for j, source in enumerate(panel.sources):
            groups[normalize(source)].append((i, j))
    shared = {k: groups[k] for k in sorted(groups) if len({i for i, _ in groups[k]}) >= 2}
    if not shared:
        return
    targets = []
    for i, panel in enumerate(panels):
        masks = np.zeros((1 + len(shared), len(panel.sources)), dtype=bool)
        for j, group in enumerate(shared.values(), 1):
            for index, src in group:
                if i == index:
                    masks[j, src] = True
        targets.append(paths(panel, masks))
    for rule in ("original", "bounded"):
        combined = overlay(np.mean([t[rule] for t in targets], axis=0))
        net, _ = account(btc, combined)
        nav = np.prod(1 + net, axis=1)
        for j, (key, group) in enumerate(shared.items(), 1):
            lost = sorted({i for i, _ in group})
            limit = len(group)*SOURCE_LIMIT*.25/len(panels)
            move = abs(combined[j] - combined[0]).max()
            if rule == "bounded" and move > limit + EPS:
                raise AssertionError("Joint loss exceeded the sum of individual bounds")
            yield dict(**tags, rule=rule, group=key, vendors="+".join(names[i] for i in lost),
                       ids=len(group), collision=int(len(group) != len(lost)),
                       base_net=nav[0]-1, net_return=nav[j]-1, gap=nav[j]/nav[0]-1,
                       max_move=move, bounded_limit=limit)


def returns(close, period):
    """Select exactly the requested Wednesday closes, with no carry between periods."""
    return close.loc[period.closes].pct_change(fill_method=None).iloc[1:].to_numpy()


def run(cache, output, target):
    rows, joint, late, ledger = [], [], [], []
    for key, period in WINDOWS.items():
        btc = returns(read_prices(cache, key)[0], period)
        expanded = pd.read_parquet(output / "stability" / "within" / f"{key}.parquet")
        if key in ("earlier", "reference"):
            frames = [read_scores(output, key if f == "coindesk" else f"{f}_{key}") for f in VENDORS]
        for scope in ("all", "btc"):
            tags = dict(window=key, feed=period.feed, scope=scope)
            panel = daily_panel(expanded, period, scope)
            rows.extend(study(panel, btc, tags))
            ledger.extend(vote_rows(panel, tags))
            if key in ("earlier", "reference"):
                panels = [daily_panel(f, period, scope) for f in frames]
                joint.extend(grouped(panels, VENDORS, btc, dict(window=key, scope=scope)))
    price = window_prices(cache, LONG)[0]
    for period, label, names in [(LONG, "long", ("gdelt",)), (SHORT, "short", FEEDS)]:
        btc = returns(price, period)
        for scope in ("theme", "btc"):
            early = []
            for feed in names:
                frame = pd.read_parquet(output / "observed" / "inputs" / f"{label}_{feed}.parquet")
                panel = daily_panel(frame, period, "btc" if scope == "btc" else "all")
                tags = dict(window=label, feed=feed, scope=scope)
                rows.extend(study(panel, btc, tags))
                ledger.extend(vote_rows(panel, tags))
                if period == SHORT:
                    early.append(paths(panel, np.zeros((1, len(panel.sources)), dtype=bool)))
            if period == SHORT:
                for rule in ("original", "bounded"):
                    votes = np.vstack([r[rule][0] for r in early])
                    for result in vendor_outages(votes, btc, names):
                        late.append(dict(scope=scope, window=label, rule=rule, **result))
    target.mkdir(exist_ok=True, parents=True)
    vote_table = pd.DataFrame(ledger)
    part = vote_table.window.where(vote_table.window.isin(["reference", "earlier"]), "extra")
    for (name, scope), frame in vote_table.groupby([part, "scope"]):
        frame.to_csv(target / f"votes_{name}_{scope}.csv", index=False)
    for name, data in (("smoothing", rows), ("shared", joint), ("outages", late)):
        if not data:
            raise ValueError(f"Empty diagnostic {name}")
        pd.DataFrame(data).to_csv(target / (name + ".csv"), index=False, float_format="%.10f")
        print(f"{name}: {len(data)} comparisons", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("news_cache"))
    parser.add_argument("--output", type=Path, default=Path("news_output"))
    parser.add_argument("--target", type=Path, default=Path("news_output/sparse"))
    run(**vars(parser.parse_args()))
