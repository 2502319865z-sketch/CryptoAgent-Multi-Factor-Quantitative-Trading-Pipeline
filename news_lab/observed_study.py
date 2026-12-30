"""Frozen rules on untouched dates. The four-week archives share the same market path."""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .inference import atomic_parquet
from .observed_feeds import LONG, SHORT, collect, eligible, read_observed
from .resources import digest
from .robust_feeds import KEEP
from .robust_prices import window_prices
from .source_study import matched, overlay
from .stability import account, daily_panel, exclusions, path_metrics, signals, stress_metrics
from .transfer import score_later

RULES = ("original", "bounded")
FEEDS = ("gdelt", "doyle", "tigzig")


def compare(panel, market, tags):
    full = signals(panel)
    omit = signals(panel, exclusions(panel, "one"), batch=max(1, 2400 // len(panel.sources)))
    scales = matched(full)
    ret = market.to_numpy()
    if not panel.ends.equals(market.index):
        raise ValueError("Decision and return dates differ")
    base = np.mean(abs(full["original"]))
    common = dict(**tags, articles=int(panel.counts.sum()), sources=len(panel.sources),
                  days=len(panel.days), missing_days=int((panel.counts.sum(axis=0) == 0).sum()),
                  complete=int(np.isfinite(full["delta"]).sum()), weeks=len(market),
                  half_net=path_metrics(ret, np.full(len(ret), .50))["net_return"],
                  btc_net=path_metrics(ret, np.ones(len(ret)))["net_return"])
    weekly = dict(**tags, week_ending=panel.ends, btc_return=ret)
    paths = dict(**tags, source=panel.sources, articles=panel.counts.sum(axis=1))
    summary = []
    for rule in RULES:
        signal = full[rule][0]
        tilt = np.mean(abs(signal))
        held = overlay(signal)
        variants = overlay(omit[rule])
        stress = stress_metrics(ret, held, variants)
        if rule == "bounded" and stress["max_move"] > .05 + 1e-10:
            raise AssertionError("Exceeded one-source bound")
        scale = scales.get("matched_" + rule, 1.)
        control = overlay(scale * full["original"][0])
        alt = overlay(scale * omit["original"])
        stats = path_metrics(ret, held)
        net = account(ret, held)[0]
        gaps = (1 + account(ret, variants)[0]).prod(axis=1) / (1 + stats["net_return"]) - 1
        j = int(np.argmax(np.abs(gaps)))
        weekly[rule] = held
        weekly[rule + "_net"] = net
        paths[rule + "_gap"] = gaps
        paths[rule + "_move"] = abs(variants - held).max(axis=1)
        summary.append(dict(**common, rule=rule, avg_signal=tilt, active_signal=np.count_nonzero(signal),
                            low_activity=int(base <= 1e-12 or tilt < .5 * base),
                            news_scale=scale, matched_gap=stress_metrics(ret, control, alt)["worst_gap"],
                            matched_net=path_metrics(ret, control)["net_return"],
                            max_gap_source=panel.sources[j] if abs(gaps[j]) > 1e-12 else "",
                            **stats, **stress))
    return summary, pd.DataFrame(weekly), pd.DataFrame(paths)


def swaps(short):
    for scope in ("theme", "btc"):
        reports = {key: short[(short.scope == scope) & (short.feed == key)] for key in FEEDS}
        for a, b in combinations(FEEDS, 2):
            x, y = reports[a], reports[b]
            if (x.week_ending.tolist() != y.week_ending.tolist()
                    or not np.array_equal(x.btc_return.to_numpy(), y.btc_return.to_numpy())):
                raise ValueError("Not the same switch calendar")
            for rule in RULES:
                first, second = [(1 + p[rule + "_net"]).prod() for p in (x, y)]
                left, right = x[rule].to_numpy(), y[rule].to_numpy()
                yield dict(scope=scope, rule=rule, first=a, second=b, weeks=len(x),
                           first_net=first-1, second_net=second-1, gap=abs(second/first-1),
                           max_move=max(abs(left-right)), opposite=int(((left-.50)*(right-.50) < 0).sum()))


def run(cache, output, target, offline=False, device="auto", batch_size=64):
    raw = collect(cache, offline, target)
    inputs = [(LONG, "gdelt", raw), (SHORT, "gdelt", raw)]
    inputs.extend((SHORT, feed, read_observed(cache, offline, feed)) for feed in FEEDS[1:])
    selection = output / "trained/cryptolin/title/selection.json"
    data = []
    for period, name, table in inputs:
        sample = eligible(table, period)
        label = "long" if period == LONG else "short"
        scored = score_later(sample, cache, selection, device, batch_size)[KEEP]
        path = output / "observed" / "inputs" / f"{label}_{name}.parquet"
        atomic_parquet(scored, path)
        data.append((period, label, name, scored, digest(path)))
    # Require all headline predictions before accessing any market path.
    prices, price_id = window_prices(cache, LONG, offline=offline)
    rows, paths, weekly = [], [], []
    for period, label, name, frame, checksum in data:
        market = prices.loc[period.closes].pct_change(fill_method=None).iloc[1:]
        for scope in ("theme", "btc"):
            panel = daily_panel(frame, period, "all" if scope == "theme" else "btc")
            tags = dict(window=label, feed=name, scope=scope)
            info, timeline, omitted = compare(panel, market, tags)
            for entry in info:
                entry.update(selection_sha256=digest(selection), scores_sha256=checksum,
                             prices_sha256=price_id)
            rows.extend(info)
            paths.append(omitted)
            weekly.append(timeline)
    hist = pd.concat(weekly, ignore_index=True)
    tables = {"replay": pd.DataFrame(rows), "weekly": hist,
              "swaps": pd.DataFrame(swaps(hist[hist.window == "short"]))}
    for (label, scope), group in pd.concat(paths, ignore_index=True).groupby(["window", "scope"]):
        tables[f"sources_{label}_{scope}"] = group
    for name, table in tables.items():
        table.to_csv(target / (name + ".csv"), index=False, date_format="%Y-%m-%d", float_format="%.10f")
    print(f"Wrote {len(rows)} observations and {len(tables['swaps'])} directed substitutions to {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("news_cache"))
    parser.add_argument("--output", type=Path, default=Path("news_output"))
    parser.add_argument("--target", type=Path, default=Path("news_output/observed"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--offline", action="store_true")
    run(**vars(parser.parse_args()))
