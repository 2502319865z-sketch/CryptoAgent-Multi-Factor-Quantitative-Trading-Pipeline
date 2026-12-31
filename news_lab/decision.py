"""Inspect one historical Wednesday target using local scores and no price data."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .robust_feeds import KEEP, Window, window_rows
from .source_study import MAIN, overlay
from .stability import SOURCE_LIMIT, daily_panel, exclusions, signals


def calendar(date):
    opening = pd.Timestamp(date)
    if (pd.isna(opening) or opening.tz is not None or opening != opening.normalize()
            or opening.weekday() != 2):
        raise ValueError("Supply a Wednesday date without a time or timezone")
    ending = opening + pd.Timedelta(days=7)
    return Window("local", str(opening.date()), str(ending.date()))


def local_decision(path, date, scope, cache, selection, device="auto", batch_size=64,
                   *, timing=None, quarantine=None):
    """Keep all past keys before selecting 14 days. No scores, prices or future rows required."""
    from .archive import load_local
    from .transfer import score_later

    window = calendar(date)
    timing = timing or ("dated" if quarantine is not None else "arrival")
    prefix = load_local(path, within=True, before=pd.Timestamp(window.start, tz="UTC"), timing=timing)
    if quarantine is not None:
        if timing != "dated" or not prefix.source.eq(quarantine).any():
            raise ValueError("Quarantine requires dated history and a known publisher ID")
        prefix = prefix.loc[prefix.source.ne(quarantine)]
    sample = window_rows(prefix, window)
    if sample.empty:
        raise ValueError("No local inputs for the requested 14 days")
    with redirect_stdout(sys.stderr):
        scored = score_later(sample, cache, selection, device, batch_size)
    result = decision(scored, date, scope)
    result["deduplication"] = "within"
    if timing == "dated":
        result["timing"] = timing
    if quarantine is not None:
        result["quarantined_source"] = quarantine
    return result


def decision(frame, date, scope="all"):
    window = calendar(date)
    sample = window_rows(frame, window)
    if scope not in ("all", "btc"):
        raise ValueError("Invalid scope")
    eligible = sample if scope == "all" else sample[sample.btc_title]
    if eligible.source.nunique() < 2:
        raise ValueError("At least two observed sources are needed for this diagnostic")
    panel = daily_panel(sample, window, scope)
    full = signals(panel)
    one = signals(panel, exclusions(panel, "one"))
    daily_sources = (panel.counts > 0).sum(axis=0)
    minimum = int(daily_sources.min())
    paired = (panel.counts[:, :7].sum(axis=1) > 0) & (panel.counts[:, 7:].sum(axis=1) > 0)
    ceiling = min(1., SOURCE_LIMIT * minimum)
    result = dict(decision=window.start, end=window.end, scope=scope,
                  first_news=str(panel.days[0].date()), last_news=str(panel.days[-1].date()),
                  articles=int(panel.counts.sum()), sources=len(panel.sources),
                  paired_sources=int(paired.sum()), minimum_daily_sources=minimum,
                  missing_days=int((daily_sources == 0).sum()),
                  thinnest_days=[str(d.date()) for d in panel.days[daily_sources == minimum]],
                  bounded_signal_ceiling=ceiling, max_news_tilt=.25 * ceiling,
                  coverage_below_half=ceiling < .50,
                  fragile=minimum == 1, rules={})
    for field in ("delta", "low", "high", "dispersion"):
        number = full[field].item()
        result[field] = number if np.isfinite(number) else None
    for key in MAIN:
        held, paths = full[key].item(), one[key][:, 0]
        shift = abs(paths - held)
        worst = int(np.argmax(shift))
        result["rules"][key] = dict(
            signal=held, overlay=overlay(held), min_if_removed=paths.min().item(),
            max_if_removed=paths.max().item(), max_change=shift[worst].item(),
            max_overlay_change=float(abs(overlay(paths[worst]) - overlay(held))),
            example_source=panel.sources[worst] if shift[worst] > 1e-12 else None,
            reversals=int((held * paths < 0).sum()),
        )
    if abs(result["rules"]["bounded"]["signal"]) > ceiling + 1e-12:
        raise AssertionError("Exceeded daily source coverage")
    if result["rules"]["bounded"]["max_change"] > SOURCE_LIMIT + 1e-12:
        raise AssertionError("Source impact exceeded its limit")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Deduplicated scores Parquet, or a CSV with --raw")
    parser.add_argument("--raw", action="store_true", help="Deduplicate local CSV within each source before scoring")
    parser.add_argument("--timing", choices=["arrival", "dated"],
                        help="With --raw, use arrival day or original day after the availability check")
    parser.add_argument("--quarantine", metavar="SOURCE",
                        help="With --raw, exclude an externally flagged source at this cutoff. Implies dated.")
    parser.add_argument("--cache", type=Path, default=Path("news_cache"))
    parser.add_argument("--selection", type=Path, default=Path("news_output/trained/cryptolin/title/selection.json"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--date", required=True, help="Wednesday at the start of the return week")
    parser.add_argument("--scope", choices=("all", "btc"), default="all")
    args = parser.parse_args()
    if (args.timing or args.quarantine is not None) and not args.raw:
        parser.error("--timing and --quarantine require --raw and a CSV with timestamps")
    if args.quarantine is not None and args.timing == "arrival":
        parser.error("--quarantine uses dated history")
    if args.raw:
        result = local_decision(args.input, args.date, args.scope, args.cache, args.selection,
                                args.device, args.batch_size, timing=args.timing, quarantine=args.quarantine)
    else:
        result = decision(pd.read_parquet(args.input, columns=KEEP), args.date, args.scope)
    print(json.dumps(result, allow_nan=False, indent=2))
