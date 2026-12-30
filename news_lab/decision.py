"""Inspect one historical Wednesday target using local scores and no price data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .robust_feeds import KEEP, Window, window_rows
from .source_study import MAIN, overlay
from .stability import SOURCE_LIMIT, daily_panel, exclusions, signals


def decision(frame, date, scope="all"):
    opening = pd.Timestamp(date)
    if (pd.isna(opening) or opening.tz is not None or opening != opening.normalize()
            or opening.weekday() != 2):
        raise ValueError("Supply a Wednesday date without a time or timezone")
    ending = opening + pd.Timedelta(days=7)
    window = Window("local", str(opening.date()), str(ending.date()))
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
    result = dict(decision=window.start, end=window.end, scope=scope,
                  first_news=str(panel.days[0].date()), last_news=str(panel.days[-1].date()),
                  articles=int(panel.counts.sum()), sources=len(panel.sources),
                  minimum_daily_sources=minimum, missing_days=int((daily_sources == 0).sum()),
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
    if result["rules"]["bounded"]["max_change"] > SOURCE_LIMIT + 1e-12:
        raise AssertionError("Source impact exceeded its limit")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, help="Scored, already deduplicated Parquet file")
    parser.add_argument("--date", required=True, help="Wednesday at the start of the return week")
    parser.add_argument("--scope", choices=("all", "btc"), default="all")
    args = parser.parse_args()
    data = pd.read_parquet(args.scores, columns=KEEP)
    print(json.dumps(decision(data, args.date, args.scope), allow_nan=False, indent=2))
