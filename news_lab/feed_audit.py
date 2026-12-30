"""Diagnostics for swapping whole news archives and individual model seeds.

Two post-hoc checks. They do not select a model or tune an allocation.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .replay_audit import load_scores
from .resources import digest
from .robust_feeds import SWITCHES, WINDOWS, identity, read_scores, scored_path
from .robust_prices import read_prices
from .source_study import MAIN, coverage, overlay
from .stability import account, daily_panel, exclusions, path_metrics, signals, stress_metrics
from .transfer import TUNED


def compare(panel, alt, btc):
    """Rebuild positions and turnover on one clock. Do not squeeze time over gaps."""
    if not panel.ends.equals(alt.ends) or not panel.ends.equals(btc.index):
        raise ValueError("Cannot compare different calendars")
    original, substitute = signals(panel), signals(alt)
    both = np.isfinite(original["delta"][0]) & np.isfinite(substitute["delta"][0])
    for calendar in ("full", "common"):
        enabled = both if calendar == "common" else np.ones_like(both)
        for key in MAIN:
            first, second = [np.where(enabled, model[key][0], 0.) for model in (original, substitute)]
            a, b = [account(btc, held)[0] for held in (first, second)]
            ref, other = (1 + a).prod(), (1 + b).prod()
            shared = (abs(first) > 0) & (abs(second) > 0)
            base_overlay, alt_overlay = [account(btc, overlay(p))[0] for p in (first, second)]
            oa, ob = (1 + base_overlay).prod(), (1 + alt_overlay).prod()
            eligible = coverage(substitute)
            yield dict(calendar=calendar, rule=key, weeks=len(both), common_weeks=int(both.sum()),
                       **eligible, low_activity=int(abs(second).sum() < .5 * np.sum(
                           abs(np.where(enabled, substitute["original"][0], 0.)))),
                       overlay_reference_net=oa - 1, overlay_alternate_net=ob - 1,
                       overlay_gap=abs(ob / oa - 1),
                       reference_active=np.count_nonzero(first), alternate_active=np.count_nonzero(second),
                       both_active=int(shared.sum()), opposite=int((first * second < 0).sum()),
                       reference_exposure=np.mean(abs(first)), alternate_exposure=np.mean(abs(second)),
                       reference_net=ref - 1, alternate_net=other - 1,
                       wealth_gap=abs(other / ref - 1), mean_abs_position_gap=abs(first - second).mean(),
                       weekly_gap_rms=np.sqrt(np.mean((a - b)**2)))


def swaps(cache, output):
    for key, window in SWITCHES.items():
        feed, period = key.split("_")
        prices, _ = read_prices(cache, period)
        btc = prices.pct_change(fill_method=None).iloc[1:]
        first, second = read_scores(output, period), read_scores(output, key)
        archive = identity(key, output / "trained/cryptolin/title/selection.json")["archive"]
        for scope in ("all", "btc"):
            base = daily_panel(first, WINDOWS[period], scope)
            alt = daily_panel(second, window, scope)
            for result in compare(base, alt, btc):
                yield dict(window=period, scope=scope, substitute=feed,
                           articles=int(alt.counts.sum()), sources=len(alt.sources),
                           days=len(alt.days), covered=int((alt.counts.sum(axis=0) > 0).sum()),
                           **result, archive_sha256=archive, scores_sha256=digest(scored_path(output, key)))


def seeds(cache, output, device):
    table, names = load_scores(cache, output, device)
    prices, _ = read_prices(cache, "reference")
    btc = prices.pct_change(fill_method=None).iloc[1:].to_numpy()
    for scope in ("all", "btc"):
        for name in names + [TUNED]:
            panel = daily_panel(table.assign(**{TUNED: table[name]}), WINDOWS["reference"], scope)
            full, one = signals(panel), signals(panel, exclusions(panel, "one"))
            for rule in MAIN:
                pos = full[rule][0]
                yield dict(scope=scope, seed="ensemble" if name == TUNED else name, rule=rule,
                           **path_metrics(btc, pos), **stress_metrics(btc, pos, one[rule]))


def run(cache, output, target, device):
    target.mkdir(parents=True, exist_ok=True)
    for file, records in (("feed_swap", swaps(cache, output)), ("seeds", seeds(cache, output, device))):
        df = pd.DataFrame(records)
        df.to_csv(target / (file + ".csv"), index=False, float_format="%.10f")
        print(f"{file}: {len(df)} checks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("news_cache"))
    parser.add_argument("--output", type=Path, default=Path("news_output"))
    parser.add_argument("--target", type=Path, default=Path("news_output/stability/report"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto",
                        help="Cache of the original transfer, used to check individual seeds")
    run(**vars(parser.parse_args()))
