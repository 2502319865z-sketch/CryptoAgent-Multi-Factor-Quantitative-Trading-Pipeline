"""Test fixed sizing on unmodified VADER, Custom VADER and pretrained FinBERT scores."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .experiment import read_json
from .resources import ASSETS, COINDESK_REV, MODEL_REV, digest
from .robust_feeds import window_rows
from .robust_prices import PRICE_WINDOWS, read_prices
from .source_study import MAIN, overlay
from .stability import daily_panel, exclusions, path_metrics, signals, stress_metrics
from .transfer import TUNED

CLASSIFIERS = ["vader", "custom_vader", "finbert"]


def archive(output):
    folder = output / "coindesk"
    info = read_json(folder / "manifest.json")
    if (info["revision"] != COINDESK_REV or info["model"] != MODEL_REV
            or info["sha256"] != ASSETS["coindesk.csv"].sha256 or info["buffer_days"] != 1):
        raise ValueError("The original full archive is required")
    path = folder / "scores.parquet"
    table = pd.read_parquet(path, columns=["id", "timestamp", "source", "btc_title", *CLASSIFIERS])
    if len(table) != info["n"] or not table.id.is_unique:
        raise ValueError("Changed archive scores")
    return table, digest(path)


def comparisons(cache, output):
    # No access to the supervised selection or model checkpoint is needed.
    source, signature = archive(output)
    for key in ("legacy", "reference"):
        window = PRICE_WINDOWS[key]
        frame = window_rows(source, window)
        prices, checksum = read_prices(cache, key)
        btc = prices.pct_change(fill_method=None).iloc[1:].to_numpy()
        for scope in ("all", "btc"):
            for model in CLASSIFIERS:
                # TUNED is the name of the numeric score column expected by daily_panel.
                panel = daily_panel(frame.assign(**{TUNED: frame[model]}), window, scope)
                base = signals(panel)
                deletes = signals(panel, exclusions(panel, "one"))
                for mode in ("signal", "overlay"):
                    for rule in MAIN:
                        full, other = base[rule][0], deletes[rule]
                        if mode == "overlay":
                            full, other = overlay(full), overlay(other)
                        # Hold the scale fixed across deletions to isolate pure de-risking.
                        scale = np.sum(abs(base[rule])) / max(1., np.sum(abs(base["original"])))
                        if scale > 1 + 1e-12:
                            raise ValueError("Matched control would require leverage")
                        control, removed = base["original"][0]*scale, deletes["original"]*scale
                        if mode == "overlay":
                            control, removed = overlay(control), overlay(removed)
                        matched = stress_metrics(btc, control, removed)
                        stats = path_metrics(btc, full)
                        stress = stress_metrics(btc, full, other)
                        yield dict(window=key, scope=scope, mode=mode, model=model, rule=rule,
                                   weeks=len(btc), articles=int(panel.counts.sum()),
                                   sources=len(panel.sources), available=int(np.isfinite(base["delta"]).sum()),
                                   **stats, **stress, news_scale=scale, matched_gap=matched["worst_gap"],
                                   matched_net=path_metrics(btc, control)["net_return"],
                                   prices_sha256=checksum, scores_sha256=signature)


def run(cache, output, target):
    table = pd.DataFrame(comparisons(cache, output))
    target.mkdir(parents=True, exist_ok=True)
    table.to_csv(target / "models.csv", index=False, float_format="%.10f")
    print(f"Wrote {len(table)} classifier comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("news_cache"))
    parser.add_argument("--output", type=Path, default=Path("news_output"))
    parser.add_argument("--target", type=Path, default=Path("news_output/stability/report"))
    run(**vars(parser.parse_args()))
