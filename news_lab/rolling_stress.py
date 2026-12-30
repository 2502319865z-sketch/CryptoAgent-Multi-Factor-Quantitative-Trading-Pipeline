"""Reprice overlapping 13-week segments using committed positions. Standard library only."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import median

from .stability_report import MODES, ROOT, RULES, packet, positions, replay, value


def rolling(study, width=13):
    """Prior news stays available. Every segment starts and ends with zero position."""
    if width < 2:
        raise ValueError("At least two return weeks required")
    market = [row["btc_return"] for row in study["weeks"]]
    if len(market) < width:
        return
    info = study["info"]
    for rule in RULES:
        base = [w[rule] for w in study["weeks"]]
        paths = [base] + [positions(src[rule], base) for src in study["sources"]]
        for mode in MODES:
            weights = paths if mode == "signal" else [[.5 + .25*w for w in p] for p in paths]
            for stop in range(width, len(market) + 1):
                cut = slice(stop-width, stop)
                ref, *others = [value(replay(market[cut], p[cut])[0]) for p in weights]
                gaps = [abs(v / ref - 1) for v in others]
                yield dict(window=info["window"], scope=info["scope"], mode=mode,
                           rule=rule, width=width, ending=study["weeks"][stop-1]["week_ending"],
                           net=ref-1, worst=max(gaps))


def summarize(studies):
    for window, views in studies.items():
        for scope, study in views.items():
            results = list(rolling(study))
            if not results:
                continue
            for mode in MODES:
                series = {key: [r for r in results if (r["rule"], r["mode"]) == (key, mode)]
                          for key in RULES}
                original = series["original"]
                for key, items in series.items():
                    gaps = [r["worst"] for r in items]
                    net = [r["net"] for r in items]
                    better = sum(x["worst"] < y["worst"] - 1e-9 for x, y in zip(items, original))
                    worse = sum(x["worst"] > y["worst"] + 1e-9 for x, y in zip(items, original))
                    yield dict(window=window, scope=scope, mode=mode, rule=key, width=13,
                               segments=len(items), gap_lower=better, gap_equal=len(items)-better-worse,
                               gap_higher=worse, median_gap=median(gaps), max_gap=max(gaps),
                               worst_ending=items[gaps.index(max(gaps))]["ending"],
                               min_net=min(net), median_net=median(net), max_net=max(net),
                               negative_segments=sum(value < 0 for value in net))


def write(folder, target):
    results = list(summarize(packet(folder)))
    if not results:
        raise ValueError("No window with 13 weekly returns")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        for result in results:
            writer.writerow({k: f"{v:.10f}" if isinstance(v, float) else v for k, v in result.items()})
    print(f"Validated source paths and wrote {len(results)} comparisons to {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT)
    parser.add_argument("--target", type=Path, default=Path("news_output/stability/report/rolling.csv"))
    args = parser.parse_args()
    write(args.folder, args.target)
