"""Build a self-contained bilingual comparison from the public aggregate CSVs.

No network, model weights, API credentials or external JavaScript libraries are needed.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import date, timedelta
from math import prod
from pathlib import Path

MODELS = ["vader", "custom_vader", "finbert", "tfidf", "finbert_tuned"]
LABELS = {"cryptolin": ["negative", "neutral", "positive"],
          "dlt": ["bearish", "neutral", "bullish"]}


def rows(folder, file, source=None):
    with (folder / f"{file}.csv").open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f)
                if source is None or (r["source"] == source and r["view"] == "title")]


def packet(folder):
    data = {}
    for task, labels in LABELS.items():
        stats = rows(folder, "holdout", task)
        matrix = rows(folder, "confusion", task)
        pairs = rows(folder, "paired_f1", task)
        models, comparisons = [], {}
        for name in MODELS:
            record, = [r for r in stats if r["model"] == name]
            counts = [[0] * 3 for _ in labels]
            for item in matrix:
                if item["model"] == name:
                    counts[labels.index(item["actual"])][labels.index(item["predicted"])] = int(item["n"])
            total = sum(map(sum, counts))
            correct = sum(counts[i][i] for i in range(3))
            if total != int(record["n"]) or abs(correct / total - float(record["accuracy"])) > 1e-6:
                raise ValueError(f"Inconsistent matrix {task}/{name}")
            metrics = {key: float(record[key]) for key in
                       ("accuracy", "macro_f1", "f1_low", "f1_high", "validation_f1")}
            models.append(dict(model=name, matrix=counts, n=total, correct=correct, **metrics))
        for pair in pairs:
            i, j = MODELS.index(pair["first"]), MODELS.index(pair["second"])
            delta, low, high = (float(pair[key]) for key in ("delta", "low", "high"))
            improved, worse = int(pair["corrected"]), int(pair["regressed"])
            if improved - worse != models[j]["correct"] - models[i]["correct"]:
                raise ValueError("The paired predictions do not match total correct counts")
            comparisons[f"{j}-{i}"] = [delta, low, high, improved, worse]
            comparisons[f"{i}-{j}"] = [-delta, -high, -low, worse, improved]
        if len(comparisons) != len(MODELS) * (len(MODELS) - 1):
            raise ValueError("Incomplete paired differences")
        data[task] = {"models": models, "comparisons": comparisons,
                      "weeks": int(stats[0]["observed_weeks"])}
    return data


def extensions(folder):
    """Read optional diagnostics as numbers only. Retain support for title-only runs."""
    result = {}
    if (folder / "context_effect.csv").is_file():
        items = {}
        for row in rows(folder, "context_effect"):
            fields = ("title", "summary", "delta", "low", "high", "n", "corrected", "regressed", "changed")
            metrics = {k: float(row[k]) for k in fields}
            if (abs(metrics["summary"] - metrics["title"] - metrics["delta"]) > 2e-7
                    or int(row["summary_correct"]) - int(row["title_correct"])
                    != metrics["corrected"] - metrics["regressed"]):
                raise ValueError("Inconsistent input comparison")
            items[row["model"]] = metrics
        result["context"] = [items[k] for k in ("vader", "custom_vader", "phrase_vader",
                                                "finbert", "finbert_tuned")]
    if (folder / "replay_risk.csv").is_file():
        risk = rows(folder, "replay_risk")
        weekly = rows(folder, "replay_weekly")
        ends = [date.fromisoformat(r["week_ending"]) for r in weekly]
        if (not ends or ends[0].weekday() != 2
                or any(b - a != timedelta(days=7) for a, b in zip(ends, ends[1:]))):
            raise ValueError("Invalid replay calendar")
        fee, = {float(r["cost_bps"]) for r in risk}
        stats, paths = {}, {}
        for row in risk:
            name, scope, run = (row[k] for k in ("model", "universe", "run"))
            key = name if scope == "none" else f"{name}_{scope}"
            if run not in {"fixed", "ensemble", "benchmark"}:
                key += "_" + run
            if int(row["weeks"]) != len(weekly) or key in stats:
                raise ValueError("Unmatched BTC risk report")
            stats[key] = [float(row[k]) for k in ("net_return", "max_drawdown", "net_2023", "net_2024")]
            if key + "_net" in weekly[0]:
                returns = [float(r[key + "_net"]) for r in weekly]
                if abs(prod(1 + x for x in returns) - 1 - stats[key][0]) > 1e-7:
                    raise ValueError("Weekly returns do not match the risk report")
                paths[key] = returns
        changes = {}
        for scope in ("all", "btc"):
            a, b = f"finbert_{scope}", f"finbert_tuned_{scope}"
            changes[scope] = [i for i, r in enumerate(weekly)
                              if float(r[a + "_held"]) != float(r[b + "_held"])]
        gaps = {}
        if (folder / "replay_gaps.csv").is_file():
            for row in rows(folder, "replay_gaps"):
                scope = row["universe"]
                if int(row["block_weeks"]) == 4 and row["reference"] == f"finbert_{scope}":
                    values = [float(row[k]) for k in ("mean_gap_bps", "low_bps", "high_bps")]
                    diff = sum(paths[f"finbert_tuned_{scope}"]) - sum(paths[f"finbert_{scope}"])
                    if int(row["weeks"]) != len(weekly) or abs(diff * 10000 / len(weekly) - values[0]) > 1e-5:
                        raise ValueError("Inconsistent weekly gap")
                    gaps[scope] = values
        sensitive = {}
        if (folder / "replay_source_weeks.csv").is_file():
            for r in rows(folder, "replay_source_weeks"):
                scope = r["universe"]
                count, total = int(r["changed"]), int(r["eligible_sources"])
                day = date.fromisoformat(r["week_ending"])
                if day not in ends or not 0 < count <= total:
                    raise ValueError("Invalid source removal record")
                if scope not in sensitive or count > sensitive[scope]["changed"]:
                    sensitive[scope] = dict(date=day.isoformat(), changed=count, total=total,
                                            points=float(r["index_change"]), btc=float(r["btc_return"]))
        result["replay"] = dict(stats=stats, paths=paths, dates=[d.isoformat() for d in ends],
                                start=(ends[0] - timedelta(days=7)).isoformat(), bps=fee,
                                changes=changes, gaps=gaps, sensitive=sensitive)
    return result


def render(folder, output):
    template = Path(__file__).with_name("comparison.html").read_text(encoding="utf-8")
    data = json.dumps({**packet(folder), **extensions(folder)},
                      ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    html = template.replace("{{BENCHMARK_DATA}}", data.replace("<", "\\u003c"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("docs/benchmark"))
    parser.add_argument("--output", type=Path, default=Path("news_output/comparison.html"))
    args = parser.parse_args()
    render(args.folder, args.output)
    print(f"Saved {args.output}")
