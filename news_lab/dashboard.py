"""Build a self-contained bilingual comparison from the public aggregate CSVs.

No network, model weights, API credentials or external JavaScript libraries are needed.
"""
from __future__ import annotations

import argparse
import csv
import json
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


def render(folder, output):
    template = Path(__file__).with_name("comparison.html").read_text(encoding="utf-8")
    data = json.dumps(packet(folder), ensure_ascii=True, separators=(",", ":"), allow_nan=False)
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
