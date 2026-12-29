"""Build a portable, aggregate-only experiment summary from saved test artifacts."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .experiment import TASKS, read_json
from .resources import digest

NAMES = {
    "vader": "VADER", "custom_vader": "Custom VADER", "finbert": "FinBERT",
    "phrase_vader": "Custom + phrases", "tfidf": "TF-IDF + logistic",
    "finbert_tuned": "Tuned FinBERT", "majority": "Majority class",
    "combined_scores": "Score combination", "finbert_calibrated": "FinBERT score fit",
}
DISPLAY = ["vader", "custom_vader", "finbert", "tfidf", "finbert_tuned"]


def verified_tables(folder):
    manifest = read_json(folder / "manifest.json")
    selection = read_json(folder / "selection.json")
    if manifest["selection"] != digest(folder / "selection.json"):
        raise ValueError(f"Selection changed after test for {folder}")
    scores = pd.read_csv(folder / "metrics.csv").set_index("model")
    matrix = pd.read_csv(folder / "confusion.csv")
    if not scores.n.eq(manifest["test_n"]).all():
        raise ValueError("Inconsistent support")
    for name, rows in matrix.groupby("model"):
        counts = rows.pivot(index="actual", columns="predicted", values="n").to_numpy()
        tp = np.diag(counts)
        denominator = counts.sum(axis=0) + counts.sum(axis=1)
        f1 = np.divide(2 * tp, denominator, out=np.zeros(3), where=denominator > 0)
        if (counts.sum() != manifest["test_n"] or not np.isclose(f1.mean(), scores.loc[name, "macro_f1"])
                or not np.isclose(tp.sum() / counts.sum(), scores.loc[name, "accuracy"])):
            raise ValueError(f"Metrics do not match confusion matrix for {name}")
    return manifest, selection, scores


def aggregate(output, target, include_summary=False):
    """Allowlist aggregate fields. Do not publish row-level examples, text or weights."""
    target.mkdir(parents=True, exist_ok=True)
    tasks = [("cryptolin", "title"), ("dlt", "title")]
    if include_summary:
        tasks.append(("dlt", "summary"))
    metrics, comparisons, replicates, slices, confusions, calibration = [], [], [], [], [], []
    for source, view in tasks:
        folder = output / "trained" / source / view
        manifest, selection, scores = verified_tables(folder)
        scores["validation_winner"] = scores.index == selection["selected"]
        scores["validation_f1"] = pd.Series({k: v["macro_f1"] for k, v in selection["entries"].items()})
        validation = pd.read_csv(folder / "validation.csv").set_index("name")
        for key in ["vader", "custom_vader", "phrase_vader", "finbert"]:
            scores.loc[key, "validation_f1"] = validation.loc[key, "macro_f1"]
        cols = ["n", "observed_weeks", "accuracy", "macro_f1", "f1_low", "f1_high",
                "macro_precision", "macro_recall", "validation_f1", "validation_winner"]
        metrics.append(scores[cols].reset_index().assign(source=source, view=view))
        pairs = pd.read_csv(folder / "differences.csv")
        pairs = pairs[pairs["first"].isin(DISPLAY) & pairs["second"].isin(DISPLAY)]
        comparisons.append(pairs.assign(source=source, view=view))
        rep = pd.read_csv(folder / "replicates.csv")
        rep = rep[["name", "seed", "best_epoch", "parameters", "n", "accuracy", "macro_f1"]]
        replicates.append(rep.assign(source=source, view=view,
                                     selected=rep.name.eq(selection["entries"]["finbert_tuned"]["name"])))
        breakdown = pd.read_csv(folder / "slices.csv")
        slices.append(breakdown.loc[breakdown.model.isin(DISPLAY),
                                    ["model", "subset", "target", "n", "accuracy", "macro_f1"]]
                      .assign(source=source, view=view))
        mat = pd.read_csv(folder / "confusion.csv")
        confusions.append(mat.loc[mat.model.isin(DISPLAY)].assign(source=source, view=view))
        quality = pd.read_csv(folder / "calibration.csv")
        calibration.append(quality.assign(source=source, view=view))
        if manifest["classes"] != list(TASKS[source]):
            raise ValueError("Invalid class order")
    for name, rows in {"holdout": metrics, "paired_f1": comparisons, "validation_seeds": replicates,
                       "slices": slices, "confusion": confusions, "calibration": calibration}.items():
        table = pd.concat(rows, ignore_index=True)
        cols = ["source", "view"] + [c for c in table if c not in ["source", "view"]]
        table[cols].to_csv(target / f"{name}.csv", index=False, float_format="%.7f")
    archive = output / "coindesk"
    for name in ["distributions", "agreement", "market_replay", "legacy_coverage"]:
        if (archive / f"{name}.csv").is_file():
            pd.read_csv(archive / f"{name}.csv").to_csv(target / f"{name}.csv", index=False,
                                                       float_format="%.7f")
    if (output / "lexicon_audit.csv").is_file():
        pd.read_csv(output / "lexicon_audit.csv").to_csv(target / "lexicon_audit.csv", index=False)
    if include_summary and (output / "context_effect.csv").is_file():
        pd.read_csv(output / "context_effect.csv").to_csv(target / "context_effect.csv", index=False,
                                                          float_format="%.7f")
    tuned = output / "coindesk-tuned" / "market_replay.csv"
    if tuned.is_file():
        pd.read_csv(tuned).to_csv(target / "transfer_replay.csv", index=False, float_format="%.7f")


def plot_scores(summary, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter
    data = pd.read_csv(summary / "holdout.csv")
    ink, muted, green = "#162A3C", "#455F70", "#047D6E"
    colors = ["#7990A2", "#607D96", "#326AAC", "#997637", green]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.6), sharex=True)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=.165, right=.963, bottom=.225, top=.66, wspace=.11)
    fig.text(.045, .914, "CryptoAgent   /   News research", color=green, fontsize=11, weight="bold")
    fig.text(.045, .825, "How well do models classify crypto headlines?", color=ink,
             fontsize=22, weight="bold")
    for ax, task, title in zip(axes, ["cryptolin", "dlt"], ["Human sentiment", "Community direction"]):
        rows = data[(data.source == task) & (data.view == "title")].set_index("model").loc[DISPLAY]
        count = int(rows.n.iloc[0])
        ax.set_title(f"{title}   ·   {count:,} items", loc="left", fontsize=13, weight="bold",
                     color=ink, pad=13)
        for j, (_, row) in enumerate(rows.iterrows()):
            y = len(rows) - j - 1
            ax.barh(y, row.macro_f1, height=.56, color=colors[j], zorder=2)
            ax.plot([row.f1_low, row.f1_high], [y, y], color=ink, lw=1.65, marker="|",
                    markersize=7, zorder=3)
            ax.text(row.f1_high + .023, y, f"{row.macro_f1:.3f}", va="center", fontsize=10.5,
                    weight="bold", color=green if j == len(rows)-1 else ink)
        ax.set_yticks(range(len(rows)), [NAMES[x] for x in reversed(DISPLAY)] if task == "cryptolin" else [])
        ax.set_xlim(0, .83)
        ax.set_xticks([0, .2, .4, .6, .8])
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.tick_params(axis="both", length=0, pad=7, colors=muted)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#DFE7ED", lw=.8)
    fig.text(.045, .105, "Three-class macro-F1   ·   Higher is better   ·   Lines show 95% weekly bootstrap intervals",
             fontsize=10.5, color=ink)
    fig.text(.045, .055, "Separate time splits and models for CryptoLin and DLT-Sentiment-News. Neither task measures investment returns.",
             fontsize=10, color=muted)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("news_output"))
    parser.add_argument("--target", type=Path, default=Path("news_output/report"))
    parser.add_argument("--include-summary", action="store_true")
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    aggregate(args.output, args.target, args.include_summary)
    if args.plot:
        plot_scores(args.target, args.plot)
    print(f"Aggregates saved in {args.target}")


if __name__ == "__main__":
    main()
