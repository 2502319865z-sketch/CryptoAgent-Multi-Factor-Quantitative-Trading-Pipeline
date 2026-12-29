"""Compare title with title plus description on aligned DLT IDs and fixed recipes."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_dlt
from .experiment import read_json
from .metrics import confusion, f1_from_counts, weekly_bootstrap
from .resources import ensure, digest
from .selection import tuned_probabilities


def compare(frame, title, summary, same_recipe):
    """Report paired input effects with identical test labels and model settings."""
    for table in (title, summary):
        if (frame.id.tolist() != table.id.tolist() or
                not np.array_equal(frame.market_direction, table.target)):
            raise ValueError("Test article or target mismatch")
    y = frame.market_direction.to_numpy()
    rows = []
    for name in ("vader", "custom_vader", "phrase_vader", "finbert", "finbert_tuned"):
        before = title[name].to_numpy() if name != "finbert_tuned" else np.asarray(same_recipe)
        after = summary[name].to_numpy()
        draws = weekly_bootstrap(frame.timestamp, y, {"title": before, "summary": after})
        f1_a = f1_from_counts(confusion(y, before)).mean()
        f1_b = f1_from_counts(confusion(y, after)).mean()
        diff = draws.summary - draws.title
        rows.append(dict(model=name, n=len(y), title=f1_a, summary=f1_b, delta=f1_b-f1_a,
                         low=diff.quantile(.025), high=diff.quantile(.975),
                         changed=int(np.sum(before != after)),
                         corrected=int(np.sum((before != y) & (after == y))),
                         regressed=int(np.sum((before == y) & (after != y))),
                         title_correct=int(np.sum(before == y)), summary_correct=int(np.sum(after == y))))
    return pd.DataFrame(rows)


def run(cache, output, device="auto"):
    from .train import Recipe, verify_run
    root = output / "trained" / "dlt"
    path = root / "summary" / "selection.json"
    params = read_json(path)["entries"]["finbert_tuned"]["params"]
    for view in ("title", "summary"):
        if read_json(root / view / "manifest.json")["selection"] != digest(root / view / "selection.json"):
            raise ValueError(f"Unexpected change to the {view} selection")
    original = Recipe(**params["recipe"])
    if (original != Recipe("dlt", view="summary", blocks=4, lr=1e-5, weighting="balanced")
            or [r["seed"] for r in params["checkpoints"]] != [17, 42, 97]):
        raise ValueError("Invalid DLT summary specification")
    recipe = Recipe(**{**params["recipe"], "view": "title"})
    checkpoints = []
    for pair in params["checkpoints"]:
        seed = pair["seed"]
        record = verify_run(recipe.directory(cache) / str(seed), recipe, seed)
        checkpoints.append({"seed": seed, "weights": record["weights"]})
    # Hold the fitting procedure constant. Only the input and its token cap change.
    config = dict(recipe={**params["recipe"], "view": "title"}, checkpoints=checkpoints)
    frame = load_dlt(ensure(cache, "dlt.parquet", True))
    frame = frame[frame.split == "test"].reset_index(drop=True)
    baseline = pd.read_parquet(root / "title" / "predictions.parquet")
    summary = pd.read_parquet(root / "summary" / "predictions.parquet")
    probs = tuned_probabilities(cache, frame.title.tolist(), config, device=device)
    comparison = compare(frame, baseline, summary, probs.argmax(axis=1))
    comparison.to_csv(output / "context_effect.csv", index=False, float_format="%.7f")
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("news_cache"))
    parser.add_argument("--output", type=Path, default=Path("news_output"))
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    print(run(**vars(parser.parse_args())).round(4).to_string(index=False))
