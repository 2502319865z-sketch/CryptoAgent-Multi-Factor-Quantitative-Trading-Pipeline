"""Select training recipes using development data only and persist the decision."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .classical import candidates
from .experiment import TASKS, checked_probabilities, development, saved_predictions, save_json
from .metrics import confusion, summarize
from .resources import ASSETS, CORPORA, MODEL_REV
from .scoring import P_COLS, standard_predictions


def fingerprint(train, val, view):
    """Pin all observable development inputs for the selected candidate."""
    columns = ["id", "title", "timestamp", "target", "vader", "custom_vader", "phrase_vader",
               "phrase_hit", *P_COLS]
    if view == "summary":
        columns.append("description")
    data = pd.concat([train[columns], val[columns]], ignore_index=True)
    return hashlib.sha256(data.to_json(orient="values", double_precision=9).encode()).hexdigest()


def traditional_family(name):
    if name == "majority":
        return "majority"
    if name.endswith("_cutoffs"):
        return name
    if name.startswith("word_"):
        return "tfidf"
    if name.startswith("finbert_scores_"):
        return "finbert_calibrated"
    if name.startswith("combined_scores_"):
        return "combined_scores"
    raise ValueError(f"Unknown supervised control: {name}")


def validate_ensembles(cache, train, val, source, view):
    """Only compare complete, prespecified seed sets. Never cherry-pick a test seed."""
    from .sweep import SEEDS, jobs
    from .train import dev_signature, verify_run
    phase = "summary" if view == "summary" else "replicate"
    for recipe, seeds in jobs(source, phase):
        if tuple(seeds) != SEEDS:
            raise ValueError("Incomplete seed set")
        signature = dev_signature(train, val, recipe)
        validation, files, rows = [], [], []
        for seed in seeds:
            path = recipe.directory(cache) / str(seed)
            record = verify_run(path, recipe, seed, signature)
            probs = saved_predictions(path / "validation.parquet", val.id)
            stats = summarize(confusion(val.target, probs.argmax(axis=1)), TASKS[source])
            if not np.isclose(stats["macro_f1"], record["best_f1"], atol=1e-8):
                raise ValueError("Validation score differs from checkpoint metadata")
            validation.append(probs)
            files.append(dict(seed=seed, best_epoch=record["best_epoch"], weights=record["weights"]))
            rows.append(dict(name=recipe.name, seed=seed, best_epoch=record["best_epoch"],
                             parameters=record["num_parameters"], **stats))
        ensemble = checked_probabilities(np.mean(validation, axis=0), len(val))
        yield recipe.name, ensemble, dict(recipe=asdict(recipe), checkpoints=files), rows


def select(cache, frame, source, view, out, *, neural=False):
    train, val = development(frame, source)
    scores = []
    entries, replicates = {}, []
    def record(name, family, pred, recipe, selectable=True):
        metrics = summarize(confusion(val.target, pred), TASKS[source])
        scores.append(dict(name=name, family=family, **metrics))
        if not selectable:
            return
        item = dict(name=name, macro_f1=float(metrics["macro_f1"]), params=recipe)
        if family not in entries or entries[family]["macro_f1"] < item["macro_f1"]:
            entries[family] = item

    for name, hard in standard_predictions(val).items():
        record(name, "fixed", hard, {}, False)
    for name, hard, _, config in candidates(train, val.drop(columns="target"), view):
        record(name, traditional_family(name), hard, config)
    if neural:
        for name, probs, config, rows in validate_ensembles(cache, train, val, source, view):
            replicates.extend(rows)
            record(name, "finbert_tuned", probs.argmax(axis=1), config)
    eligible = {k: v["macro_f1"] for k, v in entries.items() if k != "majority"}
    chosen = max(eligible, key=eligible.get)
    decision = dict(
        source=source, view=view, model=MODEL_REV, dataset=ASSETS[CORPORA[source]].sha256,
        train_n=len(train), validation_n=len(val), development=fingerprint(train, val, view),
        validation_end=str(val.timestamp.max()), metric="macro_f1", selected=chosen, entries=entries,
    )
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(scores).to_csv(out / "validation.csv", index=False, float_format="%.9f")
    if replicates:
        pd.DataFrame(replicates).to_csv(out / "replicates.csv", index=False, float_format="%.9f")
    save_json(out / "selection.json", decision)
    print(f"Saved {source}/{view} decision: {chosen} at validation F1 {eligible[chosen]:.4f} → {out}")
    return decision


def check_selection(train, val, source, view, decision):
    if (decision["source"] != source or decision["view"] != view
            or decision["model"] != MODEL_REV or decision["dataset"] != ASSETS[CORPORA[source]].sha256
            or decision["development"] != fingerprint(train, val, view)):
        raise ValueError("Selection no longer matches the experiment. Rebuild it on development data.")


def tuned_probabilities(cache: Path, texts, params, device="auto", batch_size=64):
    """Load each selected seed sequentially, limiting accelerator-memory use."""
    from .train import Recipe, restore
    recipe = Recipe(**params["recipe"])
    probs = []
    for checkpoint in params["checkpoints"]:
        model = restore(cache, recipe, checkpoint["seed"], device, expected_hash=checkpoint["weights"])
        pred = model.predict(texts, batch_size, recipe.width)[P_COLS].to_numpy()
        probs.append(checked_probabilities(pred, len(texts)))
        del model
    return checked_probabilities(np.mean(probs, axis=0), len(texts))
