"""Shared checks for strictly chronological training, validation and evaluation."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from .data import CLASSES, TONE_CLASSES, CUTOFF, VALIDATION, HUMAN_CUTOFF, HUMAN_VALIDATION

TASKS = {"cryptolin": TONE_CLASSES, "dlt": CLASSES}
SPLITS = {"cryptolin": (HUMAN_VALIDATION, HUMAN_CUTOFF), "dlt": (VALIDATION, CUTOFF)}


def validate_task(source, view):
    if source not in TASKS or view not in {"title", "summary"}:
        raise ValueError(f"Invalid task: {source}/{view}")
    if source != "dlt" and view == "summary":
        raise ValueError("Only DLT provides article descriptions")


def development(data, source):
    """Return train and validation only. Stop on a split, ordering or label error."""
    lo, hi = SPLITS[source]
    train = data.loc[data.split.eq("train")].copy()
    val = data.loc[data.split.eq("validation")].copy()
    if train.empty or val.empty:
        raise ValueError("Missing training or validation period")
    if not (train.timestamp.lt(lo).all() and val.timestamp.ge(lo).all()
            and val.timestamp.lt(hi).all() and len(train) + len(val) == data.timestamp.lt(hi).sum()):
        raise ValueError("Chronological development split is inconsistent")
    if not data.id.is_unique or not data.title_key.is_unique:
        raise ValueError("Deduplicate before training")
    if set(train.target.unique()) != {0, 1, 2} or not val.target.isin([0, 1, 2]).all():
        raise ValueError("Invalid training labels or missing training classes")
    return train.reset_index(drop=True), val.reset_index(drop=True)


def checked_probabilities(probs, n):
    values = np.asarray(probs)
    if (values.shape != (n, 3) or not np.isfinite(values).all() or (values < 0).any()
            or not np.allclose(values.sum(axis=1), 1)):
        raise ValueError("Expected one normalized probability triplet per input")
    return values


def save_json(path: Path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as out:
        tmp = Path(out.name)
        try:
            json.dump(record, out, indent=2, sort_keys=True, allow_nan=False)
            out.write("\n")
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def saved_predictions(path, ids):
    table = pd.read_parquet(path)
    if table.id.tolist() != list(ids):
        raise ValueError(f"Prediction order differs from expected IDs in {path}")
    return checked_probabilities(table[["p0", "p1", "p2"]], len(ids))
