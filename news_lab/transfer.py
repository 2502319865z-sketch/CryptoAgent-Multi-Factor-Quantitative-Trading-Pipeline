"""Apply the previously selected CryptoLin model to new, later headlines only."""
from __future__ import annotations

import hashlib
from time import perf_counter

import numpy as np
import pandas as pd

from .data import TONE_CLASSES, load_cryptolin
from .experiment import checked_probabilities, read_json
from .inference import atomic_parquet
from .resources import ASSETS, MODEL_REV, digest, ensure
from .scoring import P_COLS, resolve_device

TUNED = "finbert_tuned"
TUNED_COLS = [f"tuned_p_{name}" for name in TONE_CLASSES]


def tone_recipe(decision):
    """Do not apply direction checkpoints or summary models to a headline tone task."""
    if (decision.get("source") != "cryptolin" or decision.get("view") != "title"
            or decision.get("model") != MODEL_REV
            or decision.get("dataset") != ASSETS["cryptolin.csv"].sha256):
        raise ValueError("A verified CryptoLin headline selection is required")
    params = decision["entries"][TUNED]["params"]
    if (params["recipe"]["source"] != "cryptolin" or params["recipe"]["view"] != "title"
            or [item["seed"] for item in params["checkpoints"]] != [17, 42, 97]):
        raise ValueError("Expected the complete CryptoLin seed ensemble")
    return params


def transfer_chunks(frame):
    """Bind each local prediction batch to the exact ordered IDs and headline text."""
    for start in range(0, len(frame), 4096):
        items = frame.iloc[start:start + 4096][["id", "title"]]
        key = hashlib.sha256(items.to_json(orient="values").encode()).hexdigest()
        yield start, items, key


def score_later(frame, cache, selection, device="auto", batch_size=64, refresh=False):
    """Score once per seed and chunk. Only IDs and probabilities are cached."""
    from .train import Recipe, restore, verify_run
    params = tone_recipe(read_json(selection))
    recipe = Recipe(**params["recipe"])
    human = load_cryptolin(ensure(cache, "cryptolin.csv", True))
    earliest = human.timestamp.max().normalize() + pd.Timedelta(days=1)
    if not len(frame) or not frame.timestamp.ge(earliest).all():
        raise ValueError(f"For transfer use only headlines from {earliest.date()} onward")
    if not frame.id.is_unique or batch_size <= 0:
        raise ValueError("Require unique IDs and positive batch size")
    device = resolve_device(device)
    path = cache / "transfer" / digest(selection) / device
    total = np.zeros((len(frame), 3), dtype=np.float64)
    chunks = list(transfer_chunks(frame))
    for checkpoint in params["checkpoints"]:
        seed = checkpoint["seed"]
        model = None
        record = verify_run(recipe.directory(cache) / str(seed), recipe, seed)
        if record["weights"] != checkpoint["weights"]:
            raise ValueError("Model weights changed since selection")
        started = perf_counter()
        for i, (start, items, key) in enumerate(chunks):
            file = path / str(seed) / f"{key}.parquet"
            if file.exists() and not refresh:
                table = pd.read_parquet(file)
                if table.id.tolist() != items.id.tolist():
                    raise ValueError(f"Cached IDs changed in {file}")
            else:
                if model is None:
                    model = restore(cache, recipe, seed, device, expected_hash=checkpoint["weights"])
                raw = model.predict(items.title.tolist(), batch_size, recipe.width)
                table = raw[P_COLS].copy()
                table.insert(0, "id", items.id.to_numpy())
                checked_probabilities(table[P_COLS], len(items))
                atomic_parquet(table, file)
            total[start:start + len(items)] += checked_probabilities(table[P_COLS], len(items))
            if (i + 1) % 5 == 0 or i + 1 == len(chunks):
                print(f"Tone transfer seed {seed}: {start+len(items):,}/{len(frame):,}, "
                      f"{perf_counter()-started:.1f}s", flush=True)
        del model
    probabilities = checked_probabilities(total / len(params["checkpoints"]), len(frame))
    result = frame.copy()
    result[TUNED_COLS] = probabilities
    result[TUNED] = probabilities[:, 2] - probabilities[:, 1]
    return result


def transfer_window(frame):
    """Four warm-up days are needed to reproduce the first Jan 4 Wednesday index."""
    dates = frame.timestamp
    return frame.loc[dates.ge("2022-12-28") & dates.lt("2025-01-01")].copy().reset_index(drop=True)
