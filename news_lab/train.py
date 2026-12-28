"""Fine-tune FinBERT on one development set, never the held-out period.

Example:
    python -m news_lab.train --source cryptolin --blocks 2 --seeds 17 42 97
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file
from transformers import get_linear_schedule_with_warmup

from .data import load_corpus, texts_for
from .experiment import (
    TASKS, checked_probabilities, development, read_json, save_json, saved_predictions,
    validate_task,
)
from .inference import atomic_parquet
from .metrics import confusion, summarize
from .resources import ASSETS, CORPORA, MODEL_REV, digest, prepare
from .scoring import FinBert, P_COLS, resolve_device


@dataclass(frozen=True)
class Recipe:
    source: str
    view: str = "title"
    blocks: int = 2
    lr: float = 2e-5
    weighting: str = "sqrt"
    epochs: int = 4
    batch_size: int = 32
    patience: int = 2
    smoothing: float = 0.0

    def __post_init__(self):
        validate_task(self.source, self.view)
        if self.weighting not in {"uniform", "sqrt", "balanced"}:
            raise ValueError("Unknown class weighting")
        if (not 0 <= self.blocks <= 12 or not 0 < self.lr <= 1e-3 or self.batch_size < 1
                or self.epochs < 1 or self.patience < 1 or not 0 <= self.smoothing < 1):
            raise ValueError("Invalid training parameters")

    @property
    def width(self):
        return 64 if self.view == "title" else 128

    @property
    def name(self):
        return (f"b{self.blocks}-{self.weighting}-lr{self.lr:g}-e{self.epochs}-"
                f"bs{self.batch_size}-p{self.patience}-s{self.smoothing:g}")

    def directory(self, cache):
        return cache / "runs" / self.source / self.view / self.name


def weights_for(y, weighting):
    counts = np.bincount(np.asarray(y, dtype=int), minlength=3)
    if len(counts) != 3 or counts.min() < 1:
        raise ValueError("Every training class must have observations")
    power = {"uniform": 0., "sqrt": 0.5, "balanced": 1.}[weighting]
    weights = (counts.sum() / (3 * counts)) ** power
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def trainable(model, blocks):
    """Keep embeddings and the early encoder frozen. Always train pooler and head."""
    layers = model.bert.encoder.layer
    if not 0 <= blocks <= len(layers):
        raise ValueError("Invalid encoder block count")
    model.requires_grad_(False)
    active = [model.bert.pooler, model.classifier, model.dropout, *layers[len(layers)-blocks:]]
    for module in active:
        module.requires_grad_(True)
    return active


def dev_signature(train, val, recipe):
    """Bind run artifacts to the exact text, labels and order used in development."""
    result = hashlib.sha256()
    for df in (train, val):
        values = pd.DataFrame({"id": df.id, "text": texts_for(df, recipe.view), "y": df.target})
        result.update(values.to_json(orient="values").encode())
    return result.hexdigest()


def encode(tokenizer, texts, width):
    enc = tokenizer(texts, max_length=width, truncation=True, padding="max_length",
                    return_tensors="pt", return_token_type_ids=False)
    return enc["input_ids"], enc["attention_mask"]


def minibatches(lengths, batch_size, rng):
    """Shuffle per epoch then sort locally to avoid padding every batch to the maximum."""
    indices = rng.permutation(len(lengths))
    batches = []
    window = batch_size * 20
    for start in range(0, len(indices), window):
        group = indices[start:start+window]
        group = group[np.argsort(lengths[group], kind="stable")]
        batches.extend(group[i:i+batch_size] for i in range(0, len(group), batch_size))
    rng.shuffle(batches)
    return batches


def write_state(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    params = {name: p.detach().cpu().contiguous() for name, p in model.named_parameters()
              if p.requires_grad}
    tmp = path.with_suffix(".tmp")
    try:
        save_file(params, str(tmp))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return digest(path)


def verify_run(directory, recipe, seed, signature=None):
    record = read_json(directory / "run.json")
    if (record["recipe"] != asdict(recipe) or record["seed"] != seed
            or record["model"] != MODEL_REV
            or record["dataset"] != ASSETS[CORPORA[recipe.source]].sha256
            or (signature is not None and signature != record["development"])
            or digest(directory / "best.safetensors") != record["weights"]
            or digest(directory / "validation.parquet") != record["validation"]):
        raise ValueError(f"Incompatible training artifacts in {directory}")
    return record


def restore(cache, recipe, seed, device="auto", expected_hash=None):
    """Overlay the saved trainable tensors on a fresh, pinned base model."""
    path = recipe.directory(cache) / str(seed)
    record = verify_run(path, recipe, seed)
    if expected_hash is not None and expected_hash != record["weights"]:
        raise ValueError("Checkpoint changed after model selection")
    neural = FinBert(cache, device)
    trainable(neural.model, recipe.blocks)
    expected = {k for k, v in neural.model.named_parameters() if v.requires_grad}
    state = load_file(str(path / "best.safetensors"))
    if state.keys() != expected:
        raise ValueError("Checkpoint parameter names differ from the recipe")
    neural.model.load_state_dict(state, strict=False)
    neural.model.eval()
    return neural


def run(cache, train, val, recipe, seed, device, *, restart=False):
    directory = recipe.directory(cache) / str(seed)
    signature = dev_signature(train, val, recipe)
    manifest = directory / "run.json"
    if manifest.exists() and not restart:
        record = verify_run(directory, recipe, seed, signature)
        saved_predictions(directory / "validation.parquet", val.id)
        print(f"Reusing {directory}, validation F1 {record['best_f1']:.4f}", flush=True)
        return record
    if manifest.exists():
        manifest.unlink()
    random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    neural = FinBert(cache, device)
    model = neural.model
    active = trainable(model, recipe.blocks)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{recipe.source}/{recipe.view} {recipe.name} seed {seed} on {neural.device}, "
          f"{n_params:,} trainable parameters, {len(train):,} training rows", flush=True)
    inputs, masks = encode(neural.tokenizer, texts_for(train, recipe.view), recipe.width)
    lengths = masks.sum(dim=1).numpy()
    labels = torch.tensor(train.target.to_numpy(), dtype=torch.long)
    weights = weights_for(labels, recipe.weighting).to(neural.device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=recipe.smoothing)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=recipe.lr, weight_decay=0.01)
    steps = recipe.epochs * ((len(train) + recipe.batch_size - 1) // recipe.batch_size)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    val_text = texts_for(val, recipe.view)
    best, best_epoch, history = -1., 0, []
    for epoch in range(1, recipe.epochs + 1):
        # Disable dropout through the frozen feature extractor.
        model.eval()
        for module in active:
            module.train()
        epoch_start = perf_counter()
        total = 0.0
        seen = 0
        for step, ix in enumerate(minibatches(lengths, recipe.batch_size, rng), start=1):
            width = min(recipe.width, 16 * ((int(lengths[ix].max()) + 15) // 16))
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids=inputs[ix, :width].to(neural.device),
                           attention_mask=masks[ix, :width].to(neural.device)).logits
            loss = loss_fn(logits[:, neural.order], labels[ix].to(neural.device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, max_norm=1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(ix)
            seen += len(ix)
            if step % 150 == 0:
                print(f"  epoch {epoch}: {seen}/{len(train)}, mean loss {total/seen:.4f}, "
                      f"{perf_counter()-epoch_start:.0f}s", flush=True)
        if seen != len(train) or not np.isfinite(total):
            raise RuntimeError("Incomplete epoch or non-finite training loss")
        model.eval()
        probs = neural.predict(val_text, recipe.batch_size, recipe.width)[P_COLS].to_numpy()
        checked_probabilities(probs, len(val))
        metrics = summarize(confusion(val.target, probs.argmax(axis=1)), TASKS[recipe.source])
        history.append({"epoch": epoch, "train_loss": total / seen, **metrics})
        print(f"  epoch {epoch}: loss {total/seen:.4f}, validation F1 {metrics['macro_f1']:.4f}, "
              f"accuracy {metrics['accuracy']:.4f}, {perf_counter()-epoch_start:.1f}s", flush=True)
        if metrics["macro_f1"] > best:
            best, best_epoch = float(metrics["macro_f1"]), epoch
            sha = write_state(model, directory / "best.safetensors")
            table = pd.DataFrame(probs, columns=["p0", "p1", "p2"])
            table.insert(0, "id", val.id.to_numpy())
            atomic_parquet(table, directory / "validation.parquet")
        if epoch - best_epoch >= recipe.patience:
            break
    record = dict(recipe=asdict(recipe), seed=seed, device=neural.device, train_size=len(train),
                  num_parameters=n_params, best_epoch=best_epoch, best_f1=best, history=history,
                  model=MODEL_REV, dataset=ASSETS[CORPORA[recipe.source]].sha256,
                  development=signature, weights=sha, validation=digest(directory / "validation.parquet"),
                  torch_version=str(torch.__version__))
    save_json(manifest, record)
    return record


def train_recipe(cache, recipe, seeds, device="auto", offline=False, restart=False):
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise ValueError("Use distinct nonnegative seeds")
    prepare(cache, offline, source=recipe.source)
    train, val = development(load_corpus(cache, recipe.source), recipe.source)
    device = resolve_device(device)
    for seed in seeds:
        run(cache, train, val, recipe, seed, device, restart=restart)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=list(TASKS), default="cryptolin")
    parser.add_argument("--view", choices=["title", "summary"], default="title")
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--weighting", choices=["uniform", "sqrt", "balanced"], default="sqrt")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--smoothing", type=float, default=0.)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--cache", type=Path, default=Path("news_cache"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--restart", action="store_true", help="Replace this recipe's training run")
    args = vars(parser.parse_args())
    recipe = Recipe(**{k: args.pop(k) for k in Recipe.__dataclass_fields__})
    train_recipe(recipe=recipe, **args)


if __name__ == "__main__":
    main()
