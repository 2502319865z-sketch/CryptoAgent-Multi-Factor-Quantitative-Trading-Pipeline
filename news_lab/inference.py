"""Resumable local inference with deterministic source IDs and no cached targets."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import pandas as pd

from .data import load_corpus, texts_for
from .resources import CORPORA, prepare
from .scoring import (
    FinBert, batch_key, lexicon_scores, lexicons, resolve_device, standard_predictions,
)


def atomic_parquet(frame, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        frame.to_parquet(temporary, index=False)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def score(frame, source, view, cache, device="auto", batch_size=64, refresh=False):
    device = resolve_device(device)
    if not len(frame) or not frame.id.is_unique or batch_size < 1:
        raise ValueError("Expect nonempty unique news IDs and a positive batch size")
    max_length = 64 if view == "title" else 128
    path = cache / "predictions" / source / view
    model = None
    analyzers = lexicons(cache)
    chunks = []
    started = perf_counter()
    for start in range(0, len(frame), 4096):
        subset = frame.iloc[start:start + 4096]
        texts = texts_for(subset, view)
        key = batch_key(texts, source, view, device, max_length)
        file = path / f"{key}.parquet"
        if file.exists() and not refresh:
            batch = pd.read_parquet(file)
            status = "reused"
        else:
            if model is None:
                model = FinBert(cache, device)
            neural = model.predict(texts, batch_size, max_length)
            lexical = lexicon_scores(texts, analyzers)
            batch = pd.concat([lexical, neural], axis=1)
            batch.insert(0, "id", subset.id.to_numpy())
            standard_predictions(batch)
            atomic_parquet(batch, file)
            status = "scored"
        if batch.id.tolist() != subset.id.tolist():
            raise ValueError(f"Invalid cached IDs in {file}, use --refresh")
        standard_predictions(batch)
        chunks.append(batch)
        print(f"{source}/{view} {device}: {status} through {start+len(batch)}/{len(frame)} "
              f"({perf_counter()-started:.1f}s)", flush=True)
    return frame.merge(pd.concat(chunks), on="id", validate="one_to_one", sort=False)


def load_and_score(cache, source="dlt", view="title", offline=False, **kwargs):
    if source != "dlt" and view != "title":
        raise ValueError(f"{source} uses title-only scoring")
    prepare(cache, offline, source=source)
    data = load_corpus(cache, source)
    return score(data, source, view, cache, **kwargs)


def common_options(parser):
    parser.add_argument("--cache", type=Path, default=Path("news_cache"))
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--offline", action="store_true", help="Require all assets in the cache")
    parser.add_argument("--refresh", action="store_true", help="Recompute cached predictions")
    parser.add_argument("--batch-size", type=int, default=64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    common_options(parser)
    parser.add_argument("--source", choices=list(CORPORA), default="dlt")
    parser.add_argument("--view", choices=["title", "summary"], default="title")
    data = load_and_score(**vars(parser.parse_args()))
    print(f"{len(data):,} unique items. {data.truncated.sum():,} truncated.")
