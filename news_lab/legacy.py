"""Audit the original processing and filters separately from the matched comparison."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .resources import ensure
from .scoring import lexicons


def original_workflows(raw, cache):
    """Call the same preprocessing, analyzers, threshold and length filters as the old drivers."""
    import crypto_news_pipeline as basic
    import sentiment_pipeline as custom
    from run_sentiment_pipeline import PC_TILE, THR

    basic_vader, custom_vader = lexicons(cache)
    if (basic_vader.lexicon != basic._VADER.lexicon or
            custom_vader.lexicon != custom._custom_analyzer().lexicon):
        raise ValueError("Installed VADER dictionary differs from the pinned benchmark dictionary")
    prepared = custom.stage2_add_columns(raw)
    prepared["compound"] = prepared.all_text.map(
        lambda text: custom._custom_analyzer().polarity_scores(text)["compound"]
    )
    strong = prepared.loc[prepared.compound.abs().ge(THR)]
    filtered = custom._add_word_filters(strong, PC_TILE)
    kept = filtered.index[~filtered.below_pctl]
    original = raw.body.map(basic._preprocess_text).map(lambda s: basic._VADER.polarity_scores(s)["compound"])
    return pd.DataFrame({
        "original_vader": original,
        "basic_positive": original.gt(0.05),
        "original_custom_vader": prepared.compound,
        "strong": prepared.index.isin(strong.index),
        "retained": prepared.index.isin(kept),
    }, index=raw.index)


def audit_archive(cache, output, offline=False):
    """Check December 2024 as one fixed, complete month, including real article bodies."""
    path = ensure(cache, "coindesk.csv", offline)
    ensure(cache, "vader_lexicon.zip", offline)
    frames = []
    for frame in pd.read_csv(path, chunksize=10000, dtype={"id": str},
                             usecols=["published_on", "title", "body", "tags", "id"]):
        frames.append(frame.loc[frame.published_on.str.startswith("2024-12-")])
    sample = pd.concat(frames, ignore_index=True).rename(
        columns={"published_on": "date", "tags": "keywords"}
    )
    archived = pd.read_parquet(output / "coindesk" / "scores.parquet",
                               columns=["id", "vader", "custom_vader", "finbert",
                                        "vader_class", "custom_vader_class", "finbert_class"])
    data = sample.merge(archived, how="inner", on="id", validate="one_to_one")
    if data.empty:
        raise ValueError("No archive overlap. Run python -m news_lab.archive first.")
    scores = original_workflows(data, cache)
    values = data.join(scores)
    values["month"] = "2024-12"
    values["custom_positive"] = values.original_custom_vader.ge(0.05)
    values["same_binary_decision"] = values.basic_positive.eq(values.custom_positive)
    counts = []
    for name, selected in [("all", values), ("strong", values.loc[values.strong]),
                           ("retained", values.loc[values.retained])]:
        counts.append(dict(
            month="2024-12", subset=name, n=len(selected), coverage=len(selected) / len(values),
            basic_positive_rate=selected.basic_positive.mean(),
            custom_positive_rate=selected.custom_positive.mean(),
            original_binary_agreement=selected.same_binary_decision.mean(),
            basic_vs_headline_positive_agreement=selected.basic_positive.eq(selected.vader.gt(.05)).mean(),
            custom_vs_headline_positive_agreement=selected.custom_positive.eq(selected.custom_vader.ge(.05)).mean(),
            finbert_headline_neutral=selected.finbert_class.eq(0).mean(),
        ))
    result = pd.DataFrame(counts)
    result.to_csv(output / "coindesk" / "legacy_coverage.csv", index=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("news_cache"))
    parser.add_argument("--output", type=Path, default=Path("news_output"))
    parser.add_argument("--offline", action="store_true")
    print(audit_archive(**vars(parser.parse_args())).round(4).to_string(index=False))
