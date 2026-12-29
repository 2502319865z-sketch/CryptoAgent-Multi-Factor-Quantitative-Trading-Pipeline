"""Describe where the custom dictionary changes VADER decisions. No weight fitting."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from nltk.sentiment.vader import SentiText

from vader_custom_lexicon import custom_words
from .data import load_corpus
from .resources import CORPORA, ensure
from .scoring import join_phrases, lexicons


def hits(text, constants):
    parsed = SentiText(text, constants.PUNC_LIST, constants.REGEX_REMOVE_PUNCTUATION)
    return {w.lower() for w in parsed.words_and_emoticons if w.lower() in custom_words}


def diagnostic(frame, predictions, constants):
    """Each headline belongs to at most one single-hit group. No raw text in the result."""
    merged = frame[["id", "title"]].merge(predictions[["id", "target", "vader", "custom_vader",
                                                         "phrase_vader"]], on="id", validate="1:1")
    if len(merged) != len(predictions):
        raise ValueError("Missing IDs in benchmark data")
    raw = [hits(t, constants) for t in merged.title]
    joined = [hits(join_phrases(t), constants) for t in merged.title]
    raw_n = np.fromiter(map(len, raw), dtype=int)
    counts = Counter(next(iter(s)) for s in raw if len(s) == 1)
    groups = {"no_match": raw_n == 0, "one_match": raw_n == 1, "multiple": raw_n > 1}
    for term, count in counts.most_common():
        if count >= 5:
            groups["only_" + term] = np.array([s == {term} for s in raw])
    groups["joined_term"] = np.array([a != b for a, b in zip(raw, joined)])
    rows = []
    for name, mask in groups.items():
        selected = merged.loc[mask]
        a, b = ("custom_vader", "phrase_vader") if name == "joined_term" else ("vader", "custom_vader")
        before = selected[a].eq(selected.target)
        after = selected[b].eq(selected.target)
        rows.append({"group": name, "n": len(selected), "first": a, "second": b,
                     "changed": int(selected[a].ne(selected[b]).sum()),
                     "corrected": int((~before & after).sum()), "regressed": int((before & ~after).sum()),
                     "net_correct": int(after.sum() - before.sum())})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("news_cache"))
    parser.add_argument("--output", type=Path, default=Path("news_output"))
    args = parser.parse_args()
    ensure(args.cache, "vader_lexicon.zip", True)
    _, custom = lexicons(args.cache)
    rows = []
    for source in ["cryptolin", "dlt"]:
        ensure(args.cache, CORPORA[source], True)
        df = load_corpus(args.cache, source)
        preds = pd.read_parquet(args.output / "trained" / source / "title" / "predictions.parquet")
        test = df.loc[df.split == "test"]
        if test.id.tolist() != preds.id.tolist():
            raise ValueError("Expected the complete holdout in chronological order")
        data = diagnostic(test, preds, custom.constants)
        data.insert(0, "source", source)
        rows.append(data)
    summary = pd.concat(rows, ignore_index=True)
    summary.to_csv(args.output / "lexicon_audit.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
