"""Training-only controls for VADER thresholds, baseline scores and sparse text."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import texts_for
from .experiment import checked_probabilities
from .metrics import f1_from_counts
from .scoring import P_COLS, classify

LEXICAL = ("vader", "custom_vader", "phrase_vader")
WEIGHTS = ("uniform", "balanced")
REGULARIZATION = (0.25, 1., 4.)
CUTOFF_GRID = np.arange(1, 16) / 20


def tune_thresholds(scores, target):
    """Search a finite grid using only training labels. Break ties in grid order."""
    y = np.asarray(target, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if (not np.isfinite(scores).all() or y.shape != scores.shape or y.ndim != 1
            or not y.size or not np.isin(y, [0, 1, 2]).all()):
        raise ValueError("Missing or misaligned training scores")
    ix = np.eye(3, dtype=int)[y]
    negatives = (scores[None, :] <= -CUTOFF_GRID[:, None]).astype(int) @ ix
    positives = (scores[None, :] >= CUTOFF_GRID[:, None]).astype(int) @ ix
    size = len(CUTOFF_GRID)
    matrices = np.zeros((size, size, 3, 3), dtype=int)
    matrices[:, :, :, 1] = negatives[:, None, :]
    matrices[:, :, :, 2] = positives[None, :, :]
    matrices[:, :, :, 0] = ix.sum(axis=0)[None, None, :] - matrices.sum(axis=-1)
    scores = f1_from_counts(matrices).mean(axis=-1)
    a, b = np.unravel_index(scores.argmax(), scores.shape)
    return float(-CUTOFF_GRID[a]), float(CUTOFF_GRID[b])


def score_features(data, kind):
    """Fixed scores only. Log probabilities give a simple linear calibration baseline."""
    values = data[P_COLS].to_numpy()
    log_p = np.log(np.clip(values, 1e-7, 1))
    if kind == "finbert_scores":
        return log_p
    if kind == "combined_scores":
        lex = data[list(LEXICAL)].to_numpy()
        return np.column_stack([log_p, lex, np.abs(lex), data.phrase_hit.to_numpy(dtype=float)])
    raise ValueError(f"Invalid score feature set {kind}")


def vectorizer(kind):
    word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=60_000)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                           min_df=3, max_features=60_000)
    if kind == "word":
        return word
    if kind == "word_char":
        return FeatureUnion([("word", word), ("char", char)])
    raise ValueError(f"Unknown text representation {kind}")


def feature_pair(train, other, kind, view):
    if kind in ("finbert_scores", "combined_scores"):
        scale = StandardScaler()
        return scale.fit_transform(score_features(train, kind)), scale.transform(score_features(other, kind))
    vector = vectorizer(kind)
    return vector.fit_transform(texts_for(train, view)), vector.transform(texts_for(other, view))


def name_for(kind, weight, c):
    return f"{kind}_{weight}_c{c:g}"


def candidates(train, other, view="title", *, include_text=True, names=None):
    """Yield predictions without reading the recipient frame's labels."""
    y = train.target.to_numpy(dtype=int)
    if set(y) != {0, 1, 2} or not train.split.eq("train").all():
        raise ValueError("Fit only on the three-class training window")
    if train.timestamp.max() >= other.timestamp.min() or set(train.id) & set(other.id):
        raise ValueError("Training and prediction windows must be separate and ordered")
    if names is None or "majority" in names:
        majority = int(np.argmax(np.bincount(y)))
        yield "majority", np.full(len(other), majority, dtype=int), None, {"class": majority}
    for kind in LEXICAL:
        name = f"{kind}_cutoffs"
        if names is not None and name not in names:
            continue
        low, high = tune_thresholds(train[kind], y)
        yield name, classify(other[kind], low, high), None, {"low": low, "high": high}
    kinds = ["finbert_scores", "combined_scores"]
    if include_text:
        kinds += ["word", "word_char"]
    for kind in kinds:
        options = {name_for(kind, w, c) for w in WEIGHTS for c in REGULARIZATION}
        if names is not None and options.isdisjoint(names):
            continue
        a, b = feature_pair(train, other, kind, view)
        for weighting in WEIGHTS:
            for c in REGULARIZATION:
                name = name_for(kind, weighting, c)
                if names is not None and name not in names:
                    continue
                model = LogisticRegression(
                    C=c, class_weight=None if weighting == "uniform" else "balanced",
                    max_iter=400, tol=1e-5, random_state=17,
                )
                with threadpool_limits(limits=1):
                    model.fit(a, y)
                    probabilities = model.predict_proba(b)
                if np.max(model.n_iter_) == model.max_iter:
                    raise RuntimeError(f"Failed to converge: {name}")
                checked_probabilities(probabilities, len(other))
                yield name, probabilities.argmax(axis=1), probabilities, {
                    "kind": kind, "weighting": weighting, "C": c,
                }
