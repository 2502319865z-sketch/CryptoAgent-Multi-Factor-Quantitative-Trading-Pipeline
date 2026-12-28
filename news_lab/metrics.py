"""Metrics for both three-class tasks. All classes always contribute to macro-F1."""
import numpy as np
import pandas as pd

from .data import CLASSES


def confusion(y, pred):
    actual, predicted = np.asarray(y), np.asarray(pred)
    if actual.shape != predicted.shape or actual.ndim != 1 or not actual.size:
        raise ValueError("Expected matching nonempty label vectors")
    if not np.isin(actual, [0, 1, 2]).all() or not np.isin(predicted, [0, 1, 2]).all():
        raise ValueError("Unexpected class ID")
    return np.bincount(3 * actual.astype(int) + predicted.astype(int), minlength=9).reshape(3, 3)


def ratio(num, den):
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den != 0)


def f1_from_counts(counts):
    tp = np.diagonal(counts, axis1=-2, axis2=-1)
    return ratio(2 * tp, counts.sum(axis=-1) + counts.sum(axis=-2))


def summarize(counts, labels=CLASSES):
    tp = np.diag(counts)
    precision = ratio(tp, counts.sum(axis=0))
    recall = ratio(tp, counts.sum(axis=1))
    f1 = f1_from_counts(counts)
    row = dict(n=int(counts.sum()), accuracy=tp.sum() / counts.sum(),
               macro_f1=f1.mean(), macro_precision=precision.mean(), macro_recall=recall.mean())
    for i, name in enumerate(labels):
        row.update({
            f"{name}_precision": precision[i],
            f"{name}_recall": recall[i],
            f"{name}_f1": f1[i],
            f"{name}_support": int(counts[i].sum()),
            f"{name}_predictions": int(counts[:, i].sum()),
        })
    return row


def evaluate(y, predictions, labels=CLASSES):
    return pd.DataFrame([
        {"model": name, **summarize(confusion(y, pred), labels)}
        for name, pred in predictions.items()
    ])


def weekly_bootstrap(timestamp, y, predictions, draws=5000, seed=20261228):
    """Resample whole calendar weeks using identical indices for every model."""
    days = pd.DatetimeIndex(timestamp).tz_convert("UTC").tz_localize(None)
    codes, weeks = pd.factorize(days.to_period("W-SUN"))
    if len(weeks) < 2:
        raise ValueError("Need at least two weeks for a block interval")
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(weeks), np.full(len(weeks), 1 / len(weeks)), size=draws)
    samples = {}
    for name, pred in predictions.items():
        counts = np.zeros((len(weeks), 3, 3), dtype=np.int64)
        np.add.at(counts, (codes, np.asarray(y), np.asarray(pred)), 1)
        simulated = (weights @ counts.reshape(len(weeks), -1)).reshape(draws, 3, 3)
        samples[name] = f1_from_counts(simulated).mean(axis=1)
    return pd.DataFrame(samples)
