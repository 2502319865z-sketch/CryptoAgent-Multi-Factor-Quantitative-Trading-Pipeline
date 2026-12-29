"""Independent holdout diagnostics. These functions never fit a classifier."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

from .experiment import TASKS
from .metrics import confusion, evaluate, weekly_bootstrap


def repeated_story_mask(previous, current, threshold=0.85):
    """Exact token-set Jaccard search using an inverted index, without target labels."""
    if not 0 < threshold <= 1:
        raise ValueError("A Jaccard threshold in (0, 1] is required")
    index = defaultdict(list)
    sizes = []
    for i, key in enumerate(previous):
        words = set(key.split())
        sizes.append(len(words))
        for word in words:
            index[word].append(i)
    result = []
    for key in current:
        words = set(key.split())
        counts = defaultdict(int)
        for word in words:
            for i in index.get(word, ()):
                if min(len(words), sizes[i]) >= threshold * max(len(words), sizes[i]):
                    counts[i] += 1
        result.append(any(k >= threshold * (len(words) + sizes[i] - k)
                          for i, k in counts.items()))
    return np.asarray(result, dtype=bool)


def paired_intervals(frame, predictions, source, draws=5000):
    labels = TASKS[source]
    y = frame.target.to_numpy(dtype=int)
    values = evaluate(y, predictions, labels=labels)
    samples = weekly_bootstrap(frame.timestamp, y, predictions, draws=draws)
    f1 = values.set_index("model").macro_f1
    values["f1_low"] = values.model.map(samples.quantile(.025))
    values["f1_high"] = values.model.map(samples.quantile(.975))
    values["observed_weeks"] = frame.timestamp.dt.tz_localize(None).dt.to_period("W-SUN").nunique()
    pairs = []
    for a, b in combinations(predictions, 2):
        # Convention: second minus first. Use the same sampled weeks on both sides.
        delta = samples[b] - samples[a]
        first = np.asarray(predictions[a])
        second = np.asarray(predictions[b])
        pairs.append(dict(
            first=a, second=b, delta=f1[b] - f1[a], low=delta.quantile(.025),
            high=delta.quantile(.975), disagreement=int(np.sum(first != second)),
            corrected=int(np.sum((first != y) & (second == y))),
            regressed=int(np.sum((first == y) & (second != y))),
            draws=draws,
        ))
    return values, pd.DataFrame(pairs)


def confusion_table(frame, predictions, source):
    labels = TASKS[source]
    rows = []
    for model, prediction in predictions.items():
        counts = confusion(frame.target, prediction)
        for i, actual in enumerate(labels):
            for j, predicted in enumerate(labels):
                rows.append(dict(model=model, actual=actual, predicted=predicted, n=counts[i, j]))
    return pd.DataFrame(rows)


def diagnostic_slices(frame, previous, predictions, source):
    """Selectors are descriptive and never used to select any model."""
    near = repeated_story_mask(previous.title_key, frame.title_key)
    subsets = {
        "btc_mention": frame.btc_title,
        "non_btc": ~frame.btc_title,
        "omit_near_duplicates": ~near,
        "phrase_hit": frame.phrase_hit,
    }
    quarter = frame.timestamp.dt.tz_localize(None).dt.to_period("Q")
    subsets.update({str(q): quarter.eq(q) for q in quarter.unique()})
    if source == "cryptolin":
        subsets.update(unanimous=frame.unanimous, disagreement=~frame.unanimous)
    else:
        subsets.update(five_or_more_votes=frame.direction_votes.ge(5),
                       under_five_votes=frame.direction_votes.lt(5),
                       seen_source=frame.source.isin(previous.source),
                       unseen_source=~frame.source.isin(previous.source))
    rows = []
    def add(name, mask, target, label):
        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            return
        results = evaluate(np.asarray(target)[mask], {k: np.asarray(v)[mask] for k, v in predictions.items()},
                           TASKS[source])
        rows.append(results.assign(subset=name, target=label))
    for name, mask in subsets.items():
        add(name, mask, frame.target, "published")
    if source == "dlt":
        eligible = frame.direction_votes.ge(3)
        margin = frame.vote_margin
        alternate = np.select([margin.le(-.5), margin.ge(.5)], [1, 2], default=0)
        add("three_or_more_votes", eligible, frame.target, "published")
        add("three_or_more_votes", eligible, alternate, "symmetric_margin")
    return pd.concat(rows, ignore_index=True), near


def calibration_table(y, probabilities):
    """Multiclass log loss, Brier score and fixed-width reliability bins."""
    target = np.asarray(y)
    bins, rows = [], []
    for name, values in probabilities.items():
        prob = np.asarray(values, dtype=np.float64)
        confidence, guess = prob.max(axis=1), prob.argmax(axis=1)
        correct = guess == target
        group = np.minimum(9, (10 * confidence).astype(int))
        error = 0.
        for i in range(10):
            selected = group == i
            count = int(selected.sum())
            if not count:
                continue
            mean = confidence[selected].mean()
            acc = correct[selected].mean()
            error += count * abs(mean - acc) / len(target)
            bins.append(dict(model=name, lower=i / 10, upper=(i + 1) / 10, n=count,
                             mean_confidence=mean, accuracy=acc))
        rows.append(dict(model=name, ece_10=error, mean_confidence=confidence.mean(),
                         accuracy=correct.mean(),
                         log_loss=-np.log(prob[np.arange(len(target)), target].clip(min=1e-12)).mean(),
                         brier=np.square(prob - np.eye(3)[target]).sum(axis=1).mean()))
    return pd.DataFrame(rows), pd.DataFrame(bins)


def audit(frame, previous, predictions, probabilities, source, output, draws=5000):
    """Write aggregate tables and a private ID-level prediction file for audit."""
    from .inference import atomic_parquet
    output.mkdir(exist_ok=True, parents=True)
    summary, differences = paired_intervals(frame, predictions, source, draws)
    matrices = confusion_table(frame, predictions, source)
    subsets, near = diagnostic_slices(frame, previous, predictions, source)
    calibration, bins = calibration_table(frame.target, probabilities)
    for name, table in {
        "metrics": summary, "differences": differences, "confusion": matrices, "slices": subsets,
        "calibration": calibration, "reliability": bins,
    }.items():
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.9f")
    items = frame[["id", "timestamp", "target", "btc_title", "phrase_hit", "truncated"]].copy()
    items["near_previous"] = near
    for model, labels in predictions.items():
        items[model] = labels
    for model, probs in probabilities.items():
        for i, label in enumerate(TASKS[source]):
            items[f"{model}_p_{label}"] = np.asarray(probs)[:, i]
    atomic_parquet(items, output / "predictions.parquet")
    return summary
