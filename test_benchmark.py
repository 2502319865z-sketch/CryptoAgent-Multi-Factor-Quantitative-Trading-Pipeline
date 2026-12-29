"""Adversarial split tests with generated fixtures, never a measure of model quality."""
import copy

import numpy as np
import pandas as pd
import pytest

from news_lab.audit import (
    calibration_table, diagnostic_slices, paired_intervals, repeated_story_mask,
)
from news_lab.benchmark import evaluate_test, held_out, predict_selected
from news_lab.experiment import read_json
from news_lab.selection import check_selection, select


def fixture():
    out = []
    for split, start in [("train", "2021-01-01"), ("validation", "2021-07-01"), ("test", "2021-10-01")]:
        for i in range(18):
            k = i % 3
            score = [0., -.5, .5][k]
            probs = [.15, .15, .15]
            probs[k] = .7
            title = f"{['updates', 'crashes', 'gains'][k]} market event {split} {i}"
            out.append(dict(id=f"{split}{i}", title_key=title, title=title, split=split,
                            timestamp=pd.Timestamp(start, tz="UTC") + pd.Timedelta(days=i),
                            target=k, vader=score, custom_vader=score, phrase_vader=score,
                            p_neutral=probs[0], p_bearish=probs[1], p_bullish=probs[2],
                            btc_title=i % 2 == 0, phrase_hit=False, truncated=False, unanimous=True))
    return pd.DataFrame(out)


def test_boundaries_and_no_test_target_in_selection(tmp_path):
    frame = fixture()
    result = select(tmp_path, frame, "cryptolin", "title", tmp_path / "a")
    altered = frame.copy()
    altered.loc[altered.split.eq("test"), "target"] = 2
    second = select(tmp_path, altered, "cryptolin", "title", tmp_path / "b")
    assert second == result
    train, val, test = held_out(frame, "cryptolin")
    check_selection(train, val, "cryptolin", "title", result)
    with pytest.raises(ValueError, match="reference labels"):
        predict_selected(tmp_path, train, test, result)
    with pytest.raises(ValueError, match="no longer matches"):
        check_selection(train.assign(title="changed"), val, "cryptolin", "title", result)
    with pytest.raises(ValueError, match="no longer matches"):
        check_selection(train, val, "dlt", "title", result)
    with pytest.raises(ValueError, match="held-out"):
        held_out(frame.assign(split=frame.split.replace({"test": "unknown"})), "cryptolin")
    swapped = copy.deepcopy(result)
    swapped["entries"]["finbert_tuned"] = {"params": {"recipe": {"source": "dlt"}}}
    with pytest.raises(ValueError, match="another task"):
        predict_selected(tmp_path, train, test.drop(columns="target"), swapped)


def test_aggregate_report_and_prediction_privacy(tmp_path):
    pytest.importorskip("pyarrow")
    frame = fixture()
    select(tmp_path, frame, "cryptolin", "title", tmp_path)
    report = evaluate_test(tmp_path, frame, "cryptolin", "title", tmp_path, selected=True)
    assert report.n.eq(18).all()
    assert report.set_index("model").loc["finbert", "macro_f1"] == 1.
    items = pd.read_parquet(tmp_path / "predictions.parquet")
    assert "title" not in items and len(items) == 18
    assert "finbert_p_positive" in items
    assert read_json(tmp_path / "manifest.json")["test_n"] == 18


def test_near_match_requires_whole_word_overlap():
    mask = repeated_story_mask(["bitcoin etf rally today", "new business"],
                               ["today bitcoin etf rally", "bitcoin etf crash", "new"])
    assert mask.tolist() == [True, False, False]
    assert repeated_story_mask(["a b c"], ["b a"], threshold=0.65)[0]
    with pytest.raises(ValueError):
        repeated_story_mask([], [], 0)


def test_paired_differences_and_calibration():
    df = fixture().query("split == 'test'")
    a = df.target.to_numpy()
    b = a.copy()
    b[::3] = 1
    values, pairs = paired_intervals(df, {"basic": b, "fixed": a}, "cryptolin", draws=100)
    diff = pairs.iloc[0]
    assert diff.delta == pytest.approx(values.macro_f1.diff().iloc[1])
    assert diff.corrected == 6 and diff.regressed == 0
    metrics, bins = calibration_table(a, {"perfect": np.eye(3)[a]})
    assert metrics.log_loss.iloc[0] == 0 and metrics.brier.iloc[0] == 0
    assert bins.n.sum() == len(df) and metrics.ece_10.iloc[0] == 0
    _, near = diagnostic_slices(df, fixture().query("split != 'test'"), {"fixed": a}, "cryptolin")
    assert not near.any()


def test_training_batches_are_complete_and_reproducible():
    pytest.importorskip("torch")
    from news_lab.train import Recipe, minibatches, weights_for
    lengths = np.arange(121) % 17 + 10
    runs = [minibatches(lengths, 5, np.random.default_rng(17)) for _ in range(2)]
    assert sorted(np.concatenate(runs[0]).tolist()) == list(range(121))
    np.testing.assert_array_equal(np.concatenate(runs[0]), np.concatenate(runs[1]))
    assert weights_for([0, 0, 1, 2], "balanced")[1] == 2 * weights_for([0, 0, 1, 2], "balanced")[0]
    with pytest.raises(ValueError):
        Recipe("cryptolin", view="summary")
    with pytest.raises(ValueError):
        Recipe("cryptolin", blocks=13)
