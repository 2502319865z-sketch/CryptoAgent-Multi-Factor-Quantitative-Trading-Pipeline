"""Network-free regression tests for the optional historical sentiment experiment."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from news_lab.data import (
    TONE_CLASSES, article_url, clean_text, load_cryptolin, texts_for, unique_news,
)
from news_lab.experiment import checked_probabilities, development, validate_task
from news_lab.metrics import confusion, evaluate, weekly_bootstrap
from news_lab.resources import ensure


def test_canonicalization_is_chronological():
    frame = pd.DataFrame({
        "timestamp": ["2021-11-01", "2021-03-01", "2021-05-01", "2021-07-01", "2021-07-02"],
        "id": ["late", "first", "repeat", "new", "empty"],
        "title": ["BTC rallies!", "Btc   RALLIES", "Same URL", "Bitcoin ABC", "<br>"],
        "source_url": ["", "https://www.example.org/story?x=y", "https://example.org/story/",
                       "https://example.org/", ""],
    })
    result = unique_news(frame)
    assert result.id.tolist() == ["first", "new"]
    assert result.btc_title.all()
    assert clean_text("<b>No</b> win &amp;   LOSS!") == "No win & LOSS!"
    assert article_url("https://example.org/#x") == ""
    assert article_url("http://example.org/a?utm_medium=web") == "example.org/a"
    with pytest.raises(ValueError):
        unique_news(frame.assign(timestamp=pd.NaT))


def test_human_loader_ignores_precomputed_predictions(tmp_path):
    frame = pd.DataFrame({
        "id": range(5), "date": ["2021-06-01", "2021-06-02", "2021-06-03",
                                "2021-07-01", "2021-10-01"],
        "news": ["a", "b", "c", "d", "e"], "final_manual_labelling": [0, -1, 1, 0, 1],
        "finbert_positive": [8] * 5, "vader": [9] * 5, "type_abnormal_return_fama_frech": [2]*5,
    })
    for i in range(1, 4):
        frame[f"manual_labelling_{i}"] = frame.final_manual_labelling
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    result = load_cryptolin(path)
    assert not {"vader", "finbert_positive", "type_abnormal_return_fama_frech"} & set(result)
    assert result.target.tolist() == [0, 1, 2, 0, 2]
    assert result.unanimous.all()
    train, val = development(result, "cryptolin")
    assert len(train) == 3 and val.id.tolist() == ["3"]
    result.loc[4, "split"] = "train"
    with pytest.raises(ValueError, match="Chronological"):
        development(result, "cryptolin")


def test_scoring_uses_only_text():
    frame = pd.DataFrame({"title": ["No breach!"], "description": ["Verified"],
                          "target": [2], "vote_counts": [2000], "source": ["hidden"]})
    assert texts_for(frame, "title") == ["No breach!"]
    assert texts_for(frame, "summary") == ["No breach!. Verified"]
    with pytest.raises(ValueError):
        validate_task("cryptolin", "summary")
    with pytest.raises(ValueError):
        texts_for(frame, "target")
    with pytest.raises(ValueError):
        checked_probabilities([[0.2, 0.9, 0.5]], 1)


def test_scoring_mapping_and_thresholds():
    from news_lab.scoring import classify, class_order, standard_predictions
    assert class_order({0: "positive", 1: "negative", 2: "neutral"}) == [2, 1, 0]
    with pytest.raises(ValueError):
        class_order({0: "LABEL_1", 1: "LABEL_2", 2: "LABEL_3"})
    assert classify([-1., -.05, -.001, 0, .0499, .05, 1]).tolist() == [1, 1, 0, 0, 0, 2, 2]
    scores = pd.DataFrame({"vader": [0.3], "custom_vader": [-0.1], "phrase_vader": [0],
                           "p_neutral": [.1], "p_bearish": [.8], "p_bullish": [.1]})
    assert standard_predictions(scores)["finbert"].tolist() == [1]
    with pytest.raises(ValueError):
        standard_predictions(scores.assign(p_neutral=np.nan))


def test_weekly_pairing_and_three_class_metrics():
    y = [0, 1, 1, 2, 2, 2, 1, 0]
    pred = [0, 0, 1, 1, 2, 2, 1, 1]
    results = evaluate(y, {"a": pred}, labels=TONE_CLASSES).iloc[0]
    assert results.macro_f1 == pytest.approx(f1_score(y, pred, average="macro"))
    assert results.positive_support == 3
    dates = pd.date_range("2022-01-01", periods=8, freq="4D", tz="UTC")
    draws = weekly_bootstrap(dates, y, {"a": pred, "b": pred}, draws=100)
    assert (draws.a - draws.b).eq(0).all()
    assert evaluate([1, 1], {"a": [1, 1]}).iloc[0].macro_f1 == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        confusion(y, [-1] * len(y))


def test_asset_check_is_offline_and_fails_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        ensure(tmp_path, "cryptolin.csv", True)
    (Path(tmp_path) / "cryptolin.csv").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Checksum"):
        ensure(tmp_path, "cryptolin.csv", True)
