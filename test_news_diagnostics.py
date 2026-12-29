"""Paired input sensitivity and vocabulary attribution regression tests."""
import numpy as np
import pandas as pd
import pytest
from nltk.sentiment.vader import VaderConstants

from news_lab.context_check import compare
from news_lab.lexicon_audit import diagnostic


def test_match_only_counts_real_dictionary_tokens():
    raw = pd.DataFrame({"id": [1, 2, 3, 4],
                        "title": ["A news item", "A rally", "Buy the dip", "Rally and bullish"]})
    predicted = pd.DataFrame({"id": [1, 2, 3, 4], "target": [0, 2, 1, 0],
                              "vader": [0, 0, 0, 0], "custom_vader": [0, 2, 1, 2],
                              "phrase_vader": [0, 2, 2, 2]})
    table = diagnostic(raw, predicted, VaderConstants()).set_index("group")
    assert table.loc["no_match", "n"] == 1
    assert table.loc["one_match", "corrected"] == 2
    assert table.loc["multiple", "regressed"] == 1
    assert table.loc["joined_term", "n"] == 1
    assert table.loc["joined_term", "regressed"] == 1
    with pytest.raises(ValueError):
        diagnostic(raw.iloc[:3], predicted, VaderConstants())


def test_context_guards_and_matched_recipe():
    y = np.arange(15) % 3
    frame = pd.DataFrame({"id": np.arange(15), "market_direction": y,
                          "timestamp": pd.date_range("2025-01-01", periods=15, tz="UTC")})
    source = pd.DataFrame({"id": frame.id, "target": y, "vader": y, "custom_vader": y,
                           "phrase_vader": y, "finbert": y, "finbert_tuned": y})
    identical = compare(frame, source, source, y)
    assert identical.delta.eq(0).all()
    assert identical.low.eq(0).all() and identical.high.eq(0).all()
    different = compare(frame, source, source, (y+1) % 3)
    assert different.loc[different.model == "finbert_tuned", "delta"].item() == 1
    row = different.set_index("model").loc["finbert_tuned"]
    assert row.corrected == row.changed == row.summary_correct == 15
    assert row.regressed == row.title_correct == 0
    with pytest.raises(ValueError, match="mismatch"):
        compare(frame, source.iloc[::-1], source, y)
    with pytest.raises(ValueError, match="mismatch"):
        compare(frame, source, source.assign(target=0), y)
