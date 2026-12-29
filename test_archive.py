"""Local calendar, scoring and cost checks. No network, GPU or model required."""
import numpy as np
import pandas as pd
import pytest

from news_lab.archive import cost_panel, daily_indices, load_local, weekly_indices
from news_lab.classical import candidates, tune_thresholds
from news_lab.metrics import confusion, summarize
from news_lab.scoring import classify, join_phrases


def test_availability_buffer_and_missing_dates():
    dates = pd.date_range("2023-01-04", periods=15, tz="UTC")
    frame = pd.DataFrame({"timestamp": dates, "btc_title": True, "vader": 0.})
    frame.loc[7, "vader"] = 1.
    daily = daily_indices(frame, "vader")
    weekly = weekly_indices(daily)
    assert list(weekly.index) == [pd.Timestamp("2023-01-11"), pd.Timestamp("2023-01-18")]
    assert weekly.Overall.iloc[0] == 50.
    assert weekly.Overall.iloc[1] == pytest.approx(50 + 50 / 7)
    assert weekly.last_news_day.iloc[0] == pd.Timestamp("2023-01-10")
    frame.loc[3, "btc_title"] = False
    frame = frame.drop(index=9)
    daily = daily_indices(frame, "vader")
    assert len(daily) == 15 and daily.n.iloc[9] == 0
    weekly = weekly_indices(daily)
    assert weekly.BTC.isna().all()
    assert weekly.Overall.isna().tolist() == [False, True]
    assert weekly.btc_days.tolist() == [6, 6]
    with pytest.raises(ValueError):
        weekly_indices(daily.drop(daily.index[2]))


def test_one_weight_per_day_and_never_fills_a_missing_btc_day():
    frame = pd.DataFrame({"timestamp": pd.date_range("2023-01-04", periods=7, tz="UTC"),
                          "btc_title": False, "finbert": 0.})
    extra = pd.DataFrame({"timestamp": [frame.timestamp[0]] * 3, "btc_title": True, "finbert": 1.})
    full = pd.concat([frame, extra], ignore_index=True)
    days = daily_indices(full, "finbert")
    assert days.iloc[0].Overall == 87.5 and days.iloc[0].BTC == 100.
    assert days.BTC.isna().sum() == 6
    assert weekly_indices(days).iloc[0].Overall == pytest.approx((87.5 + 6 * 50) / 7)
    with pytest.raises(ValueError):
        daily_indices(full.assign(finbert=2), "finbert")


def test_costs_include_entry_flip_and_liquidation():
    panel = pd.DataFrame({"ret_btc": [0.1, 0.2, -0.1], "pos_all": [1, -1, 1],
                          "pos_btc": [0, 1, 0], "ret_strat_all": [0., 0.2, 0.1],
                          "ret_strat_btc": [0., 0., -0.1]},
                         index=pd.date_range("2023-01-04", periods=3, freq="W-WED"))
    result = cost_panel(panel, 10)
    assert result.held_all.tolist() == [0, 1, -1]
    assert result.turnover_all.tolist() == [0, 1, 3]
    assert result.net_all.to_numpy() == pytest.approx([0, 0.199, 0.097])
    assert result.turnover_btc.tolist() == [0, 0, 2]
    assert cost_panel(panel, 0).net_btc.equals(panel.ret_strat_btc)
    with pytest.raises(ValueError):
        cost_panel(panel, -1)
    with pytest.raises(ValueError):
        cost_panel(panel.drop(panel.index[1]))
    with pytest.raises(ValueError, match="lag"):
        cost_panel(panel.assign(ret_strat_all=panel.ret_btc))


def test_local_input_and_title_identity(tmp_path):
    path = tmp_path / "news.csv"
    pd.DataFrame({"date": ["2024-01-02", "2024-01-01", "2024-01-03"],
                  "title": ["BTC up!", "btc up", "ETH down"], "positive": 1,
                  "body": "Do not train on me"}).to_csv(path, index=False)
    df = load_local(path)
    assert df.title.tolist() == ["btc up", "ETH down"]
    assert df.btc_title.tolist() == [True, False]
    assert not {"body", "positive"} & set(df)
    assert join_phrases("Buy the Dip? a flash-crash") == "buy_the_dip? a flash_crash"
    assert join_phrases("aflash crash, flash crashes") == "aflash crash, flash crashes"


def test_cutoff_search_matches_bruteforce():
    rng = np.random.default_rng(2026)
    scores = rng.uniform(-1., 1., 90)
    target = rng.integers(0, 3, 90)
    low, high = tune_thresholds(scores, target)
    def f1(lo, hi):
        return summarize(confusion(target, classify(scores, lo, hi)))["macro_f1"]
    assert f1(low, high) == max(f1(-i/20, j/20) for i in range(1, 16) for j in range(1, 16))


def test_fit_does_not_read_future_labels():
    frame = pd.DataFrame({"id": range(9), "timestamp": pd.date_range("2021-01-01", periods=9),
                          "split": "train", "target": [0, 1, 2] * 3, "vader": [0., -.4, .8] * 3})
    train = frame.iloc[:6]
    future = frame.iloc[6:].drop(columns="target")
    result = list(candidates(train, future, names=["vader_cutoffs"]))
    assert result[0][1].tolist() == [0, 1, 2]
    with pytest.raises(ValueError):
        list(candidates(train, train))
    with pytest.raises(ValueError):
        list(candidates(train.assign(split="test"), future))
