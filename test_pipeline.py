import numpy as np
import pandas as pd
import pytest

from crypto_pipeline import stage2_feature_engineering
from crypto_pipeline_stage3 import sort_panels
from dynamic_model import run_dynamic_factor_weighting
from sentiment_pipeline import build_btc_sentiment_strategies


def test_cross_section():
    dates = pd.date_range("2024-01-03", periods=2, freq="W-WED")
    panel = pd.DataFrame({
        "date": dates.repeat(4), "symbol": list("ABCD") * 2,
        "signal": [1, 2, 3, 4, 4, 3, 2, 1],
        "usd_volume": [1, 1, 1, 3, 1, 1, 3, 1],
        "ret": [0] * 4 + [.01, .03, .04, .08],
    })
    spread, long, short = sort_panels(panel, ["signal"], 1, 2)
    assert list(spread.index) == [dates[1]]
    assert spread.iloc[0].EW_signal == pytest.approx(.04)
    assert spread.iloc[0].VW_signal == pytest.approx(.05)
    panel.loc[7, "ret"] = np.nan
    with pytest.raises(ValueError, match="held asset"):
        sort_panels(panel, ["signal"], 1, 2)


def test_weekly():
    dates = pd.date_range("2024-01-01", periods=105)
    prices = pd.DataFrame({
        "symbol": ["BTC"] * 105 + ["ETH"] * 105,
        "date": dates.append(dates), "close": np.arange(210) + 1,
        "usd_volume": [100.] * 105 + [10.] * 105,
    }).set_index(["symbol", "date"])
    weekly = stage2_feature_engineering(prices)
    assert weekly.date.max() <= dates.max()
    assert weekly.date.dt.weekday.eq(2).all()
    assert pd.isna(weekly[weekly.symbol == "ETH"].iloc[0].momentum_14)
    assert {"strev_daily", "strev_weekly"} <= set(weekly)


def test_dynamic(tmp_path):
    dates = pd.date_range("2024-01-03", periods=20, freq="W-WED", name="date")
    rng = np.random.default_rng(123)
    factors = pd.DataFrame(rng.normal(0, .02, (20, 5)), index=dates,
                           columns=[f"EW_{i}" for i in range(5)])
    factors.to_csv(tmp_path / "ls_returns.csv")
    btc = tmp_path / "btc.csv"
    args = tmp_path, tmp_path, btc
    with pytest.raises(ValueError, match="rolling_window"):
        run_dynamic_factor_weighting(*args, {"rolling_window": .25})
    with pytest.raises(FileNotFoundError):
        run_dynamic_factor_weighting(*args, {})
    assert not btc.exists()
    benchmark = pd.DataFrame({"ret": .01}, index=dates)
    benchmark.iloc[:-1].to_csv(btc)
    with pytest.raises(ValueError, match="BTC"):
        run_dynamic_factor_weighting(*args, {})
    benchmark.to_csv(btc)
    config = {"cap_w_max": .25, "change_limit_dw_max": .03, "costs_bps": 5}
    run_dynamic_factor_weighting(*args, config)
    weights = pd.read_csv(tmp_path / "factor_weights.csv", index_col=0)
    result = pd.read_csv(tmp_path / "dynamic_strategy_returns.csv", index_col=0)
    assert len(weights) == 8
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    assert weights.max().max() <= .250001
    assert 0 < weights.diff().abs().max().max() <= .030001
    assert not np.allclose(result.Dynamic_Gross, result.EqualWeight_Baseline)
    np.testing.assert_allclose(result.Dynamic_Gross,
                               (weights.values * factors.iloc[12:].values).sum(axis=1))
    assert (result.Dynamic_Net <= result.Dynamic_Gross).all()
    costs = pd.read_csv(tmp_path / "turnover_costs.csv", index_col=0)
    np.testing.assert_allclose(result.Dynamic_Gross - result.Dynamic_Net, costs.cost)
    assert costs.turnover.iloc[0] == 1
    leader = pd.read_csv(tmp_path / "selected_factor.csv", index_col=0)
    assert int(leader.factor.iloc[0]) == factors.iloc[:12].mean().argmax()

    # Change the last realised return. Even that week's positions must be unchanged.
    factors.iloc[-1, 0] = 100
    factors.to_csv(tmp_path / "ls_returns.csv")
    run_dynamic_factor_weighting(*args, config)
    pd.testing.assert_frame_equal(weights, pd.read_csv(tmp_path / "factor_weights.csv", index_col=0))
    pd.testing.assert_frame_equal(leader, pd.read_csv(tmp_path / "selected_factor.csv", index_col=0))
    rerun = pd.read_csv(tmp_path / "dynamic_strategy_returns.csv", index_col=0)
    pd.testing.assert_frame_equal(result.iloc[:-1], rerun.iloc[:-1])
    assert result.Dynamic_Gross.iloc[-1] != rerun.Dynamic_Gross.iloc[-1]


def test_sentiment_lag(tmp_path):
    dates = pd.date_range("2024-01-03", periods=4, freq="W-WED", name="date")
    pd.DataFrame({"Overall": [40, 60, 30, 50], "BTC": [30, 50, 60, 70]},
                 index=dates).to_csv(tmp_path / "compound_timeseries_W-WED.csv")
    price = pd.DataFrame({"close": [100, 100, 110, 121]}, index=dates)
    result = build_btc_sentiment_strategies(price, {"data_dir": tmp_path, "fig_dir": tmp_path})
    np.testing.assert_allclose(result.ret_strat_all.iloc[-2:], [-.1, .1])

def test_news_request(monkeypatch):
    from datetime import datetime, timezone
    import crypto_news_pipeline as news

    def get(url, headers, timeout):
        assert headers["authorization"] == "Apikey test"
        assert timeout > 0
        class Response:
            def raise_for_status(self):
                pass

            def json(self):
                when = datetime(2024, 1, 1, tzinfo=timezone.utc)
                return {"Data": [{"ID": 1, "PUBLISHED_ON": int(when.timestamp())}]}
        return Response()

    monkeypatch.setattr(news.requests, "get", get)
    articles = news.fetch_news_range("test", datetime(2024, 1, 1), datetime(2024, 1, 2))
    assert articles.ID.tolist() == [1]


def test_future_prices_do_not_rewrite_features():
    dates = pd.date_range("2024-01-01", periods=150)
    prices = pd.DataFrame({
        "symbol": "BTC", "date": dates, "close": np.arange(150) + 100,
        "usd_volume": np.arange(150) + 1000,
    }).set_index(["symbol", "date"])
    full = stage2_feature_engineering(prices)
    prefix = stage2_feature_engineering(prices.iloc[:119])
    pd.testing.assert_frame_equal(prefix, full.iloc[:len(prefix)])
