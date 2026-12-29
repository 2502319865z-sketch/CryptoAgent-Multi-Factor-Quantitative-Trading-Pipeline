"""Guard information timing, accounting and the published aggregate BTC evidence."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from news_lab.replay_audit import execute, paired_gaps, positions, source_sensitivity, summarize
from news_lab.transfer import transfer_chunks


def test_signal_only_uses_previous_tuesday_and_earlier():
    days = pd.Series(pd.date_range("2022-12-28", periods=35))
    closes = pd.date_range("2023-01-04", periods=5, freq="W-WED")
    scores = pd.Series(np.repeat([0., .5, -.5, .4, .1], 7))
    held = positions(scores, days, closes)
    assert held.tolist() == [0, -1, 1, -1]
    # A new story on the decision Wednesday cannot change the following return.
    scores.loc[days.ge("2023-01-11")] = .8
    changed = positions(scores, days, closes)
    assert changed.tolist() == [0, -1, -1, 0]
    # An internal gap makes both differences touching the affected week unavailable.
    keep = days.ne("2023-01-08")
    assert positions(scores[keep], days[keep], closes).tolist() == [0, 0, 0, 0]
    with pytest.raises(ValueError, match="consecutive"):
        positions(scores, days, closes.delete(2))


def test_daily_average_before_weekly_average():
    days = pd.Series(pd.date_range("2022-12-28", periods=21))
    scores = pd.Series(np.repeat([.3, 0., .2], 7))
    # Extra articles on one day cannot outweigh the other six days of its week.
    scores = pd.concat([scores, pd.Series([1.] * 30)], ignore_index=True)
    days = pd.concat([days, pd.Series([pd.Timestamp("2023-01-07")] * 30)], ignore_index=True)
    assert positions(scores, days, pd.date_range("2023-01-04", periods=3, freq="W-WED")).tolist() == [0, 1]


def test_fees_first_loss_flip_and_final_liquidation():
    dates = pd.date_range("2023-12-20", periods=3, freq="W-WED")
    btc = pd.Series([-.1, .2, -.05], index=dates)
    held = pd.Series([1, -1, -1], index=dates)
    out = execute(btc, held, 10)
    assert out.turnover.tolist() == [1, 2, 1]
    np.testing.assert_allclose(out.net, [-.101, -.202, .049])
    stats = summarize(out)
    assert stats["max_drawdown"] == pytest.approx(.899 * .798 - 1)
    assert stats["net_2023"] == pytest.approx(.899 * .798 - 1)
    assert stats["net_2024"] == pytest.approx(.049)
    assert stats["net_return"] == pytest.approx(.899 * .798 * 1.049 - 1)
    assert execute(btc.iloc[:1], held.iloc[:1], 10).turnover.item() == 2
    with pytest.raises(ValueError):
        execute(btc, held.iloc[::-1], 10)
    with pytest.raises(ValueError):
        execute(btc, held, -1)


def test_seed_cache_key_binds_ids_and_text():
    frame = pd.DataFrame({"id": range(4100), "title": "test"})
    parts = list(transfer_chunks(frame))
    assert [len(chunk) for _, chunk, _ in parts] == [4096, 4]
    frame.loc[0, "title"] = "updated"
    altered = list(transfer_chunks(frame))
    assert parts[0][2] != altered[0][2] and parts[1][2] == altered[1][2]


def test_source_removal_uses_only_available_inputs_and_preserves_gaps():
    closes = pd.date_range("2023-01-04", periods=3, freq="W-WED")
    days = pd.date_range("2022-12-28", periods=14)
    frame = pd.DataFrame({
        "day": list(days) * 2 + [closes[-1]],
        "source": ["a"] * 14 + ["b"] * 14 + ["future"],
        "finbert_tuned": [0.] * 7 + [1.] * 7 + [0.] * 7 + [-.5] * 7 + [1.],
        "btc_title": [True] * 14 + [True] * 13 + [False, True],
    })
    btc = pd.Series([.02, .1], index=closes[1:])
    held = pd.Series([0, -1], index=closes[1:])
    stats, changes = source_sensitivity(frame, frame.day, closes, btc, 0, "all", held)
    assert stats["sources"] == 2 and stats["articles"] == 28
    assert stats["min_net"] == pytest.approx(-.1)
    assert stats["max_net"] == pytest.approx(.1)
    assert changes[0]["eligible_sources"] == 2 and changes[0]["changed"] == 1
    assert changes[0]["changed_to_flat"] == 0
    assert changes[0]["index_change"] == pytest.approx(12.5)
    assert changes[0]["last_news_day"].isoformat() == "2023-01-10"
    stats, changes = source_sensitivity(frame, frame.day, closes, btc, 0, "btc", held)
    assert stats["articles"] == 27 and stats["max_net"] == 0
    assert changes[0]["changed_to_flat"] == 1


def test_paired_gaps_retain_equal_moves_and_basis_point_units():
    values = np.linspace(-.08, .12, 24)
    frame = pd.DataFrame({"buy_hold_net": values})
    for scope in ("all", "btc"):
        frame[f"finbert_{scope}_net"] = values + .001
        frame[f"finbert_tuned_{scope}_net"] = values + .001
    result = paired_gaps(frame, draws=100)
    assert set(result.block_weeks) == {1, 2, 4, 8}
    for column in ("mean_gap_bps", "low_bps", "high_bps"):
        np.testing.assert_allclose(result[column], np.where(result.reference.eq("buy_hold"), 10, 0))
    with pytest.raises(ValueError):
        paired_gaps(frame.iloc[:1])


def test_public_weekly_returns_and_results_reconcile():
    folder = Path(__file__).resolve().parent / "docs" / "benchmark"
    risk = pd.read_csv(folder / "replay_risk.csv")
    table = pd.read_csv(folder / "replay_weekly.csv", index_col=0, parse_dates=True)
    assert table.index.equals(pd.date_range("2023-01-11", "2024-12-25", freq="W-WED"))
    fee, = risk.cost_bps.unique()
    btc = table.buy_hold_net.copy()
    btc.iloc[[0, -1]] += fee / 10000
    for row in risk.itertuples():
        if row.run == "benchmark":
            key = row.model
            held = pd.Series(1., index=btc.index)
            if key == "buy_hold_delayed":
                held.iloc[0] = 0.
        elif row.model in {"finbert", "finbert_tuned"} and row.run in {"ensemble", "fixed"}:
            key = f"{row.model}_{row.universe}"
            held = table[key + "_held"]
            assert held.iloc[0] == 0
            assert row.weeks_different_from_pretrained == held.ne(table[f"finbert_{row.universe}_held"]).sum()
        else:
            continue
        calculated = execute(btc, held, fee)
        np.testing.assert_allclose(calculated.net, table[key + "_net"], atol=1e-10, rtol=0)
        for metric, value in summarize(calculated).items():
            assert getattr(row, metric) == pytest.approx(value, abs=1e-8)
    paired = pd.read_csv(folder / "context_effect.csv")
    assert (paired.corrected - paired.regressed).equals(paired.summary_correct - paired.title_correct)
    assert (paired.changed >= paired.corrected + paired.regressed).all()
    np.testing.assert_allclose(paired.summary - paired.title, paired.delta, atol=2e-7)
