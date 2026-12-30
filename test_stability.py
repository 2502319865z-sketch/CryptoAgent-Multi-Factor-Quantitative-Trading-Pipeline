"""Price-free source checks, nested outages, transaction accounting and timing."""
from dataclasses import replace
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from news_lab.decision import decision
from news_lab.feed_audit import compare
from news_lab.robust_feeds import Window, clean_feed, window_rows
from news_lab.robust_prices import read_prices, unpack
from news_lab.source_study import MAIN, matched, overlay, with_controls
from news_lab.stability import (RULES, account, daily_panel, exclusions, path_metrics, self_financing,
                                signals, stress_metrics, temporary_outages)
from news_lab.transfer import TUNED


def fixture(warmup=False, count=6):
    window = Window("test", "2023-01-04", "2023-02-01", warmup)
    rng = np.random.default_rng(806)
    rows = []
    for i, day in enumerate(window.days):
        for k in range(count):
            # Some days have exactly one contributing source.
            articles = 1 if k == 0 else (0 if i == 18 else rng.integers(0, 4))
            for _ in range(articles):
                rows.append(dict(id=len(rows), timestamp=day.tz_localize("UTC"),
                                 source=f"s{k}", btc_title=bool(k % 2 == 0),
                                 finbert_tuned=rng.uniform(-.06, .06)))
    return window, pd.DataFrame(rows)


def naive(table, window):
    """Independent loop with no source subtraction. Drop first, then rebuild means."""
    table = table.assign(day=table.timestamp.dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize())
    results = {k: [] for k in MAIN}
    for end in window.closes[1:]:
        days = pd.date_range(end - pd.Timedelta(days=21), periods=14)
        feed = table[table.day.isin(days)]

        def change(items):
            by_day = items.groupby("day")[TUNED].mean().reindex(days).to_numpy()
            return 50 * (by_day[7:].mean() - by_day[:7].mean())

        d = change(feed)
        inner = np.array([change(feed[feed.source != s]) for s in feed.source.unique()])
        orig = -np.sign(d) if np.isfinite(d) else 0.
        guarded = adaptive = 0.
        if orig and np.isfinite(inner).all():
            if np.all(orig * inner < 0):
                guarded = orig * min(1., abs(d), *abs(inner))
            r = np.linalg.norm(d - inner)
            strength = np.clip(-d / max(.75 * r, 1e-10), -1., 1.)
            adaptive = strength if abs(strength) >= .1 else 0.
        counts = feed.groupby("day").source.nunique().reindex(days, fill_value=0)
        limit = min(1, .2 * counts.min())
        vote = 0.
        for _, data in feed.groupby("source"):
            a = data.loc[data.day < days[7], TUNED]
            b = data.loc[data.day >= days[7], TUNED]
            n = min(len(a), len(b))
            if n:
                vote += .2 * n / (n + 5) * np.sign(a.mean() - b.mean())
        for key, value in zip(MAIN, (orig, guarded, adaptive, np.clip(vote, -limit, limit))):
            results[key].append(value)
    return results


@pytest.mark.parametrize("warmup", [True, False])
def test_removed_inputs_are_recomputed_including_inner_deletions(warmup):
    window, table = fixture(warmup)
    panel = daily_panel(table, window)
    masks = np.vstack([exclusions(panel, k) for k in ("full", "one", "pair")])
    values = signals(panel, masks, batch=3)
    for i in [0, 1, 3, 6, 8, 17]:
        drop = np.array(panel.sources)[masks[i]]
        expected = naive(table[~table.source.isin(drop)], window)
        for key in MAIN:
            np.testing.assert_allclose(values[key][i], expected[key], atol=1e-12, rtol=0)
    if warmup:
        for key in RULES:
            assert not values[key][:, 0].any()
    with pytest.raises(ValueError):
        signals(panel, masks.astype(int))
    with pytest.raises(ValueError):
        signals(panel, batch=0)


@pytest.mark.parametrize("warmup", [True, False])
def test_temporary_strip_matches_full_rebuild_on_all_dates(warmup):
    window, table = fixture(warmup)
    panel = daily_panel(table, window)
    full = {k: a[0] for k, a in signals(panel).items()}
    events = temporary_outages(panel, full)
    n = len(panel.sources)
    for week in range(len(panel.days) // 7):
        for k in range(n):
            t, c = panel.totals.copy(), panel.counts.copy()
            t[k, week*7:week*7+7] = c[k, week*7:week*7+7] = 0
            brute = signals(replace(panel, counts=c, totals=t))
            for name in RULES:
                np.testing.assert_allclose(events[name][week*n+k], brute[name][0], atol=1e-12)
    assert abs(events["bounded"] - full["bounded"]).max() <= .2 + 1e-12


def test_guarded_and_bounded_invariants_under_nested_outages():
    window, table = fixture(count=8)
    panel = daily_panel(table, window)
    masks = np.array([[(mask >> i) & 1 for i in range(8)] for mask in range(256)], dtype=bool)
    values = signals(panel, masks)
    for i in range(8):
        base = np.where(~masks[:, i])[0]
        lost = base | (1 << i)
        guarded = values["guarded"]
        assert (guarded[base] * guarded[lost] >= 0).all()
        pos = values["bounded"]
        assert abs(pos[base] - pos[lost]).max() <= .2 + 1e-12
        assert abs(overlay(pos[base]) - overlay(pos[lost])).max() <= .05 + 1e-12
    for key in RULES:
        assert np.isfinite(values[key]).all() and abs(values[key]).max() <= 1
        assert not values[key][-1].any()
    assert len(exclusions(panel, "pair")) == len(list(combinations(range(8), 2)))
    lost = exclusions(panel, "25pct", draws=35)
    assert np.array_equal(lost, exclusions(panel, "25pct", draws=35))
    assert (lost.sum(axis=1) == 2).all()


def test_causal_decision_and_internal_gap():
    window, table = fixture()
    scores = signals(daily_panel(table, window))
    for i, opening in enumerate(window.closes[:-1]):
        current = decision(table, opening)
        assert current["last_news"] == str((opening - pd.Timedelta(days=1)).date())
        for key in MAIN:
            assert current["rules"][key]["signal"] == pytest.approx(scores[key][0, i])
    tampered = table.copy()
    tampered.loc[table.timestamp >= "2023-01-04", TUNED] = -1.
    assert decision(tampered, "2023-01-04") == decision(table, "2023-01-04")
    with pytest.raises(ValueError, match="Wednesday"):
        decision(table, "2023-01-05")
    frag = decision(table, "2023-01-11")
    assert frag["fragile"] and frag["rules"]["adaptive"]["signal"] == 0
    assert abs(frag["rules"]["bounded"]["signal"]) <= .2
    broken = table[table.timestamp != window.days[18].tz_localize("UTC")]
    altered = signals(daily_panel(broken, window))
    for key in RULES:
        assert (altered[key][0, 1:3] == 0).all()
        np.testing.assert_allclose(altered[key][0, [0, 3]], scores[key][0, [0, 3]])
    assert decision(broken, "2023-01-11")["rules"]["bounded"]["overlay"] == .5


def test_scope_and_input_validation():
    window, table = fixture()
    filtered = daily_panel(table, window, "btc")
    assert filtered.counts.sum() == table.btc_title.sum()
    same = table.assign(timestamp=table.timestamp.dt.tz_convert("Asia/Hong_Kong"))
    np.testing.assert_array_equal(daily_panel(table, window).counts, daily_panel(same, window).counts)
    for bad in (table.assign(id=0), table.assign(source=" "), table.assign(finbert_tuned=1.01),
                table.assign(finbert_tuned=np.nan), table.assign(btc_title=1),
                table.assign(timestamp=table.timestamp.dt.tz_localize(None))):
        with pytest.raises(ValueError):
            daily_panel(bad, window)
    with pytest.raises(ValueError):
        daily_panel(table, window, "other")
    with pytest.raises(ValueError):
        daily_panel(table[table.source == "s0"], window)


def test_latest_available_time_and_duplicate_key():
    raw = pd.DataFrame(dict(id=["a", "b", "c"], headline=["BTC jumps", "BTC jumps!", "Wait"],
                            url=["https://x.test/a", "https://x.test/b", "https://x.test/c"],
                            source=["A", " B ", "C"], published_at=["2023-01-03", "2023-01-03", "2023-01-04"],
                            ingested_at=["2023-01-04", "2023-01-03", "2023-01-02"],
                            sentiment=[1, 2, 3], market_direction=[1, 2, 3]))
    result = clean_feed(raw, "katelabs")
    assert result.id.tolist() == ["b", "c"]
    assert list(result.btc_title) == [True, False]
    assert result.source.tolist() == ["B", "C"]
    assert "market_direction" not in result and "sentiment" not in result
    window = Window("test", "2023-01-04", "2023-01-11")
    assert window_rows(result, window).id.tolist() == ["b"]
    with pytest.raises(ValueError, match="Missing"):
        clean_feed(raw.assign(ingested_at=None), "katelabs")
    with pytest.raises(ValueError, match="Unrecognized"):
        clean_feed(raw, "unsupported")


def test_costs_flat_flips_liquidation_and_capital():
    btc = [-.1, .2, -.05]
    net, trades = account(btc, [.25, -.5, -.25])
    np.testing.assert_allclose(trades, [.25, .75, .5])
    np.testing.assert_allclose(net, [-.02525, -.10075, .012])
    assert account([0.], [.5])[0][0] == pytest.approx(-.001)
    with pytest.raises(ValueError, match="Capital"):
        account([1.1], [-1.])
    with pytest.raises(ValueError):
        account([0., 1.], [0.])
    with pytest.raises(ValueError):
        account([.2], [1.1])
    with pytest.raises(ValueError):
        account([.2], [.5], -1)
    assert path_metrics([-.1, .1], [1., 1.], 0)["drawdown"] == pytest.approx(-.1)
    stat = stress_metrics(btc, np.zeros(3), np.zeros((2, 3)))
    assert np.isnan(stat["movement"]) and stat["worst_gap"] == 0


def test_self_financing_fees_and_end_value():
    net, trades = self_financing([.1, -.25], [1., 1.])
    assert trades[1] == pytest.approx(.75)
    assert np.prod(1 + net) == pytest.approx(1.1 * .75 * (1 - .001) / (1 + .001))
    net, trades = self_financing([.5, 0.], [.5, .5])
    assert trades[1] > .5
    assert net[1] == pytest.approx(-trades[1] * .001)
    np.testing.assert_allclose(self_financing([.1, -.2], [-1., .5], 0)[0], [-.1, -.1])


def test_controls_use_one_constant_and_comparisons_do_not_close_gaps():
    window, table = fixture()
    panel = daily_panel(table, window)
    full = {k: a[0] for k, a in signals(panel).items()}
    scales = matched(full)
    masks = exclusions(panel, "one")
    other = signals(panel, masks)
    result = with_controls(other, scales)
    for name, scale in scales.items():
        np.testing.assert_allclose(result[name], other["original"] * scale)
    btc = pd.Series([.1, .2, -.2, .1], index=panel.ends)
    identical = list(compare(panel, panel, btc))
    assert all(row["wealth_gap"] == 0 and row["opposite"] == 0 for row in identical)
    partial = daily_panel(table[table.timestamp != window.days[10].tz_localize("UTC")], window)
    rows = list(compare(panel, partial, btc))
    both = next(row for row in rows if row["calendar"] == "common" and row["rule"] == "original")
    assert both["weeks"] == 4 and both["common_weeks"] == 2 and both["wealth_gap"] == 0


def test_candles_and_stale_cache(tmp_path, monkeypatch):
    days = pd.date_range("2025-01-01", periods=3)
    rows = [[int(d.timestamp()), 8, 10, 8, 9, 99] for d in days]
    assert unpack(rows[::-1], days).tolist() == [9, 9, 9]
    for bad in (rows[:-1], rows + rows[:1], [*rows[:2], [rows[2][0], 1, 2, 3, 0, 0]]):
        with pytest.raises(ValueError):
            unpack(bad, days)
    with pytest.raises(FileNotFoundError):
        read_prices(tmp_path, "tail")
    monkeypatch.setattr("news_lab.robust_prices.fetch", lambda d: pd.Series(9., index=d))
    _, sha = read_prices(tmp_path, "tail", offline=False)
    monkeypatch.setattr("news_lab.robust_prices.fetch", lambda d: pd.Series(4., index=d))
    with pytest.raises(ValueError, match="Revised"):
        read_prices(tmp_path, "tail", offline=False, refresh=True)
    assert read_prices(tmp_path, "tail")[1] == sha
