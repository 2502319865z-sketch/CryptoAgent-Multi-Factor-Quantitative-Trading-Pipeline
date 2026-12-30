"""Tests for publisher loss before deduplication. No archive, prices or model downloads."""
import numpy as np
import pandas as pd
import pytest

from news_lab.data import first_occurrences, ordered_news, unique_news
from news_lab.dedup_stress import restored_by_source, scenarios
from news_lab.robust_feeds import Window, window_rows
from news_lab.source_study import MAIN
from news_lab.stability import daily_panel, signals
from news_lab.stability_report import ROOT, packet
from news_lab.transfer import TUNED


def fixture():
    """Include a key chain, duplicate IDs, an empty title, a hidden publisher and a pre-window copy."""
    items = []
    for day in pd.date_range("2023-01-04", periods=21):
        for src in "ABCD":
            daykey = day.strftime("%m%d")
            label = src + daykey
            items.append((label, src, day, "BTC " + label, "", np.sin(day.day + ord(src))))
    extras = [
        ("a", "A", "2023-01-02", "April outlook", "https://foo.bar/outlook", .9),
        ("b", "B", "2023-01-04", "BTC rebound", "https://foo.bar/outlook?u=3", .1),
        ("c", "C", "2023-01-05", "BTC rebound!", "https://foo.bar/rally", -.3),
        ("d", "D", "2023-01-06", "", "https://foo.bar/m", -.9),
        ("e", "D", "2023-01-07", "BTC news", "https://foo.bar/m", .3),
        ("f", "A", "2023-01-07", "BTC dropped", "", -.3),
        ("f", "A", "2023-01-07", "BTC dropped", "", -.3),
        ("g", "E", "2023-01-08", "BTC dropped!", "", .5),
        ("h", "E", "2023-01-16", "BTC A0115", "", -.7),
    ]
    items.extend((k, src, pd.Timestamp(day), title, url, tone)
                 for k, src, day, title, url, tone in extras)
    return pd.DataFrame(items[::-1], columns=["id", "source", "timestamp", "title", "source_url", TUNED])


@pytest.mark.parametrize("scope", ["all", "btc"])
def test_raw_removal_matches_slow_filter_then_unique(scope):
    raw = fixture()
    period = Window("test", "2023-01-18", "2023-02-01")
    ordered = ordered_news(raw)
    full = window_rows(unique_news(raw), period)
    within = window_rows(pd.concat([unique_news(df) for _, df in raw.groupby("source")]), period)
    assert set(full.source) == set("ABCD")
    assert set(within.source) == set("ABCDE")
    assert set(within.id) == set(window_rows(ordered[first_occurrences(ordered, within=True)], period).id)
    restored = restored_by_source(ordered, raw.source.unique())
    assert set(restored["A"]) == {"b", "g", "h"}
    assert restored["B"] == ["c"]
    assert not restored["D"]
    for info, sources, _, variants in scenarios(full, within, restored, period, scope):
        assert set(sources) == set("ABCDE")
        for j, source in enumerate(sources):
            remaining = raw[raw.source != source]
            if info["scheme"] == "global":
                direct = unique_news(remaining)
            else:
                direct = pd.concat([unique_news(df) for _, df in remaining.groupby("source")])
            expected = signals(daily_panel(window_rows(direct, period), period, scope))
            for rule in MAIN:
                np.testing.assert_allclose(variants[rule][j], expected[rule][0], atol=1e-12)


def test_raw_results_and_observed_failure():
    studies = packet(ROOT)
    checks = [r for study in studies.values() for data in study.values() for r in data["dedup"]
              if r["mode"] == "overlay" and r["rule"] == "bounded"]
    assert len(checks) == 28
    assert sum(r["moves_above_limit"] for r in checks if r["scheme"] == "global") == 24
    local = [r for r in checks if r["scheme"] == "within"]
    assert sum(r["scenarios"] for r in local) == 769
    assert sum(r["scenarios"] * studies[r["window"]][r["scope"]]["info"]["returns"]
               for r in local) == 26265
    assert max(r["max_move"] for r in local) <= .05 + 1e-10
    assert not sum(r["moves_above_limit"] for r in local)
    worst = max(checks, key=lambda r: r["max_move"])
    assert worst["source"] == "coinpedia" and worst["week_ending"] == "2024-01-17"
    assert worst["max_move"] == pytest.approx(.1319667337)
