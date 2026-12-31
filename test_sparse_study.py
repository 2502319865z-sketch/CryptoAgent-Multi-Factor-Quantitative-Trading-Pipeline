"""Independent small-panel tests and reconciliation of all activity results."""
from itertools import product

import numpy as np
import pandas as pd
import pytest

from news_lab.archive import load_local
from news_lab.decision import decision, local_decision
from news_lab.robust_feeds import Window
from news_lab.sparse_study import grouped, normalize, paths
from news_lab.stability import daily_panel, signals
from news_lab.stability_report import ROOT
from news_lab.transfer import TUNED
from news_lab.vendor_stress import compare


def data():
    period = Window("sample", "2025-01-01", "2025-01-15")
    rows = []
    for i, day in enumerate(period.days):
        for j, s in enumerate(["One", "TWO", "three", "four"]):
            if i == 9 and j > 0:
                continue
            n = 1 + (i+j) % 3
            for k in range(n):
                tone = (-1 if j == 2 else 1) * (i//7 - 1) * .5
                rows.append((str(len(rows)), s, day.tz_localize("UTC"), tone, True, f"BTC {i} {j} {k}"))
    return period, pd.DataFrame(rows, columns=["id", "source", "timestamp", TUNED, "btc_title", "title"])


def test_ablation_is_only_a_weight_change():
    period, table = data()
    panel = daily_panel(table, period)
    masks = np.asarray(list(product([False, True], repeat=4)))
    actual = paths(panel, masks)
    known = signals(panel, masks)
    for rule in ("original", "bounded"):
        np.testing.assert_allclose(actual[rule], known[rule], atol=1e-12)
    for j, mask in enumerate(masks):
        surviving = [s for s, lost in zip(panel.sources, mask) if not lost]
        limit = .2 if "One" in surviving else 0
        direction = sum(1 if s == "three" else -1 for s in surviving)
        expected = np.clip(.2 * direction, -limit, limit)
        np.testing.assert_allclose(actual["ceiling"][j], limit)
        np.testing.assert_allclose(actual["unsmoothed"][j], expected, atol=1e-12)
    with pytest.raises(ValueError):
        paths(panel, np.ones((2, 3), dtype=bool))


def test_simultaneous_spelling_match_and_local_collision():
    p, df = data()
    other = df.replace({"source": {"TWO": "two", "three": "T-wo", "One": "other", "four": "a"}})
    panels = [daily_panel(frame, p) for frame in [df, other]]
    rows = list(grouped(panels, ("a", "b"), np.array([.2, -.1]), {}))
    assert len(rows) == 2 and {r["group"] for r in rows} == {"two"}
    assert all(r["collision"] and r["ids"] == 3 for r in rows)
    with pytest.raises(ValueError):
        normalize("--")
    with pytest.raises(ValueError):
        list(compare(np.zeros((2, 4)), np.ones(4), ["news", "news"]))


def test_local_raw_decision_deduplicates_history_and_respects_availability(tmp_path, monkeypatch):
    period, frame = data()
    path = tmp_path / "local.csv"
    raw = frame.copy()
    raw["first_seen"] = raw.timestamp
    raw.loc[0, "first_seen"] = pd.Timestamp("2025-01-01", tz="UTC")
    old = raw.iloc[[1]].assign(id="old", timestamp=pd.Timestamp("2024-10-01", tz="UTC"),
                               first_seen=pd.Timestamp("2024-10-01", tz="UTC"))
    raw = pd.concat([old, raw])
    raw.to_csv(path, index=False)
    seen = []

    def score(sample, *_args):
        seen.extend(sample.id)
        assert TUNED not in sample
        return sample.assign(**{TUNED: sample.id.map(frame.set_index("id")[TUNED])})

    monkeypatch.setattr("news_lab.transfer.score_later", score)
    result = local_decision(path, period.start, "all", tmp_path, tmp_path)
    assert not set(seen) & {"0", "1", "old"}
    assert result["deduplication"] == "within" and result["paired_sources"] == 4
    assert result["coverage_below_half"] and result["max_news_tilt"] == pytest.approx(.05)
    expected = decision(frame.iloc[2:], period.start)
    assert result["rules"] == expected["rules"]
    raw.drop(columns="source").to_csv(path, index=False)
    with pytest.raises(ValueError, match="source"):
        load_local(path, within=True)
    raw.assign(id="ambiguous").to_csv(path, index=False)
    with pytest.raises(ValueError, match="one source"):
        load_local(path, within=True)


def test_compare_published_smoothing_rows_and_outages():
    root = ROOT.parent / "sparse"
    s = pd.read_csv(root / "smoothing.csv")
    prior = pd.read_csv(ROOT / "dedup.csv").query('scheme == "within" and mode == "overlay"')
    new = pd.read_csv(ROOT.parent / "observed" / "replay.csv")
    assert len(s) == 3*22
    for item in s.itertuples():
        if item.rule != "original":
            assert item.avg_signal <= item.mean_ceiling + 1e-9
            assert item.max_move <= .05 + 1e-9
        if item.rule == "unsmoothed":
            continue
        original = new[new.feed == item.feed] if item.window in ("long", "short") else prior
        row = original[(original.window == item.window) & (original.scope == item.scope)
                       & (original.rule == item.rule)]
        assert len(row) == 1
        for field in ("net_return", "worst_gap", "drawdown", "max_move", "min_net", "max_net"):
            assert row.iloc[0][field] == pytest.approx(getattr(item, field), abs=1e-9)
    checks = pd.read_csv(root / "shared.csv")
    assert len(checks) == 238
    bounded = checks.query('rule == "bounded"')
    assert (bounded.max_move <= bounded.bounded_limit + 1e-9).all()
    late = pd.read_csv(root / "outages.csv")
    assert len(late) == 48
    reserved = late[late.policy == "reserve"]
    assert (reserved.max_move <= .25 * reserved.unavailable / 3 + 1e-9).all()
