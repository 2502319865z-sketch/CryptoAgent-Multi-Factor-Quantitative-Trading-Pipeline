"""Every batch in a small panel compared with explicitly moved timestamps."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from news_lab.archive import load_local
from news_lab.decision import local_decision
from news_lab.delay_study import POLICIES, RULES, scenarios, summarize
from news_lab.source_study import overlay
from news_lab.stability import daily_panel, signals
from news_lab.stability_report import ROOT
from news_lab.transfer import TUNED
from test_stability import fixture


@pytest.mark.parametrize("flat", [False, True])
def test_delay_recompute_each_incident_at_article_level(flat):
    window, frame = fixture(flat, count=4)
    panel = daily_panel(frame, window)
    ids, days, base, variants = scenarios(panel, batch=3)
    for k in RULES:
        np.testing.assert_allclose(base[k], overlay(signals(panel)[k][0]), atol=1e-12)
    for i, (source, day) in enumerate(zip(ids, days)):
        pub = frame.source.eq(panel.sources[source])
        delayed = pub & frame.timestamp.eq(panel.days[day].tz_localize("UTC"))
        shifted = frame.copy()
        shifted.loc[delayed, "timestamp"] += pd.Timedelta(days=1)
        arriving = signals(daily_panel(shifted, window))
        omit = signals(daily_panel(frame.loc[~pub], window))
        affected = panel.ends == panel.days[day] + pd.Timedelta(days=8)
        for k in RULES:
            target = variants[k]
            expected = overlay(arriving[k][0])
            np.testing.assert_allclose(target["arrival"][i], expected, atol=1e-12)
            np.testing.assert_allclose(target["dated"][i], np.where(affected, expected, base[k]), atol=1e-12)
            np.testing.assert_allclose(target["quarantine"][i],
                                       np.where(affected, overlay(omit[k][0]), base[k]), atol=1e-12)
    with pytest.raises(ValueError):
        scenarios(replace(panel, days=panel.days[:-1]))
    with pytest.raises(ValueError, match="clocks"):
        list(summarize(panel, pd.Series([0., .1]), {}))


def test_timestamp_recovery_never_backfills_a_decision(tmp_path, monkeypatch):
    window, table = fixture(False, count=4)
    table = table.assign(title="BTC story " + table.id.astype(str), first_seen=table.timestamp,
                         ingested_at=table.timestamp)
    cutoff = pd.Timestamp(window.start, tz="UTC")
    delayed = table.index[table.timestamp.eq(cutoff-pd.Timedelta(days=1))][0]
    source = table.loc[delayed, "source"]
    table.loc[delayed, "ingested_at"] = cutoff  # exactly on the boundary
    name = tmp_path / "headlines.csv"
    table.to_csv(name, index=False)
    for timing in ("dated", "arrival"):
        prior = load_local(name, within=True, before=cutoff, timing=timing)
        assert str(delayed) not in prior.id.values
        next_week = load_local(name, within=True, before=cutoff+pd.Timedelta(days=7), timing=timing)
        moment = next_week.loc[next_week.id.eq(str(delayed)), "timestamp"].item()
        assert moment == (cutoff if timing == "arrival" else cutoff-pd.Timedelta(days=1))
    with pytest.raises(ValueError):
        load_local(name, timing="dated")
    def score(frame, *_args):
        assert not frame.source.eq(source).any()
        assert (frame.timestamp < cutoff).all()
        return frame.assign(**{TUNED: frame.id.astype(int).map(table[TUNED])})
    monkeypatch.setattr("news_lab.transfer.score_later", score)
    args = (name, window.start, "all", tmp_path, tmp_path)
    report = local_decision(*args, quarantine=source)
    assert report["timing"] == "dated" and report["quarantined_source"] == source
    assert report["sources"] == 3
    with pytest.raises(ValueError, match="publisher ID"):
        local_decision(*args, quarantine="missing-id")
    with pytest.raises(ValueError, match="dated"):
        local_decision(*args, timing="arrival", quarantine=source)


def test_delays_hold_old_strategies_and_calendars_fixed():
    results = pd.read_csv(ROOT.parent / "delays.csv")
    original = pd.read_csv(ROOT.parent / "sparse/smoothing.csv")
    keys = ["window", "feed", "scope", "rule"]
    assert len(results) == 132 and set(results.policy) == set(POLICIES)
    assert not results.duplicated(keys + ["policy"]).any()
    assert set(results.rule) == set(RULES)
    check = results.merge(original, on=keys, suffixes=("", "_clean"), how="left", validate="m:1")
    np.testing.assert_allclose(check.net_return, check.net_return_clean, atol=1e-10, rtol=0)
    limited = results[results.rule.eq("bounded")]
    assert (limited.max_move <= .10+1e-9).all()
    assert (limited[limited.policy.eq("quarantine")].above_five == 0).all()
    assert (limited.groupby("policy").incidents.sum() == 12865).all()
    assert (results[results.policy.ne("arrival")].max_affected <= 1).all()
    assert results.max_affected.max() == 3
    assert results.loc[results.changed.eq(0), "shift_source"].isna().all()
    np.testing.assert_allclose(results.worst_gap, np.maximum(
        abs((1+results.min_net)/(1+results.net_return)-1),
        abs((1+results.max_net)/(1+results.net_return)-1)), atol=1e-8, rtol=0)
