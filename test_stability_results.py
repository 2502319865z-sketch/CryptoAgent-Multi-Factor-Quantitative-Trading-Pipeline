"""Offline regression tests using aggregate results. No network or trained model required."""
import csv
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from news_lab.rolling_stress import summarize
from news_lab.source_study import MAIN
from news_lab.stability_report import ROOT, packet, positions, render
from news_lab.vendor_stress import VENDORS, combine

BENCH = ROOT.parent / "benchmark"


def test_all_committed_single_deletions_and_local_report(tmp_path):
    studies = packet(ROOT)
    assert sum(len(s["sources"]) for d in studies.values() for s in d.values()) == 768
    assert len(studies) == 7
    for tables in studies.values():
        for data in tables.values():
            assert data["tables"]["overlay"]["bounded"]["max_move"] <= .05 + 1e-10
            assert data["tables"]["signal"]["guarded"]["reversals"] == 0
            assert len(data["outage"]["overlay"]) == 16
    dest = tmp_path / "report.html"
    render(ROOT, dest)
    text = dest.read_text(encoding="utf-8")
    assert "{{STUDIES}}" not in text and "<script src" not in text
    assert "source_url" not in text and "tuned_p_positive" not in text
    assert "cryptoagent" in text.lower() and "新闻" in text


def test_malformed_sparse_or_modified_results_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        positions("1=1 1=0", [1., 0.])
    with pytest.raises(ValueError):
        positions("0=-1", [1., 0.])
    copied = tmp_path / "public"
    shutil.copytree(ROOT, copied)
    path = copied / "weekly_reference.csv"
    frame = pd.read_csv(path)
    frame.loc[3, "adaptive_net"] += .05
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="weekly return"):
        packet(copied)


@pytest.mark.parametrize("scope", ["all", "btc"])
def test_old_replay_is_identical_on_every_week_and_source_range(scope):
    a = pd.read_csv(BENCH / "replay_weekly.csv")
    b = pd.read_csv(ROOT / "weekly_reference.csv").query("scope == @scope")
    original = pd.read_csv(BENCH / "replay_sources.csv").set_index("universe").loc[scope]
    current = pd.read_csv(ROOT / "summary.csv").query(
        'scope == @scope and rule == "original" and window == "reference"').iloc[0]
    assert a.week_ending.tolist() == b.week_ending.tolist()
    assert a["finbert_tuned_" + scope + "_held"].tolist() == b.original.tolist()
    np.testing.assert_allclose(a["finbert_tuned_" + scope + "_net"], b.original_net, atol=1e-10, rtol=0)
    assert current.any_change_weeks == original.weeks_with_any_change
    for k in ["min_net", "max_net"]:
        assert current[k] == pytest.approx(original[k], abs=1e-9)
    assert current.scenarios == original.sources


def test_legacy_models_and_seeds_match_old_archive():
    old = pd.read_csv(BENCH / "replay_risk.csv", dtype={"run": str})
    models = pd.read_csv(ROOT / "models.csv")
    seeds = pd.read_csv(ROOT / "seeds.csv", dtype={"seed": str})
    assert len(models) == 96 and len(seeds) == 32
    for row in old.itertuples():
        if row.model == "finbert_tuned":
            match = seeds[(seeds.scope == row.universe) & (seeds.seed == row.run)
                          & (seeds.rule == "original")]
        elif row.model in ("vader", "custom_vader", "finbert"):
            match = models[(models.scope == row.universe) & (models.model == row.model)
                           & (models.window == "reference") & (models["mode"] == "signal")
                           & (models.rule == "original")]
        else:
            continue
        assert len(match) == 1 and match.iloc[0].net_return == pytest.approx(row.net_return, abs=1e-9)


def test_rebuild_all_vendor_outages_without_the_study_functions():
    for period in ["reference", "earlier"]:
        result = pd.read_csv(ROOT / f"vendor_outages_{period}.csv")
        assert len(result) == 160
        calendar = "reference" if period == "reference" else "checks"
        weekly = pd.read_csv(ROOT / f"weekly_{calendar}.csv")
        for scope in ("all", "btc"):
            history = pd.read_csv(ROOT / f"vendor_{period}_{scope}.csv")
            market = weekly[(weekly.scope == scope) & (weekly.window == period)]
            for key in MAIN:
                frame = history[history.rule == key]
                assert frame.week_ending.tolist() == market.week_ending.tolist()
                np.testing.assert_allclose(frame.coindesk, market[key], atol=1e-9)
                np.testing.assert_allclose(.5 + .25 * frame[list(VENDORS)].mean(axis=1),
                                           frame.target, atol=1e-9)
                base = np.prod(1 + frame.net.to_numpy())
                for row in result[(result.scope == scope) & (result.rule == key)].itertuples():
                    excluded = row.removed.split("+")
                    survivors = [v for v in VENDORS if v not in excluded]
                    divisor = 4 if row.policy == "reserve" else len(survivors)
                    held = .5 + .25 * frame[survivors].to_numpy().sum(axis=1) / divisor
                    trades = np.abs(np.diff(np.r_[0, held, 0]))
                    fee = .001 * trades[:-1]
                    fee[-1] += .001 * trades[-1]
                    net = np.prod(1 + market.btc_return.to_numpy()*held - fee)
                    assert base - 1 == pytest.approx(row.base_net, abs=2e-8)
                    assert net - 1 == pytest.approx(row.net_return, abs=2e-8)
                    assert net/base - 1 == pytest.approx(row.gap, abs=2e-8)
                    if row.policy == "reserve":
                        assert row.max_move <= .0625 * row.unavailable + 1e-10


def test_feed_combination_and_bad_input():
    votes = np.array([[1., 0., -1.], [-1., .5, .25]])
    np.testing.assert_allclose(combine(votes, [0]), votes[1]/2)
    np.testing.assert_allclose(combine(votes, [0], "redistribute"), votes[1])
    assert not combine(votes, [0, 1], "redistribute").any()
    for lost in [[-1], [2], [1, 1]]:
        with pytest.raises(ValueError):
            combine(votes, lost)
    with pytest.raises(ValueError):
        combine(votes * 2)
    with pytest.raises(ValueError):
        combine(votes, policy="unknown")


def test_rolling_diagnostics_and_total_scenarios():
    saved = pd.read_csv(ROOT / "rolling.csv")
    rebuilt = pd.DataFrame(summarize(packet(ROOT)))
    pd.testing.assert_frame_equal(saved, rebuilt, check_exact=False, rtol=1e-8, atol=1e-9)
    assert (saved.gap_lower + saved.gap_equal + saved.gap_higher == saved.segments).all()
    totals = 0
    for name in ("summary", "outages", "group_outages"):
        with (ROOT / f"{name}.csv").open(encoding="utf-8") as f:
            totals += sum(int(float(row["scenarios"])) for row in csv.DictReader(f) if row["rule"] == "original")
    assert totals == 64_542
