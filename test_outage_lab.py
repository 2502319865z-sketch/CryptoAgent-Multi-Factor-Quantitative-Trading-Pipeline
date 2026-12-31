"""Compare the offline publisher calculator to the article-level engine."""
from itertools import product
import json
import subprocess
import sys

import numpy as np
import pytest

from news_lab.outage_lab import books, components, decode, summarize, verify, weights
from news_lab.sparse_study import vote_rows
from news_lab.stability import daily_panel, signals
from news_lab.stability_report import ROOT, rows
from test_sparse_study import data


@pytest.fixture(scope="module")
def ledgers():
    return books()


def test_aggregate_replay_matches_every_subset_of_small_panel():
    period, frame = data()
    # Leave a whole week unpaired for one publisher.
    keep = (frame.source != "four") | (~frame.timestamp.dt.tz_localize(None).isin(period.days[7:14]))
    panel = daily_panel(frame[keep], period)
    ledger = list(vote_rows(panel, {}))
    book = dict(market=[.12, -.04], offset=1, sources=[(r["source"], r["weeks"]) for r in ledger])
    totals = components(book)
    masks = np.array(list(product([False, True], repeat=len(panel.sources))))
    expected = .5 + .25*signals(panel, masks)["bounded"]
    for mask, want in zip(masks, expected):
        missing = [key for key, drop in zip(panel.sources, mask) if drop]
        np.testing.assert_allclose(weights(totals, 1, missing), want, atol=1e-12, rtol=0)


def test_all_aggregates_and_all_sources_missing(ledgers):
    assert len(ledgers) == 22 and sum(len(b["impact"]) for b in ledgers) == 2119
    for b in ledgers:
        keys = [k for k, _ in b["sources"]]
        assert weights(components(b), b["offset"], keys) == [.5]*len(b["market"])
        assert summarize(b, [])["gap"] == pytest.approx(0.)
        assert summarize(b, keys)["turnover"] == pytest.approx(1.)
        assert max(map(abs, b["impact"])) == pytest.approx(b["worst"], abs=2e-8)
    base = ledgers[0]
    result = summarize(base, ["bitcoin.com", "coinpedia", "cryptopotato"])
    assert result["changed_weeks"] == 39
    assert result["gap"] == pytest.approx(-.06037710536)
    assert result["max_move"] == pytest.approx(.13993168993)
    assert summarize(base, [], 25)["net_return"] < summarize(base, [], 5)["net_return"]


def test_calendar_and_bad_input(ledgers):
    book = ledgers[0]
    first = book["sources"][0][0]
    for missing in [["unknown"], [first, first]]:
        with pytest.raises(ValueError):
            summarize(book, missing)
    for cost in [-1, float("nan"), 10001]:
        with pytest.raises(ValueError):
            summarize(book, [], cost)
    for tokens in ["", "1:1:ff:0", "0:1:01:0", "3:1:01:0", "1:1:7f:0",
                   "1:1:01:1", "1:1:01:0 1:1:01:0", "1:1:02:0 2:1:01:-2"]:
        with pytest.raises(ValueError):
            decode(tokens, 2)
    broken = dict(book, dates=list(reversed(book["dates"])))
    expected = next(r for r in rows(ROOT.parent/"sparse", "smoothing") if r["rule"] == "bounded")
    with pytest.raises(ValueError, match="calendar"):
        verify(broken, expected)


def test_standalone_cli_without_third_party_packages():
    cmd = [sys.executable, "-S", "-m", "news_lab.outage_lab"]
    def run(*args):
        return subprocess.run([*cmd, *args], capture_output=True, text=True, cwd=ROOT.parents[1])
    assert "bitcoin.com" in run("--list").stdout.splitlines()
    res = run("--remove", "cryptopotato", "--bps", "10")
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout)["gap"] == pytest.approx(-.041027756)
    assert "distinct" in run("--remove", "fake").stderr
    assert "Choose one" in run("--window", "short", "--scope", "theme").stderr
