"""Self-contained checks for the late-2026 archive comparison."""
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from news_lab import observed_feeds as f
from news_lab.observed_study import FEEDS, compare, swaps
from news_lab.stability import daily_panel
from news_lab.stability_report import replay, value
from news_lab.transfer import TUNED


def sample_file(stamp):
    rows = []
    for i, title in enumerate(["BTC &amp; ETH", "Bitcoiners", "Unrelated", "DeFi volumes", "Cryptocurrencies"]):
        row = [f"{stamp}-{i}", stamp, "1", "example.net", "https://example.net/" + str(i)] + [""] * 21
        row.append(f"<PAGE_TITLE>{title}</PAGE_TITLE>")
        rows.append("\t".join(row))
    blob = BytesIO()
    with ZipFile(blob, "w") as z:
        z.writestr("fixture.csv", "\n".join(rows))
    return blob.getvalue()


def test_filter_local_cache_and_manifests(tmp_path, monkeypatch):
    stamp = f.schedule()[0]
    assert len(f.schedule()) == 966 and f.schedule()[-1] == "20261215200000"
    content = sample_file(stamp)
    monkeypatch.setattr(f, "fetch_batch", lambda ts: content)
    with pytest.raises(FileNotFoundError):
        f.batch(tmp_path, stamp, True)
    meta, rows = f.batch(tmp_path, stamp, False)
    assert meta["titles"] == 5 and meta["matches"] == 3
    assert meta["raw_sha256"] == sha256(content).hexdigest()
    expected = {k: str(v) for k, v in meta.items()}
    assert f.batch(tmp_path, stamp, True, expected)[1] == rows
    with pytest.raises(ValueError):
        f.batch(tmp_path, stamp, True, dict(expected, matches="4"))
    path = tmp_path / "observed" / "batches" / (stamp + ".json")
    obj = json.loads(path.read_text())
    obj["rows"][0][3] = "Different BTC title"
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        f.batch(tmp_path, stamp, True, expected)


def test_observed_feed_ignores_scores_and_uses_later_time(tmp_path, monkeypatch):
    obs = pd.DataFrame(dict(id=[1, 2, 3, 4], publisher=["A", "A", "B", "C"],
                            first_seen_utc=["2026-11-11", "2026-11-13", "2026-11-12", "2026-11-11"],
                            published_utc=["2026-11-12", "2026-11-11", "2026-11-11", "2026-11-11"],
                            title=["BTC now", "BTC now!", "BTC now", "Ignored"], url=[""]*4,
                            relevance_score=[1, 2, 3, 4]))
    file = tmp_path / "x.parquet"
    obs.to_parquet(file, index=False)
    monkeypatch.setattr(f, "ensure", lambda *a, **k: file)
    raw = f.read_observed(tmp_path, True, "tigzig")
    assert "relevance_score" not in raw
    assert list(raw.timestamp.dt.day) == [12, 13, 12, 11]
    subset = f.eligible(raw, f.SHORT)
    assert subset.id.tolist() == [1, 3]
    assert subset.btc_title.all()
    obs.loc[1, "first_seen_utc"] = None
    obs.to_parquet(file, index=False)
    with pytest.raises(ValueError):
        f.read_observed(tmp_path, True, "tigzig")


def test_inactive_never_advertised_as_stable():
    sample = pd.DataFrame(dict(id=["a", "b"], source=["A", "B"], btc_title=[True, True],
                               timestamp=pd.to_datetime(["2026-11-12", "2026-11-15"], utc=True),
                               **{TUNED: [.5, -.5]}))
    panel = daily_panel(sample, f.SHORT)
    market = pd.Series([.01, -.02, .03, .12], index=panel.ends)
    rows, weekly, _ = compare(panel, market, {"scope": "theme", "window": "short", "feed": "gdelt"})
    assert all(r["low_activity"] and r["active_signal"] == 0 and r["worst_gap"] == 0 for r in rows)
    assert weekly.bounded.tolist() == [.5] * 4
    bad = pd.concat([weekly.assign(scope=s, feed=g) for g in FEEDS for s in ("theme", "btc")])
    bad.loc[bad.feed == "tigzig", "btc_return"] = .3
    with pytest.raises(ValueError):
        list(swaps(bad))


def test_validate_published_observation_windows():
    folder = f.PUBLIC
    manifest = pd.concat([pd.read_csv(path, dtype={"stamp": str})
                          for path in sorted(folder.glob("gkg_*.csv"))])
    assert manifest.stamp.tolist() == f.schedule()
    assert set(manifest.status).issubset({200, 404})
    assert (manifest.matches <= manifest.titles).all()
    assert (manifest.titles <= manifest.scanned).all()
    assert manifest.filtered_sha256.str.len().eq(64).all()
    weekly = pd.read_csv(folder / "weekly.csv")
    results = pd.read_csv(folder / "replay.csv")
    omitted = pd.concat([pd.read_csv(file, keep_default_na=False)
                         for file in sorted(folder.glob("sources_*.csv"))])
    assert len(results) == 16
    for row in results.itertuples():
        def select(df):
            return df[(df.window == row.window) & (df.feed == row.feed) & (df.scope == row.scope)]
        period = f.LONG if row.window == "long" else f.SHORT
        timeline = select(weekly)
        assert timeline.week_ending.tolist() == period.closes[1:].strftime("%Y-%m-%d").tolist()
        ret = timeline.btc_return.tolist()
        pos = timeline[row.rule].tolist()
        net, turnover = replay(ret, pos)
        np.testing.assert_allclose(net, timeline[row.rule + "_net"], atol=1e-9)
        assert value(net)-1 == pytest.approx(row.net_return, abs=1e-8)
        assert turnover == pytest.approx(row.turnover, abs=1e-8)
        assert value(replay(ret, [.5]*row.weeks)[0])-1 == pytest.approx(row.half_net, abs=1e-8)
        assert value(replay(ret, [1.]*row.weeks)[0])-1 == pytest.approx(row.btc_net, abs=1e-8)
        assert np.mean(abs(np.asarray(pos)-.5))*4 == pytest.approx(row.avg_signal, abs=1e-8)
        assert 0 <= row.active_signal <= row.complete <= row.weeks
        src = select(omitted)
        assert src.source.nunique() == len(src) == row.sources
        assert src.articles.sum() == row.articles
        assert src[row.rule + "_gap"].abs().max() == pytest.approx(row.worst_gap, abs=1e-9)
        assert src[row.rule + "_move"].max() == pytest.approx(row.max_move, abs=1e-9)
        if row.rule == "bounded":
            assert row.max_move <= .05 + 1e-9
    switches = pd.read_csv(folder / "swaps.csv")
    assert len(switches) == 12
    expected = pd.DataFrame(swaps(weekly[weekly.window == "short"]))
    pd.testing.assert_frame_equal(switches, expected, check_exact=False, atol=2e-8, rtol=1e-8)
