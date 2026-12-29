"""Check the public aggregate reader and the later-headline transfer boundary."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from news_lab.archive import archive_predictions, write_series
from news_lab.dashboard import extensions, packet, render
from news_lab.resources import ASSETS, MODEL_REV
from news_lab.transfer import TUNED, TUNED_COLS, tone_recipe, transfer_window


def test_dashboard_contains_only_consistent_aggregates(tmp_path):
    folder = Path(__file__).resolve().parent / "docs" / "benchmark"
    data = packet(folder)
    assert set(data) == {"cryptolin", "dlt"}
    for task in data.values():
        for i, model in enumerate(task["models"]):
            assert sum(map(sum, model["matrix"])) == model["n"]
            for j in range(len(task["models"])):
                if i == j:
                    continue
                left = task["comparisons"][f"{i}-{j}"]
                right = task["comparisons"][f"{j}-{i}"]
                assert left[0] == -right[0] and left[1] == -right[2]
                assert left[3] == right[4]
    page = tmp_path / "report.html"
    render(folder, page)
    html = page.read_text(encoding="utf-8")
    assert "{{BENCHMARK_DATA}}" not in html
    assert "https://github.com/" in html and "<script src" not in html
    assert "source_url" not in html and "manual_labelling" not in html
    extra = extensions(folder)
    assert extensions(tmp_path) == {}
    assert len(extra["context"]) == 5
    assert len(extra["replay"]["dates"]) == 103
    for scope in ("all", "btc"):
        mean, low, high = extra["replay"]["gaps"][scope]
        assert low < mean < high
        assert len(extra["replay"]["paths"]["finbert_tuned_" + scope]) == 103
        sample = extra["replay"]["sensitive"][scope]
        assert sample["date"] in extra["replay"]["dates"]
        assert 0 < sample["changed"] <= sample["total"]


def test_dashboard_rejects_inconsistent_totals(tmp_path):
    folder = Path(__file__).resolve().parent / "docs" / "benchmark"
    for name in ("replay_risk.csv", "replay_weekly.csv", "replay_gaps.csv"):
        (tmp_path / name).write_bytes((folder / name).read_bytes())
    table = pd.read_csv(tmp_path / "replay_weekly.csv")
    table.loc[1, "finbert_tuned_all_net"] += .01
    table.to_csv(tmp_path / "replay_weekly.csv", index=False)
    with pytest.raises(ValueError, match="Weekly returns"):
        extensions(tmp_path)
    (tmp_path / "replay_weekly.csv").write_bytes((folder / "replay_weekly.csv").read_bytes())
    gaps = pd.read_csv(tmp_path / "replay_gaps.csv")
    gaps["mean_gap_bps"] += 5
    gaps.to_csv(tmp_path / "replay_gaps.csv", index=False)
    with pytest.raises(ValueError, match="weekly gap"):
        extensions(tmp_path)


def test_tone_transfer_rejects_direction_model_or_missing_seed():
    params = {"recipe": {"source": "cryptolin", "view": "title"},
              "checkpoints": [{"seed": seed} for seed in [17, 42, 97]]}
    record = {"source": "cryptolin", "view": "title", "model": MODEL_REV,
              "dataset": ASSETS["cryptolin.csv"].sha256, "entries": {TUNED: {"params": params}}}
    assert tone_recipe(record) == params
    with pytest.raises(ValueError):
        tone_recipe({**record, "source": "dlt"})
    params["checkpoints"].pop()
    with pytest.raises(ValueError):
        tone_recipe(record)


def test_transfer_warmup_and_scores(tmp_path):
    dates = pd.date_range("2022-12-27", "2025-01-01", tz="UTC")
    data = pd.DataFrame({"id": np.arange(len(dates)), "timestamp": dates,
                         "source": "sample", "btc_title": True, "tokens": 9, "truncated": False,
                         "vader": 0., "custom_vader": .5, "phrase_vader": .5, "phrase_hit": False,
                         "finbert": -.6, "p_neutral": .2, "p_bearish": .7, "p_bullish": .1,
                         TUNED: .5, TUNED_COLS[0]: .3, TUNED_COLS[1]: .1, TUNED_COLS[2]: .6})
    frame = transfer_window(data)
    assert len(frame) == 735
    assert frame.timestamp.iloc[0] == pd.Timestamp("2022-12-28", tz="UTC")
    assert frame.timestamp.iloc[-1] == pd.Timestamp("2024-12-31", tz="UTC")
    pred = archive_predictions(frame)
    assert np.all(pred[TUNED] == 2) and np.all(pred["finbert"] == 1)
    with pytest.raises(ValueError):
        archive_predictions(frame.assign(tuned_p_neutral=-1))
    pytest.importorskip("pyarrow")
    write_series(frame, tmp_path)
    weekly = pd.read_csv(tmp_path / TUNED / "compound_timeseries_W-WED.csv")
    assert weekly.date.iloc[0] == "2023-01-04"
    assert weekly.BTC.eq(75).all()
    assert pd.read_parquet(tmp_path / "scores.parquet").finbert_tuned_class.eq(2).all()
