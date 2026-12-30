"""Opt-in external windows for the source sensitivity study. No price inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from .data import archive_rows, unique_news
from .experiment import read_json, save_json
from .inference import atomic_parquet
from .resources import ASSETS, COINDESK_REV, HUB, MODEL_REV, Resource, digest, ensure, prepare
from .transfer import TUNED, TUNED_COLS, score_later, tone_recipe


@dataclass(frozen=True)
class Window:
    feed: str
    start: str  # initial Wednesday close
    end: str    # final Wednesday close
    flat_first: bool = False

    @property
    def closes(self):
        dates = pd.date_range(self.start, self.end, freq="W-WED")
        if len(dates) < 2 or dates[0] != pd.Timestamp(self.start) or dates[-1] != pd.Timestamp(self.end):
            raise ValueError("Use complete Wednesday boundaries")
        return dates

    @property
    def days(self):
        warmup = 7 if self.flat_first else 14
        return pd.date_range(self.closes[0] - pd.Timedelta(days=warmup),
                             self.closes[-1] - pd.Timedelta(days=8))


# The main replay keeps its original first cash week. External runs start with
# two full history weeks, with no positions or prices carried between feeds.
WINDOWS = {
    "reference": Window("coindesk", "2023-01-04", "2024-12-25", True),
    "earlier": Window("coindesk", "2022-02-09", "2022-12-28"),
    "tail": Window("coindesk", "2025-01-01", "2025-02-05"),
    "yahoo": Window("yahoo", "2025-01-15", "2025-06-04"),
    "katelabs": Window("katelabs", "2026-02-18", "2026-05-06"),
    "argus": Window("argus", "2026-05-13", "2026-07-08"),
    "challenge": Window("panic", "2025-06-04", "2025-12-03"),
}
# Diagnostic substitutions on identical prices. Kept separate from the five new periods.
SWITCHES = {
    f"{feed}_{key}": replace(WINDOWS[key], feed=feed)
    for key in ("reference", "earlier") for feed in ("yahoo", "dlt")
}
SWITCHES.update({f"panic_{key}": replace(WINDOWS[key], feed="panic")
                 for key in ("reference", "earlier", "yahoo")})
PERIODS = {**WINDOWS, **SWITCHES}
PANIC_ROOT = ("https://raw.githubusercontent.com/nirholas/cryptocurrency.cv/"
              "112fde377b628f88f6d20cacaf64fdbb50748c28/articles/")
MONTHS = {
    "2022-01.jsonl": "3eab39d7d84f5dd1e9593c3cbaa1adafaaad06b657f26c59310ec74efeffdfd2",
    "2022-02.jsonl": "4572918aa211a513a908074c43e8c0f37ddbe5538a9162d87734ed6491b6ff3d",
    "2022-03.jsonl": "c221c8d457311d32050bb3821d888c24a44aef801dd39ac95e667cca78ef5c7b",
    "2022-04.jsonl": "7c35c0866b3c9bb75c6304ea6f4b2eeebe4938fac88334439e060eb66906caef",
    "2022-05.jsonl": "cadffb4f5292a9f267381ec9142434bc992b029372f4f657c3ab3355d74cfb64",
    "2022-06.jsonl": "571e83322ed354d34b674e1c079551946eae0fbeab47b4053f978697a46b755e",
    "2022-07.jsonl": "88fadca9a925e722edab6fdfc7b2a32260a81971990991821b859e461f33e581",
    "2022-08.jsonl": "1808b76ef92e8bd94733f140ed97574741fcf6b54326c3ca0aa7705e34fa0b0e",
    "2022-09.jsonl": "3d7b48bea664a84fc2471e0480dde2cffb5899f93360f5376e59ea6575cea9a3",
    "2022-10.jsonl": "b0a6b7f7c0454b5de77ac5658cafcb307b2539b411a5b05bd9acb13c09a2dd89",
    "2022-11.jsonl": "7e767f2e2992c107a3eba9243f8c17f390d1e5ccf4400d7cba7c87700ad61b01",
    "2022-12.jsonl": "70b41e3280d2f2313da8129540dee0d25fa744a5c0a0ee5e58b7ce23f415e85c",
    "2023-01.jsonl": "7b59ea5735bb4909e02e11b7971279bf60849b5d828a82419e7e8653e142c594",
    "2023-02.jsonl": "bd9fb5a397c17ee3367e46626aabb300c56e7582b468975faf4d8200f8ce8da8",
    "2023-03.jsonl": "778465d775a2bd50a924f2823600f6fe7b6ed16cc49f1541ddca779975c0a67f",
    "2023-04.jsonl": "71a801d51b3f3e3a8d3496809ec58b3c69a7850c47281c5fc3e1a5e832f8fa16",
    "2023-05.jsonl": "abec7590fec53029f6712f50bbbfc6645dc6864c09a2f5a6a438fc3793462f4b",
    "2023-06.jsonl": "1ff2ed6499246c5dae6eb20a533706f44827aafea7595af5cb9dd1cecba6a3eb",
    "2023-07.jsonl": "e19a1c84c3be95716518d42e73334995e87d4bd0b3eb407922107d700cb25256",
    "2023-08.jsonl": "6ec5080d91ff19a81fb2a8ca22afd45e260cd326c14f86dee4454a6e03f8170d",
    "2023-09.jsonl": "39d07cdf9d17f24832725753382a1d07ac64d317f70b1444440ef68e71f12f69",
    "2023-10.jsonl": "7ccba74a8f8b2ce6533de37dda3f8c4157f40685bf23c61398ed373d219f04c0",
    "2023-11.jsonl": "420d2e55b04269efce6102b03a0ed7a655ede7926da80b5b177d66df0eb9df0b",
    "2023-12.jsonl": "13353800880f91cfd83e78865126fe13088e6454722757be13440ab92c050040",
    "2024-01.jsonl": "c528848c192d1da8537fe2424606bf081d6f3f4690cacbe11de4bc3e30032ffc",
    "2024-02.jsonl": "e6803aa26943ff12b00c6cba7ed9603d53c1deb3c0579561d1d8a3b7ba5f7559",
    "2024-03.jsonl": "86e849bcf6ffb775b6fd505885d43aa36f96220bf0d37306a0181d2ac410156e",
    "2024-04.jsonl": "a9d627657803411159e5082eec390d8a5acf4355e5b64cc5efb7f46cdbc26780",
    "2024-05.jsonl": "78de77266f039c14723acb56af803c6036ba99a254bdb7bb2cf2e0c665fe00a3",
    "2024-06.jsonl": "fab873e1b6359dbda0e690ccea8163e3cfa3f3fe94dc0459c5bbc61f2328788b",
    "2024-07.jsonl": "46a416fe0fa9731f4e8a287e8f3b49d784baa6585a7b69c258f2fdfca9017c0c",
    "2024-08.jsonl": "dbff9413503d428f528bf8afe9989eebd8ca57b1943a0725e7d58637b697c634",
    "2024-09.jsonl": "f12fe1ef0650b0abca731875221fcb530dc53559ca7cf6edb0d7edae4227ff7e",
    "2024-10.jsonl": "553b4d221270d4991f45ebfa2ed17f538efcff4a9d690bb4077c9be61db552eb",
    "2024-11.jsonl": "227e4f05eb23549f36afad811cffdde72fb339f5c1d2c4a4f132edce2ad8369d",
    "2024-12.jsonl": "7337a531c645cf16f0c4bc3e1e63c35b5c4a9cb327e2d01c41413753c0c2378c",
    "2025-01.jsonl": "76411b355fdaeac437c6ed228dd6059156d3f44baeae348a3382ee16fbb5d72d",
    "2025-02.jsonl": "2e5c854be12d5144b37f0c19dcce6ae1e94465d0f71213ad8795df5ebdb4e345",
    "2025-03.jsonl": "5f133d0454fe03e3fdef8dc9b2843a13ab3547411b5b8b040dfec6184497dbed",
    "2025-04.jsonl": "aff07d84f5ee49a6d14b08c8fe1dc90db195a7764d3fc02516435ef74b87d2c0",
    "2025-05.jsonl": "e3a65041d5225bd720805f3cc4cc27acd8eae57015da4508489fb6366c3a6b16",
    "2025-06.jsonl": "848b64e8d83c86422eefd2480c434240ef437d565775e90531ec8d31434a80b1",
    "2025-07.jsonl": "077d881fb3de3dc81b5334a0f7ba25e12fb467019ca7d595c58a1afc7464eb1c",
    "2025-08.jsonl": "308eb135600cc7e76f67f983e59773958f85ff6815cdaccfd33381ede55ba91c",
    "2025-09.jsonl": "dff7eba8ddcdb310eaa3f81e8bd5f67334ce6cb37efdf4a37da367f6fe635913",
    "2025-10.jsonl": "f3fb2e9b9f06340bafaf6c0d973ad68bcccbbf37855aede1430290e7f286beca",
    "2025-11.jsonl": "573e1eb3bd1cf6596d8ecf0b19befd16641896d952906f881f1955049393e197",
}
EXTRA = {
    "yahoo_titles.csv": Resource(
        f"{HUB}/datasets/cosu2/bitcoin_news/resolve/0a7856979aaf0fe27e8e2c8cfdc9a77528003299/"
        "BTC_match_title.csv", "1a44a24fcec107b2601ed226ca6053ed9e9ca8cba101418e24ba7e5c3457ff49"),
    "katelabs.parquet": Resource(
        f"{HUB}/datasets/katelabs/crypto-news-scored/resolve/f9a7c9c4a7f77f643f8b402d2b853d2bc2eff604/"
        "headlines_2026-02_2026-04.parquet",
        "d905eb7483e1f078936e1a23896021e624a842937f8558ead33b90df5382109f"),
    "argus.parquet": Resource(
        "https://www.kaggle.com/api/v1/datasets/download/kyrylokamennyk/argus-crypto-news-analysis/"
        "raw_news.parquet?datasetVersionNumber=60",
        "119fa50bc5cc90d25bf0e271473a7208c464ede61d7c6aec3362bbc0c56dd904"),
}
FILES = {"yahoo": "yahoo_titles.csv", "katelabs": "katelabs.parquet",
         "argus": "argus.parquet", "coindesk": "coindesk.csv", "dlt": "dlt.parquet"}
KEEP = ["id", "timestamp", "source", "btc_title", TUNED]


def clean_feed(frame, feed, *, deduplicate=True):
    if feed == "dlt":
        # Use only the underlying article URL and title. Avoid votes and direction labels.
        frame = frame.copy()
        frame["id"] = frame.url.str.extract(r"/news/(?:[^/]+/)?(\d+)/", expand=False)
        frame["source"] = frame.source_url.fillna("").map(
            lambda u: (urlsplit(u).hostname or "unknown").removeprefix("www.")
        )
        frame = frame.drop(columns="url")
    elif feed == "yahoo":
        frame = frame.assign(timestamp=pd.to_datetime(frame.time_unix, unit="s", utc=True), id=frame.url)
    elif feed == "katelabs":
        times = frame[["published_at", "ingested_at"]].apply(pd.to_datetime, utc=True)
        if times.isna().any().any():
            raise ValueError("Missing publication or ingestion time")
        frame = frame.rename(columns={"headline": "title"}).assign(timestamp=times.max(axis=1))
    elif feed == "argus":
        frame = frame.rename(columns={"published_at": "timestamp", "news_id": "id"})
    else:
        raise ValueError("Unrecognized external feed")
    # Stable within-feed identifiers. Never incorporate tags, vendor scores or price fields.
    frame = frame.rename(columns={"url": "source_url"})[["id", "timestamp", "source", "title", "source_url"]]
    frame["source"] = frame.source.fillna("").str.strip().replace("", "unattributed")
    return unique_news(frame) if deduplicate else frame


def panic_files(window):
    first = window.days[0].strftime("%Y-%m")
    last = window.days[-1].strftime("%Y-%m")
    return {m: h for m, h in MONTHS.items() if first <= m[:7] <= last}


def read_panic(cache, offline, window, *, deduplicate=True):
    """Use only the published historical CryptoPanic import, no vendor labels."""
    rows = []
    for file, sha in panic_files(window).items():
        path = ensure(cache, "panic/" + file, offline, asset=Resource(PANIC_ROOT + file, sha))
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                article = json.loads(line)
                if article["meta"]["import_source"] != "cryptopanic-dataset":
                    continue  # Skip Odaily records in the older archive.
                rows.append(dict(id=article["id"], timestamp=article["pub_date"],
                                 seen=article["first_seen"], source=article["source_key"],
                                 title=article["title"], source_url=article.get("link", "")))
    data = pd.DataFrame(rows)
    dates = data[["timestamp", "seen"]].apply(pd.to_datetime, utc=True)
    if dates.isna().any().any():
        raise ValueError("Missing CryptoPanic publication or first-seen time")
    data = data.assign(timestamp=dates.max(axis=1))
    return unique_news(data) if deduplicate else data


def read_feed(cache, feed, offline, window=None, *, deduplicate=True):
    if feed == "panic":
        return read_panic(cache, offline, window, deduplicate=deduplicate)
    name = FILES[feed]
    path = ensure(cache, name, offline, asset=EXTRA.get(name))
    if feed == "coindesk":
        raw = archive_rows(path, include_update=not deduplicate)
        return unique_news(raw) if deduplicate else raw
    if feed == "dlt":
        raw = pd.read_parquet(path, columns=["timestamp", "title", "source_url", "url"])
    elif feed == "yahoo":
        raw = pd.read_csv(path, usecols=["time_unix", "title", "source", "url"])
    else:
        columns = (["id", "published_at", "ingested_at", "source", "headline", "url"]
                   if feed == "katelabs" else ["news_id", "title", "url", "source", "published_at"])
        raw = pd.read_parquet(path, columns=columns)
    return clean_feed(raw, feed, deduplicate=deduplicate)


def window_rows(frame, window):
    start, end = window.days[[0, -1]].tz_localize("UTC")
    keep = frame.timestamp.ge(start) & frame.timestamp.lt(end + pd.Timedelta(days=1))
    return frame.loc[keep].reset_index(drop=True)


def scored_path(output, key):
    return output / "stability" / "inputs" / (key + ".parquet")


def identity(key, selection):
    period = PERIODS[key]
    if period.feed == "panic":
        # Hash the sorted manifest, while each monthly file is checked separately.
        archive = hashlib.sha256(json.dumps(panic_files(period), sort_keys=True).encode()).hexdigest()
    else:
        name = FILES[period.feed]
        archive = (ASSETS[name] if name in ASSETS else EXTRA[name]).sha256
    return dict(window=key, first=str(period.days[0].date()), last=str(period.days[-1].date()),
                archive=archive, selection=digest(selection))


def read_scores(output, key):
    selection = output / "trained/cryptolin/title/selection.json"
    tone_recipe(read_json(selection))
    info = identity(key, selection)
    if key == "reference":
        folder = output / "coindesk-tuned"
        meta = read_json(folder / "manifest.json")
        if (meta["selection"] != info["selection"] or meta["sha256"] != info["archive"]
                or meta["model"] != MODEL_REV or meta["revision"] != COINDESK_REV
                or meta["buffer_days"] != 1):
            raise ValueError("Wrong reference archive or model")
        table = pd.read_parquet(folder / "scores.parquet", columns=KEEP + TUNED_COLS)
        probs = table[TUNED_COLS].to_numpy(dtype=float)
        if (len(table) != meta["n"] or not np.isfinite(probs).all() or (probs < 0).any()
                or not np.allclose(probs.sum(axis=1), 1)
                or not np.allclose(probs[:, 2] - probs[:, 1], table[TUNED], atol=1e-9, rtol=0)):
            raise ValueError("Inconsistent reference probabilities")
        return window_rows(table[KEEP], WINDOWS[key])
    path = scored_path(output, key)
    manifest = read_json(path.with_suffix(".json"))
    if manifest != {**info, "scores": digest(path)}:
        raise ValueError(f"Changed scores, feed or model for {key}")
    table = pd.read_parquet(path, columns=KEEP)
    if len(window_rows(table, PERIODS[key])) != len(table):
        raise ValueError(f"Unexpected dates for {key}")
    return table


def score_feeds(cache, output, offline, device, batch_size, refresh, periods):
    selection = output / "trained/cryptolin/title/selection.json"
    tone_recipe(read_json(selection))
    prepare(cache, offline, source="cryptolin")
    for key in periods:
        period = PERIODS[key]
        path = scored_path(output, key)
        if path.exists() and path.with_suffix(".json").exists() and not refresh:
            print(f"{key}: verified {len(read_scores(output, key)):,} existing predictions")
            continue
        raw = window_rows(read_feed(cache, period.feed, offline, period), period)
        if raw.empty or raw.source.isna().any() or not raw.id.is_unique:
            raise ValueError(f"Invalid {key} window")
        print(f"{key}: {len(raw):,} articles / {raw.source.nunique()} sources / "
              f"{raw.timestamp.dt.normalize().nunique()} covered days", flush=True)
        table = score_later(raw, cache, selection, device, batch_size, refresh)
        if not np.isfinite(table[TUNED]).all() or not table[TUNED].between(-1, 1).all():
            raise ValueError("Invalid tuned scores")
        atomic_parquet(table[KEEP], path)
        save_json(path.with_suffix(".json"), {**identity(key, selection), "scores": digest(path)})
        print(f"Saved {key} scores without article text", flush=True)


if __name__ == "__main__":
    options = [key for key in WINDOWS if key != "reference"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("news_cache"))
    parser.add_argument("--output", type=Path, default=Path("news_output"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--periods", nargs="+", choices=options + list(SWITCHES), default=options)
    score_feeds(**vars(parser.parse_args()))
