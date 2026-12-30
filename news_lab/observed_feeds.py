"""Opt-in observation-time check. Cache filtered titles locally, never full GKG files."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import threading
from zipfile import ZipFile

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .data import BTC, clean_text, first_occurrences, ordered_news
from .resources import HUB, Resource, ensure
from .robust_feeds import Window, window_rows

LONG = Window("gdelt", "2026-07-22", "2026-12-23")
SHORT = Window("observed", "2026-11-25", "2026-12-23")
THEME = re.compile(r"\b(?:bitcoin|btc|xbt|crypto|cryptocurrenc(?:y|ies)|ethereum|eth|altcoins?|"
                   r"blockchain|stablecoins?|defi|web3|solana|xrp|dogecoin)\b", re.I)
GKG = "https://data.gdeltproject.org/gdeltv2/"
PAGE = re.compile(br"<PAGE_TITLE>(.*?)</PAGE_TITLE>")
PUBLIC = Path(__file__).resolve().parents[1] / "docs/observed"
COLUMNS = ["id", "timestamp", "source", "title", "source_url"]
LOCAL = threading.local()
DOYLE = f"{HUB}/datasets/takashi-doyle/crypto-market-news-ai-scored/resolve/"
TIGZIG = f"{HUB}/datasets/amarharolikar/financial-news-headlines-daily/resolve/"
FILES = {
    "oct": Resource(DOYLE + "7b60c53a9c70980d4622ad41c206c1544dd25bc3/crypto_macro_news_scored.parquet",
                    "8aae89111f1be283d57d12cc7701acd5cbc1598ca7d3ac52e6e2fdd18322ffc4"),
    "nov": Resource(DOYLE + "48a60fd3d4974ae4424d42a9b283b596e7ba0e77/crypto_macro_news_scored.parquet",
                    "3dc66a1b53e73b799a8a08486e3968faa00af14c0662f1e30ba2715225e95268"),
    "rss": Resource(TIGZIG + "a8f817a9e491b42aa4bee46a6828c4862881dde2/news_headlines.parquet",
                    "5911da591be9dfa78f185c47c0290206fe2888095ec954f88eafb0efbee21b3b"),
}


def schedule():
    return [d.strftime("%Y%m%d") + f"{h:02}0000" for d in LONG.days for h in range(0, 24, 4)]


def unpack(data, stamp):
    """Take monitored web articles only. Ignore vendor tone, descriptions and other metadata."""
    records = []
    n = titles = skipped = 0
    with ZipFile(BytesIO(data)) as z:
        if len(z.infolist()) != 1 or z.infolist()[0].file_size > 200_000_000:
            raise ValueError(f"Unexpected GKG file {stamp}")
        with z.open(z.infolist()[0]) as rows:
            for row in rows:
                n += 1
                fields = row.rstrip(b"\r\n").split(b"\t")
                if (len(fields) != 27 or fields[1] != stamp.encode() or fields[2] != b"1"
                        or not fields[0] or not fields[3]):
                    skipped += 1
                    continue
                title = PAGE.search(fields[-1])
                if not title:
                    continue
                titles += 1
                raw = title.group(1).decode("utf8", "replace")
                if THEME.search(clean_text(raw)):
                    records.append([fields[0].decode(), stamp, fields[3].decode("utf8", "replace"),
                                    raw, fields[4].decode("utf8", "replace")])
    if n and skipped == n:
        raise ValueError(f"Unexpected GKG fields for {stamp}")
    return n, titles, skipped, records


def signature(rows):
    return sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def fetch_batch(stamp):
    if not hasattr(LOCAL, "session"):
        retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
        LOCAL.session = requests.Session()
        LOCAL.session.mount("https://", HTTPAdapter(max_retries=retry))
    r = LOCAL.session.get(f"{GKG}{stamp}.gkg.csv.zip", timeout=(15, 45))
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.content


def batch(cache, stamp, offline, expected=None):
    path = cache / "observed" / "batches" / f"{stamp}.json"
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        meta, rows = saved["meta"], saved["rows"]
    else:
        if offline:
            raise FileNotFoundError(f"Missing batch {stamp}")
        data = fetch_batch(stamp)
        if data is None:
            if expected is not None and expected["status"] != "404":
                raise ValueError(f"Unavailable previously published file {stamp}")
            n, titles, skipped, rows, raw, size, status = 0, 0, 0, [], "", 0, 404
        else:
            n, titles, skipped, rows = unpack(data, stamp)
            raw, size, status = sha256(data).hexdigest(), len(data), 200
        meta = dict(stamp=stamp, status=status, size=size, scanned=n, titles=titles, skipped=skipped,
                    matches=len(rows), raw_sha256=raw, filtered_sha256=signature(rows))
    if (meta["stamp"] != stamp or signature(rows) != meta["filtered_sha256"]
            or len(rows) != meta["matches"] or any(row[1] != stamp for row in rows)):
        raise ValueError(f"Invalid saved records in batch {stamp}")
    if expected is not None and {k: str(v) for k, v in meta.items()} != expected:
        raise ValueError(f"Different GKG snapshot for {stamp}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as f:
            json.dump(dict(meta=meta, rows=rows), f, ensure_ascii=False)
        Path(f.name).replace(path)
    return meta, rows


def collect(cache, offline, target, *, manifest=PUBLIC, workers=2):
    keys = schedule()
    check = {}
    for path in sorted(manifest.glob("gkg_*.csv")):
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["stamp"] in check:
                    raise ValueError("Duplicate GKG manifest entry")
                check[row["stamp"]] = row
    if check and list(check) != keys:
        raise ValueError("Incomplete GKG manifest")
    if not check and manifest == PUBLIC:
        raise FileNotFoundError("GKG reference manifest missing")
    def load(stamp):
        return batch(cache, stamp, offline, check.get(stamp))
    info, articles = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for meta, items in pool.map(load, keys):
            info.append(meta)
            articles.extend(items)
            if len(info) % 40 == 0 or len(info) == len(keys):
                print(f"GKG {len(info)}/{len(keys)} batches, {len(articles):,} eligible rows", flush=True)
    table = pd.DataFrame(info)
    target.mkdir(parents=True, exist_ok=True)
    for month, rows in table.groupby(table.stamp.str[:6]):
        rows.to_csv(target / f"gkg_{month}.csv", index=False)
    raw = pd.DataFrame(articles, columns=COLUMNS)
    raw["timestamp"] = pd.to_datetime(raw.timestamp, format="%Y%m%d%H%M%S", utc=True)
    return raw


def read_observed(cache, offline, feed):
    def path(key):
        return ensure(cache, f"observed/{key}.parquet", offline, asset=FILES[key])
    if feed == "doyle":
        fields = ["record_id", "publisher", "first_seen_at", "published_at", "link", "title"]
        table = pd.concat([pd.read_parquet(path(k), columns=fields) for k in ("oct", "nov")],
                          ignore_index=True)
        table = table.rename(columns=dict(record_id="id", first_seen_at="seen", published_at="published",
                                          link="source_url"))
    elif feed == "tigzig":
        fields = ["id", "publisher", "first_seen_utc", "published_utc", "url", "title"]
        table = pd.read_parquet(path("rss"), columns=fields)
        table = table.rename(columns=dict(first_seen_utc="seen", published_utc="published",
                                          url="source_url"))
    else:
        raise ValueError("Unknown observation archive")
    dates = table[["published", "seen"]].apply(pd.to_datetime, utc=True, format="mixed")
    if dates.isna().any().any():
        raise ValueError("Both publisher and observation timestamps required")
    table = table.rename(columns={"publisher": "source"})
    table["timestamp"] = dates.max(axis=1)
    return table[COLUMNS]


def eligible(raw, period):
    """Apply one topic definition and time range before inside-source deduplication."""
    df = ordered_news(window_rows(raw, period))
    df = df[df.title.str.contains(THEME)].copy()
    df["source"] = df.source.str.strip()
    if df.source.isna().any() or df.source.eq("").any():
        raise ValueError("Missing archive source")
    df = df[first_occurrences(df, within=True)].copy()
    if not df.id.is_unique:
        raise ValueError("Conflicting IDs across publishers")
    df["btc_title"] = df.title.str.contains(BTC)
    return df.reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("news_cache"))
    parser.add_argument("--target", type=Path, default=Path("news_output/observed"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    sample = collect(args.cache, args.offline, args.target)
    for name in ("doyle", "tigzig"):
        print(f"{name}: {len(eligible(read_observed(args.cache, args.offline, name), SHORT))} headlines")
    print(f"GDELT: {len(eligible(sample, LONG))} headlines")
