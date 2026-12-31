"""Standardize local historical news and make chronological, label-free dedup decisions."""
from html import unescape
import re
import unicodedata
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

# DLT encodes community direction. CryptoLin labels the tone of the headline.
TONE_CLASSES = ("neutral", "negative", "positive")
# IDs match the DLT dataset card, not the FinBERT logit order.
CLASSES = ("neutral", "bearish", "bullish")
CUTOFF = pd.Timestamp("2024-07-01", tz="UTC")
VALIDATION = pd.Timestamp("2024-01-01", tz="UTC")
HUMAN_VALIDATION = pd.Timestamp("2021-07-01", tz="UTC")
HUMAN_CUTOFF = pd.Timestamp("2021-10-01", tz="UTC")
BTC = re.compile(r"\b(?:bitcoin|btc|xbt)\b", re.I)
TAGS = re.compile(r"<(?:/?[a-zA-Z][\w-]*)(?:\s+[^>]*)?/?>")
NON_WORD = re.compile(r"[\W_]+", re.UNICODE)


def clean_text(value):
    value = unicodedata.normalize("NFKC", unescape(str(value)))
    return " ".join(TAGS.sub(" ", value).split())


def title_key(value):
    return NON_WORD.sub(" ", value.casefold()).strip()


def article_url(url):
    """Ignore homepages, fragments and tracking query strings. Retain article IDs."""
    parts = urlsplit(url)
    host = (parts.hostname or "").removeprefix("www.")
    path = parts.path.rstrip("/")
    if not host or not path:
        return ""
    return host + path


def ordered_news(frame):
    """Prepare stable, chronological keys for every deduplication policy."""
    df = frame.copy()
    df["timestamp"] = pd.to_datetime(df.timestamp, utc=True, errors="raise")
    if df.timestamp.isna().any() or df.id.isna().any():
        raise ValueError("Every article requires a publication timestamp and ID")
    df["title"] = df.title.fillna("").map(clean_text)
    df["title_key"] = df.title.map(title_key)
    df["article_key"] = df.source_url.fillna("").map(article_url)
    return df.sort_values(["timestamp", "id"], kind="stable").reset_index(drop=True)


def first_occurrences(df, *, within=False):
    """All earlier rows reserve their keys, including previously suppressed rows."""
    keys = ["source"] if within else []
    return ~(df.title_key.eq("") | df.duplicated(keys + ["title_key"])
             | df.duplicated(keys + ["id"])
             | (df.article_key.ne("") & df.duplicated(keys + ["article_key"])))


def unique_news(frame, *, within=False):
    """Apply the legacy global rule or isolate the duplicate keys of each publisher."""
    df = ordered_news(frame)
    if within:
        if "source" not in df or df.source.isna().any() or df.source.str.strip().eq("").any():
            raise ValueError("Publisher-local deduplication requires a nonempty source for every row")
        df["source"] = df.source.str.strip()
        if (df.groupby("id").source.nunique() > 1).any():
            raise ValueError("Each article ID must belong to one source. Namespace reused IDs first.")
    df = df.loc[first_occurrences(df, within=within)].copy().reset_index(drop=True)
    df["btc_title"] = df.title.str.contains(BTC)
    return df


def load_dlt(path):
    frame = pd.read_parquet(path, columns=[
        "timestamp", "title", "description", "url", "source_url", "vote_counts",
        "market_direction",
    ])
    frame["id"] = frame.url.str.extract(r"/news/(?:[^/]+/)?(\d+)/", expand=False)
    df = unique_news(frame)
    if not df.market_direction.isin(range(len(CLASSES))).all():
        raise ValueError("Unexpected DLT market_direction value")
    df["source"] = df.source_url.fillna("").map(
        lambda url: (urlsplit(url).hostname or "unknown").removeprefix("www.")
    )
    df["description"] = df.description.fillna("").map(clean_text)
    votes = pd.DataFrame(df.vote_counts.tolist(), index=df.index)
    df["direction_votes"] = votes.bullish + votes.bearish
    df["vote_margin"] = (votes.bullish - votes.bearish) / df.direction_votes.replace(0, np.nan)
    df["split"] = np.select(
        [df.timestamp < VALIDATION, df.timestamp < CUTOFF], ["train", "validation"], "test",
    )
    return df.drop(columns=["vote_counts"])


def load_cryptolin(path):
    """Use consensus human labels only. Never load bundled model scores or returns."""
    raters = [f"manual_labelling_{i}" for i in (1, 2, 3)]
    cols = ["id", "date", "news", "final_manual_labelling", *raters]
    frame = pd.read_csv(path, usecols=cols, dtype={"id": str})
    frame = frame.rename(columns={"news": "title", "date": "timestamp"})
    frame["source_url"] = ""
    df = unique_news(frame)
    for col in ["final_manual_labelling", *raters]:
        if not df[col].isin([-1, 0, 1]).all():
            raise ValueError(f"Unexpected CryptoLin value in {col}")
    df["unanimous"] = df[raters].nunique(axis=1).eq(1)
    df["target"] = df.final_manual_labelling.map({0: 0, -1: 1, 1: 2})
    df["split"] = np.select(
        [df.timestamp < HUMAN_VALIDATION, df.timestamp < HUMAN_CUTOFF],
        ["train", "validation"], "test",
    )
    return df.drop(columns=["final_manual_labelling", *raters])


def archive_rows(path, *, include_update=False):
    fields = ["id", "published_on", "title", "source", "url"]
    if include_update:
        fields.append("last_update")
    frame = pd.read_csv(path, usecols=fields, dtype={"id": str})
    return frame.rename(columns={"published_on": "timestamp", "url": "source_url"})


def load_archive(path):
    return unique_news(archive_rows(path))


def load_corpus(cache, source):
    if source == "cryptolin":
        return load_cryptolin(cache / "cryptolin.csv")
    if source == "dlt":
        df = load_dlt(cache / "dlt.parquet")
        return df.assign(target=df.market_direction)
    if source == "coindesk":
        return load_archive(cache / "coindesk.csv")
    raise ValueError(f"Unknown corpus: {source}")


def texts_for(df, view):
    """This is the entire text feature surface. Vote and metadata fields stay isolated."""
    if view == "title":
        return df.title.tolist()
    if view == "summary":
        return (df.title + ". " + df.description).str.strip().tolist()
    raise ValueError(f"Unknown input view: {view}")
