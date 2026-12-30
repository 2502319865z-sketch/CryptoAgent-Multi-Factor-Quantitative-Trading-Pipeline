"""Validate and cache complete Coinbase UTC closes for the source stability study."""
from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .resources import digest
from .robust_feeds import WINDOWS, Window

PRICE_WINDOWS = {**WINDOWS, "legacy": Window("coindesk", "2020-01-01", "2021-12-29")}

ENDPOINT = "https://api.exchange.coinbase.com/products/BTC-USD/candles"


def check_closes(close, days):
    if (not close.index.equals(days) or not np.isfinite(close).all()
            or (close <= 0).any() or close.index.has_duplicates):
        raise ValueError("Expected a positive close for every UTC day")
    return close


def unpack(rows, days):
    data = pd.DataFrame(rows, columns=["epoch", "low", "high", "open", "close", "volume"])
    index = pd.DatetimeIndex(pd.to_datetime(data.epoch, unit="s", utc=True)).tz_localize(None)
    close = pd.Series(data.close.to_numpy(dtype=float), index=index)
    return check_closes(close.loc[close.index.isin(days)].sort_index(), days)


def fetch(days):
    retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    parts = []
    with requests.Session() as client:
        client.mount("https://", HTTPAdapter(max_retries=retry))
        for start in range(0, len(days), 240):
            chunk = days[start:start+240]
            params = dict(granularity=86400, start=chunk[0].date().isoformat(),
                          end=(chunk[-1] + pd.Timedelta(days=1)).date().isoformat())
            response = client.get(ENDPOINT, params=params, timeout=(10, 35))
            response.raise_for_status()
            parts.append(unpack(response.json(), chunk))
    return check_closes(pd.concat(parts), days)


def read_prices(cache, key, offline=True, refresh=False):
    return window_prices(cache, PRICE_WINDOWS[key], offline=offline, refresh=refresh)


def window_prices(cache, window, *, offline=True, refresh=False):
    """Apply identical checks to optional replays outside the primary calendar."""
    if offline and refresh:
        raise ValueError("Cannot refresh prices offline")
    days = pd.date_range(window.start, window.end)
    path = cache / "stability" / f"BTC-USD_{window.start}_{window.end}.csv"
    if not path.exists() or refresh:
        if offline:
            raise FileNotFoundError(f"Missing {path}. Fetch the requested price window online once.")
        close = fetch(days)
        data = close.rename("close").to_csv(index_label="date", float_format="%.8f").encode()
        parsed = pd.read_csv(BytesIO(data), index_col=0, parse_dates=True).close
        np.testing.assert_allclose(parsed, close, rtol=0, atol=1e-9)
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Revised BTC candles for {path.name}. Inspect before replacing the cache.")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                tmp.write(data)
            Path(tmp.name).replace(path)
    daily = check_closes(pd.read_csv(path, index_col=0, parse_dates=True).close, days)
    return daily.loc[window.closes], digest(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("news_cache"))
    parser.add_argument("--periods", nargs="+", choices=list(PRICE_WINDOWS), default=list(PRICE_WINDOWS))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    for period in args.periods:
        closes, checksum = read_prices(args.cache, period, args.offline, args.refresh)
        print(f"{period}: {len(closes)} Wednesday closes / {checksum}")
