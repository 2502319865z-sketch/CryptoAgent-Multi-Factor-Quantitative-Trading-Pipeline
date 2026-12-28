"""Run a fixed historical experiment with public candles and labelled test text."""
import argparse
import os
from pathlib import Path
import time

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import pandas as pd
import requests

SYMBOLS = "BTC ETH LTC BCH SOL LINK ADA AVAX DOGE DOT".split()
DAYS = pd.date_range("2024-01-01", "2024-10-01")


def download(cache, offline):
    cache.mkdir(exist_ok=True, parents=True)
    prices = []
    for symbol in SYMBOLS:
        path = cache / f"{symbol}.csv"
        if path.exists():
            df = pd.read_csv(path, parse_dates=["date"])
        else:
            if offline:
                raise FileNotFoundError(f"Missing {path}. Run demo.py online once.")
            url = f"https://api.exchange.coinbase.com/products/{symbol}-USD/candles"
            for attempt in range(3):
                try:
                    response = requests.get(url, params={
                        "granularity": 86400, "start": "2024-01-01", "end": "2024-10-01"
                    }, timeout=30)
                    response.raise_for_status()
                    break
                except requests.RequestException:
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
            df = pd.DataFrame(response.json(), columns=[
                "date", "low", "high", "open", "close", "btc_volume"
            ])
            df["date"] = pd.to_datetime(df.date, unit="s")
            df = df[df.date.isin(DAYS)].sort_values("date")
            df["symbol"] = symbol
            # Coinbase reports base units. Approximate dollar volume at the close.
            df["usd_volume"] = df.btc_volume * df.close
        if (not pd.DatetimeIndex(df.date).equals(DAYS) or not df.symbol.eq(symbol).all()
                or not np.isfinite(df[["close", "usd_volume"]]).all().all()
                or (df[["close", "usd_volume"]] <= 0).any().any()):
            raise ValueError(f"Invalid or incomplete {symbol} candles in {path}")
        if not path.exists():
            df.to_csv(path, index=False)
        prices.append(df)
    return pd.concat(prices).set_index(["symbol", "date"]).sort_index()


def sample_news():
    """Synthetic language fixtures only. Never report their performance."""
    phrases = [
        "excellent growth and strong gains", "heavy losses and terrible fraud",
        "good news and success", "bad crisis and panic", "great profit",
        "dangerous failure", "positive progress", "severe crash and fear"
    ]
    rng = np.random.default_rng(42)
    rows = []
    for day in pd.date_range(DAYS.min(), DAYS.max(), freq="W-MON"):
        for asset in ("BTC", "ETH"):
            rows.append((day, asset, rng.choice(phrases), asset))
    return pd.DataFrame(rows, columns=["date", "title", "body", "keywords"])


def run(prices):
    import crypto_pipeline as market
    from run_crypto_stage3 import main as portfolios
    from run_dynamic_model import main as dynamic
    import crypto_news_pipeline as news
    from run_sentiment_pipeline import main as sentiment
    from run_news_pipeline import main as diagnostics

    data = market.build_week_dirs("week5_crypto")
    prices.to_csv(data / "stage_1_crypto_data.csv")
    market.stage2_feature_engineering(prices, data_dir=data)
    portfolios()
    dynamic()

    print("SYNTHETIC news fixture: diagnostics are for pipeline testing only.")
    dirs = news.build_week_dirs()
    raw = sample_news()
    raw_path = dirs["data_dir"] / "stage_1_news_raw.csv"
    raw.to_csv(raw_path, index=False)
    cleaned = news.stage2_clean_text(raw, dirs["data_dir"])
    scored = news.stage3_sentiment(cleaned, dirs["data_dir"])
    news.stage4_plots(scored, dirs["fig_dir"])
    sentiment(prices.loc[["BTC"]], raw_path)
    diagnostics()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--prices-only", action="store_true")
    args = parser.parse_args()
    prices = download(Path("demo_cache/coinbase_2024"), args.offline)
    if not args.prices_only:
        output = Path("demo_output")
        output.mkdir(exist_ok=True)
        os.chdir(output)
        run(prices)
        print("Finished in demo_output. All news results use synthetic test text.")
