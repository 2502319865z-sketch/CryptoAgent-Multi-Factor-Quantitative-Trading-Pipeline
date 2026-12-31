# CryptoAgent: Multi-Factor Quantitative Trading Pipeline

An end-to-end research pipeline for building and evaluating cryptocurrency factor strategies. The project combines market data, cross-sectional factor construction, portfolio sorting, news sentiment analysis, sentiment/return diagnostics, and dynamic factor allocation.

> **Research use only.** This repository is an experimental analytics project, not financial advice or a production trading system. Backtested performance does not guarantee future results.

## Historical news benchmark

**On 943 held-out human-labeled crypto headlines, fine-tuned FinBERT reached
0.672 macro-F1.** Pretrained FinBERT scored 0.518, Custom VADER 0.430 and
VADER 0.424. A separate test on 2,945 reader-vote labels gave a smaller
advantage over TF-IDF. The code also scored 226,751 historical headlines and
replayed the original BTC sentiment rule over 103 weeks.

- [Adding article descriptions](docs/news_benchmark.md#does-the-description-help)
  raised matched FinBERT macro-F1 from 0.4872 to 0.4984 on the reader-vote
  task. The paired 95% interval for the difference includes zero.
- [BTC replay](docs/news_benchmark.md#results-after-costs) used an earlier
  model trained on human tone. Cumulative simulated returns after costs
  were +246.64% using all headlines and +77.42% using BTC mentions, versus
  +488.64% for buying and holding BTC. The tuned and pretrained models
  took different positions in only four and six weeks respectively.

[Results and limitations](docs/news_benchmark.md) · [Protocol](docs/news_protocol.md) · [Machine-readable scores](docs/benchmark/holdout.csv)

For an offline, bilingual comparison, run `python -m news_lab.dashboard`
from the repository root and open `news_output/comparison.html`. It uses only
Python's standard library and the committed aggregate CSVs. Select the target,
model and reference to inspect class errors and paired differences. Switch
between news filters to inspect the weekly BTC paths and disagreements.

Use Python 3.13 in a virtual environment. The first command below installs
the optional research dependencies. The second runs a short, real-data
comparison with pretrained FinBERT and both original VADER dictionaries.
No API key or training is required. The final command runs the larger archive
and BTC replay. Add `--offline` after the first successful run.

```bash
python -m pip install -r requirements-news.txt
python -m news_lab.benchmark
python -m news_lab.archive --market
```

On the tested macOS setup, a fresh Python 3.13 environment needed the system
CA bundle for pip. If the install fails with `CERTIFICATE_VERIFY_FAILED` and
`/etc/ssl/cert.pem` is your trusted bundle, use
`python -m pip install --cert /etc/ssl/cert.pem -r requirements-news.txt`.
For other environments use the trusted bundle for that system.

See [training and evaluation commands](docs/news_benchmark.md#run-from-the-repository-root)
to reproduce the supervised results. The research datasets and weights have
[usage conditions](docs/news_benchmark.md#sources-and-use). Keep downloaded
articles and weights local.

## What happens when a news source disappears?

On 170,224 headlines from 66 publishers, removing one publisher could move
the original BTC target by **50 percentage points**. Comparing each publisher
with its own previous week, capping its vote and deduplicating within each
publisher reduced the largest observed shift to **4.95 points**. Both rules
used the same 50% BTC base and a news adjustment of up to 25 points.

| 103 weeks, Jan 2023 to Dec 2024 | Original | Capped |
| --- | ---: | ---: |
| Worst relative change in ending wealth after one removal | 14.78% | 4.10% |
| Cumulative return after simulated fees | +259.57% | +217.95% |
| Maximum drawdown at weekly closes | −15.78% | −13.40% |
| Annualized volatility | 32.16% | 28.54% |

The gap fell in 11 of 14 historical comparisons, or 8 after matching the
average news position. In a separate 22-week GDELT sample it fell from
4.80% to 0.45%, while net return weakened from −13.31% to −14.30%.
The 5-point limit applies to one publisher's effect on a weekly target.
It cannot guarantee steadier profits or protect against a complete feed swap.
A [one-day delay](docs/source_stability.md#what-if-news-arrives-one-day-late)
can even reverse a publisher's vote. Across 12,865 simulated delays, assigning
recovered stories to their original dates reduced the number of capped
position changes over five points from 1,092 to 303. The original trading
demo remains unchanged.

**Try it offline** with Python 3.13 and the committed results. Open
`news_output/stability.html` and choose **Simulate outages** to remove
multiple sources. The initial report preserves the earlier frozen sample.
The simulator uses publisher-local deduplication for raw feed outages.

```bash
python -S -m news_lab.stability_report
python -S -m news_lab.outage_lab --remove bitcoin.com coinpedia cryptopotato
```

[Results and reproduction guide](docs/source_stability.md) · [Study plan](docs/source_stability_protocol.md) · [Source-level tests](docs/stability/dedup.csv) · [Later check](docs/observed/replay.csv)

## Live demo

**[Open the CryptoAgent web application](https://ao1rmhklbtp7.trickle.host)**

[View the standalone live-demo link page](CryptoAgent_Live_Demo_Link.pdf)

The web interface was designed and built by Kengtao Wu. The deployment was verified as reachable on September 10, 2026.

## What the project does

- Downloads daily OHLCV data for top cryptocurrencies from the CoinDesk Data API.
- Engineers volume-shock, momentum, volatility, short-term reversal, and weekly return features.
- Builds equal-weighted and dollar-volume-weighted long, short, and long-short factor portfolios with pandas.
- Collects CoinDesk news and scores it with VADER sentiment analysis.
- Extends VADER with a crypto-specific custom lexicon.
- Compares VADER and FinBERT on identical historical headlines, then fine-tunes separate models for human tone and community direction.
- Creates overall and coin-level sentiment time series, BTC sentiment strategies, and diagnostic plots.
- Tests lead/lag relationships between sentiment changes and BTC returns with cross-correlation and Granger tests.
- Dynamically combines factor portfolios using rolling risk-adjusted scores, softmax weights, concentration limits, turnover controls, and transaction costs.

## Pipeline overview

```text
CoinDesk market data
        |
        v
Stage 1: daily OHLCV
        |
        v
Stage 2: weekly factor features
        |
        v
Stage 3: long / short / long-short portfolios
        |
        v
Dynamic factor allocation and performance reports

CoinDesk news
        |
        v
Text cleaning + crypto tagging + custom VADER
        |
        v
Sentiment indices + BTC sentiment strategies
        |
        v
Cross-correlation and Granger diagnostics
```

The original market-factor and CoinDesk news drivers are separate workflows.
The historical archive command reuses the extended demo's BTC candle cache and
the original strategy and diagnostics functions. The synthetic smoke test
below remains available for checking the original drivers.

## Repository structure

| File | Purpose |
| --- | --- |
| `crypto_pipeline.py` | Market-data Stage 1 (OHLCV download) and Stage 2 (factor engineering). |
| `run_crypto_pipeline.py` | Editable driver for market-data Stages 1–2. |
| `crypto_pipeline_stage3.py` | Cross-sectional portfolio sorting, factor return panels, performance charts, and transaction-cost analysis. |
| `run_crypto_stage3.py` | Driver for Stage 3 using a configured Stage 2 CSV path. |
| `dynamic_model.py` | Dynamic factor weighting, turnover/cost adjustment, benchmarks, plots, and performance summary. |
| `run_dynamic_model.py` | Editable driver for the dynamic model. |
| `crypto_news_pipeline.py` | Standalone four-stage news download, text cleaning, basic VADER scoring, and plots. |
| `run_crypto_news_pipeline.py` | Driver for the standalone news pipeline. |
| `sentiment_pipeline.py` | Extended crypto sentiment pipeline with tagging, custom VADER, filters, time series, and BTC strategies. |
| `run_sentiment_pipeline.py` | Driver for the extended sentiment workflow. |
| `vader_custom_lexicon.py` | Crypto-specific words and sentiment weights added to VADER. |
| `get_daily_ohlcv2.py` | Retrying OHLCV downloader used by the sentiment/BTC workflow. |
| `news_pipeline.py` | Sentiment/return merge, differencing, cross-correlation, lag correlation, and Granger tests. |
| `run_news_pipeline.py` | Driver for sentiment-versus-return diagnostics. |
| `news_lab/` | Historical datasets, VADER and FinBERT scoring, model selection, holdout evaluation and BTC replay. |
| `docs/benchmark/` | Aggregate results only, including class counts, paired intervals, validation seeds and archive coverage. |

## Research reports

- [Part A: Data Design and Analysis](CryptoAgent_Part_A_Data_Design_and_Analysis.pdf) - Kengtao Wu, July 24, 2025
- [Part B: Model Design and Implementation](CryptoAgent_Part_B_Model_Design_and_Implementation.pdf) - Kengtao Wu, August 6, 2025

These reports document the design rationale behind CryptoAgent. They are not required to run the Python pipeline.

## Run the demo

Use Python 3.13 (tested on macOS). Run from the repository root.
On Windows PowerShell activate with `.venv\Scripts\Activate.ps1`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet punkt_tab vader_lexicon
python -m pytest -q
python demo.py
```

The first run fetches 275 daily Coinbase Exchange candles per asset from
2024-01-01 through 2024-10-01 UTC for BTC, ETH, LTC, BCH, SOL, LINK, ADA,
AVAX, DOGE and DOT against USD. Dollar volume approximates base volume times
closing price. Use `python demo.py --offline` after the first run.
Keep `demo_cache/` and downloaded NLTK data. Use `--prices-only` for cache setup.

Find the 24 weekly factor returns under `demo_output/week5_crypto/stage3_output/clean_data/`.
The adjacent `dynamic_model_output/` includes 12 weeks of weights and returns after
warm-up. The 52-week rolling chart requires more history.

**The 78 demo news examples are synthetic.** Files under `demo_output/news_results/`,
`demo_output/results/` and `demo_output/causality/` test the NLP and diagnostics
code only. Exclude them from empirical results. The web prototype is separate.

## Extended historical replay

Run `python demo.py --extended` for the same ten assets over 2023–2025.
After caching, rerun with `python demo.py --extended --offline`.
This market-only workflow writes to `demo_output_extended/`. In the verified
run, 10,960 daily candles yielded 130 evaluation weeks (2023-07-12 through
2025-12-31) after feature and allocation warm-up.

For each Wednesday return, the dynamic allocation and single-factor comparator
use data through the preceding Wednesday. The comparator holds the factor
with the highest arithmetic mean over the previous 12 weeks. Its gross return
column is now `RollingLeader_Gross`, replacing `BestSingleFactor_InSample`.
Inspect `selected_factor.csv` for the weekly choice and `turnover_costs.csv`
for the dynamic allocation's weight changes and costs, in decimal units.
Only Dynamic_Net includes this allocation fee. All comparison series are gross.
The historical replay uses a fixed asset list and is not an independent holdout.

## Optional CoinDesk runs

Set `COINDESK_API_KEY` in your environment for authenticated downloads.
Check your plan's coverage and quotas. Keep all market stages in the same week folder.

### Download prices and build factors

```bash
python run_crypto_pipeline.py
```

Default outputs:

```text
week5_crypto/results/clean_data/
├── stage_1_crypto_data.csv
└── stage_2_crypto_data.csv
```

Stage 2 converts daily observations to Wednesday-ending weekly observations (`W-WED`) and creates:

- log returns and weekly returns;
- volume shocks over 7, 14, 21, 28, and 42 days;
- momentum over 14, 21, 28, 42, and 90 days;
- annualized volatility over the same momentum windows;
- daily and weekly short-term reversal proxies.

Stablecoins, wrapped tokens, symbols containing `USD`, and observations resembling delisting events are filtered from the weekly panel.

### 3. Form factor portfolios

Confirm that `CSV_PATH` in `run_crypto_stage3.py` points to the Stage 2 file, then run:

```bash
python run_crypto_stage3.py
```

For each available predictor, Stage 3 uses pandas to form five portfolios by default and exports equal-weighted (`EW_`) and dollar-volume-weighted (`VW_`) long, short, and long-short returns.

Default outputs:

```text
week5_crypto/stage3_output/
├── clean_data/
│   ├── ls_returns.csv
│   ├── long_returns.csv
│   ├── short_returns.csv
│   └── ls_returns_net.csv
└── figures/
    ├── cumret_top5.png
    ├── mean_bars.png
    ├── vol_bars.png
    ├── sharpe_bars.png
    ├── cumret_cost_impact.png
    ├── sharpe_cost_impact.png
    └── additional factor dashboards
```

The built-in transaction-cost analysis assumes weekly rebalancing and subtracts a fixed two-sided cost from long-short returns.

### 4. Run dynamic factor allocation

Stage 3 exports `btc_returns_full.csv` from BTC closes. Review `MODEL_CONFIG`, `BASE_RESULTS_DIR`, `BTC_RETURNS_PATH`, and `OUTPUT_DIR` in `run_dynamic_model.py`, then run:

```bash
python run_dynamic_model.py
```

The model:

1. selects either `EW_` or `VW_` factor return series;
2. computes a rolling mean-to-volatility score;
3. maps scores to non-negative weights with a row-wise softmax;
4. applies a maximum weight and a maximum period-to-period weight change;
5. shifts weights by one period to reduce look-ahead in realized returns;
6. subtracts turnover-based transaction costs; and
7. compares the result with an equal-weight baseline, a rolling single-factor leader, and BTC.

Outputs are written under `week5_crypto/stage3_output/dynamic_model_output/`:

- `factor_weights.csv`
- `dynamic_strategy_returns.csv`
- `table_performance_summary.csv`
- `plot_cumulative_returns.png`
- `plot_weight_heatmap.png`
- `plot_turnover_costs.png`

## Quick start: news-sentiment workflow

There are two related news workflows.

### Basic four-stage workflow

Choose several months with BTC coverage for diagnostics. Edit the dates in `run_crypto_news_pipeline.py`, then run:

```bash
python run_crypto_news_pipeline.py
```

This workflow downloads CoinDesk articles, cleans and lemmatizes article bodies, counts common words, applies standard VADER, and produces word clouds, a confusion matrix, a classification report, and a compound-score histogram.

Default output directories:

```text
news_results/
├── news_clean_data/
└── news_figures/
```

### Extended crypto-specific sentiment workflow

The extended workflow first checks `news_results/news_clean_data/stage_1_news_raw.csv`, then looks for `stage_1_news_raw.csv` either in the repository root or in `results/news_clean_data/`.

Review the settings at the top of `run_sentiment_pipeline.py`, then run:

```bash
python run_sentiment_pipeline.py
```

The workflow combines article titles and bodies, removes a conservative set of neutral words, counts words, tags articles by dominant crypto keyword, and applies VADER with `vader_custom_lexicon.py`. It then:

- removes weak sentiment observations using `|compound| >= THR`;
- removes articles below a daily word-count percentile;
- rescales compound sentiment from `[-1, 1]` to `[0, 100]`;
- computes length-weighted daily and weekly sentiment indices;
- creates overall and per-asset sentiment plots;
- compares predicted sentiment with the API-provided positive label; and
- constructs BTC sentiment-conditioned strategies.

The default crypto tags are BTC, ETH, XRP, USDT, BNB, SOL, USDC, ADA, DOGE, TON, Meme, and Mixed.

Main outputs under `results/` include:

```text
results/
├── news_clean_data/
│   ├── clean_news_timeseries.csv
│   ├── compound_timeseries_daily.csv
│   ├── compound_timeseries_W-WED.csv
│   └── btc_sentiment_strategies_W-WED.csv
└── news_figures/
    ├── confusion_matrix.png
    ├── classification_report.txt
    ├── cumulative-return and Sharpe plots
    └── sentiment histograms, time series, heatmaps, and gauges
```

### Sentiment/return diagnostics

After the extended workflow has produced the two weekly input files, run:

```bash
python run_news_pipeline.py
```

This creates cross-correlation, lag-correlation, dual-axis, and bidirectional Granger-test charts under `causality/`.

Granger-test significance means that lagged values improve prediction within the fitted model. It does **not** establish economic or causal truth.

## Command-line entry points

Some core modules can also be called directly:

```bash
python crypto_pipeline.py --pages 1 --top_limit 50 --history_limit 2000 --week week5_crypto

python crypto_news_pipeline.py \
  --start_dt 2025-01-01 \
  --end_dt 2025-01-10 \
  --base_dir .

python crypto_pipeline_stage3.py \
  week5_crypto/results/clean_data/stage_2_crypto_data.csv \
  --week week5_crypto \
  --hp 1 \
  --nportf 5
```

## Research assumptions

- Stage 3 replaces PyBondLab with pandas weekly high-minus-low sorts. Ties break by symbol. Short leg returns are reported before negation. Holdings use the previous Wednesday's signal and volume. Longer holding periods average overlapping vintages. Results can differ from the old library.
- Dynamic weights use 12 completed weeks, temperature 1, a 25% cap and a 10 percentage-point step limit. Each dollar of absolute factor-weight change costs 5 bps including allocation from cash. This excludes coin turnover within factors, borrowing, slippage and market impact.
- Top five charts use full-sample rankings. Fixed or current universes introduce selection bias. Short samples cannot establish long-run performance.
- BTC sentiment positions follow a contrarian rule with one week of lag. Flat or missing changes give zero exposure. Granger summaries use the smallest p-value across lags without a multiple-testing adjustment.

## License

No license file is currently included. Unless a license is added, reuse and redistribution rights are not explicitly granted.
