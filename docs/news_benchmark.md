# Historical crypto news benchmark

**Fine-tuning helped most when the question was how a headline reads to people.** On 943 later headlines with human consensus labels, the selected FinBERT ensemble scored 0.6720 macro-F1, versus 0.4299 for the original custom dictionary. The corresponding task on reader votes was harder. The evidence for choosing a transformer over a simpler supervised model was much weaker there.

This report covers a research run on December 29, 2026. [Experiment plan](news_protocol.md) · [Test scores](benchmark/holdout.csv) · [Paired comparisons](benchmark/paired_f1.csv) · [Training replicates](benchmark/validation_seeds.csv)

## What the models were asked to predict

| Corpus | Training | Validation | Time-based test | Label source |
| --- | ---: | ---: | ---: | --- |
| CryptoLin | 1,118 | 621 | 943 · Oct 1, 2021 to Jan 25, 2022 | Human consensus on neutral, negative or positive tone |
| DLT-Sentiment-News | 18,368 | 1,720 | 2,945 · Jul 1, 2024 to May 23, 2025 | Published neutral, bearish or bullish community direction |
| CoinDesk Data archive | – | – | 226,751 scored headlines, Oct 29, 2019 to Feb 1, 2025 | Unlabeled feed used for historical replay |

The time windows and labels differ. Do not average the two tasks. No cross-corpus fitting took place. There are 147 normalized headlines shared by CryptoLin and DLT. The feed is a separate coverage check and may contain some of the same stories.

**Main test results.** Every method saw the same cleaned, unfiltered English headlines within a task. Macro-F1 weights each of the three classes equally. Accuracy is the fraction of correct decisions.

| Model | Human F1 | Human accuracy | Community F1 | Community accuracy |
| --- | ---: | ---: | ---: | ---: |
| Training majority | 0.2147 | 47.5% | 0.1922 | 40.5% |
| VADER | 0.4244 | 42.2% | 0.3672 | 39.0% |
| Custom VADER | 0.4299 | 42.6% | 0.3515 | 36.1% |
| Custom with phrase matching | 0.4358 | 43.2% | 0.3502 | 36.0% |
| FinBERT, pretrained | 0.5178 | 52.6% | 0.3637 | 38.3% |
| TF-IDF + logistic regression | 0.5884 | 62.5% | 0.4743 | 47.9% |
| Logistic regression on model scores | 0.6128 | 61.9% | 0.4158 | 41.5% |
| **FinBERT, fine-tuned** | **0.6720** | **68.7%** | **0.4911** | **49.9%** |

The first four sentiment scorers use fixed rules or fixed weights. The last three rows use training labels and validation-based model selection. The comparison between pretrained and fine-tuned FinBERT measures the benefit of task-specific fitting and averaging three runs together. It does not isolate either effect on its own.

### How much of the difference is reliable?

Paired 95% percentile intervals come from 5,000 resamples of the same calendar weeks for all models. The human holdout contains 18 observed weeks and the community holdout 47. The intervals describe test-period sampling uncertainty, with no correction for multiple comparisons. They do not cover all sources of training or regime risk.

| Change in macro-F1 | Human consensus | Community direction |
| --- | --- | --- |
| Custom VADER minus VADER | +0.0055 [−0.0041, +0.0147] | −0.0157 [−0.0252, −0.0063] |
| Pretrained FinBERT minus VADER | +0.0934 [+0.0439, +0.1378] | −0.0035 [−0.0234, +0.0160] |
| Tuned FinBERT minus Custom VADER | +0.2421 [+0.1993, +0.2843] | +0.1397 [+0.1154, +0.1627] |
| Tuned FinBERT minus pretrained | +0.1542 [+0.1114, +0.1953] | +0.1274 [+0.1036, +0.1487] |
| Tuned FinBERT minus TF-IDF | +0.0836 [+0.0450, +0.1225] | +0.0169 [+0.0001, +0.0342] |

The original dictionary has 290 entries including 197 underscore phrases. Matching spaces and hyphens explicitly changed 7,719 compound scores and 3,135 class decisions across the full archive. Its small and inconsistent test gains do not support replacing the original dictionary by default.

The [dictionary audit](benchmark/lexicon_audit.csv) examines tokens as seen by NLTK. Only 37 of 943 human-test headlines matched an original custom entry. Custom VADER changed 23 classifications, correcting 12 and introducing 8 errors. The remaining 3 changes were between two incorrect classes. On DLT, 497 of 2,945 headlines matched a term. Among 57 headlines where `upgrade` was the sole matching custom entry, the dictionary corrected 3 decisions and introduced 29 errors against the vote labels. These are descriptive findings from the held-out data. The dictionary was left unchanged.

### What still goes wrong

- **Neutral news.** Tuned FinBERT classified 366 of 448 positive human examples correctly. It also mapped 139 of 363 neutral headlines to positive. The model's predicted positive share exceeds the human positive share. [Confusion counts](benchmark/confusion.csv)
- **Confidence.** On human tone the tuned model averaged 76.4% maximum probability and achieved 68.7% accuracy. On community direction the gap was 59.0% versus 49.9%. Treat these numbers as model outputs. They are unsuitable as direct probabilities of price movements. [Calibration](benchmark/calibration.csv)
- **Time and target sensitivity.** Community macro-F1 fell from 0.559 in Q4 2024 to 0.423 in Q1 2025. On 2,606 items with at least three directional votes, changing the target to a symmetric vote margin moved agreement from 0.499 to 0.537. This changes the question. It is excluded from the main result.
- **Duplicates.** Deduplication removed one CryptoLin record and 268 DLT records. Excluding high token-overlap headlines from later periods removed zero and one more respectively. This simple check cannot rule out different accounts of the same event or pretraining overlap. [Diagnostic slices](benchmark/slices.csv)

## From the original pipeline to a fair comparison

The original basic script lemmatizes article bodies and uses a binary positive cutoff above +0.05. The extended script removes selected stop words from headline plus body, updates NLTK VADER with the repository dictionary, drops weak scores and removes short texts within each day. In December 2024 these filters retained 5,633 of 7,697 unique articles (73.2%). Of the retained articles, 89.2% received a positive label. [Legacy coverage audit](benchmark/legacy_coverage.csv)

The matched benchmark preserves the original VADER implementations and dictionary while standardizing input and output. Each classifier sees every retained headline. VADER maps scores at or below −0.05 to negative and at or above +0.05 to positive. FinBERT uses the highest probability after mapping class names from its configuration. The feed index uses the continuous difference between positive and negative probabilities. DLT maps negative and positive to bearish and bullish as an explicit proxy.

### Model selection

We controlled the training data, used separate validation windows and kept the test labels out of fitting. The two selected recipes below average probabilities from seeds 17, 42 and 97. Each seed retains its strongest checkpoint by validation macro-F1 over at most four epochs. The implementation trains the pooler, classification head and final encoder blocks with AdamW, gradient clipping, a linear learning-rate schedule, 10% warm-up and batches of 32. The initial label weights are proportional to inverse square root of class counts for both selected headline models.

| Target | Trainable blocks | Peak learning rate | Validation F1 | Test F1 |
| --- | ---: | ---: | ---: | ---: |
| Human tone | Last 8 | 1e-5 | 0.6887 | 0.6720 |
| Community direction | Last 2 | 2e-5 | 0.5560 | 0.4911 |

The three-seed community ensembles differed by less than 0.001 validation F1. The small validation gap does not establish the two-block choice as universally optimal. The supervised text control used word and character TF-IDF, balanced logistic regression and C = 0.25 for each target. VADER cutoffs were fitted on the earlier training period only.

## Historical feed and BTC replay

The archive yielded 226,751 deduplicated records from 79 source identifiers. The 2023–2024 overlap includes 170,532 headlines, with 96,427 mentioning Bitcoin, BTC or XBT, and at least one such headline on each of 731 days. These counts describe the archived feed, which varies substantially in volume and source mix. [Coverage by year](benchmark/distributions.csv) · [Disagreements](benchmark/agreement.csv)

The original contrarian strategy uses the negative sign of the weekly index change. Average articles per UTC day and then days per week. A Wednesday decision only sees news through Tuesday, and positions apply to the next weekly BTC close-to-close return. The same decision timeline applies to each model. Empty days give missing weekly indices, and an unavailable change implies zero exposure. Turnover charges include entry, flips and final liquidation at an illustrative ten basis points per unit. Borrow costs, funding, slippage beyond the assumption, and execution constraints are omitted.

Over 103 Wednesday returns, 102 with active signals, the raw BTC-headline strategy had net cumulative returns of 51.9% for VADER, 65.4% for Custom VADER and 23.5% for pretrained FinBERT. The BTC price series rose 489.8% across the same 103 returns before costs. All three lagged correlations were weak. Rankings change for the all-news index. These are exploratory simulations over a particular historical period. No rule was tuned against returns. [Full market replay](benchmark/market_replay.csv)

## Run from the repository root

**For a presentation without downloads**, use `python -m news_lab.dashboard`
and open `news_output/comparison.html`. This interactive English and Chinese
report uses only the included aggregates and Python's standard library.
It does not run inference. Use `--folder news_output/report` to show your own
results after running the full benchmark and report commands.

Use Python 3.13 and a virtual environment. The historical workflows use public research downloads and require no CoinDesk API key. Allow disk space for a roughly 438 MB base model, datasets and local checkpoints. The full sweep can take hours depending on the device. The quick baseline uses no training.

```bash
python -m pip install -r requirements-news.txt
python -m news_lab.benchmark --source both
python -m news_lab.archive --market
python -m pytest -q
```

To reproduce the headline selection and test, run the stages in order. The pilot explains how the shortlist was developed. The replicate phase alone trains all required shortlist checkpoints.

```bash
python -m news_lab.sweep --phase pilot
python -m news_lab.sweep --phase replicate
python -m news_lab.benchmark --source both --stage select --with-training
python -m news_lab.benchmark --source both --stage test --with-training
python -m news_lab.lexicon_audit
python -m news_lab.report --plot news_output/comparison.png
```

The fitted scores and comparison tables live under `news_output/trained/{source}/title/`. The baseline-only command uses a separate `news_output/baseline/` tree. Replace the last two benchmark commands with the same commands without `--with-training` for supervised controls without neural fine-tuning. Run `python -m news_lab.archive --input path/to/stage_1_news_raw.csv` for your own headlines, with a title column and date or timestamp. Local input predictions are kept separate by file hash.

### Score later headlines using the selected tone model

After the CryptoLin replicate and selection stages, run the following commands
to add the three-seed ensemble to the four fixed scorers.

```bash
python -m news_lab.archive --input path/to/stage_1_news_raw.csv --tuned
python -m news_lab.archive --market --tuned
```

The first command accepts dates from January 26, 2022 onward, after the last
CryptoLin example. The second covers 2023–2024 plus four calendar days
for the first Wednesday's warm-up. It places separate results in
`news_output/coindesk-tuned/`. The original full archive remains unchanged.
The scored Parquet file contains IDs, timestamps, scores and class codes.
Class 0 is neutral, 1 negative and 2 positive. Tuned probabilities use
`tuned_p_neutral`, `tuned_p_negative` and `tuned_p_positive`. For compatibility
the original output uses `p_neutral`, `p_bearish` and `p_bullish` to store the
pretrained model's three tone probabilities in that order.
The direction model was trained on later observations and is deliberately
excluded from this historical trading exercise.

For the optional original-workflow audit, also install the original NLTK resources and run the archive command first.

```bash
python -m nltk.downloader stopwords wordnet punkt_tab vader_lexicon
python -m news_lab.legacy --offline
```

### Optional description experiment

Run the title stages first. This exploratory check adds the description
to the DLT headline and trains an independent four-block ensemble. The
context comparison also evaluates the matching four-block headline recipe.
These runs never change the two-block model selected for the main test.

```bash
python -m news_lab.sweep --phase summary --source dlt
python -m news_lab.benchmark --source dlt --view summary --stage select --with-training
python -m news_lab.benchmark --source dlt --view summary --stage test --with-training
python -m news_lab.context_check
python -m news_lab.report --include-summary
```

Use `--offline` on data and training commands after populating the relevant caches. Select `--device cpu`, `mps` or `cuda` if auto-detection is unsuitable. Leave `news_cache/`, `news_output/` and `demo_cache/` local. A missing checkpoint must be regenerated from the same recipe. Predictions can vary across hardware, library builds and training runs. The published results used Apple MPS.

## Sources and use

- [CryptoLin, official research repository](https://github.com/manoelgadi/CryptoLin) and [publication](https://doi.org/10.1007/s10579-024-09743-x). Only consensus labels and headline text are used for the main benchmark. The supplied model scores, abnormal returns and text spans are excluded.
- [DLT-Sentiment-News by Hernandez Cruz et al.](https://huggingface.co/datasets/ExponentialScience/DLT-Sentiment-News) and [methodology, section 4.2](https://arxiv.org/abs/2602.22045). The published labels use reader votes and percentile rules, with engagement and selection biases. CC BY-NC 4.0.
- CoinDesk Data via the CryptoCompare API, archived by [M. Fakhari, CoinDesk Cryptocurrency News Dataset](https://huggingface.co/datasets/maryamfakhari/crypto-news-coindesk-2020-2025). The publisher requests academic and research use and attribution to both parties. CC BY-NC 4.0.
- [ProsusAI FinBERT](https://huggingface.co/ProsusAI/finbert/blob/main/README.md), copyright MIH AI B.V. The model card specifies CC BY-NC-SA 4.0 for weights. This project uses local research checkpoints only. Review original terms before any redistribution or commercial use.
- [NLTK VADER](https://www.nltk.org/api/nltk.sentiment.vader.html) with the repository's [existing dictionary](../vader_custom_lexicon.py). [Pinned asset versions and SHA-256 checksums](../news_lab/resources.py) identify every upstream download used by the new benchmark. Market bars are cached separately by the existing Coinbase demo.

No raw headlines, bodies, private user inputs or model weights are distributed here.
