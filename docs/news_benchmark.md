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

## Does the description help?

**The small gain for tuned FinBERT is uncertain.** We paired the same 2,945 DLT articles by ID and used the dataset's original short description. The target is a community vote label. The experiment does not test text summarization or predict BTC returns.

| Method | Title F1 | Title + description F1 | Change and paired 95% interval |
| --- | ---: | ---: | --- |
| VADER | 0.3672 | 0.3389 | −0.0282 [−0.0465, −0.0099] |
| Custom VADER | 0.3515 | 0.3204 | −0.0311 [−0.0485, −0.0137] |
| Custom with phrase matching | 0.3502 | 0.3196 | −0.0306 [−0.0483, −0.0131] |
| Pretrained FinBERT | 0.3637 | 0.3768 | +0.0131 [−0.0066, +0.0323] |
| **Tuned FinBERT, four blocks** | **0.4872** | **0.4984** | **+0.0112 [−0.0036, +0.0270]** |

The four-block comparison holds the training recipe fixed across inputs, including balanced loss, a peak rate of 1e-5 and seeds 17, 42 and 97. The token cap rises from 64 to 128. No test titles were truncated, while 181 longer inputs were truncated (6.1%). Validation selected epochs 3, 4 and 4 for the titles and epoch 3 for all three longer-input runs. Both the token budget and the selected epochs can contribute to the difference.

Adding the description changed 657 decisions. It fixed 271 errors and introduced 240, leaving 146 changes between two incorrect classes. Correct predictions rose from 1,444 to 1,475 (49.03% to 50.08%). The summary ensemble scored 0.5723 on validation and 0.4984 on the later test. It beat the same-input TF-IDF control (0.4611) by 0.0374 [0.0207, 0.0550]. [Paired input effects](benchmark/context_effect.csv) · [Same-input comparisons](benchmark/paired_f1.csv)

The **main** headline score of 0.4911 belongs to the separately selected two-block model. Comparing that result with 0.4984 also changes the training recipe. We retain the headline benchmark as the default. The evidence for adding descriptions is weak for FinBERT, and both original dictionaries performed worse with more text.

## Historical feed and BTC replay

The archive yielded 226,751 deduplicated records from 79 source identifiers. The 2023–2024 overlap includes 170,532 headlines, with 96,427 mentioning Bitcoin, BTC or XBT, and at least one such headline on each of 731 days. These counts describe the archived feed, which varies substantially in volume and source mix. [Coverage by year](benchmark/distributions.csv) · [Disagreements](benchmark/agreement.csv)

The original contrarian strategy uses the negative sign of the weekly index change. Average articles per UTC day and then days per week. A Wednesday decision only sees news through Tuesday, and positions apply to the next weekly BTC close-to-close return. The same decision timeline applies to each model. Empty days give missing weekly indices, and an unavailable change implies zero exposure. Turnover charges include entry, flips and final liquidation at an illustrative ten basis points per unit. Borrow costs, funding, slippage beyond the assumption, and execution constraints are omitted.

### Results after costs

**The tuned signal led the tested news rules, but holding BTC earned more and had a smaller weekly drawdown.** We used the earlier CryptoLin tone ensemble, whose last labeled example was January 25, 2022. The DLT models use data from the replay period and are excluded to avoid look-ahead. Both news filters trade only BTC. The BTC filter requires Bitcoin, BTC or XBT in the headline.

The replay covers 103 Wednesday-to-Wednesday returns from January 4, 2023 to December 25, 2024. It starts with one flat week and has 102 active weeks. The tuned scoring run includes 170,532 headlines from 2023–2024 and 458 from December 28–31, 2022 for warm-up. The last realized holding week uses news through December 17, 2024. The last two weeks of the archive cannot influence these returns.

| Signal | All news · net | All news · max drawdown | BTC mentions · net | BTC mentions · max drawdown |
| --- | ---: | ---: | ---: | ---: |
| VADER | −33.35% | −50.53% | +51.86% | −30.78% |
| Custom VADER | +13.51% | −35.26% | +65.42% | −27.80% |
| Custom with phrase matching | +35.27% | −34.19% | +68.76% | −37.32% |
| Pretrained FinBERT | +53.84% | −41.08% | +23.45% | −32.00% |
| **Tuned FinBERT** | **+246.64%** | **−27.62%** | **+77.42%** | **−27.62%** |
| Buy and hold BTC | +488.64% | −24.59% | +488.64% | −24.59% |

Net returns are compounded over the entire period. Maximum drawdown uses Wednesday closes and an initial wealth of one. The weekly net return equals the previous signal (−1, 0 or +1) times the BTC return, less 0.001 per unit of turnover. Reversals cost two units. Buy and hold pays for entry and exit at the same rate. Its price-only gain was 489.79%. Delaying its entry until the signal's first active week still earned 452.60% net. The long-only benchmark and the long/short signals have different exposures.

The all-news ensemble incurred 124 turnover units, reducing its cumulative return from 292.26% gross to 246.64% net. The BTC filter incurred 132 units and fell from 102.40% to 77.42%. The effect on compounded wealth depends on the path. [Fixed scorers](benchmark/market_replay.csv) · [Gross and net replay](benchmark/transfer_replay.csv) · [Risk and seed results](benchmark/replay_risk.csv)

### How dependent is the result on a few weeks?

- **Few trades changed.** The tuned and pretrained models differed in position in just 4 of 103 weeks for all news and 6 for BTC mentions. In both filters, the tuned model went long and the original went short in the weeks ending January 18 and December 6, 2023. BTC rose 15.21% and 15.58% in those weeks. The two tuned filters differed in 16 weeks. [Weekly positions and net returns](benchmark/replay_weekly.csv)
- **The result varied across years.** The tuned all-news rule earned +190.14% in 2023 and +19.48% in 2024. The BTC-only rule earned +52.33% and +16.47%, versus +157.85% and +128.29% for holding BTC. These are portions of the replay grouped by the year of the ending Wednesday.
- **Training varied too.** The three individual runs earned +153.07% to +246.64% on all news and +29.53% to +97.80% on BTC mentions. These runs share training data and trading dates. We averaged the three probability vectors before forming the signal and kept every seed.
- **The weekly advantage remains uncertain.** In an exploratory check, the mean weekly net difference versus pretrained FinBERT was +78.2 basis points [−7.2, +178.4] with all news and +34.7 [−40.7, +132.2] for BTC mentions. Both 95% intervals include zero. These describe the arithmetic weekly differences, a separate measure from cumulative wealth.

For this last check we resampled the paired, already realized weekly net returns 10,000 times in circular four-week blocks. The same conclusion held for one-, two- and eight-week blocks. This diagnostic does not refit models, recompute trading costs at resampling boundaries or capture future market regimes. The trading rule was not tuned to returns. [Weekly gap diagnostics](benchmark/replay_gaps.csv)

### How sensitive is the model to the news feed?

In a separate, exploratory check, we removed one source ID at a time from the deduplicated feed, recomputed the tuned indices and repeated the original cost calculation. This includes 169,288 articles from 66 sources that could affect the realized positions, or 96,264 articles from 63 sources for BTC mentions. No discarded duplicates were restored. A missing day invalidated any signal that depended on it.

The most sensitive week ended **December 6, 2023**. The all-news index fell just 0.0155 points on a 0–100 scale. The contrarian rule took a full long position and BTC gained 15.58%. Removing just one source would have flipped that position in 21 of the 49 individual exclusions relevant to the two input weeks. The BTC-only figure was 17 of 44. The rule acts on the sign of a change, even if the change is tiny.

Across the full replay, the single-source exclusions produced net returns between +70.50% and +293.84% for all headlines and between +13.56% and +102.43% for BTC mentions. These ranges describe alternative input feeds and carry no probability interpretation. We kept the full feed for the reported strategy. [Source sensitivity](benchmark/replay_sources.csv) · [Affected weeks](benchmark/replay_source_weeks.csv)

The [source stability follow-up](source_stability.md) starts from these exact positions, tests what changes when the outage precedes deduplication and compares rules at the same BTC exposure limits. It reports individual publisher losses, whole-archive replacements, smaller news positions and a later 22-week check separately. The original long/short results above remain unchanged.

### Replication checks

The offline audit checked the three cached probability vectors against their average, then rebuilt each model's positions, turnover and net returns from daily article scores and weekly prices. All 731 daily BTC closes matched a separate download from [Coinbase Exchange](https://docs.cdp.coinbase.com/api-reference/exchange-api/rest-api/products/get-product-candles). The original four scorers produced identical aggregates in the full and transfer runs.

For an additional hardware check, CPU inference reproduced all 2,945 tuned description decisions and the matched F1 comparison from the original Apple MPS run. We also rescored the 21,305 headlines behind the eight distinct weeks where at least one FinBERT position differed. Both models reproduced all of those positions for both filters. The CPU check covered those weeks only. These checks address reproducibility, while real-time publication delays, archive revisions, shorting constraints and unseen market regimes remain untested.

## Run from the repository root

**For a presentation without downloads**, use `python -m news_lab.dashboard`
and open `news_output/comparison.html`. This interactive English and Chinese
report uses only the included aggregates and Python's standard library.
The description table compares matched four-block models. Switch news filters
in the BTC panel to inspect weekly wealth and positions. It runs no inference. Use `--folder news_output/report` to show your own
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
to score the archive and verify the replay offline. Use the same device for
both commands so the audit can read the matching per-seed cache.

```bash
python -m news_lab.archive --market --tuned
python -m news_lab.replay_audit
```

The first command writes the 2023–2024 window and four warm-up days to
`news_output/coindesk-tuned/`. The original full archive remains unchanged.
The audit adds risk, weekly paths, paired gaps and source sensitivity
tables to `news_output/report/`. To score a local file, use
`python -m news_lab.archive --input path/to/stage_1_news_raw.csv --tuned`.
Only dates from January 26, 2022 onward are eligible for the tuned model.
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
python -m news_lab.dashboard --folder news_output/report
```

Use `--offline` on data and training commands after populating the relevant caches. Select `--device cpu`, `mps` or `cuda` if auto-detection is unsuitable. Leave `news_cache/`, `news_output/` and `demo_cache/` local. A missing checkpoint must be regenerated from the same recipe. Predictions can vary across hardware, library builds and training runs. The published results used Apple MPS.

## Sources and use

- [CryptoLin, official research repository](https://github.com/manoelgadi/CryptoLin) and [publication](https://doi.org/10.1007/s10579-024-09743-x). Only consensus labels and headline text are used for the main benchmark. The supplied model scores, abnormal returns and text spans are excluded.
- [DLT-Sentiment-News by Hernandez Cruz et al.](https://huggingface.co/datasets/ExponentialScience/DLT-Sentiment-News) and [methodology, section 4.2](https://arxiv.org/abs/2602.22045). The published labels use reader votes and percentile rules, with engagement and selection biases. CC BY-NC 4.0.
- CoinDesk Data via the CryptoCompare API, archived by [M. Fakhari, CoinDesk Cryptocurrency News Dataset](https://huggingface.co/datasets/maryamfakhari/crypto-news-coindesk-2020-2025). The publisher requests academic and research use and attribution to both parties. CC BY-NC 4.0.
- [ProsusAI FinBERT](https://huggingface.co/ProsusAI/finbert/blob/main/README.md), copyright MIH AI B.V. The model card specifies CC BY-NC-SA 4.0 for weights. This project uses local research checkpoints only. Review original terms before any redistribution or commercial use.
- [NLTK VADER](https://www.nltk.org/api/nltk.sentiment.vader.html) with the repository's [existing dictionary](../vader_custom_lexicon.py). [Pinned asset versions and SHA-256 checksums](../news_lab/resources.py) identify every upstream download used by the new benchmark. Market bars are cached separately by the existing Coinbase demo.

No raw headlines, bodies, private user inputs or model weights are distributed here.
