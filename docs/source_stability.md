# How much can a missing publisher change a BTC backtest?

**Limiting each publisher's vote reduced the largest single-publisher wealth gap from 14.78% to 4.10% over 103 weeks.** Both runs used the same headlines, prices, fee schedule and 25–75% BTC range. The capped version also earned less, +217.95% versus +259.57% after simulated costs. On a separate 22-week market interval, the gap fell again while the loss grew. This supports a control on publisher influence. An improvement in expected returns remains unproven.

Research snapshot · 31 December 2026 · [Study plan and revision history](source_stability_protocol.md) · [Original NLP and trading benchmark](news_benchmark.md) · [Paired results](sparse/smoothing.csv)

## Try a failure case offline

From the repository root, use Python 3.13. Both tools run on the committed aggregates using only the standard library.

```bash
python -S -m news_lab.stability_report
python -S -m news_lab.outage_lab --list
python -S -m news_lab.outage_lab --remove bitcoin.com coinpedia cryptopotato
python -S -m news_lab.outage_lab --window long --scope theme --feed gdelt --bps 25 --remove econotimes.com
```

Open `news_output/stability.html` locally. Switch between Chinese and English, inspect a weekly trade with the slider and compare four rules. The top section holds the original globally deduplicated sample fixed. The section **Simulate outages** uses publisher-local deduplication, has its own window selector and lets you remove any combination of sources. The late-2026 section separately reports how much of the news position survived. No external scripts, account, API key or article download is needed.

The three-source example changes 39 of 103 weekly targets. The largest change is **13.99 percentage points** in the week ending 6 November 2024, from 57.76% to 43.77% BTC. Cumulative net return falls from +217.95% to +198.75%. Ending wealth falls 6.04% relative to the full feed. The calculator removes all three contributions together, recomputes daily coverage and reprices each rebalance. Adding three individual return impacts would miss those interactions. Removing every publisher leaves the constant 50% BTC control.

## What failed

The original contrarian strategy turns a tiny fall in sentiment into a full long position and a tiny rise into a full short position. On 29 November 2023 the index fell by **0.0155 points on a 0–100 scale**. On the frozen sample, deleting one source reversed the sign in 21 of 49 cases. BTC rose 15.58% over the next week. A preprocessing change could therefore flip a large realized gain into a large loss. [Original weekly audit](benchmark/replay_source_weeks.csv) · [Frozen positions and prices](stability/weekly_reference.csv)

The [previous long/short strategy](news_benchmark.md#results-after-costs) remains intact. We reproduced all 206 reference positions across the two filters. Its +246.64% all-news result used a different risk budget from the 50% base discussed below. Keeping these two portfolios separate avoids crediting a change in market exposure to the sentiment model.

## A rule with a checkable limit

1. **Use past news only.** At the Wednesday BTC close, use the two completed Wednesday–Tuesday weeks, in UTC. Hold until the next Wednesday close. A complete missing day cancels the news position. The 103-week reference retains the original first week with no news signal. Other windows use 14 days of prior observations. A row dated `week_ending` is the end of the holding period.
2. **Freeze the classifier.** Average three CryptoLin title models with seeds 17, 42 and 97. Tone is the positive probability minus the negative probability. The last human-labeled headline was dated 25 January 2022. Only later observations are eligible for this transfer. Exclude reader-direction models, descriptions, vendor labels and future prices. [Model guard](../news_lab/transfer.py)
3. **Compare on equal terms.** The original signal is the negative sign of 50 times the change between two weekly averages of daily mean tone. For the overlay both rules use `BTC weight = 0.50 + 0.25 × signal`, with cash as the balance. No news means 50% BTC. The separate long/short test uses the signal itself as the weight, ranging from −100% to +100%.
4. **Limit each publisher.** For each publisher compare its two weekly means over articles. Let `n` be its smaller weekly article count. Its vote is `−sign(change) × 0.20 × n / (n + 5)`. A tie or an empty week gives zero. Add votes without redistributing missing weight.
5. **Account for thin days.** Let `m` be the smallest daily count of distinct publishers over all 14 days. Clip the sum of votes to ±`min(1, 0.20 × m)`. The constants were chosen for exploration after seeing results on the first seven intervals. [Sizing and accounting code](../news_lab/stability.py)

Deleting one publisher changes the sum by at most 0.20 and either clipping endpoint by at most 0.20. Clipping takes the median of the sum and those two endpoints. If all three inputs change by at most 0.20, so does their median. Multiplying by 0.25 gives a **5 percentage point limit on the change in a weekly target**. This assumes the surviving publishers' records, IDs and scores stay fixed. It gives no such limit on a week's gain, drawdown, cumulative wealth, story edits, or simultaneous outages.

### Why deduplication matters

| What the experiment removes | All-news records | Largest weekly shift | Worst wealth gap | Full-feed net |
| --- | ---: | ---: | ---: | ---: |
| One source after freezing global duplicates | 169,288 | 4.95 pp | 4.23% | +210.68% |
| One source before rerunning global deduplication | 169,288 | 13.20 pp | 4.22% | +210.68% |
| One source with publisher-local deduplication | 170,224 | 4.95 pp | 4.10% | +217.95% |

The first and second rows start with the same full feed. Removing `coinpedia` upstream restored other publishers' previously suppressed records and moved the target by 13.20 points in the week ending 17 January 2024. Across the seven windows and two filters, global reprocessing produced **24** changes above five points. Keys scoped to each publisher produced **zero** across 26,265 source-week comparisons and 769 full-period exclusions. The frozen experiment has 768 exclusions because global deduplication can hide a whole source. [Preprocessing audit](stability/dedup.csv) · [Key handling](../news_lab/data.py)

Publisher-local deduplication retains 936 more records on the main dates. An identical story from two different outlets can count twice. Syndication, shared ownership and relabeled sources are residual risks. The first two wealth gaps differ by less than 0.01 percentage point despite the large difference in weekly sensitivity.

## What changed after costs

For each omission compare final wealth to the **same rule on the full feed**. The gap is `abs(wealth_without / wealth_full − 1)`, maximized across sources. Both unusually good and unusually bad outcomes count. This measures dependence on data composition. Max shift is the largest absolute change in any weekly BTC target across the same tests. The two maxima can come from different publishers. Neither metric is a confidence interval or a probability of loss.

### Reference results using publisher-local deduplication

CoinDesk Data, 4 January 2023 to 25 December 2024, 170,224 headlines, 66 publishers. [All values including turnover and costs](sparse/smoothing.csv)

| Metric | Original overlay | Capped overlay |
| --- | ---: | ---: |
| Worst wealth gap | 14.78% | 4.10% |
| Max shift | 50.00 pp | 4.95 pp |
| Cumulative net return | +259.57% | +217.95% |
| Net range after individual deletions | +206.42% to +266.39% | +204.90% to +228.61% |
| Annualized volatility | 32.16% | 28.54% |
| Weekly maximum drawdown | −15.78% | −13.40% |
| Mean BTC weight | 52.91% | 50.02% |
| Turnover in units of equity | 31.50 | 31.83 |

The worst gap fell **72.25% relative to the original**. The return cost was **41.63 percentage points**, using unrounded values. Even the lowest return among the 66 capped omissions was below the original's lowest return. Lower sensitivity does not guarantee a better downside outcome. Constant 50% BTC returned +157.78% with a −12.01% drawdown, while [100% BTC](benchmark/replay_risk.csv) returned +488.64% with a −24.59% drawdown.

A useful control shrinks the original news tilt by one fixed factor to match the capped rule's mean absolute tilt. Keep the base weight unchanged. On these dates the factor was 82.77%, net return +240.25% and gap 12.40%. Limiting individual publishers reduced the gap further here. Estimating the factor takes the full window, so this control is for attribution only. It does not match every week's risk, turnover or directional exposure.

### All seven historical windows

The table uses publisher-local deduplication throughout. “Scaled” means the original tilted by the matching factor above. “Size” is the capped average absolute news tilt divided by the original's, irrespective of direction. All news means all eligible titles in that archive. BTC requires a whole-word match for Bitcoin, BTC or XBT. [Recompute from the CSV](sparse/smoothing.csv) · [Exact calendars and archive IDs](stability/inputs.csv)

| Window | Scope | Weeks | Original gap | Scaled gap | Capped gap | Size | Original net | Capped net |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CoinDesk 2023–24 | All | 103 | 14.78% | 12.40% | 4.10% | 82.8% | +259.57% | +217.95% |
| CoinDesk 2023–24 | BTC | 103 | 6.97% | 5.26% | 2.37% | 74.8% | +206.10% | +171.88% |
| CoinDesk 2022 | All | 46 | 16.49% | 12.93% | 3.01% | 76.9% | −39.76% | −46.19% |
| CoinDesk 2022 | BTC | 46 | 4.51% | 1.82% | 2.76% | 39.8% | −47.95% | −40.71% |
| CoinDesk Jan–Feb 2025 | All | 5 | 0.00% | 0.00% | 0.02% | 100.0% | −1.57% | −1.57% |
| CoinDesk Jan–Feb 2025 | BTC | 5 | 0.00% | 0.00% | 0.42% | 60.8% | −1.57% | +0.43% |
| Yahoo Jan–Jun 2025 | All | 20 | 3.97% | 0.95% | 1.17% | 24.4% | −3.51% | +0.78% |
| Yahoo Jan–Jun 2025 | BTC | 20 | 3.97% | 0.95% | 1.17% | 24.4% | −3.51% | +0.78% |
| CryptoPanic Jun–Dec 2025 | All | 26 | 7.47% | 5.51% | 1.41% | 73.0% | +4.55% | −1.84% |
| CryptoPanic Jun–Dec 2025 | BTC | 26 | 4.44% | 0.92% | 0.84% | 20.3% | +0.36% | −3.58% |
| katelabs Feb–May 2026 | All | 11 | 3.59% | 3.30% | 0.55% | 92.0% | +8.58% | +10.77% |
| katelabs Feb–May 2026 | BTC | 11 | 0.00% | 0.00% | 0.79% | 66.6% | +8.58% | +7.70% |
| Argus May–Jul 2026 | All | 8 | 8.13% | 7.26% | 1.02% | 88.8% | −8.35% | −14.37% |
| Argus May–Jul 2026 | BTC | 8 | 7.60% | 6.32% | 0.95% | 83.6% | −14.22% | −13.39% |

Across these 14 comparisons the gap fell in **11**, or **8** against the scaled control. Volatility fell in 9. Drawdown improved in 8, worsened in 4 and tied in 2. Net return rose in 6, fell in 7 and tied once. The capped return exceeded constant 50% BTC in only 4. Yahoo was prefiltered for Bitcoin and overlaps the CoinDesk tail. These are correlated comparisons of unequal lengths. A score of 11 out of 14 is descriptive.

### Later check on different market dates

The [follow-up design](https://github.com/2502319865z-sketch/CryptoAgent-Multi-Factor-Quantitative-Trading-Pipeline/blob/039d8151987c6302859ad3729e0eb05afd34c0b1/docs/source_stability_protocol.md#locked-follow-up-on-unscored-dates-30-december-2026) was committed before measuring these returns. Coverage and file layouts were known. This is a historical check on different dates, with archives selected for availability. There was no live forward test.

For 22 July to 23 December 2026, use the 00, 04, 08, 12, 16 and 20 UTC quarter-hour GDELT GKG batches. This samples 6 of 96 daily batches. All 966 scheduled batches were retrieved from 8 July through 15 December. Of 961,796 rows, two lacked domains. The fixed topic filter matched 2,139 titles. Publisher-local deduplication left 2,089 titles across 646 domains. [Monthly manifests, positions and deletions](observed/) · [Exact filter](../news_lab/observed_feeds.py)

| Filter | Active news weeks | Relative size | Original gap | Scaled gap | Capped gap | Original net | Capped net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Crypto theme | 20 of 22 | 23.95% | 4.80% | 1.19% | 0.45% | −13.31% | −14.30% |
| BTC only | 5 of 22 | 9.40% | 3.13% | 0.30% | 0.64% | −13.48% | −13.95% |

The theme sample had one missing day. Its maximum drawdown worsened from −26.06% to −27.28%. The scaled control returned −14.11%, constant 50% BTC −14.44% and 100% BTC −29.02%. The BTC subset had 18 missing days and the scaled control had a smaller gap. Both filters fell below the study's half-activity threshold. [Late results](observed/replay.csv)

**Why low activity matters.** Removing all `m` sources on the thinnest day forces a zero news tilt. If each deletion can change the signal by at most 0.20, stepping through these deletions limits the original signal to `0.20 × m` or less. Seven of the 22 window, feed and scope combinations cannot retain half the original mean absolute tilt under these constraints. The BTC-only 22-week ceiling is 28%. Removing only the count discount after seeing the results raised theme activity from 23.95% to 33.00% but enlarged the gap from 0.45% to 2.00%. This [diagnostic](sparse/smoothing.csv) was exploratory and did not replace the frozen rule.

## What if news arrives one day late?

A full outage removes one vote. A partial delay can **reverse** that vote. A publisher changing from almost −0.20 to almost +0.20 can move the overlay by nearly 10 percentage points, even when every article eventually arrives.

We [specified this diagnostic](https://github.com/2502319865z-sketch/CryptoAgent-Multi-Factor-Quantitative-Trading-Pipeline/blob/bdbc3cd3890efd9093c205952ee80a4d6c24ff35/docs/source_stability_protocol.md#publisher-delay-diagnostic-after-the-source-study-31-december-2026) after seeing the earlier results. In each scenario one publisher's entire nonempty Tuesday batch arrives exactly 24 hours late. The Wednesday 00:00 UTC information cutoff excludes that batch. The simulation keeps the same deduplicated article IDs, classifier scores, Wednesday closes and 10 bp fee. Each incident starts with a clean history.

| Capped overlay across 22 samples | Scenarios with a changed target | Over 5 pp | Largest shift | Largest wealth gap |
| --- | ---: | ---: | ---: | ---: |
| Assign stories to arrival day | 7,137 | 1,092 | 9.90 pp | 2.90% |
| Restore original dates once observable | 3,128 | 303 | 9.76 pp | 2.71% |
| Exclude the alerted source for one decision | 4,646 | 0 | 5.00 pp | 1.46% |

Each row covers the same **12,865 publisher-Tuesday scenarios**, including warm-up, last-week and no-change cases. Scopes and overlapping dates are counted separately. These tests cannot estimate true incident frequency. The [132 comparisons](delays.csv) include the original rule and both beneficial and adverse changes. The delay table in the HTML report follows the selected sample, with fixed 10 bp costs and no additional removals.

- **Arrival day** changes the observations in two adjacent news weeks. One late batch can affect three decisions. Delaying `coinotag` on 26 November 2024 moved the 4 December BTC target from 60.01% to 69.91%. Both timestamp conventions saw 5,589 headlines by 4 December.
- **Restoring dates** keeps Tuesday as the story date once the late records are available. It never rewrites a past trade. Compared with arrival timing, the average absolute wealth gap fell in 22 of 22 samples. The worst gap fell in 19 and tied in three. This requires trustworthy original dates and availability logs.
- **Excluding an alerted publisher** omits its two-week history at the affected decision only. After recovery, use original dates for later decisions. This respected the 5-point limit and reduced the worst gap against arrival timing in 18 of 22 samples, but increased the average absolute gap in 17. It assumes a reliable alert before the cutoff. Silence alone cannot distinguish an incident from a quiet news day.

The capped rule made many more small adjustments than the original. In the 3,993 all-news reference cases using arrival dates, its targets changed in 2,142 cases versus 17. The worst wealth gap fell from 6.97% to 1.82%, while the mean absolute gap rose from 0.016% to 0.059%. Reducing the largest disruption and reducing average error are different goals. Use the date recovery diagnostic to investigate the latter. Reserve quarantine for independently confirmed interruptions. The project defaults remain unchanged.

## Stress tests that can change the interpretation

- **Other sizing rules.** On the frozen all-news long/short reference, the original, guarded, adaptive and capped rules returned +246.64%, +83.52%, +140.30% and +90.97%, respectively. Their worst gaps were 50.81%, 17.94%, 22.88% and 17.13%. Guarded requires agreement under all single exclusions and takes the weakest magnitude capped at one. Adaptive shrinks positions when the exclusions disagree strongly. Guarded eliminated the original 50 sign flips, but had a larger mean movement relative to exposure. The capped signal crossed zero 133 times under deletions, usually in small steps. Its drawdown worsened from −27.62% to −35.50%. The separate BTC-only long/short gap fell from 36.00% to 10.30%. [Full rule grid](stability/summary.csv)
- **Temporary and joint losses.** The frozen study includes 768 single deletions, 22,539 pairs, 7,168 seeded draws each at 10% and 25% of sources, and 26,899 one-publisher one-week omissions, including inactive weeks. That is 64,542 scenarios before repeating them across rules. Temporary outages recompute both affected signals and fees. For the reference all-news overlay, the capped gap was lower in 57 of 91 overlapping 13-week slices. The median fell from 2.23% to 1.19%. [Outages](stability/overlay_outages.csv) · [Rolling check](stability/rolling.csv)
- **Replacing an archive.** In the frozen full-calendar comparisons, the capped overlay reduced the gap in 8 of 14 feed swaps. Substituting CryptoPanic for CoinDesk on the all-news reference increased the gap from 1.63% to 9.09%. During 25 November to 23 December 2026 the three GDELT, Doyle and TigZig pairs improved in all three theme comparisons and none of the BTC-only comparisons. These four weeks fall inside the later 22-week sample. [Earlier switches](stability/feed_swap.csv) · [Later switches](observed/swaps.csv)
- **Losing archives or shared publishers.** Giving four archives a quarter of the news allocation each and leaving a missing share unused limited the single-archive shift to 6.25 points. In 10 of 16 capped single-archive outages, the gap was smaller than when reallocating to survivors. The worst gap still reached 4.81%, versus 4.01% with reallocation. Across 35 overlapping outlet names in the all-news reference, deleting a name from every archive reduced the worst gap from 5.67% to 1.78% when moving from original to capped. Names ignore case, punctuation and separators. Aliases and collisions remain possible. [Reference losses](stability/vendor_outages_reference.csv) · [Earlier losses](stability/vendor_outages_earlier.csv) · [Shared names](sparse/shared.csv) · [Late outages](sparse/outages.csv)
- **Other classifiers.** On the 104-week 2020–21 interval, the frozen capped overlay reduced the gap for all six combinations of VADER, Custom VADER and pretrained FinBERT with the two filters. It improved on the scaled control in five. The tuned model was excluded to avoid overlap with training. Dictionaries and pretrained weights may still reflect later information. [Classifier checks](stability/models.csv) · [Individual training seeds](stability/seeds.csv)

### Costs and data limits

Each week's net return equals BTC return times target weight minus 10 basis points per unit of absolute target change, including entry and final liquidation. A full long-to-short reversal trades two units. Compound the weekly net returns from 1. Volatility is the sample standard deviation of net weekly returns times √52. Drawdown measures the worst decline from a weekly peak, including initial wealth. Intraperiod losses can be larger. The simulation omits interest, borrow costs, funding, margin rules and market impact.

For the publisher-local reference, capped cumulative returns at 0, 5, 10 and 25 bp were +228.14%, +223.00%, +217.95% and +203.24%. A separate [self-financing check](stability/drift.csv) on the frozen sample charged fees against drifted BTC notional. It changed +210.68% to +210.46% and left the reported 4.23% gap unchanged at two decimals.

Most dates proxy availability with publication time. A later update timestamp appears more than 24 hours after publication for [168,925 of 169,288 reference records](stability/updates.csv). That metadata cannot tell us whether a given headline was edited. Backfilled feeds, selection bias and distribution shifts remain. Keep the original default strategy and treat the capped version as a research diagnostic. A stronger test would record incoming headlines, arrival timestamps, immutable revisions and predeclared targets in real time, then evaluate on unseen returns without reselecting a rule.

## Reproduce or inspect a decision

The standalone HTML validates the aggregate CSVs and replays the committed paths. It cannot retrain the classifier. The seven `votes_*.csv` files store one row per source and sample. Each space-separated token is `week:count:mask:direction`. Input weeks are one-based. Bit zero of the hexadecimal day mask means Wednesday. Direction is the contrarian sign for adjacent weeks. The reference starts without a prior input week. The other samples include one extra week of history. The [standalone calculator](../news_lab/outage_lab.py) rebuilds the capped targets and checks article counts, costs, turnover, worst gaps and largest shifts across all 22 samples.

### Full research rebuild

Use a fresh Python 3.13 environment from the repository root. The [benchmark setup](news_benchmark.md#run-from-the-repository-root) describes platform and usage conditions. This sequence downloads data, trains checkpoints and runs inference. The first GKG run alone reads about 4.1 GB of archives, retaining only filtered records and checksums locally. If the three CryptoLin checkpoints, selection and both CoinDesk score files already exist, start at `robust_prices`. Use the same device for cached inference and the seed audit. Hardware and training differences can change probabilities and file hashes.

```bash
python -m pip install -r requirements-news.txt
python -m news_lab.sweep --source cryptolin --phase replicate
python -m news_lab.benchmark --source cryptolin --stage select --with-training
python -m news_lab.archive --market
python -m news_lab.archive --market --tuned

python -m news_lab.robust_prices
python -m news_lab.robust_feeds
python -m news_lab.robust_feeds --periods dlt_reference yahoo_reference panic_reference dlt_earlier yahoo_earlier panic_earlier panic_yahoo
python -m news_lab.source_study
python -m news_lab.vendor_stress
python -m news_lab.model_stress
python -m news_lab.feed_audit
python -m news_lab.dedup_stress
python -S -m news_lab.rolling_stress --folder news_output/stability/report
python -m news_lab.observed_study --target news_output/stability/observed
python -m news_lab.sparse_study --target news_output/stability/sparse
python -m news_lab.delay_study --target news_output/stability/delays.csv
python -S -m news_lab.stability_report --folder news_output/stability/report
python -m pytest -q
```

Keep `report`, `observed` and `sparse` in sibling directories so the HTML renderer can find all sections. The reference results live in [stability](stability/), [observed](observed/) and [sparse](sparse/). Comparing regenerated tables using the same local inputs is a reproducibility test. It cannot establish independent performance.

### Inspect a Wednesday without any price input

```bash
python -m news_lab.decision news_cache/coindesk.csv --raw --date 2023-11-29
python -m news_lab.decision news_output/coindesk-tuned/scores.parquet --date 2023-11-29
```

The first command uses publisher-local deduplication and scores only the eligible period. It yields 2,866 articles, 49 sources and 44 with paired coverage. The original signal flips under 11 single removals. The capped overlay has a 69.93% BTC target with a largest change of 4.80 points. The second command uses the earlier globally deduplicated scores and reproduces the 21 reversals discussed above. Neither command sends orders.

For your own CSV supply `source`, `title` and one of `timestamp`, `published_on` or `date` in UTC. Preserve history before the input fortnight because older duplicates reserve their keys. Use stable IDs, namespace an ID if publishers reuse it and provide `first_seen` or `ingested_at` when possible. With `--raw`, the latest supplied availability time wins. The command requires at least two eligible publishers and locally trained checkpoints. To save scores for later inspection use `python -m news_lab.archive --input my.csv --tuned --within-source --offline` with a populated cache and eligible dates.

### Inspect a late batch from local history

```bash
python -m news_lab.decision my.csv --raw --date 2024-11-27 --timing dated
python -m news_lab.decision my.csv --raw --date 2024-11-27 --quarantine coinotag
python -m news_lab.decision my.csv --raw --date 2024-12-04 --timing dated
```

Supply publication timestamps and at least one arrival column to distinguish late stories. With `--timing dated` the loader first drops records unavailable at the cutoff, then applies publisher-local deduplication using original timestamps. The default `--timing arrival` uses the latest available timestamp for both filtering and grouping. The explicit `--quarantine` flag requires a known publisher, implies dated timing and applies only to that decision. Omit it when the feed has recovered. The tool has no incident detector. Raw history can contain late duplicates whose eligibility changes with time, while the batch test holds article membership fixed. Preserve prior decisions separately. [Batch test](../news_lab/delay_study.py) · [Local decision code](../news_lab/decision.py)

## Input provenance

- [CoinDesk Data via M. Fakhari](https://huggingface.co/datasets/maryamfakhari/crypto-news-coindesk-2020-2025), [Yahoo Bitcoin titles](https://huggingface.co/datasets/cosu2/bitcoin_news), [DLT-Sentiment-News](https://huggingface.co/datasets/ExponentialScience/DLT-Sentiment-News) and the [CryptoPanic import](https://github.com/nirholas/cryptocurrency.cv/blob/main/docs/reference/archive.md) supply the reference and historical substitutions. The importer excludes Odaily. Vendor scores and vote labels are ignored.
- [katelabs](https://huggingface.co/datasets/katelabs/crypto-news-scored) uses the later of publication and ingestion. [Argus version 60](https://www.kaggle.com/datasets/kyrylokamennyk/argus-crypto-news-analysis) assumes UTC. [Pinned downloads and transformations](../news_lab/robust_feeds.py)
- [GDELT GKG](https://blog.gdeltproject.org/gkg-2-0-now-includes-page-titles/) uses batch observation time. [Doyle](https://huggingface.co/datasets/takashi-doyle/crypto-market-news-ai-scored) and [TigZig](https://huggingface.co/datasets/amarharolikar/financial-news-headlines-daily) use the later of publication and first observation. [Observation-time loader](../news_lab/observed_feeds.py)
- [Coinbase Exchange](https://docs.cdp.coinbase.com/api-reference/exchange-api/rest-api/products/get-product-candles) supplies BTC-USD daily bars. The [price loader](../news_lab/robust_prices.py) checks the full UTC calendar. See [dataset and model terms](news_benchmark.md#sources-and-use) before reusing the inputs. Article text and checkpoints stay local.
