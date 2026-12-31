# Source stability study plan

Recorded on December 29, 2026, after inspecting the 2023–2024 replay and its source exclusions. The first report is a retrospective reference. Its dates, returns and influential weeks have already been seen. This follow-up addresses the failure mode of a full-size contrarian trade on a near-zero change. The new windows were chosen by coverage before evaluating their strategy returns. No models will be refitted or chosen on those returns.

## Decision time and exposure

Keep the selected three-seed CryptoLin title model, UTC daily article means, equal days, a Wednesday decision using news through Tuesday, and a one-week holding period. A missing day in either week means no signal. Freeze the previous 103-return calendar including its first cash week. Start separate new windows with 14 days of warm-up. Fees use the same linear convention including entry, reversals and final liquidation, with 10 basis points per unit as the main assumption. Check 0, 5 and 25 bps as sensitivities. Use buy and hold as a contextual benchmark with the same fees.

Let d be the change in the 0–100 index, in points. Positions are fractions of equity between −1 and +1. A fall in sentiment indicates a long position. A rise indicates a short position.

1. **Original** holds the negative sign of d, exactly as before.
2. **Fixed band** trades at full size only when the magnitude exceeds one index point. This tests a simple threshold.
3. **Gradual** clips −d to the interval [−1, 1]. This tests proportional sizing alone.
4. **Consensus** trades at full size only if the original direction remains strictly the same after removing any one source. This tests the exclusion rule alone.
5. **Guarded** is the primary candidate. Consider the full d and its values after each one-source removal. If a removal breaks coverage, gives zero, or crosses zero, stay flat. Otherwise take the smallest absolute change, cap it at one, and use the original contrarian direction. The one-point unit is a round reference close to the first quartile of absolute all-news changes observed in 2023. It is fixed across feeds, scopes and dates.
6. **Matched exposure** scales the original strategy by the ratio of guarded to original mean absolute exposure on the full window. Apply that same multiplier to every removal. This retrospective control needs the complete window and is ineligible for trading.

Other than the matched control, decisions depend only on the two completed news weeks. Source keys identify archive feeds, with no attempt to infer common ownership. Keep earliest-record deduplication fixed. Recompute the guarded decision, including its inner exclusions, from scratch under an outer exclusion. A trade permitted on the full feed cannot go directly from long to short or vice versa following one removal. It may shrink, go flat, or go from flat to active. This property alone cannot establish stable returns.

## Evaluation

Compare both all-news and Bitcoin-mention scopes on identical prices and calendars. Use the full feed to compute returns, volatility, drawdown, turnover, gross exposure and time in market. For each source, delete all its records, then repeat all signals and costs. Count reversals separately from position changes. The primary economic diagnostic is the largest absolute change in final wealth relative to the original wealth **of the same strategy** across individual source removals. Also report the full return range and exposure-normalized position movement. A change of 0.1 in relative wealth means a 10% difference in terminal wealth. A range of exclusion outcomes is a stress test, never a statistical confidence interval.

Prefer a candidate that reduces exposure-normalized movement and worst wealth sensitivity in both original scopes, keeps at least half of the original average absolute exposure, and improves on the matched control. Report trade-offs even when it fails these criteria. Keep the original as the project default. Check multiple missing sources separately by removing pairs and by seeded group outages, with the same masks for each strategy. Do not tune the guard using market outcomes or select a different strategy per window.

## New checks

| Feed | Starting close | Final close | Returns | Purpose |
| --- | --- | --- | ---: | --- |
| CoinDesk archive | 2022-02-09 | 2022-12-28 | 46 | Earlier, post-CryptoLin historical check |
| CoinDesk archive | 2025-01-01 | 2025-02-05 | 5 | Same-feed tail |
| Yahoo Finance title archive | 2025-01-15 | 2025-06-04 | 20 | Sparse feed already filtered by title |
| katelabs | 2026-02-18 | 2026-05-06 | 11 | Later feed with publication and ingestion timestamps |
| Argus | 2026-05-13 | 2026-07-08 | 8 | Later feed, timestamp assumed UTC |

The Yahoo and CoinDesk tail overlap in market time. The Yahoo title filter makes its two scopes almost identical. Never pool these observations as independent trials. Use the later of publication and ingestion when both are supplied. Elsewhere, publication time is only a proxy for availability. Ignore vendor sentiment, asset assignments, prices and impact labels. New samples are short, retrospective archive checks with changing sources. They are not prospective trading evidence.

## Exploratory extension, frozen before running returns on the five additional windows

On the reference, the primary guard removed direct reversals but worsened mean exposure-normalized movement. Using reference news and positions, I explored equal source weights, limits on article weights, smoothing, thresholding, consensus and dispersion-scaled sizes. Equal weighting increased single-source reversals on both scopes. Retain it as an illustrative diagnostic, using the mean of each day's contributing source means before applying the original sign rule.

Freeze one **adaptive** candidate separately from the original plan. Let r be the square root of the sum of squared differences between each one-source exclusion's d and the full d, on the two weeks in question. It measures sensitivity, with no statistical interpretation. Target clip(−d / max(0.75 r, 1e−10), −1, 1), staying flat below 0.10 absolute size or if any inner exclusion loses coverage. Use the same construction inside every outage, plus a separate matched-exposure control. A reversal is possible. The scale and minimum size were chosen after comparing reference positions, including dispersion multipliers from 0.25 to 2. They are exploratory, not estimates from an independent sample. No adaptive returns or strategy returns on the new windows were consulted for this choice.

Use all single deletions, all pairs, and 512 seeded masks each for 10% and 25% of source IDs rounded up. Draw without replacement within a mask and allow repeated masks. Also test one source missing for one Wednesday–Tuesday news week at a time, restoring it in subsequent weeks. Recompute both affected decisions and all trading costs. Keep the primary metrics unchanged. Report average absolute movement and RMS movement relative to the respective full exposure norms, and the count of absolute changes of at least 0.50, to separate frequent small adjustments from large shifts. No selection by new market outcomes.

## Final challenge after the initial replays

The first five checks and substitution of DLT and Yahoo on the old dates exposed an important failure. When one outlet is the only contributor on any day, a single deletion can suppress the entire guarded or adaptive position. Small terminal changes with very little activity can be uninformative. Preserve those results. Evaluate a new, separate stress period using the [public CryptoPanic import](https://github.com/nirholas/cryptocurrency.cv/blob/main/docs/reference/archive.md) from the close on June 4 to December 3, 2025, 26 weekly returns. Its input dates are May 21–November 25. We checked coverage and source IDs before calculating any strategy returns on these dates. No price returns from this period have been used to choose the following design.

1. Reapply all previously fixed rules, the same gap policy, and both filters. Report the new 26 weeks apart from the initial five windows.
2. Test whether an explicit limit on news risk is useful. Simulate a constant 50% BTC exposure plus 25% of the original, guarded or adaptive position. This limits total exposure to 25–75% with no short position. Missing signals leave only the 50% base. Use the same net turnover fees on the combined position. Compare to constant 50%, constant exposure matched to the full overlay's time average (a retrospective diagnostic), and 100% BTC. Report news contribution relative to 50% BTC, including costs, and test the same outages. Always compare the adaptive overlay against the original overlay with identical limits. A lower sensitivity due solely to a smaller news budget is not evidence of better prediction.
3. Report how often the inputs cover both weeks, how often an inner single deletion can break this coverage, and how often each candidate stays active. Flag mean absolute news exposure below half the original. A strategy that is nearly always in cash fails the activity test even if its returns barely change. Do not relax the missing-day rule or choose a different signal for each news vendor.

This is an exploratory allocation originally motivated by the earlier results. It changes the market exposure of the strategy. It does not replace the primary long/short evaluation or the demo defaults.

## Post-hoc source limit

After inspecting all the results above, we found that losing the only source on one day could suppress two weekly signals. To limit the size of the discontinuity without ever trading on missing days, test one additional design. It is exploratory on **all** the dates above, including the 26 weeks.

For each source present in both weeks, compare its two weekly mean article tone scores. It contributes a contrarian vote of at most 0.20, multiplied by n / (n + 5), where n is the smaller of its two article counts. A tie or no overlap contributes zero. Sum these votes without redistributing a missing source's weight. Cap the absolute sum at the smaller of 1 and 0.20 times the minimum number of distinct sources on any of the 14 days. Use the same position budget on every date and both scopes. The five-article smoothing constant and the five-source budget are round exploratory choices. Leave all earlier rules unchanged.

Removing one whole source changes the unbounded sum by at most 0.20. It changes the cap by at most 0.20. The clipped result is the median of the lower bound, the sum and the upper bound. Moving each of three numbers by at most 0.20 moves their median by at most 0.20. This also applies to losing one entire news week from one source, when its paired vote vanishes. The 50% plus 25% overlay therefore moves by at most 0.05. This limits target position changes, not cumulative wealth changes. The bound presumes frozen deduplication, fixed source identities and the same input scores. It does not cover arbitrary edits to stories or wholesale vendor changes. Check the bound in code for each scenario. Preserve the exposure and price controls.

## Additional model and archive diagnostics

Assess the four sizing rules on the 103-week reference and a separate 104-return interval from January 1, 2020 to December 29, 2021. The earlier interval was chosen for two calendar years and input coverage before replaying these rules on those prices. We inspected the existing archive coverage and label-free model scores. Use the unchanged original VADER, Custom VADER and pretrained FinBERT headline scores. Do not apply CryptoLin-tuned weights to the earlier interval. Its dates overlap training and validation. Off-the-shelf models and the custom dictionary may themselves include information from later years. Interpret this as a mechanical check across inputs, with no claim of historical investability.

Use identical position and fee conventions and each complete single-source exclusion. Check original versus bounded sizing within each model, both for the signal and the overlay. Keep the earlier 14 comparisons unchanged, and keep the archive substitution and overlapping 13-week diagnostics separate. No model or period will be dropped based on its outcome.

## Preprocessing audit after the primary analysis

The main study fixes global deduplication. An actual publisher outage happens upstream.
After seeing the main results, we replayed each deletion before applying the existing
first-occurrence criteria, then repeated the experiment with all keys local to each
source. Compare all seven windows and both scopes. Include sources hidden by global
deduplication. Preserve the main results and label this separate audit as retrospective.

## Locked follow-up on unscored dates, 30 December 2026

The preceding results were visible when this plan was written. No strategy outcomes or
BTC prices from the following periods have been inspected for this follow-up. We checked
sample file structure, dates and headline coverage. This is a retrospective check on
different market dates, with archives selected for availability. Keep it separate from
the first 14 comparisons. Do not change the rule or choose parameters on these dates.

* Use the non-translation [GDELT GKG files](https://blog.gdeltproject.org/gkg-2-0-now-includes-page-titles/)
  starting 8 July 2026. Take exactly the 00, 04, 08, 12, 16 and 20 UTC quarter-hour
  batches each day through 15 December inclusive. This selects 6 of 96 scheduled
  batches per day. Keep a manifest of fetches, including missing files. Use the
  batch timestamp as the observation time. Evaluate all 22 Wednesday returns from
  the 22 July close through the 23 December close. This is a sample of news, not
  a comprehensive or continuously observed feed.
* Compare the same six batches, two contiguous public evaluation snapshots from
  [T. Doyle](https://huggingface.co/datasets/takashi-doyle/crypto-market-news-ai-scored)
  (revisions 7b60c53a and 48a60fd3), and
  [TigZig via Amar Harolikar](https://huggingface.co/datasets/amarharolikar/financial-news-headlines-daily)
  (revision a8f817a9) over exactly four returns from 25 November to 23 December.
  Use the later of observation and publication and the provider's publisher field,
  or GDELT domain. Discard vendor scores, group labels and descriptions. Use only
  eligible article times within each test's two-week history and replay interval.
  Keep these comparisons even if the news position stays flat. The last four weeks
  overlap the 22-week check. The archives may carry the same publishers or stories.
* Apply a fixed case-insensitive whole-word title filter for Bitcoin, BTC, XBT, crypto,
  cryptocurrency, cryptocurrencies, Ethereum, ETH, altcoin, altcoins, blockchain,
  stablecoin, stablecoins, DeFi, Web3, Solana, XRP or Dogecoin. Also run the prior
  Bitcoin-only subset. Use the same normalization, three-seed headline model,
  14-day coverage rule, contrarian signs, smoothing, 50% base, 25% news budget,
  BTC closes and 10 bps fees as before. No imputation or reweighting for outages.
* Use publisher-local deduplication as the principal comparison on these dates.
  Run the original and capped rules on the same input. Check the 5 percentage point
  bound and largest absolute terminal wealth change across all single deletions.
  Compare against the original scaled to the same mean absolute news allocation.
  Flag activity below half the original or an inactive baseline. Also measure
  net return, drawdown, turnover, fixed 50% BTC and full BTC returns. Report
  missing days and exposure. A lower gap caused by near-zero activity is inconclusive.
  Compare the three short-window archives pairwise with prices held fixed, regardless
  of whether their relative wealth gaps improve. No vendor is promoted to the default.

## Sparse coverage follow-up after observing the late-2026 results

The observed-date checks showed low activity. Keep them unchanged. In a separate
ablation, remove just the count smoother and set every paired, non-tied vote to
±0.20, retaining the daily coverage cap. Do not search for a new smoothing
constant. Use exactly the same inputs after publisher-local deduplication. Test
both the 14 earlier comparisons and the eight late-2026 comparisons, report
activity, risk, matched controls, costs and single-source gaps. Preserve all
failures. Also report the mean of the daily coverage ceiling and how much of
the original absolute news size this permits. This is an upper bound for
methods that require every day, go flat on any gap and retain a 0.20
one-deletion bound throughout a chain of deletions.

As a separate test of a whole feed switch, use the three later, common-date
archives in one portfolio alongside the four earlier archives in their own
periods. Compare equal allocations under two outage policies, one that keeps
a missing allocation at zero and one that distributes it to surviving feeds.
Measure single and pair outages for both periods of the earlier four-archive
replay and the late-2026 comparison. For a second dependence check, group
outlets that share identical normalized source IDs across the four earlier
archives, then remove a group everywhere at once. Treat this as a lower
bound on the identity matching problem. Different spellings, syndication,
ownership and correlated events remain unresolved. Do not assume an ID
identifies a corporate entity. Keep all diagnostics separate from the
primary rules and the fixed follow-up.

## Publisher delay diagnostic after the source study, 31 December 2026

All preceding results and dates have been seen. This is an operational stress test, not
an additional holdout or a new trading rule. Freeze the original and capped overlays,
publisher-local deduplication, article scores, 50% base, 25% news budget, target-change
costs of 10 bp, the 14 historical comparisons and eight later comparisons.

* Delay one **nonempty Tuesday batch of one publisher** by 24 hours at a time. Test
  every such combination including warm-up and final Tuesdays, even when it changes
  no position. Freeze news at 00:00 UTC on Wednesday and take the target at the
  Wednesday close as before. A delayed batch is unavailable at the first cutoff.
  Scores and membership after within-source deduplication stay fixed. Move the
  affected counts and score totals, never use a later observation early. No other
  publisher changes. The last batch may arrive outside the sample.
* Compare three ways to handle the same backlog. With **arrival** timing, delayed
  stories count on Wednesday. With **dated** replay, retain their original day once
  available and leave earlier trades alone. With **quarantine**, use an explicit
  external incident flag to omit that publisher from the whole two-week calculation
  at the affected cutoff, then use the recovered, originally dated history. The last
  policy assumes reliable monitoring, original timestamps and complete next-day
  recovery. Do not infer an outage from an empty news day.
* For each combination report the affected targets and worst absolute relative
  ending-wealth gap versus clean history after all fees. Compare the worst target
  shift, how often it exceeds five points and the net range for each policy. Include
  ties and no-op scenarios. A different vote from one publisher can change the
  capped overlay by up to 10 points. Complete omission still has the five-point
  bound. A batch moving to the next week can affect three successive decisions.
  A smaller target change alone need not improve ending wealth.
* Measure incident frequency and alert accuracy separately on future operational
  logs if available. Neither is identifiable from this replay. Do not select a
  policy based on historical returns or overwrite the earlier benchmark.
