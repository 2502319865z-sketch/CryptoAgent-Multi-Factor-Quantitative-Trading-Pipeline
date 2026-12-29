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
