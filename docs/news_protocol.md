# Historical news experiment design

This plan separates **tone** from **community reaction**. Decisions below were fixed before scoring the final test labels. During development, the original DLT validation scores were already known. Comparing a headline with a headline plus description on DLT is exploratory.

## Three independent inputs

| Source | Question | Train | Validation | Held out |
| --- | --- | ---: | ---: | ---: |
| [CryptoLin](https://github.com/manoelgadi/CryptoLin) | Does the headline sound negative, neutral or positive to human readers? | through Jun 2021 · 1,118 | Jul–Sep 2021 · 621 | Oct 2021–Jan 25, 2022 · 943 |
| [DLT-Sentiment-News](https://huggingface.co/datasets/ExponentialScience/DLT-Sentiment-News) | Does text agree with the published community direction label? | 2021–23 · 18,368 | Jan–Jun 2024 · 1,720 | Jul 2024–May 23, 2025 · 2,945 |
| [CoinDesk Data via CryptoCompare, archived by M. Fakhari](https://huggingface.co/datasets/maryamfakhari/crypto-news-coindesk-2020-2025) | Can the pipeline score a historical feed and produce time-aligned BTC indices? | No label fitting | No model selection | Descriptive replay |

Treat timestamps without a zone as UTC. Retain the first occurrence by date and ID, discarding repeated ID, normalized headline or nonempty canonical article URL. Deduplicate before splitting, without labels. Check repeated or near-repeated stories across windows separately. No cross-corpus training. The archives can contain the same stories. Do not add the three counts as if they were unique.

CryptoLin's final consensus uses three human annotations, with special handling for opposing votes. Only the headline enters a classifier. Ignore all model scores, abnormal returns and text spans already supplied in its CSV. A headline may be neutral even if its readers are excited.

DLT's published labels use reader votes and corpus-derived thresholds. They can reflect selection, engagement, delayed reactions and label construction. A directional vote split of 3 to 1 need not have a bullish label. Never use votes, reactions, returns, timestamps, links or source as text features. Use vote counts only to audit labels. These historical labels cannot establish what a live trader knew.

## Primary comparisons

1. Compare the original NLTK VADER, VADER plus the repository's unmodified custom dictionary, and [ProsusAI FinBERT](https://huggingface.co/ProsusAI/finbert) on identical cleaned headlines. Use all retained rows including neutral items. Keep negations, case and punctuation. Apply the standard inclusive compound thresholds ±0.05 or argmax over mapped FinBERT logits. Record the effect of joining compound terms as a separate variant.
2. Report the fixed models separately from every supervised variant. Compare a training-majority reference, training-only VADER cutoff search, text-only TF–IDF logistic regression, score calibration, and FinBERT fine-tuning. No DLT-fitted model may be evaluated as a historical CryptoLin predictor. No tuning on the archive.
3. Primary metric is unweighted three-class macro-F1 (zero for an undefined class). Also show accuracy, precision, recall, per-class support, prediction counts, confusion matrices and disagreement. Pairwise intervals resample calendar weeks with replacement using the same 5,000 draws across models. Report 2.5th and 97.5th percentiles. Intervals are descriptive, with no multiplicity adjustment. The shortest test has few weeks.
4. Keep headline-only training and test runs as the primary comparison. DLT headline plus description is a separate sensitivity check, limited to 128 WordPieces for FinBERT versus 64 for titles. Include the truncation count. Do not impute missing descriptions with labels or other articles.

## Tuning and selection

- Use only training labels to estimate parameters, class weights, vectorizers and lower-level thresholds. Use the validation window to choose a recipe by macro-F1. Keep later labels out of tuning and model selection. Save the recipes, validation predictions and checkpoint hashes before the final test. Report the original three models even if a tuned model performs worse.
- Explore unweighted, inverse square root and balanced cross-entropy, learning rates in the range 5e-6 to 5e-5, different numbers of trainable encoder blocks and a frozen-encoder control. Include replicates of the strongest configurations with multiple random seeds. Use validation macro-F1 for checkpoint selection. When averaging probabilities, select the recipe on validation and report the full seed list. Do not select a seed using test results.
- Evaluate simple word and character features and a learned combination of frozen baseline scores as cost controls. Choose the best supervised headline candidate per task on validation. Held-out scores are read once the selection is recorded. A model that wins on one target need not win on another.
- Inspect calendar slices and BTC mentions, unanimous human votes, higher vote counts and a symmetric vote-margin alternative (at least three directional votes, margin ≥ 0.5 or ≤ −0.5, otherwise neutral). Use these checks for interpretation only. Do not use any slice to select a model.

## Market replay

Use raw, fixed models on the unlabeled archive. Restrict the main BTC overlap to 2023–2024. Average headline scores by UTC day, then average days by Wednesday-ending week. Show coverage and gaps. Use a full-day information buffer before the Wednesday close and apply a position at most once to the next weekly return. Report the assumptions for missing data and turnover. Any correlations or simulated returns are descriptive. Do not optimize trading rules using these returns. No evidence here establishes a profitable, deployable strategy.

## Replication decisions after the pilot, before evaluating either test

The seed-17 pilot suggested the last two, four or eight blocks. Repeat those three headline configurations with seeds 17, 42 and 97. Keep the best validation checkpoint per seed, breaking epoch ties in favor of the earliest epoch. Average the three probability vectors in a configuration and rank the resulting predictions by validation macro-F1. Use the full seed set for every tuned headline result. Select supervised controls within families using the same metric and grid order to break ties. The DLT summary check uses four blocks, balanced loss and learning rate 1e-5.

Keep intermediate scores and checkpoint hashes in the local selection file. Publish the selected configuration, validation summaries, test aggregates and differences. Treat quantitative slices and probability reliability bins as diagnostics. Check near-repeats against both earlier windows using token-set Jaccard similarity of at least 0.85. Training never uses these similarity scores. Apply a block bootstrap to whole evaluation weeks, preserving partial boundary weeks. Zero-denominator class F1 is zero even in small slices.

For the legacy coverage audit, use the complete December 2024 subset of the deduplicated archive. Compare decisions on the original body and original combined text, including neutral and length filters. This measures coverage and changes in decisions, with no accuracy claim. The alternate, fine-tuned historical replay is restricted to CryptoLin models and dates after its last observation. Keep this extension separate from the fixed-model replay.

## Input sensitivity check

The development procedure selected two blocks for the DLT headline benchmark.
To avoid attributing a difference in trainable layers to the description,
the exploratory input comparison uses the four-block, balanced, 1e-5 recipe
from the original shortlist on both sides. It pairs each test ID with itself
and uses the same three seeds. The two headline results are therefore distinct.
Keep the original headline benchmark unchanged. The longer input has a
128-token limit, while titles have a 64-token limit. The comparison includes
that token-budget difference and each input's validation-selected epochs.
