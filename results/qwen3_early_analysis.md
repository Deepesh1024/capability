# Pruning fingerprint: what does the model lose per category when one expert is removed?

Inputs: all per-expert shares (row-normalized).

Scores: mean over experts of the Spearman correlation across the 10 categories between the predictor and the expert's damage shares (z-scored per category across experts). 'Halves' scores are averaged over the two disjoint probe halves, so they are directly comparable with the ceiling. p: expert permutation against the pooled fingerprint; Holm across the primary family (layers [0, 12, 24], forced_norm, beyond routing).

## Ceiling and routing

Split-half = agreement of the two noisy halves; bound ≈ √split-half is the most a noise-free predictor can reach against one half. Room beyond routing = split-half agreement after routing is removed.

| Layer | Split-half | ≈ Bound | Room beyond routing | usage | share | routing / bound |
|---|---|---|---|---|---|---|
| 0 | +0.255 | 0.505 | +0.222 (p 0.002) | +0.261 | +0.299 | 59% |
| 12 | +0.420 | 0.648 | +0.204 (p 0.002) | +0.486 | +0.536 | 83% |
| 24 | +0.411 | 0.641 | +0.146 (p 0.002) | +0.509 | +0.580 | 90% |

## Predictors beyond all routing (primary family marked *)

| Layer | Predictor | Raw | Beyond routing | p (experts) | Holm p |
|---|---|---|---|---|---|
| 0* | forced_norm | +0.170 | -0.008 | 0.7166 | 1.0000 |
| 0* | uniqueness_dir | -0.125 | +0.001 | 0.4790 | – |
| 0* | rw_norm | +0.159 | +0.075 | 0.0299 | – |
| 0* | routed_contribution | +0.277 | +0.056 | 0.1297 | – |
| 0* | uniqueness_rw | -0.156 | -0.033 | 0.1936 | – |
| 12* | forced_norm | +0.324 | -0.000 | 0.9760 | 1.0000 |
| 12* | uniqueness_dir | +0.053 | -0.007 | 0.5349 | – |
| 12* | rw_norm | +0.059 | -0.018 | 0.7525 | – |
| 12* | routed_contribution | +0.459 | +0.024 | 0.5948 | – |
| 12* | uniqueness_rw | -0.120 | -0.009 | 0.6647 | – |
| 24* | forced_norm | +0.289 | +0.001 | 0.6507 | 1.0000 |
| 24* | uniqueness_dir | +0.003 | -0.024 | 0.8623 | – |
| 24* | rw_norm | -0.020 | -0.025 | 0.3792 | – |
| 24* | routed_contribution | +0.511 | +0.022 | 0.4691 | – |
| 24* | uniqueness_rw | -0.128 | -0.024 | 0.2435 | – |
