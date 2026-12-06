# Pruning fingerprint: what does the model lose per category when one expert is removed?

Inputs: all per-expert shares (row-normalized).

Scores: mean over experts of the Spearman correlation across the 10 categories between the predictor and the expert's damage shares (z-scored per category across experts). 'Halves' scores are averaged over the two disjoint probe halves, so they are directly comparable with the ceiling. p: expert permutation against the pooled fingerprint; Holm across the primary family (layers [0, 6, 12, 18, 23], forced_norm, beyond routing).

## Ceiling and routing

Split-half = agreement of the two noisy halves; bound ≈ √split-half is the most a noise-free predictor can reach against one half. Room beyond routing = split-half agreement after routing is removed.

| Layer | Split-half | ≈ Bound | Room beyond routing | usage | share | routing / bound |
|---|---|---|---|---|---|---|
| 0 | +0.231 | 0.480 | +0.122 (p 0.056) | +0.322 | +0.310 | 67% |
| 6 | +0.527 | 0.726 | +0.087 (p 0.152) | +0.647 | +0.688 | 95% |
| 12 | +0.684 | 0.827 | +0.168 (p 0.004) | +0.673 | +0.705 | 85% |
| 18 | +0.544 | 0.738 | +0.045 (p 0.477) | +0.614 | +0.702 | 95% |
| 23 | +0.474 | 0.689 | +0.056 (p 0.381) | +0.563 | +0.656 | 95% |

## Predictors beyond all routing (primary family marked *)

| Layer | Predictor | Raw | Beyond routing | p (experts) | Holm p |
|---|---|---|---|---|---|
| 0* | forced_norm | +0.289 | +0.121 | 0.1109 | 0.2219 |
| 0* | uniqueness_dir | -0.255 | -0.080 | 0.3863 | – |
| 0* | rw_norm | +0.213 | +0.095 | 0.0600 | – |
| 0* | routed_contribution | +0.315 | +0.077 | 0.1664 | – |
| 0* | uniqueness_rw | -0.151 | +0.033 | 0.3533 | – |
| 6* | forced_norm | +0.396 | -0.114 | 0.0280 | 0.1399 |
| 6* | uniqueness_dir | -0.215 | +0.133 | 0.0045 | – |
| 6* | rw_norm | +0.373 | -0.056 | 0.4198 | – |
| 6* | routed_contribution | +0.612 | -0.050 | 0.4813 | – |
| 6* | uniqueness_rw | -0.194 | +0.142 | 0.0010 | – |
| 12* | forced_norm | +0.526 | -0.069 | 0.0620 | 0.1859 |
| 12* | uniqueness_dir | -0.348 | -0.018 | 0.8181 | – |
| 12* | rw_norm | +0.488 | -0.024 | 0.5902 | – |
| 12* | routed_contribution | +0.672 | +0.007 | 0.5832 | – |
| 12* | uniqueness_rw | -0.316 | -0.016 | 0.2769 | – |
| 18* | forced_norm | +0.257 | +0.074 | 0.0330 | 0.1399 |
| 18* | uniqueness_dir | -0.113 | -0.014 | 0.6877 | – |
| 18* | rw_norm | +0.153 | +0.051 | 0.1904 | – |
| 18* | routed_contribution | +0.621 | +0.089 | 0.0650 | – |
| 18* | uniqueness_rw | +0.047 | +0.012 | 0.3738 | – |
| 23* | forced_norm | -0.084 | -0.070 | 0.6822 | 0.6822 |
| 23* | uniqueness_dir | +0.044 | +0.114 | 0.2399 | – |
| 23* | rw_norm | +0.009 | -0.135 | 0.0170 | – |
| 23* | routed_contribution | +0.548 | -0.138 | 0.0330 | – |
| 23* | uniqueness_rw | +0.214 | +0.139 | 0.0345 | – |
