# Pruning fingerprint: what does the model lose per category when one expert is removed?

Inputs: all per-expert shares (row-normalized).

Scores: mean over experts of the Spearman correlation across the 10 categories between the predictor and the expert's damage shares (z-scored per category across experts). 'Halves' scores are averaged over the two disjoint probe halves, so they are directly comparable with the ceiling. p: expert permutation against the pooled fingerprint; Holm across the primary family (layers [0, 6, 12, 18, 23], non-routing predictors, beyond routing).

## Ceiling and routing

Split-half = agreement of the two noisy halves; bound ≈ √split-half is the most a noise-free predictor can reach against one half. Room beyond routing = split-half agreement after routing is removed.

| Layer | Split-half | ≈ Bound | Room beyond routing | usage | share | routing / bound |
|---|---|---|---|---|---|---|
| 0 | +0.140 | 0.374 | +0.114 (p 0.008) | +0.105 | +0.125 | 33% |
| 6 | +0.383 | 0.619 | +0.224 (p 0.002) | +0.346 | +0.455 | 73% |
| 12 | +0.375 | 0.613 | +0.207 (p 0.002) | +0.420 | +0.440 | 72% |
| 18 | +0.315 | 0.561 | +0.236 (p 0.002) | +0.385 | +0.371 | 69% |
| 23 | +0.427 | 0.654 | +0.275 (p 0.002) | +0.379 | +0.412 | 63% |

## Predictors beyond all routing (primary family marked *)

| Layer | Predictor | Raw | Beyond routing | p (experts) | Holm p |
|---|---|---|---|---|---|
| 0* | forced_norm | +0.200 | +0.204 | 0.0005 | 0.0025 |
| 0* | uniqueness_dir | -0.127 | -0.103 | 0.0120 | – |
| 0* | rw_norm | +0.247 | +0.205 | 0.0005 | – |
| 0* | routed_contribution | +0.263 | +0.205 | 0.0005 | – |
| 0* | uniqueness_rw | -0.179 | -0.147 | 0.0010 | – |
| 6* | forced_norm | +0.511 | +0.329 | 0.0005 | 0.0025 |
| 6* | uniqueness_dir | -0.269 | -0.170 | 0.0005 | – |
| 6* | rw_norm | +0.475 | +0.266 | 0.0005 | – |
| 6* | routed_contribution | +0.509 | +0.288 | 0.0005 | – |
| 6* | uniqueness_rw | -0.466 | -0.238 | 0.0005 | – |
| 12* | forced_norm | +0.379 | +0.251 | 0.0005 | 0.0025 |
| 12* | uniqueness_dir | -0.077 | -0.053 | 0.0335 | – |
| 12* | rw_norm | +0.368 | +0.169 | 0.0005 | – |
| 12* | routed_contribution | +0.479 | +0.207 | 0.0005 | – |
| 12* | uniqueness_rw | -0.212 | -0.026 | 0.2714 | – |
| 18* | forced_norm | +0.361 | +0.335 | 0.0005 | 0.0025 |
| 18* | uniqueness_dir | -0.134 | -0.117 | 0.0005 | – |
| 18* | rw_norm | +0.382 | +0.340 | 0.0005 | – |
| 18* | routed_contribution | +0.476 | +0.363 | 0.0005 | – |
| 18* | uniqueness_rw | -0.131 | -0.065 | 0.0345 | – |
| 23* | forced_norm | +0.313 | +0.314 | 0.0005 | 0.0025 |
| 23* | uniqueness_dir | -0.209 | -0.099 | 0.0030 | – |
| 23* | rw_norm | +0.353 | +0.269 | 0.0005 | – |
| 23* | routed_contribution | +0.486 | +0.280 | 0.0005 | – |
| 23* | uniqueness_rw | -0.221 | -0.111 | 0.0020 | – |
