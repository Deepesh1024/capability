# Pruning fingerprint: what does the model lose per category when one expert is removed?

Inputs: all per-expert shares (row-normalized).

Scores: mean over experts of the Spearman correlation across the 10 categories between the predictor and the expert's damage shares (z-scored per category across experts). 'Halves' scores are averaged over the two disjoint probe halves, so they are directly comparable with the ceiling. p: expert permutation against the pooled fingerprint; Holm across the primary family (layers [1, 7, 13, 20, 26], non-routing predictors, beyond routing).

## Ceiling and routing

Split-half = agreement of the two noisy halves; bound ≈ √split-half is the most a noise-free predictor can reach against one half. Room beyond routing = split-half agreement after routing is removed.

| Layer | Split-half | ≈ Bound | Room beyond routing | usage | share | routing / bound |
|---|---|---|---|---|---|---|
| 1 | +0.382 | 0.618 | +0.264 (p 0.002) | +0.408 | +0.361 | 66% |
| 7 | +0.384 | 0.619 | +0.213 (p 0.002) | +0.514 | +0.489 | 83% |
| 13 | +0.379 | 0.616 | +0.277 (p 0.002) | +0.479 | +0.489 | 79% |
| 20 | +0.482 | 0.694 | +0.334 (p 0.002) | +0.493 | +0.445 | 71% |
| 26 | +0.382 | 0.618 | +0.221 (p 0.002) | +0.464 | +0.424 | 75% |

## Predictors beyond all routing (primary family marked *)

| Layer | Predictor | Raw | Beyond routing | p (experts) | Holm p |
|---|---|---|---|---|---|
| 1* | forced_norm | +0.386 | +0.262 | 0.0005 | 0.0025 |
| 1* | uniqueness_dir | -0.098 | -0.037 | 0.5392 | – |
| 1* | rw_norm | +0.412 | +0.307 | 0.0005 | – |
| 1* | routed_contribution | +0.467 | +0.315 | 0.0005 | – |
| 1* | uniqueness_rw | -0.241 | -0.146 | 0.0005 | – |
| 7* | forced_norm | +0.511 | +0.287 | 0.0005 | 0.0025 |
| 7* | uniqueness_dir | -0.119 | -0.115 | 0.0665 | – |
| 7* | rw_norm | +0.506 | +0.324 | 0.0005 | – |
| 7* | routed_contribution | +0.548 | +0.322 | 0.0005 | – |
| 7* | uniqueness_rw | -0.285 | -0.138 | 0.0035 | – |
| 13* | forced_norm | +0.420 | +0.266 | 0.0005 | 0.0025 |
| 13* | uniqueness_dir | -0.092 | -0.042 | 0.2409 | – |
| 13* | rw_norm | +0.429 | +0.292 | 0.0005 | – |
| 13* | routed_contribution | +0.530 | +0.311 | 0.0005 | – |
| 13* | uniqueness_rw | -0.128 | +0.010 | 0.9535 | – |
| 20* | forced_norm | +0.296 | +0.324 | 0.0005 | 0.0025 |
| 20* | uniqueness_dir | -0.083 | -0.087 | 0.0345 | – |
| 20* | rw_norm | +0.433 | +0.327 | 0.0005 | – |
| 20* | routed_contribution | +0.534 | +0.369 | 0.0005 | – |
| 20* | uniqueness_rw | -0.087 | -0.050 | 0.2144 | – |
| 26* | forced_norm | +0.320 | +0.199 | 0.0005 | 0.0025 |
| 26* | uniqueness_dir | -0.053 | +0.022 | 0.9915 | – |
| 26* | rw_norm | +0.369 | +0.287 | 0.0005 | – |
| 26* | routed_contribution | +0.504 | +0.309 | 0.0005 | – |
| 26* | uniqueness_rw | -0.088 | -0.054 | 0.1709 | – |
