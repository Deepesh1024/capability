# Pruning fingerprint: what does the model lose per category when one expert is removed?

Inputs: all per-expert shares (row-normalized).

Scores: mean over experts of the Spearman correlation across the 10 categories between the predictor and the expert's damage shares (z-scored per category across experts). 'Halves' scores are averaged over the two disjoint probe halves, so they are directly comparable with the ceiling. p: expert permutation against the pooled fingerprint; Holm across the primary family (layers [4, 8, 12], forced_norm, beyond routing).

## Ceiling and routing

Split-half = agreement of the two noisy halves; bound ≈ √split-half is the most a noise-free predictor can reach against one half. Room beyond routing = split-half agreement after routing is removed.

| Layer | Split-half | ≈ Bound | Room beyond routing | usage | share | routing / bound |
|---|---|---|---|---|---|---|
| 4 | +0.420 | 0.648 | +0.212 (p 0.002) | +0.571 | +0.537 | 88% |
| 8 | +0.466 | 0.683 | +0.302 (p 0.002) | +0.563 | +0.499 | 83% |
| 12 | +0.495 | 0.704 | +0.178 (p 0.002) | +0.591 | +0.535 | 84% |

## Predictors beyond all routing (primary family marked *)

| Layer | Predictor | Raw | Beyond routing | p (experts) | Holm p |
|---|---|---|---|---|---|
| 4* | forced_norm | +0.508 | +0.143 | 0.0005 | 0.0015 |
| 4* | uniqueness_dir | +0.012 | -0.043 | 0.3573 | – |
| 4* | rw_norm | +0.355 | +0.208 | 0.0005 | – |
| 4* | routed_contribution | +0.533 | +0.200 | 0.0005 | – |
| 4* | uniqueness_rw | -0.060 | -0.044 | 0.1629 | – |
| 8* | forced_norm | +0.467 | +0.224 | 0.0005 | 0.0015 |
| 8* | uniqueness_dir | -0.165 | +0.027 | 0.3663 | – |
| 8* | rw_norm | +0.399 | +0.207 | 0.0005 | – |
| 8* | routed_contribution | +0.554 | +0.202 | 0.0005 | – |
| 8* | uniqueness_rw | -0.175 | +0.018 | 0.4248 | – |
| 12* | forced_norm | +0.539 | +0.255 | 0.0005 | 0.0015 |
| 12* | uniqueness_dir | -0.104 | +0.053 | 0.0325 | – |
| 12* | rw_norm | +0.491 | +0.197 | 0.0005 | – |
| 12* | routed_contribution | +0.608 | +0.207 | 0.0005 | – |
| 12* | uniqueness_rw | -0.022 | +0.035 | 0.0950 | – |
