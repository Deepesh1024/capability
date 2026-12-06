# Pruning fingerprint: what does the model lose per category when one expert is removed?

Inputs: all per-expert shares (row-normalized).

Scores: mean over experts of the Spearman correlation across the 10 categories between the predictor and the expert's damage shares (z-scored per category across experts). 'Halves' scores are averaged over the two disjoint probe halves, so they are directly comparable with the ceiling. p: expert permutation against the pooled fingerprint; Holm across the primary family (layers [4, 8, 12], forced_norm, beyond routing).

## Ceiling and routing

Split-half = agreement of the two noisy halves; bound ≈ √split-half is the most a noise-free predictor can reach against one half. Room beyond routing = split-half agreement after routing is removed.

| Layer | Split-half | ≈ Bound | Room beyond routing | usage | share | routing / bound |
|---|---|---|---|---|---|---|
| 4 | +0.393 | 0.627 | +0.043 (p 0.317) | +0.616 | +0.600 | 98% |
| 8 | +0.398 | 0.631 | +0.153 (p 0.002) | +0.568 | +0.529 | 90% |
| 12 | +0.509 | 0.713 | +0.136 (p 0.004) | +0.607 | +0.564 | 85% |

## Predictors beyond all routing (primary family marked *)

| Layer | Predictor | Raw | Beyond routing | p (experts) | Holm p |
|---|---|---|---|---|---|
| 4* | forced_norm | +0.535 | +0.136 | 0.0005 | 0.0015 |
| 4* | uniqueness_dir | -0.003 | -0.034 | 0.1609 | – |
| 4* | rw_norm | +0.354 | +0.172 | 0.0005 | – |
| 4* | routed_contribution | +0.586 | +0.184 | 0.0005 | – |
| 4* | uniqueness_rw | -0.095 | -0.008 | 0.7921 | – |
| 8* | forced_norm | +0.480 | +0.183 | 0.0005 | 0.0015 |
| 8* | uniqueness_dir | -0.162 | +0.035 | 0.1584 | – |
| 8* | rw_norm | +0.403 | +0.195 | 0.0005 | – |
| 8* | routed_contribution | +0.566 | +0.189 | 0.0005 | – |
| 8* | uniqueness_rw | -0.180 | +0.029 | 0.4308 | – |
| 12* | forced_norm | +0.555 | +0.218 | 0.0005 | 0.0015 |
| 12* | uniqueness_dir | -0.072 | +0.052 | 0.0280 | – |
| 12* | rw_norm | +0.482 | +0.193 | 0.0005 | – |
| 12* | routed_contribution | +0.615 | +0.223 | 0.0005 | – |
| 12* | uniqueness_rw | -0.003 | +0.023 | 0.0460 | – |
