# Pruning fingerprint: what does the model lose per category when one expert is removed?

Inputs: all per-expert shares (row-normalized).

Scores: mean over experts of the Spearman correlation across the 10 categories between the predictor and the expert's damage shares (z-scored per category across experts). 'Halves' scores are averaged over the two disjoint probe halves, so they are directly comparable with the ceiling. p: expert permutation against the pooled fingerprint; Holm across the primary family (layers [12, 13, 14, 15], non-routing predictors, beyond routing).

## Ceiling and routing

Split-half = agreement of the two noisy halves; bound ≈ √split-half is the most a noise-free predictor can reach against one half. Room beyond routing = split-half agreement after routing is removed.

| Layer | Split-half | ≈ Bound | Room beyond routing | usage | share | routing / bound |
|---|---|---|---|---|---|---|
| 8 | +0.449 | 0.670 | +0.149 (p 0.002) | +0.615 | +0.560 | 92% |
| 12 | +0.463 | 0.681 | +0.142 (p 0.002) | +0.603 | +0.577 | 89% |
| 13 | +0.407 | 0.638 | +0.110 (p 0.014) | +0.605 | +0.558 | 95% |
| 14 | +0.506 | 0.711 | +0.173 (p 0.002) | +0.607 | +0.583 | 85% |
| 15 | +0.421 | 0.649 | +0.159 (p 0.006) | +0.547 | +0.546 | 84% |

## Predictors beyond all routing (primary family marked *)

| Layer | Predictor | Raw | Beyond routing | p (experts) | Holm p |
|---|---|---|---|---|---|
| 8 | forced_norm | +0.523 | +0.226 | 0.0005 | – |
| 8 | uniqueness_dir | -0.177 | +0.030 | 0.0830 | – |
| 8 | rw_norm | +0.444 | +0.217 | 0.0005 | – |
| 8 | routed_contribution | +0.612 | +0.221 | 0.0005 | – |
| 8 | uniqueness_rw | -0.196 | +0.011 | 0.3933 | – |
| 12* | forced_norm | +0.571 | +0.182 | 0.0005 | 0.0100 |
| 12* | uniqueness_dir | -0.022 | +0.088 | 0.0005 | 0.0100 |
| 12* | rw_norm | +0.468 | +0.161 | 0.0005 | 0.0100 |
| 12* | routed_contribution | +0.605 | +0.178 | 0.0005 | 0.0100 |
| 12* | uniqueness_rw | +0.024 | +0.052 | 0.0335 | 0.1674 |
| 13* | forced_norm | +0.533 | +0.197 | 0.0005 | 0.0100 |
| 13* | uniqueness_dir | -0.079 | +0.085 | 0.0055 | 0.0330 |
| 13* | rw_norm | +0.401 | +0.123 | 0.0005 | 0.0100 |
| 13* | routed_contribution | +0.587 | +0.166 | 0.0005 | 0.0100 |
| 13* | uniqueness_rw | +0.078 | +0.109 | 0.0010 | 0.0100 |
| 14* | forced_norm | +0.501 | +0.214 | 0.0005 | 0.0100 |
| 14* | uniqueness_dir | +0.308 | +0.150 | 0.0020 | 0.0180 |
| 14* | rw_norm | +0.143 | +0.030 | 0.2429 | 0.7286 |
| 14* | routed_contribution | +0.585 | +0.051 | 0.1344 | 0.5377 |
| 14* | uniqueness_rw | +0.363 | +0.100 | 0.0030 | 0.0210 |
| 15* | forced_norm | -0.120 | +0.173 | 0.0005 | 0.0100 |
| 15* | uniqueness_dir | +0.277 | +0.144 | 0.0025 | 0.0200 |
| 15* | rw_norm | -0.379 | +0.023 | 0.7526 | 1.0000 |
| 15* | routed_contribution | +0.488 | -0.021 | 0.8781 | 1.0000 |
| 15* | uniqueness_rw | +0.400 | +0.149 | 0.0005 | 0.0100 |
