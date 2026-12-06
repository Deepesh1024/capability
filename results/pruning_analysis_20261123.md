# Pruning fingerprint: what does the model lose per category when one expert is removed?

Scores: mean over experts of the Spearman correlation across the 10 categories between the predictor and the expert's damage shares (z-scored per category across experts). 'Halves' scores are averaged over the two disjoint probe halves, so they are directly comparable with the ceiling. p: expert permutation against the pooled fingerprint; Holm across the primary family (layers [12, 13, 14, 15], non-routing predictors, beyond routing).

## Ceiling and routing

| Layer | Ceiling (split-half) | Room beyond routing | usage | share | routing / ceiling |
|---|---|---|---|---|---|
| 8 | +0.354 | +0.027 (p 0.952) | +0.541 | +0.567 | 160% |
| 12 | +0.378 | +0.089 (p 0.068) | +0.545 | +0.522 | 144% |
| 13 | +0.326 | +0.026 (p 0.727) | +0.535 | +0.525 | 164% |
| 14 | +0.380 | +0.020 (p 0.836) | +0.551 | +0.540 | 145% |
| 15 | +0.394 | +0.111 (p 0.200) | +0.464 | +0.482 | 122% |

## Predictors beyond all routing (primary family marked *)

| Layer | Predictor | Raw | Beyond routing | p (experts) | Holm p |
|---|---|---|---|---|---|
| 8 | forced_norm | +0.527 | +0.122 | 0.0040 | – |
| 8 | uniqueness_dir | -0.179 | -0.077 | 0.0515 | – |
| 8 | rw_norm | +0.437 | -0.053 | 0.3978 | – |
| 8 | routed_contribution | +0.568 | -0.021 | 0.9765 | – |
| 8 | uniqueness_rw | -0.153 | -0.087 | 0.0400 | – |
| 12* | forced_norm | +0.560 | +0.231 | 0.0005 | 0.0100 |
| 12* | uniqueness_dir | -0.060 | +0.071 | 0.1039 | 0.9355 |
| 12* | rw_norm | +0.448 | +0.122 | 0.0015 | 0.0240 |
| 12* | routed_contribution | +0.511 | +0.040 | 0.5267 | 1.0000 |
| 12* | uniqueness_rw | +0.011 | +0.025 | 0.3343 | 1.0000 |
| 13* | forced_norm | +0.517 | +0.197 | 0.0005 | 0.0100 |
| 13* | uniqueness_dir | -0.088 | +0.113 | 0.0005 | 0.0100 |
| 13* | rw_norm | +0.414 | +0.087 | 0.0145 | 0.1739 |
| 13* | routed_contribution | +0.516 | +0.062 | 0.2724 | 1.0000 |
| 13* | uniqueness_rw | +0.100 | +0.047 | 0.1629 | 1.0000 |
| 14* | forced_norm | +0.508 | +0.154 | 0.0005 | 0.0100 |
| 14* | uniqueness_dir | +0.293 | +0.156 | 0.0055 | 0.0715 |
| 14* | rw_norm | +0.175 | +0.065 | 0.0650 | 0.6497 |
| 14* | routed_contribution | +0.521 | +0.018 | 0.5807 | 1.0000 |
| 14* | uniqueness_rw | +0.391 | +0.100 | 0.0035 | 0.0490 |
| 15* | forced_norm | -0.111 | +0.007 | 0.3108 | 1.0000 |
| 15* | uniqueness_dir | +0.246 | -0.028 | 0.2329 | 1.0000 |
| 15* | rw_norm | -0.370 | -0.119 | 0.0020 | 0.0300 |
| 15* | routed_contribution | +0.402 | -0.096 | 0.0420 | 0.4618 |
| 15* | uniqueness_rw | +0.359 | +0.024 | 0.4368 | 1.0000 |
