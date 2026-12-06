# Pruning fingerprint: what does the model lose per category when one expert is removed?

Inputs: all per-expert shares (row-normalized).

Scores: mean over experts of the Spearman correlation across the 10 categories between the predictor and the expert's damage shares (z-scored per category across experts). 'Halves' scores are averaged over the two disjoint probe halves, so they are directly comparable with the ceiling. p: expert permutation against the pooled fingerprint; Holm across the primary family (layers [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], non-routing predictors, beyond routing).

## Ceiling and routing

Split-half = agreement of the two noisy halves; bound ≈ √split-half is the most a noise-free predictor can reach against one half. Room beyond routing = split-half agreement after routing is removed.

| Layer | Split-half | ≈ Bound | Room beyond routing | usage | share | routing / bound |
|---|---|---|---|---|---|---|
| 0 | +0.318 | 0.564 | +0.184 (p 0.002) | +0.382 | +0.368 | 68% |
| 1 | +0.275 | 0.524 | +0.102 (p 0.018) | +0.390 | +0.368 | 74% |
| 2 | +0.413 | 0.642 | +0.207 (p 0.002) | +0.562 | +0.562 | 87% |
| 3 | +0.436 | 0.661 | +0.181 (p 0.002) | +0.578 | +0.560 | 87% |
| 4 | +0.393 | 0.627 | +0.043 (p 0.317) | +0.616 | +0.600 | 98% |
| 5 | +0.419 | 0.648 | +0.034 (p 0.449) | +0.640 | +0.604 | 99% |
| 6 | +0.433 | 0.658 | +0.060 (p 0.180) | +0.630 | +0.607 | 96% |
| 7 | +0.400 | 0.632 | +0.105 (p 0.020) | +0.587 | +0.573 | 93% |
| 8 | +0.398 | 0.631 | +0.153 (p 0.002) | +0.568 | +0.529 | 90% |
| 9 | +0.389 | 0.623 | +0.226 (p 0.002) | +0.549 | +0.503 | 88% |
| 10 | +0.417 | 0.646 | +0.151 (p 0.002) | +0.586 | +0.559 | 91% |
| 11 | +0.452 | 0.672 | +0.135 (p 0.006) | +0.595 | +0.578 | 89% |
| 12 | +0.509 | 0.713 | +0.136 (p 0.004) | +0.607 | +0.564 | 85% |
| 13 | +0.406 | 0.637 | +0.059 (p 0.160) | +0.597 | +0.564 | 94% |
| 14 | +0.477 | 0.691 | +0.144 (p 0.002) | +0.592 | +0.575 | 86% |
| 15 | +0.515 | 0.718 | +0.189 (p 0.002) | +0.558 | +0.566 | 79% |

## Predictors beyond all routing (primary family marked *)

| Layer | Predictor | Raw | Beyond routing | p (experts) | Holm p |
|---|---|---|---|---|---|
| 0* | forced_norm | +0.235 | +0.164 | 0.0005 | 0.0080 |
| 0* | uniqueness_dir | -0.157 | -0.020 | 0.3933 | – |
| 0* | rw_norm | +0.180 | +0.187 | 0.0005 | – |
| 0* | routed_contribution | +0.415 | +0.202 | 0.0005 | – |
| 0* | uniqueness_rw | -0.077 | +0.036 | 0.1214 | – |
| 1* | forced_norm | +0.374 | +0.150 | 0.0005 | 0.0080 |
| 1* | uniqueness_dir | +0.076 | +0.070 | 0.0055 | – |
| 1* | rw_norm | +0.204 | +0.121 | 0.0005 | – |
| 1* | routed_contribution | +0.367 | +0.144 | 0.0005 | – |
| 1* | uniqueness_rw | +0.041 | +0.037 | 0.0700 | – |
| 2* | forced_norm | +0.542 | +0.195 | 0.0005 | 0.0080 |
| 2* | uniqueness_dir | +0.085 | +0.094 | 0.0185 | – |
| 2* | rw_norm | +0.337 | +0.165 | 0.0005 | – |
| 2* | routed_contribution | +0.554 | +0.211 | 0.0005 | – |
| 2* | uniqueness_rw | -0.031 | +0.063 | 0.1174 | – |
| 3* | forced_norm | +0.547 | +0.172 | 0.0005 | 0.0080 |
| 3* | uniqueness_dir | +0.117 | +0.106 | 0.0020 | – |
| 3* | rw_norm | +0.363 | +0.182 | 0.0005 | – |
| 3* | routed_contribution | +0.549 | +0.208 | 0.0005 | – |
| 3* | uniqueness_rw | -0.061 | +0.042 | 0.0515 | – |
| 4* | forced_norm | +0.535 | +0.136 | 0.0005 | 0.0080 |
| 4* | uniqueness_dir | -0.003 | -0.034 | 0.1609 | – |
| 4* | rw_norm | +0.354 | +0.172 | 0.0005 | – |
| 4* | routed_contribution | +0.586 | +0.184 | 0.0005 | – |
| 4* | uniqueness_rw | -0.095 | -0.008 | 0.7921 | – |
| 5* | forced_norm | +0.539 | +0.100 | 0.0010 | 0.0080 |
| 5* | uniqueness_dir | +0.041 | -0.008 | 0.7601 | – |
| 5* | rw_norm | +0.314 | +0.115 | 0.0005 | – |
| 5* | routed_contribution | +0.611 | +0.111 | 0.0005 | – |
| 5* | uniqueness_rw | +0.010 | +0.072 | 0.0715 | – |
| 6* | forced_norm | +0.523 | +0.135 | 0.0005 | 0.0080 |
| 6* | uniqueness_dir | -0.074 | -0.059 | 0.1229 | – |
| 6* | rw_norm | +0.243 | +0.167 | 0.0005 | – |
| 6* | routed_contribution | +0.581 | +0.157 | 0.0005 | – |
| 6* | uniqueness_rw | -0.210 | -0.002 | 0.5862 | – |
| 7* | forced_norm | +0.493 | +0.099 | 0.0050 | 0.0080 |
| 7* | uniqueness_dir | -0.052 | +0.037 | 0.1459 | – |
| 7* | rw_norm | +0.301 | +0.105 | 0.0015 | – |
| 7* | routed_contribution | +0.562 | +0.115 | 0.0015 | – |
| 7* | uniqueness_rw | -0.176 | +0.047 | 0.0895 | – |
| 8* | forced_norm | +0.480 | +0.183 | 0.0005 | 0.0080 |
| 8* | uniqueness_dir | -0.162 | +0.035 | 0.1584 | – |
| 8* | rw_norm | +0.403 | +0.195 | 0.0005 | – |
| 8* | routed_contribution | +0.566 | +0.189 | 0.0005 | – |
| 8* | uniqueness_rw | -0.180 | +0.029 | 0.4308 | – |
| 9* | forced_norm | +0.480 | +0.275 | 0.0005 | 0.0080 |
| 9* | uniqueness_dir | -0.147 | +0.089 | 0.0145 | – |
| 9* | rw_norm | +0.383 | +0.206 | 0.0005 | – |
| 9* | routed_contribution | +0.544 | +0.201 | 0.0005 | – |
| 9* | uniqueness_rw | -0.137 | +0.086 | 0.0075 | – |
| 10* | forced_norm | +0.546 | +0.302 | 0.0005 | 0.0080 |
| 10* | uniqueness_dir | -0.122 | +0.030 | 0.4083 | – |
| 10* | rw_norm | +0.443 | +0.225 | 0.0005 | – |
| 10* | routed_contribution | +0.596 | +0.232 | 0.0005 | – |
| 10* | uniqueness_rw | -0.148 | +0.015 | 0.5112 | – |
| 11* | forced_norm | +0.513 | +0.179 | 0.0005 | 0.0080 |
| 11* | uniqueness_dir | -0.198 | +0.056 | 0.0065 | – |
| 11* | rw_norm | +0.425 | +0.131 | 0.0005 | – |
| 11* | routed_contribution | +0.586 | +0.151 | 0.0005 | – |
| 11* | uniqueness_rw | -0.082 | +0.093 | 0.0075 | – |
| 12* | forced_norm | +0.555 | +0.218 | 0.0005 | 0.0080 |
| 12* | uniqueness_dir | -0.072 | +0.052 | 0.0280 | – |
| 12* | rw_norm | +0.482 | +0.193 | 0.0005 | – |
| 12* | routed_contribution | +0.615 | +0.223 | 0.0005 | – |
| 12* | uniqueness_rw | -0.003 | +0.023 | 0.0460 | – |
| 13* | forced_norm | +0.544 | +0.246 | 0.0005 | 0.0080 |
| 13* | uniqueness_dir | -0.055 | +0.129 | 0.0005 | – |
| 13* | rw_norm | +0.410 | +0.158 | 0.0005 | – |
| 13* | routed_contribution | +0.596 | +0.191 | 0.0005 | – |
| 13* | uniqueness_rw | +0.103 | +0.145 | 0.0005 | – |
| 14* | forced_norm | +0.491 | +0.228 | 0.0005 | 0.0080 |
| 14* | uniqueness_dir | +0.259 | +0.106 | 0.1624 | – |
| 14* | rw_norm | +0.165 | +0.038 | 0.3673 | – |
| 14* | routed_contribution | +0.568 | +0.051 | 0.4243 | – |
| 14* | uniqueness_rw | +0.333 | +0.101 | 0.0200 | – |
| 15* | forced_norm | -0.110 | +0.186 | 0.0005 | 0.0080 |
| 15* | uniqueness_dir | +0.271 | +0.097 | 0.0155 | – |
| 15* | rw_norm | -0.378 | +0.004 | 0.2229 | – |
| 15* | routed_contribution | +0.499 | -0.027 | 0.3273 | – |
| 15* | uniqueness_rw | +0.406 | +0.145 | 0.0005 | – |
