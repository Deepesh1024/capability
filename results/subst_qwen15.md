# Substitution: local removal effect against the pruning fingerprint

Primary: `removal_sq` beyond routing, Holm across layers [0, 6, 12, 18, 23]. Scores as in run_validate_ablation.py --row-normalize ('halves' scores, comparable with the bound).

| Layer | Split-half | ≈ Bound | Room beyond routing | Recovered by substitutes | Substitution vs drop, beyond routing (p) | Local check |
|---|---|---|---|---|---|---|
| 0 | +0.140 | 0.374 | +0.114 (p 0.008) | -4% | -0.004 (0.2914) | 4.3e-02 |
| 6 | +0.383 | 0.619 | +0.224 (p 0.002) | 79% | +0.009 (0.4988) | 3.3e-02 |
| 12 | +0.375 | 0.613 | +0.207 (p 0.002) | -13% | -0.003 (0.7006) | 2.7e-02 |
| 18 | +0.315 | 0.561 | +0.236 (p 0.002) | -10% | +0.005 (0.4543) | 4.2e-02 |
| 23 | +0.427 | 0.654 | +0.275 (p 0.002) | -6% | -0.010 (0.4813) | 9.5e-02 |

| Layer | Predictor | Raw | Beyond routing | p (experts) | Holm p |
|---|---|---|---|---|---|
| 0 | removal_sq * | +0.319 | +0.283 | 0.0005 | 0.0025 |
| 0 | removal_norm | +0.297 | +0.285 | 0.0005 | – |
| 0 | drop_sq | +0.323 | +0.282 | 0.0005 | – |
| 0 | drop_norm | +0.298 | +0.273 | 0.0005 | – |
| 0 | forced_norm | +0.200 | +0.204 | 0.0005 | – |
| 6 | removal_sq * | +0.572 | +0.408 | 0.0005 | 0.0025 |
| 6 | removal_norm | +0.563 | +0.438 | 0.0005 | – |
| 6 | drop_sq | +0.578 | +0.401 | 0.0005 | – |
| 6 | drop_norm | +0.562 | +0.419 | 0.0005 | – |
| 6 | forced_norm | +0.511 | +0.329 | 0.0005 | – |
| 12 | removal_sq * | +0.538 | +0.352 | 0.0005 | 0.0025 |
| 12 | removal_norm | +0.521 | +0.344 | 0.0005 | – |
| 12 | drop_sq | +0.533 | +0.352 | 0.0005 | – |
| 12 | drop_norm | +0.505 | +0.316 | 0.0005 | – |
| 12 | forced_norm | +0.379 | +0.251 | 0.0005 | – |
| 18 | removal_sq * | +0.500 | +0.381 | 0.0005 | 0.0025 |
| 18 | removal_norm | +0.476 | +0.395 | 0.0005 | – |
| 18 | drop_sq | +0.485 | +0.375 | 0.0005 | – |
| 18 | drop_norm | +0.486 | +0.366 | 0.0005 | – |
| 18 | forced_norm | +0.361 | +0.335 | 0.0005 | – |
| 23 | removal_sq * | +0.516 | +0.307 | 0.0005 | 0.0025 |
| 23 | removal_norm | +0.541 | +0.367 | 0.0005 | – |
| 23 | drop_sq | +0.514 | +0.312 | 0.0005 | – |
| 23 | drop_norm | +0.527 | +0.342 | 0.0005 | – |
| 23 | forced_norm | +0.313 | +0.314 | 0.0005 | – |
