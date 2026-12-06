# Substitution: local removal effect against the pruning fingerprint

Primary: `removal_sq` beyond routing, Holm across layers [1, 7, 13, 20, 26]. Scores as in run_validate_ablation.py --row-normalize ('halves' scores, comparable with the bound).

| Layer | Split-half | ≈ Bound | Room beyond routing | Recovered by substitutes | Substitution vs drop, beyond routing (p) | Local check |
|---|---|---|---|---|---|---|
| 1 | +0.382 | 0.618 | +0.264 (p 0.002) | -5% | +0.010 (0.1494) | 2.9e-02 |
| 7 | +0.384 | 0.619 | +0.213 (p 0.002) | -11% | +0.015 (0.0620) | 2.5e-02 |
| 13 | +0.379 | 0.616 | +0.277 (p 0.002) | -12% | +0.027 (0.0110) | 2.0e-02 |
| 20 | +0.482 | 0.694 | +0.334 (p 0.002) | -7% | +0.032 (0.0020) | 4.5e-02 |
| 26 | +0.382 | 0.618 | +0.221 (p 0.002) | 13% | -0.008 (0.7816) | 1.2e-01 |

| Layer | Predictor | Raw | Beyond routing | p (experts) | Holm p |
|---|---|---|---|---|---|
| 1 | removal_sq * | +0.487 | +0.333 | 0.0005 | 0.0025 |
| 1 | removal_norm | +0.493 | +0.331 | 0.0005 | – |
| 1 | drop_sq | +0.486 | +0.324 | 0.0005 | – |
| 1 | drop_norm | +0.482 | +0.328 | 0.0005 | – |
| 1 | forced_norm | +0.386 | +0.262 | 0.0005 | – |
| 7 | removal_sq * | +0.598 | +0.343 | 0.0005 | 0.0025 |
| 7 | removal_norm | +0.560 | +0.404 | 0.0005 | – |
| 7 | drop_sq | +0.590 | +0.330 | 0.0005 | – |
| 7 | drop_norm | +0.565 | +0.343 | 0.0005 | – |
| 7 | forced_norm | +0.511 | +0.287 | 0.0005 | – |
| 13 | removal_sq * | +0.530 | +0.333 | 0.0005 | 0.0025 |
| 13 | removal_norm | +0.539 | +0.400 | 0.0005 | – |
| 13 | drop_sq | +0.525 | +0.314 | 0.0005 | – |
| 13 | drop_norm | +0.521 | +0.322 | 0.0005 | – |
| 13 | forced_norm | +0.420 | +0.266 | 0.0005 | – |
| 20 | removal_sq * | +0.501 | +0.269 | 0.0005 | 0.0025 |
| 20 | removal_norm | +0.507 | +0.406 | 0.0005 | – |
| 20 | drop_sq | +0.471 | +0.237 | 0.0005 | – |
| 20 | drop_norm | +0.486 | +0.283 | 0.0005 | – |
| 20 | forced_norm | +0.296 | +0.324 | 0.0005 | – |
| 26 | removal_sq * | +0.490 | +0.288 | 0.0005 | 0.0025 |
| 26 | removal_norm | +0.525 | +0.355 | 0.0005 | – |
| 26 | drop_sq | +0.484 | +0.285 | 0.0005 | – |
| 26 | drop_norm | +0.503 | +0.311 | 0.0005 | – |
| 26 | forced_norm | +0.320 | +0.199 | 0.0005 | – |
