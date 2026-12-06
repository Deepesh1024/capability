# Substitution: local removal effect against the pruning fingerprint

Primary: `removal_sq` beyond routing, Holm across layers [0, 12, 24, 36, 47]. Scores as in run_validate_ablation.py --row-normalize ('halves' scores, comparable with the bound).

| Layer | Split-half | ≈ Bound | Room beyond routing | Recovered by substitutes | Substitution vs drop, beyond routing (p) | Local check |
|---|---|---|---|---|---|---|
| 0 | +0.255 | 0.505 | +0.222 (p 0.002) | 19% | +0.005 (0.6762) | 1.4e-02 |
| 12 | +0.420 | 0.648 | +0.204 (p 0.002) | -22% | -0.001 (0.8906) | 2.3e-02 |
| 24 | +0.411 | 0.641 | +0.146 (p 0.002) | -23% | +0.010 (0.3673) | 1.5e-02 |
| 36 | +0.427 | 0.653 | +0.159 (p 0.002) | -18% | +0.012 (0.2854) | 2.3e-02 |
| 47 | +0.443 | 0.666 | +0.313 (p 0.002) | 30% | -0.003 (0.8901) | 5.3e-02 |

| Layer | Predictor | Raw | Beyond routing | p (experts) | Holm p |
|---|---|---|---|---|---|
| 0 | removal_sq * | +0.297 | +0.052 | 0.0515 | 0.1544 |
| 0 | removal_norm | +0.315 | +0.074 | 0.0035 | – |
| 0 | drop_sq | +0.298 | +0.060 | 0.0720 | – |
| 0 | drop_norm | +0.316 | +0.083 | 0.0065 | – |
| 0 | forced_norm | +0.170 | -0.008 | 0.7126 | – |
| 12 | removal_sq * | +0.507 | +0.051 | 0.5827 | 0.5827 |
| 12 | removal_norm | +0.516 | +0.039 | 0.8071 | – |
| 12 | drop_sq | +0.509 | +0.054 | 0.5552 | – |
| 12 | drop_norm | +0.525 | +0.038 | 0.9325 | – |
| 12 | forced_norm | +0.324 | -0.000 | 0.9770 | – |
| 24 | removal_sq * | +0.530 | +0.041 | 0.0580 | 0.1544 |
| 24 | removal_norm | +0.548 | +0.014 | 0.3418 | – |
| 24 | drop_sq | +0.543 | +0.041 | 0.1459 | – |
| 24 | drop_norm | +0.564 | +0.015 | 0.8161 | – |
| 24 | forced_norm | +0.289 | +0.001 | 0.6507 | – |
| 36 | removal_sq * | +0.562 | +0.094 | 0.0010 | 0.0040 |
| 36 | removal_norm | +0.569 | +0.076 | 0.0010 | – |
| 36 | drop_sq | +0.573 | +0.088 | 0.0030 | – |
| 36 | drop_norm | +0.590 | +0.059 | 0.0420 | – |
| 36 | forced_norm | +0.198 | -0.039 | 0.6117 | – |
| 47 | removal_sq * | +0.442 | +0.216 | 0.0005 | 0.0025 |
| 47 | removal_norm | +0.419 | +0.198 | 0.0005 | – |
| 47 | drop_sq | +0.452 | +0.219 | 0.0005 | – |
| 47 | drop_norm | +0.434 | +0.214 | 0.0005 | – |
| 47 | forced_norm | +0.146 | +0.077 | 0.0335 | – |
