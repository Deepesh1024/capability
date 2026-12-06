# Substitution: local removal effect against the pruning fingerprint

Primary: `removal_sq` beyond routing, Holm across layers [0, 6, 12, 18, 23]. Scores as in run_validate_ablation.py --row-normalize ('halves' scores, comparable with the bound).

| Layer | Split-half | ≈ Bound | Room beyond routing | Recovered by substitutes | Substitution vs drop, beyond routing (p) | Local check |
|---|---|---|---|---|---|---|
| 0 | +0.231 | 0.480 | +0.122 (p 0.056) | 27% | +0.005 (0.8541) | 1.8e-02 |
| 6 | +0.527 | 0.726 | +0.087 (p 0.152) | 0% | +0.066 (0.3023) | 2.2e-02 |
| 12 | +0.684 | 0.827 | +0.168 (p 0.004) | 32% | +0.063 (0.0575) | 1.9e-02 |
| 18 | +0.544 | 0.738 | +0.045 (p 0.477) | 25% | +0.058 (0.0705) | 1.5e-02 |
| 23 | +0.474 | 0.689 | +0.056 (p 0.381) | 56% | +0.172 (0.0025) | 2.0e-02 |

| Layer | Predictor | Raw | Beyond routing | p (experts) | Holm p |
|---|---|---|---|---|---|
| 0 | removal_sq * | +0.312 | +0.117 | 0.0035 | 0.0140 |
| 0 | removal_norm | +0.364 | +0.171 | 0.0005 | – |
| 0 | drop_sq | +0.309 | +0.120 | 0.0050 | – |
| 0 | drop_norm | +0.348 | +0.149 | 0.0005 | – |
| 0 | forced_norm | +0.289 | +0.121 | 0.1109 | – |
| 6 | removal_sq * | +0.634 | +0.094 | 0.0465 | 0.0760 |
| 6 | removal_norm | +0.684 | +0.112 | 0.0220 | – |
| 6 | drop_sq | +0.631 | +0.025 | 0.3163 | – |
| 6 | drop_norm | +0.659 | +0.013 | 0.4623 | – |
| 6 | forced_norm | +0.396 | -0.114 | 0.0280 | – |
| 12 | removal_sq * | +0.696 | +0.054 | 0.0125 | 0.0375 |
| 12 | removal_norm | +0.700 | +0.055 | 0.0115 | – |
| 12 | drop_sq | +0.693 | +0.023 | 0.1699 | – |
| 12 | drop_norm | +0.697 | +0.042 | 0.0665 | – |
| 12 | forced_norm | +0.526 | -0.069 | 0.0620 | – |
| 18 | removal_sq * | +0.669 | +0.102 | 0.0380 | 0.0760 |
| 18 | removal_norm | +0.699 | +0.083 | 0.0935 | – |
| 18 | drop_sq | +0.684 | +0.071 | 0.2139 | – |
| 18 | drop_norm | +0.707 | +0.065 | 0.2194 | – |
| 18 | forced_norm | +0.257 | +0.074 | 0.0330 | – |
| 23 | removal_sq * | +0.672 | +0.305 | 0.0005 | 0.0025 |
| 23 | removal_norm | +0.691 | +0.340 | 0.0005 | – |
| 23 | drop_sq | +0.641 | +0.171 | 0.0005 | – |
| 23 | drop_norm | +0.670 | +0.166 | 0.0005 | – |
| 23 | forced_norm | -0.084 | -0.070 | 0.6822 | – |
