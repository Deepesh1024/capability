# Reviewer-requested checks: is response strength just one per-expert scale factor?

## 1. Spectrum of the experts x categories response-strength matrix

| Layer | Top-1 share (raw) | Effective rank (raw) | Top-1 share (scale removed) | Effective rank (scale removed) |
|---|---|---|---|---|
| 8 | 99.8% | 1.02 | 56.1% | 4.05 |
| 12 | 99.3% | 1.05 | 46.2% | 4.54 |
| 13 | 99.3% | 1.05 | 49.3% | 4.91 |
| 14 | 99.5% | 1.04 | 41.5% | 5.30 |
| 15 | 99.7% | 1.02 | 47.0% | 4.59 |

## 2. Does the category-specific part predict the pruning fingerprint beyond routing?

Profile test against the pooled fingerprint, all routing removed, expert permutation. 'As pre-registered' uses raw predictor and controls; 'scale removed' turns the predictor and the routing controls into per-expert shares like the target; 'rank-1 removed' also removes the common category profile.

| Layer | As pre-registered | p | Scale removed | p | Rank-1 removed | p |
|---|---|---|---|---|---|---|
| 8 | +0.148 | 0.0040 | +0.353 | 0.0005 | +0.352 | 0.0005 |
| 12 | +0.295 | 0.0005 | +0.207 | 0.0005 | +0.208 | 0.0005 |
| 13 | +0.267 | 0.0005 | +0.255 | 0.0005 | +0.258 | 0.0005 |
| 14 | +0.177 | 0.0005 | +0.269 | 0.0005 | +0.267 | 0.0005 |
| 15 | +0.049 | 0.3108 | +0.225 | 0.0005 | +0.225 | 0.0005 |

## 3. One-number baseline: total pruning damage per expert

| Layer | usage | share | mean norm (1 number) | mean norm beyond usage+share | p |
|---|---|---|---|---|---|
| 8 | +0.405 | +0.698 | +0.404 | +0.193 | 0.1314 |
| 12 | +0.313 | +0.455 | +0.428 | +0.343 | 0.0080 |
| 13 | +0.421 | +0.692 | +0.583 | +0.310 | 0.0155 |
| 14 | +0.364 | +0.569 | +0.466 | +0.329 | 0.0100 |
| 15 | +0.393 | +0.609 | +0.400 | +0.230 | 0.0665 |

Exploratory checks requested in review; not part of a pre-registration.
