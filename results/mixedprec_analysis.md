# Mixed-precision experts against pruning and uniform quantisation

## Target: law (64 target questions, 576 others)

Positive difference = the first condition is closer to the original model (lower KL).

| Test | KL difference | p |
|---|---|---|
| MP1 tiered vs prune (target) | +0.58697 | 0.0001 |
| MP2 tiered vs prune (other domains) | +0.82139 | 0.0001 |
| MP3 tiered vs random (target) | -0.01350 | 0.0001 |
| MP4 tiered vs uniform 8-bit (target) | -0.05831 | 0.0001 |
| 8-bit rule: two_tier vs tiered (target) | -0.00000 | 0.9718 |

Original accuracy: target 0.516, other 0.498.

| Condition | Expert memory | KL target | KL other | Accuracy target | Accuracy other |
|---|---|---|---|---|---|
| tiered | 66.4% | 0.0597 | 0.0814 | 0.484 | 0.483 |
| two_tier | 70.3% | 0.0597 | 0.0814 | 0.469 | 0.493 |
| prune | 66.5% | 0.6467 | 0.9028 | 0.375 | 0.366 |
| random_s0 | 66.4% | 0.0546 | 0.0701 | 0.453 | 0.507 |
| random_s1 | 66.4% | 0.0125 | 0.0141 | 0.500 | 0.497 |
| random_s2 | 66.4% | 0.0715 | 0.0901 | 0.453 | 0.497 |
| uniform8 | 51.6% | 0.0014 | 0.0014 | 0.516 | 0.498 |
| uniform4 | 26.6% | 0.0834 | 0.1035 | 0.484 | 0.503 |

## Target: math (64 target questions, 576 others)

Positive difference = the first condition is closer to the original model (lower KL).

| Test | KL difference | p |
|---|---|---|
| MP1 tiered vs prune (target) | +0.32145 | 0.0001 |
| MP2 tiered vs prune (other domains) | +0.94942 | 0.0001 |
| MP3 tiered vs random (target) | +0.06884 | 0.0001 |
| MP4 tiered vs uniform 8-bit (target) | -0.00306 | 0.0001 |
| 8-bit rule: two_tier vs tiered (target) | -0.00001 | 0.7191 |

Original accuracy: target 0.297, other 0.523.

| Condition | Expert memory | KL target | KL other | Accuracy target | Accuracy other |
|---|---|---|---|---|---|
| tiered | 58.1% | 0.0045 | 0.0095 | 0.297 | 0.526 |
| two_tier | 58.8% | 0.0045 | 0.0094 | 0.312 | 0.523 |
| prune | 58.1% | 0.3259 | 0.9589 | 0.281 | 0.358 |
| random_s0 | 58.1% | 0.0952 | 0.0845 | 0.328 | 0.526 |
| random_s1 | 58.1% | 0.0135 | 0.0139 | 0.312 | 0.523 |
| random_s2 | 58.1% | 0.1111 | 0.0946 | 0.328 | 0.517 |
| uniform8 | 51.6% | 0.0014 | 0.0014 | 0.297 | 0.523 |
| uniform4 | 26.6% | 0.1160 | 0.0999 | 0.297 | 0.524 |

