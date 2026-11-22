# Replication results (pre-registered in PREREGISTRATION.md)

Runs: profiles `results/20261122T130547_profiles` (layers 12–14; probe manifest identical
to `20261121T141434_profiles`, 640 items), merge damage `results/20261122T13*_merge_L{12..15}`
(pair seed 1, probe seed 4, 200 pairs, 0 probe items shared with the profile probes;
21 of 200 layer-15 pairs coincide with the first run, about what chance gives).
Analysis: `scripts/run_validate_merge.py` at commit 59d5d9b, 2000 permutations.

## Pre-registered tests (layer 15)

| Test | First run | Replication | Outcome |
|---|---|---|---|
| **H1** `rw_direction`, which categories, all routing removed | +0.149, p = 0.0035 | **+0.087**, p = 0.0945 | **Not replicated** (p ≥ 0.05) |
| H2 `direction`, same test | +0.099, p = 0.114 | +0.069, p = 0.210 | Not significant in either run |
| H3 `rw_direction`, total damage given routing | +0.326, p = 0.0065 | **+0.277, p = 0.0235** | **Replicated** |

p-values: expert-level permutation, two-sided. In both runs the pair-bootstrap 95% CI
for H1 excluded zero while the expert permutation did not reach 0.05 in the
replication — pair-bootstrap intervals are optimistic because pairs share experts.

Cross-check: total probe merge damage vs WikiText Oracle KL on the same pairs,
Spearman +0.375 (first run +0.308).

## Exploratory (layers 12–14; no claim rests on these)

Profile test, all routing removed, expert-permutation p (Holm within layer):

| Layer | `direction` | `rw_direction` | `norm_diff` |
|---|---|---|---|
| 12 | +0.096 (0.058) | +0.074 (0.140) | **+0.129 (0.001)** |
| 13 | **+0.194 (0.0005)** | **+0.177 (0.0005)** | **+0.177 (0.0005)** |
| 14 | +0.099 (0.116) | **+0.165 (0.002)** | **+0.153 (0.001)** |
| 15 | +0.069 (0.210) | +0.087 (0.095) | −0.075 (0.057) |

Total damage given routing: `norm_profile` at layer 13 +0.478 (p = 0.0005); the
direction factors are not significant at layers 12–14.

Pattern (to be tested, not claimed): output-based measures carry category-specific
information beyond routing in layers 12–14, and which measure is strongest varies by
layer, including the norm-based one that failed at layers 8 and 15.
