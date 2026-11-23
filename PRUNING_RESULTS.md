# Pruning-fingerprint results (pre-registered in PREREG_PRUNING.md)

Runs: `results/20261123T*_ablation_L{8,12,13,14,15}` — probe seed 5, 64 items per category,
the same 640 items in every layer, 0 shared with the profile probes, all 64 experts, two
disjoint halves. Profiles: `20261121T141434_profiles` (layers 8, 15) and
`20261122T130547_profiles` (12–14). Analysis: `scripts/run_validate_ablation.py` at commit
3d6f1c8, 2000 expert permutations. Full table: `results/pruning_analysis_20261123.md`.

## H1 (primary): some non-routing predictor beats routing in layers 12–15 — **supported**

Positive scores beyond all routing with Holm p < 0.05 (20 tests):

| Layer | Predictor | Beyond routing | Holm p |
|---|---|---|---|
| 12 | `forced_norm` | +0.231 | 0.010 |
| 12 | `rw_norm` | +0.122 | 0.024 |
| 13 | `forced_norm` | +0.197 | 0.010 |
| 13 | `uniqueness_dir` | +0.113 | 0.010 |
| 14 | `forced_norm` | +0.154 | 0.010 |
| 14 | `uniqueness_rw` | +0.100 | 0.049 |

Also significant but in the **opposite** direction: `rw_norm` at layer 15 (−0.119, Holm 0.030).
Nothing positive survives at layer 15. Outside the primary family, `forced_norm` at layer 8 is
+0.122 (p = 0.004), repeating the earlier exploratory layer-8 value (+0.10, p = 0.04).

`forced_norm` is the original CARE capability measure (mean output size per category), here on
the correct normalized input. It failed against merge damage but predicts the pruning
fingerprint beyond routing in layers 8 and 12–14.

## H2 (secondary): routing reaches ≥ 90% of the ceiling at layer 8 — **supported**

As pre-registered (split-half agreement as the ceiling) the ratio is 160%, so H2 holds.

**Deviation / correction.** The pre-registered ceiling is the agreement between two *noisy*
halves. A noise-free predictor scored against one noisy half can exceed that; the
correct bound is approximately √(split-half agreement). The conclusion of H2 does not
change, but the corrected numbers are the ones to interpret (approximate, since the score is a
mean of rank correlations):

| Layer | Split-half agreement | ≈ Ceiling (√) | Best routing | Routing / ceiling |
|---|---|---|---|---|
| 8 | 0.354 | 0.595 | 0.567 | ≈ 95% |
| 12 | 0.378 | 0.615 | 0.545 | ≈ 89% |
| 13 | 0.326 | 0.571 | 0.535 | ≈ 94% |
| 14 | 0.380 | 0.616 | 0.551 | ≈ 89% |
| 15 | 0.394 | 0.628 | 0.482 | ≈ 77% |

The split-half agreement *after* removing routing ("room beyond routing") is small and not
significant in any layer (+0.02 to +0.11, p ≥ 0.07).

## Reading

- Routing explains most of what each expert is needed for (≈ 89–95% of the reachable
  signal in layers 8–14).
- A small, reliable remainder exists in layers 8 and 12–14 and is captured by how strongly
  the expert responds to each category (`forced_norm`), independently of how often it is
  routed there.
- Layer 15 is different: routing reaches only ≈ 77% of the ceiling, yet no tested measure
  captures the rest.
