# Pruning-fingerprint results (pre-registered in PREREG_PRUNING.md)

Runs: `results/20261123T*_ablation_L{8,12,13,14,15}` — probe seed 5, 64 items per category,
the same 640 items in every layer, 0 shared with the profile probes, all 64 experts, two
disjoint halves. Profiles: `20261121T141434_profiles` (layers 8, 15) and
`20261122T130547_profiles` (12–14). Analysis: `scripts/run_validate_ablation.py` at commit
ea0297f, 2000 expert permutations. Full table: `results/pruning_analysis_20261123.md`.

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

---

## Addendum (exploratory, added after the pre-registered analysis)

Found while answering the Interp4Science reviews: the profile test turns the **target** into
per-expert shares but compared it with **predictors and routing controls on their raw scale**.
Response strength is almost entirely one per-expert scale factor (top singular value
99.3–99.8% of the matrix, effective rank ≈ 1.0), so the mismatch distorted the per-category
z-scoring. The corrected analysis (`run_validate_ablation.py --row-normalize`, code in commit
f694a7d) puts predictor, routing controls and target all on per-expert shares. Same runs, same
predictors and controls, 2000 expert permutations. Full tables:
`results/pruning_analysis_20261123_rownorm.md`, `results/reviewer_checks_20261123.md`.
The pre-registered results above are unchanged and remain the confirmatory ones.

### Ceiling and routing (corrected)

| Layer | Split-half | ≈ Bound (√) | Routing / bound | Room beyond routing |
|---|---|---|---|---|
| 8 | 0.449 | 0.670 | 92% | +0.149 (p 0.002) |
| 12 | 0.463 | 0.681 | 89% | +0.142 (p 0.002) |
| 13 | 0.407 | 0.638 | 95% | +0.110 (p 0.014) |
| 14 | 0.506 | 0.711 | 85% | +0.173 (p 0.002) |
| 15 | 0.421 | 0.649 | 84% | +0.159 (p 0.006) |

With consistent scaling there is a reliable remainder beyond routing in every layer.

### Response strength beyond all routing (corrected)

| Layer | `forced_norm` | Holm p (12–15 family) |
|---|---|---|
| 8 | +0.226 (p 0.0005) | – |
| 12 | +0.182 | 0.010 |
| 13 | +0.197 | 0.010 |
| 14 | +0.214 | 0.010 |
| 15 | +0.173 | 0.010 |

Other predictors beyond routing with Holm p < 0.05: `rw_norm` and `routed_contribution`
(layers 12–13), `uniqueness_dir` (12–15), `uniqueness_rw` (13–15). Under the corrected
analysis layer 15 is no longer an exception.

### Reviewer checks (KQDt #2)

- **Not one scale factor.** Removing each expert's scale leaves an effective rank of 4–5.3,
  and that category-specific part predicts the pruning fingerprint beyond routing in every
  layer (+0.21 to +0.35, p = 0.0005), also after removing the rank-1 component.
- **One-number baseline.** Mean output size predicts each expert's *total* pruning damage
  beyond usage and share in layers 12–14 (+0.31 to +0.34, p ≤ 0.016), not at 8 (p = 0.13)
  or 15 (p = 0.07).

These corrected results are exploratory. The planned all-16-layer pruning run will
pre-register the corrected analysis as its primary test.
