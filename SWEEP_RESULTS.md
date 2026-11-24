# 16-layer sweep results (pre-registered in PREREG_SWEEP.md)

Runs: profiles (probe seed 0; manifests identical across `20261121T141434`, `20261122T130547`,
`20261123T172704`); pruning fingerprint for all 16 layers, `results/20261123T1{7,8}*_ablation_L*`
(probe seed 6, 640 items, identical across layers, 0 items shared with seed 0 or seed 5, all 64
experts, two halves). Analysis: `run_validate_ablation.py --row-normalize --primary-layers 0..15
--primary-predictors forced_norm` at commit 4749dc3, 2000 expert permutations. Full table:
`results/sweep_analysis_prereg.md`.

## Pre-registered hypotheses

| Hypothesis | Result |
|---|---|
| **H1 (primary)**: `forced_norm` beyond routing, Holm p < 0.05, in ≥ 12 of 16 layers | **Supported: 16 / 16 layers**, scores +0.10 to +0.30, Holm p = 0.008 in every layer |
| **H2**: replication in layers 8, 12, 13, 14, 15 | **Supported**: +0.18, +0.22, +0.25, +0.23, +0.19 (Holm p = 0.008 each) |
| **H3**: routing ≥ 80% of the √(split-half) bound in every layer | **Not supported**: 13 / 16 layers pass; layer 0 (68%), layer 1 (74%) and layer 15 (79%) fall below |

## Per layer

| Layer | Routing / bound | Room beyond routing | `forced_norm` beyond routing |
|---|---|---|---|
| 0 | 68% | +0.184 (p 0.002) | +0.164 |
| 1 | 74% | +0.102 (p 0.018) | +0.150 |
| 2 | 87% | +0.207 (p 0.002) | +0.195 |
| 3 | 87% | +0.181 (p 0.002) | +0.172 |
| 4 | 98% | +0.043 (p 0.317) | +0.136 |
| 5 | 99% | +0.034 (p 0.449) | +0.100 |
| 6 | 96% | +0.060 (p 0.180) | +0.135 |
| 7 | 93% | +0.105 (p 0.020) | +0.099 |
| 8 | 90% | +0.153 (p 0.002) | +0.183 |
| 9 | 88% | +0.226 (p 0.002) | +0.275 |
| 10 | 91% | +0.151 (p 0.002) | +0.302 |
| 11 | 89% | +0.135 (p 0.006) | +0.179 |
| 12 | 85% | +0.136 (p 0.004) | +0.218 |
| 13 | 94% | +0.059 (p 0.160) | +0.246 |
| 14 | 86% | +0.144 (p 0.002) | +0.228 |
| 15 | 79% | +0.189 (p 0.002) | +0.186 |

Bounds and ratios are approximate (√ of a mean rank correlation). In layers 4–6 and 13 the
split-half "room beyond routing" is not significant, yet `forced_norm` still adds a significant
remainder: a noise-free predictor detects a small reliable component more easily than two noisy
halves agree on it.

## Reading

- **Routing explains most of an expert's capability**, about 85–99% of the reachable signal in
  layers 2–14, less at the edges (layer 0: 68%, layer 1: 74%, layer 15: 79%).
- **Response strength adds a reliable, category-specific remainder at every depth** (H1, 16/16).
- Exploratory, uncorrected: `rw_norm` and `routed_contribution` are also positive beyond routing in
  14/16 layers (all but 14–15); the uniqueness measures mainly in late layers
  (`uniqueness_rw` 6/16, layers 9–15).

## Merge vs prune vs output merge (exploratory)

Identical 200 pairs and identical questions for all three operations (layer 8: pair seed 0, probe
seed 3; layer 15: pair seed 1, probe seed 4, disjoint from the profile probes). "Prune weaker" =
pruning the less important expert of the pair.

| | Layer 8 | Layer 15 |
|---|---|---|
| Weight merge costs more than pruning the weaker expert (KL) | 199/200, median 1.62× | 197/200, median 2.53× |
| Output merge costs more than pruning the weaker expert (KL) | 71/200, median 0.91× | 79/200, median 0.87× |
| Same in loss (Δ cross-entropy): output merge worse than pruning | 119/200 | 89/200 |
| Output merge cheaper than weight merge (KL) | 200/200 (Wilcoxon p 1e-34) | 199/200 (p 2e-34) |
| Rank agreement weight vs output merge (KL) | +0.958 | +0.923 |
| Weight merge ≈ × (removal damage of i + of j) | 0.64 (Spearman 0.996) | 0.81 (0.962) |
| Output merge ≈ × (removal damage of i + of j) | 0.35 (0.952) | 0.26 (0.903) |

Reading: weight averaging is what makes merging lose to pruning; a function-preserving
(output-averaging) merge brings it to roughly the cost of pruning the weaker expert — slightly
better in KL, mixed in loss — but not clearly better. Under both operators, damage is ranked
mainly by how much the model relies on the two experts. Single merge steps only; sequential
compression was not tested here.
