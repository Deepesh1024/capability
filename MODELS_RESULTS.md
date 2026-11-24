# Results beyond OLMoE: Qwen1.5-MoE and DeepSeek-V2-Lite (pre-registered in PREREG_MODELS.md)

Pre-registration: `PREREG_MODELS.md`, committed in `a46b27f` (2026-11-24 12:51 +0530) and pushed
before the runs started (13:12). Runs on one L40S. Both smoke tests printed `ALL OK`
(`results/logs/smoke_*.log`):
- each layer chose the same experts as the model's router;
- reconstruction error was ≤ 2.8e-3;
- removing an expert and removing the shared expert both fired their hooks and changed the output.

| Key | Model | Router | Experts | Shared | Layers |
|---|---|---|---|---|---|
| qwen15 | Qwen/Qwen1.5-MoE-A2.7B, bf16 | softmax → top-4 | 60 | 1, sigmoid-gated | 0, 6, 12, 18, 23 |
| dsv2lite | deepseek-ai/DeepSeek-V2-Lite, bf16 | softmax → top-6 (greedy) × scaling | 64 | 2, always on (removed together) | 1, 7, 13, 20, 26 |

**Questions.** Profiles use probe seed 0 with 640 items. Pruning fingerprints use probe seed 6 with 640
items, which are the same questions as the OLMoE sweep's pruning runs (by design). Profile and pruning
questions share no item. Each layer removes every routed expert one at a time, plus the shared expert(s),
and records two disjoint halves.

**Analysis.** `run_validate_ablation.py --row-normalize --primary-layers <5 layers>
--primary-predictors forced_norm`, 2000 expert permutations, per model. `run_shared_analysis.py`
on the same layers. Full tables:
- `results/models_qwen15.md`, `results/models_dsv2lite.md`;
- `results/models_shared_qwen15.md`, `results/models_shared_dsv2lite.md`.

## Pre-registered hypotheses

| Hypothesis | qwen15 | dsv2lite |
|---|---|---|
| **M1 (primary)**: `forced_norm` beyond routing, Holm p < 0.05, in ≥ 4 of 5 layers | **Supported, 5 / 5** | **Supported, 5 / 5** |
| **S1**: shared expert's spread below the median routed expert's, ≥ 4 of 5 layers | **Supported, 5 / 5** | **Supported, 5 / 5** |
| **S2**: removing the shared expert costs more than removing any single routed expert, ≥ 4 of 5 layers | **Supported, 4 / 5** (fails at layer 6: 0.97×) | **Supported, 4 / 5** (fails at layer 1: 0.88×) |
| M2 (gpt-oss-20b, Qwen3-30B-A3B) | not run yet | |

Holm p is 0.0025 in all 10 M1 tests. That is the smallest value possible: 5 tests × the permutation floor of 1/2000.

## M1 per layer

The routing / bound column gives the share of the √(split-half) bound that routing alone reaches.

| Model | Layer | Split-half | Routing / bound | Room beyond routing | `forced_norm` raw | `forced_norm` beyond routing |
|---|---|---|---|---|---|---|
| qwen15 | 0 | +0.140 | 33% | +0.114 (p 0.008) | +0.200 | +0.204 |
| qwen15 | 6 | +0.383 | 73% | +0.224 (p 0.002) | +0.511 | +0.329 |
| qwen15 | 12 | +0.375 | 72% | +0.207 (p 0.002) | +0.379 | +0.251 |
| qwen15 | 18 | +0.315 | 69% | +0.236 (p 0.002) | +0.361 | +0.335 |
| qwen15 | 23 | +0.427 | 63% | +0.275 (p 0.002) | +0.313 | +0.314 |
| dsv2lite | 1 | +0.382 | 66% | +0.264 (p 0.002) | +0.386 | +0.262 |
| dsv2lite | 7 | +0.384 | 83% | +0.213 (p 0.002) | +0.511 | +0.287 |
| dsv2lite | 13 | +0.379 | 79% | +0.277 (p 0.002) | +0.420 | +0.266 |
| dsv2lite | 20 | +0.482 | 71% | +0.334 (p 0.002) | +0.296 | +0.324 |
| dsv2lite | 26 | +0.382 | 75% | +0.221 (p 0.002) | +0.320 | +0.199 |

**Descriptive (no threshold).** Routing reaches 33–83% of the bound here, against 68–99% on OLMoE.
More of the fingerprint lies beyond routing in these two models. Qwen1.5 layer 0 has a weak fingerprint
(split-half +0.14). Its routing / bound figure is therefore imprecise, although M1 still passes there.

## Shared experts per layer

Spread is the coefficient of variation across categories, after each category is divided by the mean
routed-expert damage; low means generalist. The percentile is the share of routed experts with a lower
spread. The gate is the mean sigmoid gate of the shared expert (DeepSeek's shared experts are ungated, so 1.00).

| Model | Layer | Shared / max routed (total KL) | Shared spread | Routed median | Percentile | Split-half of shared profile | Gate |
|---|---|---|---|---|---|---|---|
| qwen15 | 0 | 13.1× | 0.098 | 0.128 | 28% | −0.38 | 0.04 |
| qwen15 | 6 | 0.97× | 0.140 | 0.294 | 3% | −0.07 | 0.12 |
| qwen15 | 12 | 5.2× | 0.038 | 0.251 | 0% | −0.48 | 0.14 |
| qwen15 | 18 | 5.7× | 0.174 | 0.323 | 7% | +0.59 | 0.18 |
| qwen15 | 23 | 133× | 0.133 | 0.487 | 3% | +0.19 | 0.24 |
| dsv2lite | 1 | 0.88× | 0.050 | 0.114 | 5% | −0.01 | 1.00 |
| dsv2lite | 7 | 2.6× | 0.079 | 0.178 | 8% | +0.10 | 1.00 |
| dsv2lite | 13 | 5.9× | 0.059 | 0.159 | 6% | −0.12 | 1.00 |
| dsv2lite | 20 | 4.4× | 0.158 | 0.172 | 44% | +0.49 | 1.00 |
| dsv2lite | 26 | 13.4× | 0.336 | 0.414 | 28% | +0.66 | 1.00 |

## Exploratory (not pre-registered)

**Is S1 just noise?** Routed experts do much less damage than the shared expert, so their profiles are
noisier, and noise alone raises the spread. A noise-corrected spread uses only what the two halves
agree on: the square root of the mean cross-half product of the relative deviations. With this measure:
- The shared expert is below the median routed expert in 9 of 10 layers. DeepSeek layer 20 is the
  exception, at the 55th percentile.
- Against the 10% of routed experts with the most damage, whose profiles are about as precise, it has
  a lower spread in every layer (percentile 0–29%).

The low spread is therefore not only a precision artefact. The shared profile's own split-half is near
zero or negative in 6 of 10 layers. That fits a flat profile: there is no reliable category pattern to
reproduce.

**The Qwen gate is small but the shared expert matters.** The mean gate is 0.04–0.24, yet removing the
shared expert costs up to 133× the costliest routed expert (layer 23). Gate size does not indicate
importance.

**Other predictors** (beyond routing):
- `routed_contribution` and `rw_norm` are also positive in every layer (p = 0.0005 each):
  qwen15 +0.17 to +0.36, dsv2lite +0.29 to +0.37.
- In dsv2lite, both are stronger than `forced_norm` in all 5 layers.
- In qwen15, `forced_norm` is stronger than each of them in 3 of 5 layers.
- The uniqueness measures are negative or near zero, matching OLMoE.

`forced_norm` was pre-registered and is the only one tested with Holm. The others are reported as
they came.

## Not done

- M2: gpt-oss-20b and Qwen3-30B-A3B-FP8.
- The OLMoE layer 8 FP8-vs-bf16 check.
- Qwen3.5, Granite and OLMoE-0125.
