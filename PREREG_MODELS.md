# Pre-registration: does the result hold beyond OLMoE, and what do shared experts do?

**DRAFT — commit this file before the runs below; the commit is the timestamp.**
Code: `capfactors/` and `scripts/` as of that commit (`run_validate_ablation.py --row-normalize`,
`run_shared_analysis.py`).

## Background

On OLMoE, response strength (`forced_norm`) predicted the pruning fingerprint beyond routing in
all 16 layers (`SWEEP_RESULTS.md`, H1). Routing reached ≥ 80% of the reachable signal in 13 of
16 layers, with the first and last layers below (H3 not supported). This run asks whether the
first result holds in MoE models with different routers, sizes and training. It also asks
whether an always-on shared expert behaves like a generalist.

## Models and runs

`scripts/run_models.sh <model>`, on an L40S. Each model's smoke test must print `ALL OK`
before its runs; a model that fails it is reported and dropped.

| Key | Model | Layers (5, spread over depth) |
|---|---|---|
| qwen15 | Qwen/Qwen1.5-MoE-A2.7B (bf16) | 0, 6, 12, 18, 23 |
| dsv2lite | deepseek-ai/DeepSeek-V2-Lite (bf16; layer 0 is dense) | 1, 7, 13, 20, 26 |
| gptoss | openai/gpt-oss-20b (dequantised to bf16) | 0, 6, 12, 18, 23 |
| qwen3 | Qwen/Qwen3-30B-A3B-FP8 (official FP8) | 0, 12, 24, 36, 47 |

- Profiles use probe seed 0, 64 questions per category.
- Pruning fingerprints use probe seed 6, 64 per category, with the OLMoE sweep's exclusions.
  These are exactly the OLMoE sweep's questions, and they share no item with the profile
  questions.
- Every routed expert is removed one at a time, and the shared expert(s) on their own.

## Analysis

For each model, `run_validate_ablation.py --row-normalize --primary-layers <its 5 layers>
--primary-predictors forced_norm` with 2000 expert permutations. This is the same scoring as the
OLMoE sweep:
- per-expert shares;
- routing controls: usage, share, usage², log usage, log share;
- Holm correction across that model's 5 layers.

For qwen15 and dsv2lite, `run_shared_analysis.py` on the same layers.

## Hypotheses

**M1 (primary).** In each of qwen15 and dsv2lite, `forced_norm` is positive beyond routing with
Holm p < 0.05 in at least 4 of the 5 layers. This is tested and reported per model.

**M2 (secondary).** The same for gptoss and qwen3, if they are run.

**S1 (shared expert = generalist).** Spread is the coefficient of variation across categories
after dividing by the mean routed damage per category. In at least 4 of 5 layers per model, the
shared expert's damage profile has a lower spread than the median routed expert (qwen15,
dsv2lite).

**S2.** In at least 4 of 5 layers per model, removing the shared expert(s) costs more (total KL)
than removing any single routed expert (qwen15, dsv2lite).

**Descriptive, no threshold.** Routing / √(split-half) bound per layer. Given H3 on OLMoE, no
threshold is set.

**Exploratory.**
- all other predictors;
- the room beyond routing by depth;
- the split-half agreement of the shared profile;
- Qwen3.5-35B-A3B, Granite and OLMoE-0125 if run;
- OLMoE layer 8 with `--quant fp8` against bf16 (does the fingerprint survive FP8?).

All models, layers and predictors are reported, including failures. If M1 fails for a model, the
OLMoE result is reported as not generalising to that model.
