# Results beyond OLMoE: Qwen1.5-MoE, DeepSeek-V2-Lite, gpt-oss-20b, and Qwen3-30B-A3B (pre-registered in PREREG_MODELS.md)

Pre-registration: `PREREG_MODELS.md`, committed in `d278b57` (2026-11-24 12:51 +0530) and pushed
before the runs started (13:12). Runs on one L40S. All smoke tests printed `ALL OK`
(`results/logs/smoke_*.log`):
- each layer chose the same experts as the model's router;
- reconstruction error was ≤ 2.8e-3;
- removing an expert (and the shared expert, where there is one) fired its hook and changed the output.

gpt-oss and Qwen3 ran after two code changes, both committed before their runs:
- `93d2a18` (18:17) keeps pre-quantised models fully on the GPU;
- `ba9f46b` (19:57) sets the batch size per model.

The gpt-oss profiles ran at batch 8 and its pruning runs at batch 2, after batch 8 ran out of memory
(the failed folder `results/20261124T125316_ablation_L0` is not used). Batch size changes results only
at floating-point noise level: padding is masked and halves are assigned by question.

| Key | Model | Router | Experts | Shared | Layers |
|---|---|---|---|---|---|
| qwen15 | Qwen/Qwen1.5-MoE-A2.7B, bf16 | softmax → top-4 | 60 | 1, sigmoid-gated | 0, 6, 12, 18, 23 |
| dsv2lite | deepseek-ai/DeepSeek-V2-Lite, bf16 | softmax → top-6 (greedy) × scaling | 64 | 2, always on (removed together) | 1, 7, 13, 20, 26 |
| gptoss | openai/gpt-oss-20b, MXFP4 dequantised to bf16 | top-4 logits → softmax | 32 | none | 0, 6, 12, 18, 23 |
| qwen3 | Qwen/Qwen3-30B-A3B-FP8, official fine-grained FP8 | softmax → top-8, renormalised | 128 | none | 0, 12, 24, 36, 47 |

**Questions.** Profiles use probe seed 0 with 640 items. Pruning fingerprints use probe seed 6 with 640
items, which are the same questions as the OLMoE sweep's pruning runs (by design). Profile and pruning
questions share no item. Each layer removes every routed expert one at a time, plus the shared expert(s)
where applicable, and records two disjoint halves.

**Analysis.** `run_validate_ablation.py --row-normalize --primary-layers <5 layers>
--primary-predictors forced_norm`, 2000 expert permutations, per model. `run_shared_analysis.py`
on qwen15 and dsv2lite. Full tables:
- `results/models_qwen15.md`, `results/models_dsv2lite.md`, `results/models_gptoss.md`, `results/models_qwen3.md`;
- `results/models_shared_qwen15.md`, `results/models_shared_dsv2lite.md`.

## Pre-registered hypotheses

| Hypothesis | qwen15 | dsv2lite | gptoss | qwen3 |
|---|---|---|---|---|
| **M1 (primary)**: `forced_norm` beyond routing, Holm p < 0.05, in ≥ 4 of 5 layers | **Supported, 5 / 5** | **Supported, 5 / 5** | — | — |
| **S1**: shared expert's spread below the median routed expert's, ≥ 4 of 5 layers | **Supported, 5 / 5** | **Supported, 5 / 5** | — | — |
| **S2**: removing the shared expert costs more than removing any single routed expert, ≥ 4 of 5 layers | **Supported, 4 / 5** (fails L6: 0.97×) | **Supported, 4 / 5** (fails L1: 0.88×) | — | — |
| **M2 (secondary)**: `forced_norm` beyond routing, Holm p < 0.05, in ≥ 4 of 5 layers | — | — | **Not supported, 0 / 5** | **Not supported, 0 / 5** |

Holm p is 0.0025 in all 10 M1 tests. That is the smallest value possible: 5 tests × the permutation floor of 1/2000.
For M2, neither gptoss nor qwen3 reaches Holm p < 0.05 for `forced_norm` in any layer. Beyond routing,
`forced_norm` is near zero in Qwen3 (−0.04 to +0.08). In gpt-oss it has mixed signs (−0.11 to +0.12),
and it is negative in 3 of 5 layers. p values are two-sided.

**So the OLMoE result holds in Qwen1.5 and DeepSeek-V2-Lite but does not generalise to gpt-oss-20b
or Qwen3-30B-A3B.** As pre-registered, this is reported as a failure to generalise.

Both M2 analyses were rerun independently from the copied result files. The outputs
(`results/m2_gptoss.md`, `results/m2_qwen3.md`) are identical to `results/models_gptoss.md` and
`results/models_qwen3.md`.

## M1 & M2 per layer

The routing / bound column gives the share of the √(split-half) bound that routing alone reaches.

| Model | Layer | Split-half | Routing / bound | Room beyond routing | `forced_norm` raw | `forced_norm` beyond routing | p (perm) | Holm p |
|---|---|---|---|---|---|---|---|---|
| qwen15 | 0 | +0.140 | 33% | +0.114 (p 0.008) | +0.200 | +0.204 | 0.0005 | 0.0025 |
| qwen15 | 6 | +0.383 | 73% | +0.224 (p 0.002) | +0.511 | +0.329 | 0.0005 | 0.0025 |
| qwen15 | 12 | +0.375 | 72% | +0.207 (p 0.002) | +0.379 | +0.251 | 0.0005 | 0.0025 |
| qwen15 | 18 | +0.315 | 69% | +0.236 (p 0.002) | +0.361 | +0.335 | 0.0005 | 0.0025 |
| qwen15 | 23 | +0.427 | 63% | +0.275 (p 0.002) | +0.313 | +0.314 | 0.0005 | 0.0025 |
| dsv2lite | 1 | +0.382 | 66% | +0.264 (p 0.002) | +0.386 | +0.262 | 0.0005 | 0.0025 |
| dsv2lite | 7 | +0.384 | 83% | +0.213 (p 0.002) | +0.511 | +0.287 | 0.0005 | 0.0025 |
| dsv2lite | 13 | +0.379 | 79% | +0.277 (p 0.002) | +0.420 | +0.266 | 0.0005 | 0.0025 |
| dsv2lite | 20 | +0.482 | 71% | +0.334 (p 0.002) | +0.296 | +0.324 | 0.0005 | 0.0025 |
| dsv2lite | 26 | +0.382 | 75% | +0.221 (p 0.002) | +0.320 | +0.199 | 0.0005 | 0.0025 |
| gptoss | 0 | +0.231 | 67% | +0.122 (p 0.056) | +0.289 | +0.121 | 0.1109 | 0.2219 |
| gptoss | 6 | +0.527 | 95% | +0.087 (p 0.152) | +0.396 | -0.114 | 0.0280 | 0.1399 |
| gptoss | 12 | +0.684 | 85% | +0.168 (p 0.004) | +0.526 | -0.069 | 0.0620 | 0.1859 |
| gptoss | 18 | +0.544 | 95% | +0.045 (p 0.477) | +0.257 | +0.074 | 0.0330 | 0.1399 |
| gptoss | 23 | +0.474 | 95% | +0.056 (p 0.381) | -0.084 | -0.070 | 0.6822 | 0.6822 |
| qwen3 | 0 | +0.255 | 59% | +0.222 (p 0.002) | +0.170 | -0.008 | 0.7126 | 1.0000 |
| qwen3 | 12 | +0.420 | 83% | +0.204 (p 0.002) | +0.324 | -0.000 | 0.9770 | 1.0000 |
| qwen3 | 24 | +0.411 | 90% | +0.146 (p 0.002) | +0.289 | +0.001 | 0.6507 | 1.0000 |
| qwen3 | 36 | +0.427 | 90% | +0.159 (p 0.002) | +0.198 | -0.039 | 0.6117 | 1.0000 |
| qwen3 | 47 | +0.443 | 59% | +0.313 (p 0.002) | +0.146 | +0.077 | 0.0335 | 0.1674 |

**Descriptive (no threshold).** The share of the bound that routing reaches:

| Model | Routing / bound | Lowest layers |
|---|---|---|
| OLMoE (`SWEEP_RESULTS.md`) | 68–99% | layer 0 (68%), layer 1 (74%), layer 15 (79%) |
| Qwen1.5, DeepSeek-V2-Lite | 33–83% | |
| gpt-oss middle and last layers | 85–95% | |
| Qwen3 middle layers | 83–90% | |
| gpt-oss layer 0, Qwen3 layers 0 and 47 | 59–67% | |

The first and last layers are lower again, as on OLMoE.

The two failures differ:
- **gpt-oss: little left to explain.** Room beyond routing is significant only in layer 12
  (p 0.004). In layers 6, 18 and 23, routing reaches 95% of the bound. gpt-oss has 32 experts per
  layer, so these tests also have the least power.
- **Qwen3: something is left, but `forced_norm` does not find it.** Room beyond routing is
  significant in all 5 layers (+0.15 to +0.31, p 0.002), and it is largest in layers 0 and 47. None of
  the profile predictors capture it in layers 12–36 (all |score| ≤ 0.04). This part of Qwen3's
  fingerprint is reliable but is not explained by routing or by any measure we have.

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

## FP8 check on OLMoE (pre-registered in `PREREG_FP8.md`)

**Why.** Both models that failed M2 are quantised, and the three that pass are bf16. This check asks
whether FP8 weights on their own remove the `forced_norm` signal, in a model where it is known to exist.

**Timing.** `PREREG_FP8.md` was committed in `b61b10f` (2026-11-25 22:47 +0530) and pushed. The run
started at 22:55 (17:25 UTC). The pre-registration was written after the M2 results were known.

**Run.**
- Model: `allenai/OLMoE-1B-7B-0924`, quantised to FP8 on load, layers 4, 8 and 12. Batch 8,
  transformers 5.22.1.
- The questions are identical to the bf16 sweep's (same probe manifests).
- The smoke test printed `ALL OK` and reported `float8_e4m3fn` expert weights in every tested layer.
- Folders:
  - profiles: `results/20261125T172551_profiles`;
  - pruning runs: `results/20261125T172814_ablation_L4`, `results/20261125T173253_ablation_L8`,
    `results/20261125T173731_ablation_L12`.
- Analysis: `results/fp8_olmoe_fp8.md`, `results/fp8_olmoe_bf16.md` and `results/fp8_compare.md`.

| Layer | `forced_norm` beyond routing, bf16 | …FP8 | Holm p (bf16 / FP8) | Routing / bound (bf16 / FP8) | Room beyond routing (bf16 / FP8) |
|---|---|---|---|---|---|
| 4 | +0.136 | +0.143 | 0.0015 / 0.0015 | 98% / 88% | +0.043 (p 0.317) / +0.212 (p 0.002) |
| 8 | +0.183 | +0.224 | 0.0015 / 0.0015 | 90% / 83% | +0.153 (p 0.002) / +0.302 (p 0.002) |
| 12 | +0.218 | +0.255 | 0.0015 / 0.0015 | 85% / 84% | +0.136 (p 0.004) / +0.178 (p 0.002) |

**F1 holds, 3 / 3 layers.** `forced_norm` stays positive beyond routing under FP8, with Holm p =
0.0015 in every layer. That is the smallest value possible: 3 tests × the permutation floor. The bf16
reference also passes 3 / 3, so the test is informative. **FP8 weights alone do not remove the signal in
OLMoE.** As pre-registered, quantisation to FP8 therefore does not explain the Qwen3 failure on its own.

**Descriptive** (`run_quant_compare.py`; both precisions see the same questions, so no change would give
agreements near 1):

| Layer | Damage pattern agreement, FP8 vs bf16 | bf16 split-half | Total damage, FP8 / bf16 | `forced_norm` agreement |
|---|---|---|---|---|
| 4 | +0.876 | +0.393 | 1.96× | +0.992 |
| 8 | +0.876 | +0.398 | 1.43× | +0.992 |
| 12 | +0.956 | +0.509 | 1.30× | +0.995 |

- The `forced_norm` profile is almost unchanged by FP8 (agreement 0.99).
- The damage pattern changes a little (0.88–0.96). That is far less than switching to the other half
  of the questions (split-half 0.39–0.51).
- Removing an expert costs more in total under FP8, 1.3–2.0× the bf16 damage.
- Under FP8, routing explains a somewhat smaller share of the pattern, and `forced_norm` scores
  slightly higher beyond routing in every layer. This is not tested.

**Limits, as pre-registered.**
- One model and three layers.
- On-load FP8 is close to, but not the same as, Qwen3's released FP8 checkpoint.
- MXFP4 (gpt-oss) is not tested.

## Substitution test (pre-registered in `PREREG_SUBSTITUTION.md`; committed after the runs)

**Timing, stated plainly.**
- `PREREG_SUBSTITUTION.md` was written at 2026-11-26 16:35 IST (SHA-256 `6ec6598a…`).
- The VM runs used that uncommitted file and code and started at 17:11 IST (11:41 UTC).
- The file was then committed unchanged in `3f320f9` (18:33), after the runs. An earlier commit
  attempt had been blocked.
- The analysis was run exactly as written, with no changes. The hypotheses were fixed before any data
  existed, but unlike the other pre-registrations here, no commit timestamp proves it. Read these
  results as slightly weaker evidence than M1 / M2 / FP8.

**Question.** In Qwen3, reliable damage structure remains beyond routing, and no measure explained it.
When an expert is removed, the router hands its tokens to other experts. Does the damage depend on how
well those experts replace it?

**Measure** (`capfactors.factors.removal_deltas`). For every routed expert, on the profile questions:
- **`removal_sq`**: the mean squared change in the MoE layer's output when the expert is removed and the
  router re-chooses, exactly as in the pruning runs ("with substitution").
- **`drop_sq`**: the same for the expert's routed contribution alone, w_e · E_e(x), as if nothing took
  over ("without substitution").

Every run checked, in every layer, that the local effect equals removing the expert in the live model.
The largest relative error was 0.12 (DeepSeek layer 26), against the pre-registered limit of 0.15.
Most errors were 0.01–0.05. Runs: `results/20261126T114104_subst` (Qwen3), `…114910` (OLMoE), `…115604`
(Qwen1.5), `…120544` (DeepSeek-V2-Lite), `…121617` (gpt-oss). Analysis: `results/subst_<model>.md`.

| Model | `removal_sq` beyond routing | Layers with Holm p < 0.05 | Hypothesis | `drop_sq` beyond routing | Layers where substitution beats drop (p < 0.05) | `forced_norm` beyond routing, same layers |
|---|---|---|---|---|---|---|
| **Qwen3** | +0.04 to +0.22 | **2 / 5** (layers 36, 47) | **SU1 not supported** | +0.04 to +0.22 | 0 / 5 (SU3 not supported) | −0.04 to +0.08 |
| OLMoE | +0.18 to +0.38 | 16 / 16 | SU2 supported | +0.16 to +0.37 | 4 / 16 | +0.10 to +0.30 |
| Qwen1.5 | +0.28 to +0.41 | 5 / 5 | SU2 supported | +0.28 to +0.40 | 0 / 5 | +0.20 to +0.34 |
| DeepSeek-V2-Lite | +0.27 to +0.34 | 5 / 5 | SU2 supported | +0.24 to +0.33 | 2 / 5 | +0.20 to +0.32 |
| gpt-oss | +0.05 to +0.31 | 3 / 5 (layers 0, 12, 23) | SU2 not supported | +0.02 to +0.17 | 1 / 5 (layer 23) | −0.11 to +0.12 |

No layer of any model showed substitution scoring significantly *lower* than drop.

**Pre-registered reading.**
- SU1 fails, so Qwen3's remaining structure is not explained by the layer's local effect. It arises
  further downstream in the network.
- SU3 fails in Qwen3. Which experts take over does not explain the damage there.
- In the other models, scoring with and without substitution gives nearly the same result.
  Substitution adds a little only in a few layers: OLMoE 4 / 16, DeepSeek 2 / 5, gpt-oss layer 23.

**Descriptive.**
- **Substitutes do not replace the removed expert.** The share of the lost contribution that the
  substitutes recover (1 − Σ `removal_sq` / Σ `drop_sq`) is −23% to +30% in Qwen3, and mostly negative
  in OLMoE, Qwen1.5 and DeepSeek. Negative means removal changes the layer output *more* than simply
  deleting the expert's contribution.
  - In routers without top-k renormalisation (OLMoE, Qwen1.5, DeepSeek), part of this is that every
    token's other experts get slightly more weight.
  - In Qwen3's middle layers (renormalised, −18% to −23%), the substitute adds its own output, which is
    unrelated to the removed expert's. Different experts write unrelated outputs:
    `scripts/run_expert_directions.py`, `results/expert_directions.md`, centred cross-expert overlap
    ≈ 0 in every layer.
- **The local effect is the best cheap predictor found so far.** Beyond routing it beats `forced_norm`
  in every model. At OLMoE layer 15, `forced_norm` is negative on its own (−0.11) and +0.19 beyond
  routing; the local effect is +0.64 on its own and +0.34 beyond routing.
- **On its own**, without removing routing (pooled raw score, mean over layers):

  | Model | Local effect | Routing alone (usage / share) |
  |---|---|---|
  | OLMoE | 0.73 | 0.68 / 0.66 |
  | Qwen1.5 | 0.59 | 0.39 / 0.43 |
  | DeepSeek-V2-Lite | 0.63 | 0.56 / 0.52 |
  | gpt-oss | 0.70 | 0.65 / 0.70 |
  | Qwen3 | 0.54 | 0.50 / 0.56 |

  The local effect is higher than routing alone in OLMoE, Qwen1.5 and DeepSeek, and level with it in
  gpt-oss and Qwen3. This was not tested for significance.
- **The cheap version is enough.** `drop_sq` scores almost exactly like `removal_sq`. It is the
  per-token energy of the expert's routed output, w_e · E_e(x), and needs one pass over calibration
  text with no pruning runs.
  - It does much better than `routed_contribution` (usage × the norm of the routed output vector
    averaged over tokens). In Qwen3, for example, `drop_sq` reaches +0.22 at layer 47, against
    `routed_contribution` at about +0.06.
  - A likely reason: averaging output vectors over tokens before taking their size lets outputs that
    point in different directions cancel. This is not tested.
  - Scores of this kind exist in the expert-pruning literature (router weight × expert output). What
    this adds is the per-category test against measured damage, beyond routing and against noise
    ceilings.

## Domain-aware mixed precision on OLMoE (pre-registered in `PREREG_DOMAIN_PRECISION.md`)

Pre-registered in commit 1fc6420 (30 Nov 2026, 14:30 IST). Run `results/20261130T114658_domainprec`
started at 17:16 IST, finished 17:46 IST, on an L40S. Analysis: `results/domainprec_analysis.md`.

- **An earlier attempt exists.** `results/20261130T102608_domainprec` (started 15:56 IST) has the same
  arguments and data manifest but contains no calibration, plan or evaluation output. Why it stopped is not
  recorded. Its log is not in `results/logs`.
- Checks passed: local substitution error 1.2–2.2% (limit 15%), untouched copy identical, all pruning hooks
  fired. 17 conditions, 1,792 items (math 1,000, code 664, WikiText-2 128 chunks).
- Expert memory (16-bit = 100%): math plan 64.5%, code plan 57.9%, `uniform8` 51.6%, `uniform4` 26.6%,
  `uniform4_loud` 28.1%. The two plans use different memory, so they are not directly comparable.

### Pre-registered tests

KL to the original; positive = the first condition is closer. Sign-flip test, 10,000 flips; p = 0.0001 is the
smallest value this test can give. No correction across the 11 tests.

| Test | Math target | Code target | Result |
|---|---|---|---|
| D1 `tiered` < `prune`, target items | +0.2837 | +0.1293 | holds |
| D2 `tiered` < `prune`, other items | +0.5362 | +0.6573 | holds |
| D3 `tiered` < random, target items | +0.0357 | +0.0122 | holds |
| D4 `tiered` < `uniform8`, target items | −0.0085 | −0.0607 | **fails; `uniform8` is significantly better** |
| L2 `tiered_loud` < `tiered`, target items | +0.0065 | +0.0048 | holds |
| L1 `uniform4_loud` < `uniform4`, all items | +0.0171 (one test) | | holds |

All p = 0.0001.

### Mean KL by evaluation domain

| Condition | Expert memory | Math | Code | WikiText-2 |
|---|---|---|---|---|
| uniform8 | 51.6% | 0.0014 | 0.0013 | 0.0018 |
| math/tiered_loud | 64.9% | 0.0035 | 0.0031 | 0.0149 |
| math/tiered | 64.5% | 0.0099 | 0.0091 | 0.0173 |
| code/tiered_loud | 58.1% | 0.0340 | 0.0571 | 0.0266 |
| code/tiered | 57.9% | 0.0398 | 0.0620 | 0.0288 |
| uniform4_loud | 28.1% | 0.0402 | 0.0648 | 0.0355 |
| uniform4 | 26.6% | 0.0559 | 0.0859 | 0.0424 |
| math/prune | 64.4% | 0.2937 | 0.3939 | 1.3386 |
| code/prune | 57.9% | 0.5989 | 0.1913 | 1.4535 |

Random allocation (mean of 3 seeds, target items): math 0.0456, code 0.0742. `two_tier` (16/4) equals
`tiered` to four decimals in every domain mean.

### Perplexity

| Condition | GSM8K | MATH | MBPP | HumanEval | WikiText-2 |
|---|---|---|---|---|---|
| original | 5.949 | 3.262 | 3.955 | 3.168 | 10.284 |
| uniform8 | 5.948 | 3.263 | 3.947 | 3.168 | 10.287 |
| math/tiered_loud | 5.963 | 3.266 | 4.006 | 3.173 | 10.417 |
| math/tiered | 6.006 | 3.278 | 4.021 | 3.187 | 10.439 |
| math/two_tier | 6.007 | 3.278 | 4.020 | 3.188 | 10.438 |
| code/tiered_loud | 6.120 | 3.326 | 4.316 | 3.224 | 10.513 |
| code/tiered | 6.160 | 3.337 | 4.319 | 3.238 | 10.540 |
| code/two_tier | 6.162 | 3.337 | 4.321 | 3.238 | 10.539 |
| uniform4_loud | 6.145 | 3.341 | 4.393 | 3.230 | 10.614 |
| uniform4 | 6.250 | 3.374 | 4.496 | 3.265 | 10.701 |
| math/random_s0 | 6.190 | 3.355 | 4.432 | 3.247 | 10.552 |
| math/random_s1 | 6.175 | 3.342 | 4.423 | 3.241 | 10.526 |
| math/random_s2 | 6.213 | 3.349 | 4.417 | 3.247 | 10.536 |
| code/random_s0 | 6.216 | 3.365 | 4.433 | 3.257 | 10.582 |
| code/random_s1 | 6.158 | 3.357 | 4.466 | 3.249 | 10.552 |
| code/random_s2 | 6.135 | 3.349 | 4.372 | 3.225 | 10.536 |
| math/prune | 7.867 | 4.085 | 5.589 | 4.137 | 40.189 |
| code/prune | 12.727 | 4.465 | 4.697 | 3.849 | 44.965 |

### Reading (fixed in advance where marked)

- **D1–D3 hold and D4 fails.** As fixed in advance: the tiered scheme beats pruning, but plain 8-bit is the
  better choice at this memory. `uniform8` is better on every target and uses less memory.
- **Compared with the MMLU run** (`results/mixedprec_analysis.md`): tiered beat pruning and lost to `uniform8`
  for both targets there too. Tiered beat random for math (MP3 +0.0688) but **lost to random for law**
  (−0.0135), so D3 is not a replication across all targets.
- **L1 holds, but loud experts explain only part of the 4-bit damage.** Protecting 21 of 1,024 experts cut mean
  KL over all items from 0.0661 to 0.0490 (−26%) for 1.5 points of memory. It does not reach 8-bit quality:
  `uniform8` is 0.0014. The pre-registration's "most of the damage" wording is not supported here.
- **L2 is large for math (KL −65%, 0.0099 to 0.0035), small for code (−8%, 0.0620 to 0.0571).**
- **D3 does not isolate router ranking.** The random plans protect fewer loud experts: 10–13 of 21
  for math (tiered 15) and 7–11 for code (tiered 17). The loudest, layer 2 expert 30, is
  at 16-bit in both tiered plans and in only 1 of the 6 random plans. A random-plus-loud control was not run.
- **The code plan is weak, and the cause is not known.** The math plan has lower KL on code items than the code
  plan (0.0091 against 0.0620). It also uses more memory (64.5% against 57.9%), so this is not a like-for-like
  comparison, and unlike the loud-expert effect it is not removed by `tiered_loud`.
- **The 8-bit near-pair rule did nothing**: 7 experts (math) and 2 (code), and `two_tier` is the same.
- **Pruning is far worse than quantisation at matched memory**: WikiText-2 perplexity 40 and 45 against 10.3.

**Loud experts already at 16-bit:** 15 of 21 in the math plan and 18 of 21 in the code plan are in the
"important" tier (17 for code in the actual `tiered` bits: the near-pair rule moved one to 8-bit). The 21 loud
experts of this run were at 16-bit in 17 cases (including the loudest) in the MMLU math plan and in 11 (not the
loudest) in the law plan. So the pre-registration's statement that the router sends loud experts to 4-bit is
true for law, not in general.

**Limits:** one model, two targets, simulated round-to-nearest quantisation, no task accuracy, no real memory
or speed measured, loud threshold set on MMLU counts and not tuned here.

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

**Other predictors on gpt-oss-20b and Qwen3-30B-A3B** (beyond routing):
There are 50 tests here: 5 predictors × 5 layers × 2 models. No correction is applied, so about 2–3
of them would reach p < 0.05 by chance.
- Two results would survive a Bonferroni correction over the 50 tests (p ≤ 0.001):
  - `uniqueness_dir` in Qwen3 layer 47 (+0.108, p 0.0005);
  - `uniqueness_rw` in gpt-oss layer 6 (+0.142, p 0.0010).
- Nominal results (p < 0.05, not corrected):
  - gpt-oss layer 6: `uniqueness_dir` +0.133;
  - gpt-oss layer 23: `uniqueness_rw` +0.139, `rw_norm` −0.135, `routed_contribution` −0.138;
  - Qwen3 layer 0: `rw_norm` +0.075.
- In Qwen1.5, DeepSeek-V2-Lite and OLMoE, uniqueness was negative or near zero. A positive uniqueness
  effect in single layers of two models is a lead for a new pre-registered test, not a finding.
- `routed_contribution` and `rw_norm`, which were strong in Qwen1.5 and DeepSeek-V2-Lite, are near zero
  in Qwen3 layers 12–36. They are mixed in gpt-oss.

`forced_norm` was pre-registered and is the only one tested with Holm. The others are reported as
they came.

### Why did M2 fail? A check of `forced_norm` itself

This check was run after the M2 results were known, using only data that already existed (no new GPU
runs). It asks whether `forced_norm` is measured badly in gpt-oss and Qwen3, or whether it is measured
well but does not match the damage.

It uses `scripts/run_forced_norm_check.py`, with the same scoring as the main analysis (row-normalised,
per-category z-scores, mean Spearman over experts). The full table is in `results/forced_norm_check.md`.
Columns:
- **Reliability:** the `forced_norm` profile from profile half 0 scored against half 1.
- **Beyond routing:** the same after removing the five routing controls. This is how reliable
  `forced_norm`'s non-routing part is.
- **Overlap with usage:** `forced_norm` scored against usage, i.e. how much it copies routing.
- **Room beyond routing** and **`forced_norm` beyond routing** come from each model's analysis.

OLMoE uses layers 1, 4, 7, 9 and 11, the sweep layers whose profiles are on this machine.

| Model | Reliability | Beyond routing | Overlap with usage | Room beyond routing | `forced_norm` beyond routing |
|---|---|---|---|---|---|
| OLMoE (passes) | 0.51–0.66 | 0.24–0.38 | 0.53–0.73 | 0.04–0.23 | +0.10 to +0.28 |
| Qwen1.5 (passes) | 0.52–0.73 | 0.48–0.68 | −0.07–0.32 | 0.11–0.28 | +0.20 to +0.34 |
| DeepSeek-V2-Lite (passes) | 0.62–0.74 | 0.46–0.67 | 0.25–0.60 | 0.21–0.33 | +0.20 to +0.32 |
| gpt-oss (fails) | 0.58–0.72 | 0.37–0.68 | −0.19–0.73 | 0.05–0.17 | −0.11 to +0.12 |
| Qwen3 (fails) | 0.51–0.66 | 0.35–0.65 | 0.17–0.53 | 0.15–0.31 | −0.04 to +0.08 |

What this shows:
- **`forced_norm` is not measured badly in the failing models.** Its reliability, and the reliability
  of its non-routing part, are in the same range as in the passing models. FP8 and MXFP4 did not make
  the profile noisy.
- **`forced_norm` is not just a copy of routing there.** Its overlap with usage in gpt-oss and Qwen3 is
  no higher than in OLMoE, where it passes.
- **gpt-oss: little to predict.** Room beyond routing is small (0.05–0.17) and is significant only in
  layer 12. With 32 experts, the test has the least power of all models.
- **Qwen3: a real mismatch.** Both the damage and `forced_norm` have reliable non-routing structure,
  but the two do not line up. In Qwen3, how strongly an expert responds to a category does not tell
  what the model loses when it is removed.

**Possible reasons (only quantisation has been tested).**
- **Substitution:** Qwen3 has 128 experts with 8 active per token. When one expert is removed, a similar
  expert may take over, so the damage would depend on whether a substitute exists rather than on the
  removed expert's strength. The uniqueness measures were meant to capture this, but they add signal
  only in layer 47.
- **Quantisation, now unlikely for FP8:** both failing models are quantised and the three passing ones
  are bf16. The pre-registered FP8 check above shows that FP8 weights alone keep the signal in OLMoE
  (F1, 3 / 3 layers). MXFP4 (gpt-oss) is still untested, but gpt-oss had little room beyond routing to
  begin with.
- **Model generation and size:** the failing models are newer and larger, with more experts (Qwen3) or
  fewer (gpt-oss).

With FP8 ruled out on its own, substitution and model generation remain. These results cannot tell them
apart.

### Head-to-head: `forced_norm` alone against routing alone

M1 and M2 ask whether `forced_norm` adds anything *on top of* routing. This check asks a different
question: on its own, does it predict the pruning fingerprint as well as routing does on its own? It was
not pre-registered and was run after the M2 results. It uses existing result files only.

**Method.** `scripts/run_head_to_head.py`, on all 36 layers: the 16 OLMoE sweep layers plus the 5 layers
of each other model.
- Each predictor gets its raw score, as in the main analysis: the mean over experts of the Spearman
  correlation across categories, against the pooled fingerprint. The scores equal the saved analyses'
  raw `score_pooled` exactly (largest difference 0).
- The comparison is paired by expert: `forced_norm` against `usage`, and against `share`.
- p values come from a two-sided sign-flip test over experts with 2000 permutations, per layer, with no
  correction across layers.

Full table: `results/head_to_head.md`.

| Model | Layers | `forced_norm` | usage | share | `routed_contribution` | `forced_norm` significantly better than both | …significantly worse than both |
|---|---|---|---|---|---|---|---|
| OLMoE | 16 | +0.553 | +0.679 | +0.655 | +0.665 | 0 | 6 |
| Qwen1.5 | 5 | +0.426 | +0.392 | +0.432 | +0.525 | 1 (layer 6) | 0 |
| DeepSeek-V2-Lite | 5 | +0.473 | +0.560 | +0.522 | +0.629 | 0 | 2 |
| gpt-oss | 5 | +0.335 | +0.647 | +0.700 | +0.640 | 0 | 4 |
| Qwen3 | 5 | +0.269 | +0.504 | +0.558 | +0.497 | 0 | 5 |

**Results.**
- **Routing alone predicts the fingerprint better than `forced_norm` alone in 4 of 5 models.** Qwen1.5
  is a tie.
- Across the 36 layers, `forced_norm` is significantly better than both routing measures in 1 layer
  and significantly worse than both in 17.
- **`forced_norm` is weakest in the last layer:** OLMoE layer 15 scores −0.13 and gpt-oss layer 23
  scores −0.05, while routing scores about 0.65 there.
- `routed_contribution` (usage × routed output norm) is the best predictor in Qwen1.5 and
  DeepSeek-V2-Lite. In the other three models it is close to routing alone. It is built mostly from
  routing.

**What this means.**
- The router's own statistics are the better and cheaper guide to which expert carries which category.
- `forced_norm` carries a modest extra part that routing does not, in OLMoE, Qwen1.5 and
  DeepSeek-V2-Lite (M1). That is a complement to routing, not a replacement for it.
- Per-layer p values are not corrected for the 36 layers. The direction is consistent enough that a
  correction would not change the conclusion.

## Not done

- An MXFP4 check: the FP8 check does not cover gpt-oss's format.
- A downstream pruning test: prune experts chosen by routing alone against experts chosen by the local
  routed-output energy (`drop_sq`), and compare per-category accuracy. `drop_sq` is now the strongest
  candidate.
- Where Qwen3's remaining damage arises downstream: for example, the change in the next layers'
  inputs or in the final logits when an expert is removed.
- Qwen3.5, Granite and OLMoE-0125.
