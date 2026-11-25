# Pre-registration addendum: does FP8 alone remove the `forced_norm` signal? (OLMoE)

**Commit this file before the run; the commit is the timestamp.** This extends the exploratory item
"OLMoE layer 8 with `--quant fp8` against bf16" in `PREREG_MODELS.md`. It is written after the M2
results were known (`MODELS_RESULTS.md`, commits `3dfcedd` and `f7e570a`): `forced_norm` added nothing
beyond routing in gpt-oss-20b and Qwen3-30B-A3B-FP8 (0 / 5 layers each), while it passed in OLMoE,
Qwen1.5 and DeepSeek-V2-Lite. Both failing models are quantised and all passing ones are bf16. This
run asks whether FP8 weights on their own remove the signal, in a model where it is known to exist.

## Run

`bash scripts/run_models.sh olmoefp8` on the L40S:
- `allenai/OLMoE-1B-7B-0924`, quantised on load to fine-grained FP8 (`--quant fp8`: 128 × 128 weight
  blocks, dynamic activation scaling), layers **4, 8, 12**;
- profiles with probe seed 0 and pruning fingerprints with probe seed 6, 64 questions per category,
  with the OLMoE sweep's exclusions, at batch 8. These are the same questions, settings and batch size
  as the bf16 sweep;
- the smoke test must print `ALL OK`, and must report FP8 (`float8`) expert weights in every tested
  layer, before the profiles run.

bf16 reference (the OLMoE sweep, already run, same questions and batch size):

| Layer | Profiles | Pruning fingerprint |
|---|---|---|
| 4 | `results/20261123T172704_profiles` | `results/20261123T175232_ablation_L4` |
| 8 | `results/20261121T141434_profiles` | `results/20261123T181551_ablation_L8` |
| 12 | `results/20261122T130547_profiles` | `results/20261123T183918_ablation_L12` |

## Analysis

1. `run_validate_ablation.py --row-normalize --primary-layers 4 8 12 --primary-predictors forced_norm`,
   2000 expert permutations, run separately on the FP8 runs and on the bf16 reference. Holm correction
   is across the 3 layers within each precision. This is the scoring used for M1 and M2.
2. `run_quant_compare.py` (descriptive):
   - how well the FP8 fingerprint agrees with the bf16 one, next to the bf16 split-half;
   - how well the FP8 `forced_norm` profile agrees with the bf16 one, next to its own split-half;
   - `forced_norm` beyond routing, and routing / bound, in both precisions.

## Hypothesis and decision rule

**F1.** Under FP8, `forced_norm` is positive beyond routing with Holm p < 0.05 in at least 2 of the 3
layers.
- **F1 holds:** FP8 weights alone do not remove the signal in OLMoE. Quantisation to FP8 then does not
  explain the Qwen3 failure on its own.
- **F1 fails:** FP8 alone removes or weakens the signal. Quantisation becomes a likely explanation for
  the Qwen3 failure, and FP8 results should not be compared directly with bf16 ones.
- **Not informative:** if the bf16 reference does not itself pass (Holm p < 0.05 in at least 2 of 3
  layers), no conclusion is drawn.

## Limits, stated in advance

- One model and three layers.
- On-load FP8 of a bf16 model is close to, but not the same as, Qwen3's released FP8 checkpoint.
- gpt-oss used MXFP4 (4-bit) weights, dequantised to bf16. This run does not test MXFP4, so it cannot
  explain the gpt-oss result. gpt-oss also had little room beyond routing in the first place.
- All results are reported, whichever way they come out.
