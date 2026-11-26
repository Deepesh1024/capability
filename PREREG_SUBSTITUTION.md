# Pre-registration: does substitution explain the pruning fingerprint where routing does not?

**Commit this file before the runs; the commit is the timestamp.** Written after the M2, FP8,
head-to-head and expert-direction results (`MODELS_RESULTS.md`).

## Background

- In Qwen3-30B-A3B the pruning fingerprint has reliable structure beyond routing in all 5 layers
  (+0.15 to +0.31). Nothing explains it: not `forced_norm`, the uniqueness measures, `rw_norm` or
  `routed_contribution`. FP8 alone does not explain it either (`PREREG_FP8.md`, F1 held).
- Different experts write unrelated outputs (cross-expert overlap ≈ 0 after centring).
- When an expert is removed, the router hands its tokens to other experts. In routers without top-k
  renormalisation, every token's remaining weights also rise slightly.
- So the damage may depend less on how strong the removed expert is and more on how well the experts
  that take over replace it.

None of the earlier predictors looked at which experts actually take over. This run does.

## Measure

`capfactors.factors.removal_deltas` and `extract_substitution`, run by `scripts/run_substitution.sh`.
For each layer and routed expert e, on the profile questions (probe seed 0, 64 per category, the same
as the profiles):
- **`removal_sq`** (primary): the mean over all tokens of the squared change in the MoE block output
  when e is removed. The router re-chooses among the remaining experts and re-normalises, exactly as in
  the pruning runs. This is the local effect of removal *with substitution*.
- **`drop_sq`**: the same for the contribution e would leave behind if nothing took over
  (w_e · E_e(x)). This is the local effect *without substitution*.
- `removal_norm` and `drop_norm`: the unsquared versions, reported.

Correctness:
- Tests check, for every supported router family, that the local effect equals the change in the real
  block when the expert is removed (`tests/test_architectures.py`).
- Every run repeats this check against the live model in each layer and stops if the relative error,
  on tokens that used the expert, exceeds 0.15. bf16 and FP8 rounding give errors well below that; a
  wrong routing rule gives errors of order 1.

## Runs

Same models, layers and batch sizes as the profile and pruning runs. Qwen3 runs first.

| Key | Model | Layers |
|---|---|---|
| qwen3 | Qwen/Qwen3-30B-A3B-FP8 | 0, 12, 24, 36, 47 |
| olmoe | allenai/OLMoE-1B-7B-0924 (bf16) | 0–15 |
| qwen15 | Qwen/Qwen1.5-MoE-A2.7B | 0, 6, 12, 18, 23 |
| dsv2lite | deepseek-ai/DeepSeek-V2-Lite | 1, 7, 13, 20, 26 |
| gptoss | openai/gpt-oss-20b (dequantised to bf16) | 0, 6, 12, 18, 23 |

The target is the existing pruning fingerprints (probe seed 6, `MODELS_RESULTS.md` and
`SWEEP_RESULTS.md`). They share no question with the profile questions used here.

## Analysis

`scripts/run_validate_substitution.py`, per model:
- the same scoring as M1 and M2 (`--row-normalize` scoring, the five routing controls, 2000 expert
  permutations);
- Holm correction across that model's layers for `removal_sq` beyond routing;
- `removal_sq` against `drop_sq` beyond routing, paired by expert, with a two-sided sign-flip test
  (2000).

## Hypotheses

**SU1 (primary).** In Qwen3, `removal_sq` is positive beyond routing with Holm p < 0.05 in at least 4
of 5 layers.

**SU2.** The same for each other model, tested and reported per model: at least 4 of 5 layers, or for
OLMoE at least 13 of 16 layers.

**SU3 (substitution matters).** In Qwen3, `removal_sq` scores higher than `drop_sq` beyond routing
(paired by expert, p < 0.05) in at least 3 of 5 layers. Reported for all models.

**Reading the results, fixed in advance:**
- **SU1 and SU3 hold:** which experts take over explains Qwen3's fingerprint beyond routing.
- **SU1 holds, SU3 fails:** the local effect predicts the fingerprint, but substitution is not why;
  the local lost contribution is enough.
- **SU1 fails:** Qwen3's remaining structure is not explained by the layer's local effect. It arises
  further downstream in the network.

**Descriptive, no threshold.**
- The share of the lost contribution that substitutes recover: 1 − Σ `removal_sq` / Σ `drop_sq`.
- Raw scores against routing alone (as in the head-to-head).
- `forced_norm`, as a reference.

## Limits, stated in advance

- Scoring layers by how much their output changes when an expert is removed is a known kind of pruning
  criterion; for example, expert-pruning methods that minimise layer-output reconstruction loss. The
  new parts here are:
  - the per-category test against measured pruning damage, beyond routing, with noise ceilings;
  - the split into "with" and "without" substitution.
- The local effect is computed on the profile questions, not on the fingerprint questions.
- All models and layers are reported, including failures.
