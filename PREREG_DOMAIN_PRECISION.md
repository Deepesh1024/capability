# Pre-registration: domain-aware mixed precision on math and code data (OLMoE)

**Commit this file and the code before the run; the commit is the timestamp.**

## Why

The MMLU-based test (`PREREG_MIXED_PRECISION.md`, run `results/20261129T182012_mixedprec`):
- The tiered scheme beat pruning at matched memory by a wide margin.
- Plain 8-bit for every expert, which uses less memory, beat the tiered scheme.
- The 8-bit near-pair rule had no effect.
- Exploratory: most of the damage seemed to come from quantising a few extremely loud experts (one in
  layer 2 has about 73,000× the median output energy). The router rarely selects them, so router-based
  ranking sends them to 4-bit.

This run repeats the test on real math and code data instead of MMLU questions. It adds one rule from that
finding: keep the loud experts at 16-bit.

## Data (`capfactors/domains.py`)

Calibration sets the plan; evaluation measures it. They never share a split or a dataset.

| | Calibration (256 texts each, seed 0) | Evaluation (seed 1) |
|---|---|---|
| Math | GSM8K train (question + worked answer) | GSM8K test (500), MATH test (500, 7 subjects; problem + solution) |
| Code | CodeParrot clean-valid Python files | MBPP test (500; task + code), HumanEval (all 164; prompt + solution) |
| General | WikiText-2 train (paragraphs ≥ 400 characters) | WikiText-2 test, a standard protocol (128 chunks × 512 tokens) |

Texts are truncated to 512 tokens. Every sampled row is listed in `data_manifest.json`.

## Rule (`scripts/run_domain_precision.py`, `make_plans`)

Model: `allenai/OLMoE-1B-7B-0924` (bf16), all 16 layers. Targets: **math** and **code**. Per layer:
- **Tiers:** the same rule as `PREREG_MIXED_PRECISION.md`, with router statistics from the calibration
  text instead of MMLU.
  - 16-bit for the experts receiving 80% of the target domain's router selections.
  - 8-bit for the lower expert of a near pair: MMLU category profiles correlate ≥ 0.9 and the order flips
    between calibration halves. The similarity uses the OLMoE sweep's MMLU profiles, as before.
  - 4-bit for the rest.
- **Loud experts:** routed output energy on all calibration text (math + code + general) at least 10× the
  layer median. The 10× threshold was chosen from the counts on MMLU data (23 of 1,024 experts there),
  not from any evaluation.

The plans are computed inside the run from the calibration statistics and written to `plan_math.json` and
`plan_code.json` before any evaluation. The rule is fixed here; the resulting memory numbers are not known
in advance.

## Conditions

Per target:
- `tiered` (the proposal);
- `two_tier` (16 / 4);
- `prune` (most-selected experts at 16-bit, the rest removed, matched memory);
- `random_s0..2` (the same tier counts, random experts);
- `tiered_loud` (`tiered` with loud experts at 16-bit).

Shared by both targets: `uniform8`, `uniform4`, and `uniform4_loud` (4-bit everywhere except loud experts
at 16-bit).

Quantisation is simulated round-to-nearest, per group of 128, as before. Memory counts expert weights with
group scales; everything else stays 16-bit.

## Measures

Per evaluation item (text or WikiText chunk), on every condition:
- the mean KL(original ‖ compressed) over its tokens (**primary**);
- the summed token negative log-likelihood, giving perplexity per evaluation set.

Checks that stop the run:
- the local substitution check during calibration (relative error ≤ 0.15);
- the untouched copy matches the original;
- every pruning hook fires.

## Hypotheses

KL is paired by item and tested with a two-sided sign-flip test (10,000 flips), p < 0.05. Target items are
GSM8K + MATH for math, and MBPP + HumanEval for code. Tested per target:
- **D1 (primary):** `tiered` < `prune` on target items.
- **D2:** `tiered` < `prune` on all other items (the other domain + WikiText-2).
- **D3:** `tiered` < random allocation (mean of the 3 seeds) on target items.
- **D4:** `tiered` < `uniform8` on target items (`uniform8` uses less memory).
- **L2:** `tiered_loud` < `tiered` on target items.

Target-independent:
- **L1:** `uniform4_loud` < `uniform4` on all items.

**Reading the results, fixed in advance:**
- **D1–D3 hold and D4 fails (as on MMLU):** the tiered scheme beats pruning, but plain 8-bit is the better
  choice at this memory.
- **L1 holds:** protecting a few loud experts reduces 4-bit damage. Then `uniform4_loud` against
  `uniform8` (descriptive) shows whether near-8-bit quality is possible at about half the memory.
- **L1 fails:** the loud-expert explanation from the MMLU run is not supported.

**Descriptive:**
- perplexity per evaluation set and memory for every condition;
- `uniform4_loud` against `uniform8`;
- `two_tier` against `tiered`.

## Limits, stated in advance

- One model and two targets.
- Simulated round-to-nearest quantisation; no real memory or speed measured.
- No task accuracy (GSM8K exact match, HumanEval pass@1). These need generation and are a follow-up.
- CodeParrot is GitHub code, so MBPP and HumanEval solutions may resemble calibration files. Calibration
  sets the plan only; it is never scored.
- All conditions and both targets are reported, including failures.
