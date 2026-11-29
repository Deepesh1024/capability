# Pre-registration: domain-aware mixed-precision experts (OLMoE)

**Commit this file, `allocations/` and the code before the run; the commit is the timestamp.**

## Idea

Compress an MoE model for a target domain without deleting anything:
- the experts the router uses for that domain stay **16-bit**;
- the experts it does not need go to **4-bit**;
- when two important experts are so alike that the router cannot reliably tell which matters more, the
  lower-ranked one goes to **8-bit**.

The aim is to keep the target domain close to the original model and other domains better than pruning
does, at the same memory.

## Tier rules (`capfactors/quantize.py`, `tiers`)

Computed per layer from the existing OLMoE profile runs: router statistics on the profile questions,
probe seed 0. These are the sweep's profiles in `results/20261121T141434_profiles`, `…20261122T130547…`
and `…20261123T172704…`.

- **Importance:** the router selection rate on the target domain (`share`: the fraction of the domain's
  tokens whose top-8 includes the expert).
- **Important → 16-bit:** the smallest set of experts that receives 80% of the domain's selections.
- **Near pair → the lower one to 8-bit:** two important experts whose category profiles (router usage
  across all 10 categories) correlate ≥ 0.9, *and* whose order on the target flips between the two
  question halves, so the router cannot rank them reliably. Pairs are taken most-similar first; each
  expert is moved at most once.
- **The rest → 4-bit.**

The cut-offs (80% coverage, correlation 0.9) were chosen by looking only at the resulting tier *counts*
on the profile data, before any evaluation run. Router selection rate replaced routed-output energy as the
importance measure because, in layers 1–3, energy put 90% of the domain on one or two experts.

## Plans (fixed in `allocations/olmoe_math.json` and `allocations/olmoe_law.json`)

Model: `allenai/OLMoE-1B-7B-0924`, all 16 layers, 64 experts each. Targets: **math** and **law**.

| Condition | What it is | Expert memory, math / law |
|---|---|---|
| `tiered` | **the proposal** (16 / 8 / 4) | 58.1% / 66.4% |
| `two_tier` | 16 / 4, without the 8-bit rule | 58.8% / 70.3% |
| `prune` | keep the most-selected experts at 16-bit and remove the rest; the router re-chooses | 58.1% / 66.5% |
| `random_s0..2` | the same numbers of 16 / 8 / 4-bit experts as `tiered`, assigned at random | 58.1% / 66.4% |
| `uniform8` | every expert 8-bit | 51.6% |
| `uniform4` | every expert 4-bit | 26.6% |

Memory counts expert weights only, with one fp16 scale and one fp16 zero point per group of 128 weights.
Attention, embeddings and routers stay 16-bit in every condition. Math has about 27 sixteen-bit experts
per layer and 14 eight-bit experts in total; law has about 33 per layer and 83 eight-bit in total.

## Quantisation and evaluation

- **Quantisation:** simulated, asymmetric round-to-nearest per group of 128 input weights, applied per
  expert (`fake_quant_`). It gives the accuracy of b-bit experts; memory is computed, not measured. The
  same quantiser is used in every condition.
- **Run:** `scripts/run_mixed_precision.py`. Two copies of the model are loaded. Before each condition
  the working copy is restored from the original; it is then quantised or pruned.
- **Questions:** the pruning-fingerprint questions (probe seed 6, the OLMoE sweep's exclusions, 64 per
  category, 640 in total). They share no item with the profile questions that set the tiers.
- **Per question:**
  - the mean KL(original ‖ compressed) over its tokens (**primary**);
  - whether the correct option letter gets the highest score after "Answer:" (secondary).
- **Built-in checks that stop the run:**
  - the restored copy must match the original (KL < 1e-6);
  - every pruning hook must fire.

## Hypotheses

Each is tested separately for math and for law. Every test compares KL paired by question, with a
two-sided sign-flip test (10,000 flips) and p < 0.05.

- **MP1 (primary).** On target-domain questions, `tiered` has lower KL than `prune` at matched memory.
- **MP2.** On all other questions, `tiered` has lower KL than `prune`.
- **MP3.** On target-domain questions, `tiered` has lower KL than random allocation (mean of the 3
  seeds). This tests whether choosing *which* experts to quantise matters.
- **MP4.** On target-domain questions, `tiered` has lower KL than `uniform8`, which uses *less* memory.

**Reading the results, fixed in advance:**
- **MP1–MP3 hold, MP4 holds:** domain-aware mixed precision is worth using. It beats pruning and plain
  8-bit for the target domain.
- **MP1–MP3 hold, MP4 fails:** it beats pruning at the same memory, but plain 8-bit everywhere is as good
  or better with less memory. Then plain 8-bit is the better product choice.
- **MP3 fails:** the choice of experts does not matter; the gain comes from quantising rather than
  deleting.

**Descriptive.**
- The 8-bit rule: `tiered` against `two_tier` (the memory saved and the KL change).
- `uniform4`.
- Accuracy per condition. With 64 questions per category, accuracy is a coarse signal; KL is primary.

## Limits, stated in advance

- One model (OLMoE) and two target domains.
- Simulated round-to-nearest quantisation. GPTQ, AWQ or HQQ would do better at 4-bit, in every condition
  alike. No real memory or speed is measured.
- Pruning uses the same router-selection ranking. REAP's own score could prune differently.
- All conditions and both targets are reported, including failures.
