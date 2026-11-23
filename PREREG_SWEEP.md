# Pre-registration: response strength beyond routing, across all 16 layers

Written 2026-11-23, **before** the runs below. The commit adding this file is the timestamp.
Analysis: `scripts/run_validate_ablation.py --row-normalize` and `capfactors/expert_analysis.py`
as of that commit.

## Background

`PRUNING_RESULTS.md`: in layers 8 and 12–15 (probe seed 5), response strength (`forced_norm`)
predicted the pruning fingerprint beyond routing. With the scale-consistent analysis (addendum,
exploratory) it did so in all five layers (+0.17 to +0.23). This run tests that across depth
on fresh questions, with the scale-consistent analysis fixed as primary.

## Runs

- Model `allenai/OLMoE-1B-7B-0924`, bf16, L40S.
- Profiles, probe seed 0 (64 per category): layers 1–7 and 9–11 new; 0, 8, 15 from
  `20261121T141434_profiles`; 12–14 from `20261122T130547_profiles`. The probe manifests must be
  identical, otherwise this is reported.
- Pruning fingerprint, **all 16 layers**: 64 items per category, **probe seed 6**, disjoint from
  the profile probes (seed 0) **and** from the earlier pruning probes (seed 5)
  (`--exclude-manifest` with both manifests; the script refuses any overlap).

## Analysis

`run_validate_ablation.py --row-normalize --primary-layers 0 … 15 --primary-predictors forced_norm`:
predictor, routing controls (usage, share, usage², log usage, log share) and target as per-expert
shares; expert-level permutation (2000), two-sided.

## Hypotheses

**H1 (primary).** `forced_norm` has a positive score beyond routing with Holm-corrected
p < 0.05 (16 tests, one per layer) in **at least 12 of the 16 layers**.

**H2 (secondary, replication).** In each of layers 8, 12, 13, 14 and 15, `forced_norm` is
positive beyond routing with Holm p < 0.05 (from the H1 family).

**H3 (secondary).** Routing (best of usage / share) reaches at least 80% of the √(split-half)
bound in every layer.

**Exploratory.** Room beyond routing by depth; all other predictors; the separate
merge-vs-prune comparison runs.

All layers and all predictors are reported, including failures. If H1 fails, the claim is
limited to the layers that pass, reported as layer-specific.
