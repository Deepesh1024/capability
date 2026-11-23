# Pre-registration: capability as the pruning fingerprint

Written 2026-11-23, **before** the runs below. The commit adding this file is the timestamp.
Analysis code: `scripts/run_validate_ablation.py` and `capfactors/expert_analysis.py` as of
that commit.

## Why this test

Merge damage is mostly "how much the model relies on the two experts" (layer 8: merge damage
≈ 0.9 × the sum of the two experts' removal damage, Spearman 0.975), so it is a poor target
for capability. Here capability is defined causally:

> **Pruning fingerprint** of expert e = how much worse the model gets on each of the 10
> categories when e alone is removed and the router re-chooses among the others.

A cheap profile (computed without pruning) is a capability measure only if it predicts the
fingerprint **beyond routing**. Exploratory result that motivated this (layer 8, existing
ablation seeds 1 and 2): split-half ceiling +0.615; usage alone +0.595 (≈ 97% of the ceiling).

## Runs

- Model `allenai/OLMoE-1B-7B-0924`, bf16, L40S.
- Ablation for layers **8, 12, 13, 14, 15**: 64 items per category, **probe seed 5**,
  probes disjoint from the profile probes (`--exclude-manifest` with
  `results/20261121T141434_profiles/probe_manifest.json`). Each run is split into two
  disjoint halves (even / odd item) for the noise ceiling.
- Profiles (unchanged, probe seed 0): layers 8 and 15 from `20261121T141434_profiles`,
  layers 12–14 from `20261122T130547_profiles`.

## Predictors

Routing baselines: `usage`, `share`. Non-routing: `forced_norm`, `uniqueness_dir`,
`rw_norm`, `routed_contribution`, `uniqueness_rw`. "Beyond routing" removes usage, share,
usage², log usage, log share. p-values: expert permutation (2000), two-sided.

## Hypotheses

**H1 (primary).** In layers 12–15, at least one non-routing predictor has a positive score
beyond routing with Holm-corrected p < 0.05 across the 20 (layer × predictor) tests.

**H2 (secondary).** At layer 8, the better of `usage` / `share` reaches at least 90% of the
split-half ceiling.

**Descriptive (no test).** The ceiling, the room left beyond routing, and the routing /
ceiling ratio for each layer.

If H1 fails, the conclusion is: *with these measures, an OLMoE expert's capability (what the
model loses without it) is explained by routing; no output-based measure adds reliable
information.* All runs and results are reported, including failures.
