# Pre-registration: replication of the layer-15 direction result

Written 2026-11-22, **before** any replication run. The commit that adds this file is
the timestamp. Analysis code: `scripts/run_validate_merge.py` and
`capfactors/axis_analysis.py` as of that commit; they will not be changed for the
primary and secondary tests.

## What is being replicated

First run (pair seed 0, probe seed 3, 200 random pairs, OLMoE-1B-7B-0924, layer 15):
the profile test ("which categories does a merge hurt?") with all routing removed
(usage, share, usage², log usage, log share) and an expert-level permutation null gave

| Predictor | Score | p (experts) |
|---|---|---|
| `rw_direction` | +0.149 | 0.007 |
| `direction` | +0.099 | 0.098 |

At layer 8 neither factor showed any signal. Weaknesses of that run: one pair sample;
65 of its 320 probe items were also in the profile probes; the strong control was
chosen after seeing the usage-only results.

## Replication design

- Model: `allenai/OLMoE-1B-7B-0924`, bf16, same server.
- Profiles: probe seed 0, 64 per axis (layer 15 reused from
  `results/20261121T141434_profiles`; layers 12–14 run fresh with the same seed; the
  probe manifests must be identical, otherwise this is reported).
- Merge damage: layers 12, 13, 14, 15; **pair seed 1** (new pairs), **probe seed 4**,
  32 per axis, 200 pairs per layer, **probe items disjoint from the profile probes**
  (`--exclude-manifest` with the profile run's `probe_manifest.json`; the script refuses
  to run if any overlap remains).
- Merge operator unchanged (both slots ← ½(Wᵢ + Wⱼ), one layer, router unchanged).

## Hypotheses and decision rules

**H1 (primary).** At layer 15, `rw_direction` has a positive primary profile score
(all routing removed) with expert-permutation p < 0.05 (two-sided, 2000 permutations).
H1 replicates if and only if both hold.

**H2 (secondary).** Same test for `direction` at layer 15.

**H3 (secondary).** At layer 15, `rw_direction` has a positive partial Spearman with
total probe damage given pair-level routing (usage sum, share sum, |usage difference|),
expert-relabelling p < 0.05.

**Exploratory.** Layers 12–14, all other predictors, and any analysis not listed above.
These are reported in full but no claim rests on them.

If H1 fails, the first layer-15 result is reported as **not replicated**, together with
both runs' numbers. All runs and results are reported, including failures.
