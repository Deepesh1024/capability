# capability — measuring what MoE experts (and dense MLP units) do

A clean, standalone package for testing new **capability factors**. It does not
import or modify anything in an earlier, separate experiment repository; it only *reads* the
Oracle merge-KL matrices there to validate against.

## Why this exists

The audit of the earlier experiment repository found that the original capability vector Cᵢ shows
no detectable rank correlation with merge damage (ρ = −0.03 / 0.06), while
routing usage (ρ ≈ 0.56–0.77) and routing-weighted output distance (ρ ≈ 0.84 on
substitution damage) do. Cᵢ has two fixable design flaws:

1. **Wrong input.** It fed experts `hidden_states[layer]` (the raw residual
   stream). Inside the model, experts receive the post-attention *normalized*
   state.
2. **Norm only.** It kept ‖Eᵢ(h)‖ and threw away the output direction, so two
   experts that write orthogonal outputs of equal size look identical.

## Factors

| Factor | Name in results | What it is | MoE | Dense |
|---|---|---|---|---|
| Old Cᵢ, correct input | `norm_profile` | mean output norm per axis (row-normalised), on the true expert input | ✓ | ✓ |
| **Output direction** | `direction` | per-axis mean output **vector**; distance = mean (1 − cosine) over axes | ✓ | ✓ |
| Routing-weighted direction | `rw_direction` | as above, each token weighted by the router probability of the unit | ✓ | – |
| Routing share profile | `share_profile` | per-axis fraction of tokens whose top-k includes the unit | ✓ | – |
| **Ablation profile** | `ablation_profile` | per-axis KL(P_base ‖ P_without_unit); distance between units' damage profiles | ✓ | ✓ |
| Ablation totals | `ablation_min_total`, `ablation_sum_total` | total damage of the less important / both units | ✓ | ✓ |

Every factor is computed on **two halves of the probe set** so its
reliability (split-half agreement of pairwise distances) is reported next to
its predictive value. All factors are tested **after controlling for usage**.

**Which usage?** The control must be measured on the same text as the target.
The Oracle merge KL was measured on WikiText-2, so `run_validate.py` controls for
WikiText routing frequency (the earlier experiment repository exp1) by default
(`--usage-source wikitext`). Probe usage (MMLU/ARC) is nearly unrelated to it
(Spearman −0.29 to +0.12 across layers) and is a much weaker control.

## Per-category merge damage (the direct capability test)

Merge damage on WikiText is mostly explained by usage (Spearman 0.55–0.85), so
it is a weak target for *capability*. `run_merge_damage.py` merges a uniform
random sample of expert pairs, one at a time, with the same operator as the
Oracle (both slots ← ½(Wᵢ + Wⱼ), one layer, router unchanged), and records
the KL damage **on each probe category**. `run_validate_merge.py` then asks:

- **Which categories does a merge hurt?** (primary) For each pair, does the
  per-axis predictor (e.g. per-axis direction distance) rank the 10 axes the
  same way as the pair's damage shares? Axes are z-scored across pairs (so an
  axis that is always hurt more cannot drive it) and **all routing** (usage,
  share, usage², log usage, log share) is removed first. p-values come from
  relabelling experts (pairs share experts), Holm-corrected.
- **How much does it hurt?** (secondary) Pair-level factor vs total probe
  damage, with probe-text routing controls (usage sum, share sum, |usage diff|).
- **Cross-check:** total probe damage vs the WikiText Oracle KL on the same pairs.

### First result and replication

First run (layer 15, pair seed 0): `rw_direction` predicted which categories a
merge hurts beyond all routing (+0.149, p = 0.007); `direction` did not survive
the full routing control (+0.099, p = 0.098); nothing at layer 8. The
replication is pre-registered in [PREREGISTRATION.md](PREREGISTRATION.md):
new pairs, probes disjoint from the profile probes, layers 12–15.

```bash
python scripts/run_profiles.py --layers 12 13 14 --n-per-axis 64 --probe-seed 0
for L in 15 14 13 12; do
  python scripts/run_merge_damage.py --layer $L --n-pairs 200 --pair-seed 1 --probe-seed 4 \
    --exclude-manifest results/20261121T141434_profiles/probe_manifest.json
done
```

Dense models: the MLP's intermediate neurons are split into `--dense-groups`
contiguous groups, each treated as one unit (fixed, arbitrary grouping). There
is no Oracle merge matrix for dense models yet, so `run_validate.py` currently
targets OLMoE only; profiles and ablation run on dense models already.

## Layout

```
capfactors/adapters.py   units, routing, ablation hooks (fused OLMoE, ModuleList MoE, dense gated MLP)
capfactors/probes.py     10-axis probe set (MMLU subjects + ARC-Challenge), seeded, with manifest
capfactors/factors.py    profile extraction (one pass) and per-axis ablation damage
capfactors/validate.py   distances, Spearman / partial Spearman, expert bootstrap, split-half reliability
capfactors/merge.py      Oracle-matched pair merge (exact restore) and per-axis merge damage
capfactors/axis_analysis.py  "which categories" profile test and total-damage test
scripts/run_profiles.py  GPU: profiles for chosen layers
scripts/run_ablation.py  GPU: ablation damage for one layer
scripts/run_merge_damage.py  GPU: per-axis merge damage for random pairs in one layer
scripts/run_validate.py  laptop: tests factors against the earlier experiment repository Oracle KL
scripts/run_validate_merge.py  laptop: analyses per-axis merge damage
tests/                   20 tests on tiny random OLMoE / Llama models (CPU, no downloads)
```

## Run order (GPU server, e.g. the L40S)

OLMoE-1B-7B needs ~14 GB in bf16, so it cannot run on an 8 GB laptop.

```bash
pip install -r requirements.txt
python scripts/run_profiles.py --model allenai/OLMoE-1B-7B-0924 --layers 0 8 15 --n-per-axis 64
python scripts/run_ablation.py --model allenai/OLMoE-1B-7B-0924 --layer 8 --n-per-axis 32 --probe-seed 1
python scripts/run_ablation.py --model allenai/OLMoE-1B-7B-0924 --layer 8 --n-per-axis 32 --probe-seed 2   # reliability
```

Per-category merge damage (≈ 200 pairs per layer, probe seed 3; cost (1 + 200) forwards per batch):

```bash
python scripts/run_merge_damage.py --model allenai/OLMoE-1B-7B-0924 --layer 15 --n-pairs 200
python scripts/run_merge_damage.py --model allenai/OLMoE-1B-7B-0924 --layer 8 --n-pairs 200
```

Then, anywhere (copy the `results/` folders back if needed):

```bash
python scripts/run_validate.py --profiles results/<run>/profiles_L8.npz --ablation results/<run>/ablation_L8.npz --oracle-layer middle
python scripts/run_validate_merge.py --merge results/<run>/merge_L15.npz --profiles results/<run>/profiles_L15.npz --oracle-layer last
python scripts/run_validate_merge.py --merge results/<run>/merge_L8.npz --profiles results/<run>/profiles_L8.npz --ablation results/<run>/ablation_L8.npz --oracle-layer middle
```

Layer mapping used by the Oracle matrices: first = 0, middle = 8, last = 15.
Ablation cost is (1 + 64) forward passes per probe batch; runtimes have not
been measured yet.

## Suggested decision rule (fix it before looking at results)

A factor counts as evidence of capability only if **both** hold:

- split-half reliability ≥ 0.8, and
- the 95% CI of its partial Spearman given usage excludes zero.

Report every factor, including the ones that fail. Several factors are tested
on the same target, so treat the table as exploratory unless you correct for
multiple comparisons.

## Caveats

- The Oracle KL target merges a pair **in one layer** on WikiText-2 *train*
  text (the earlier experiment repository exp1); the probes are MMLU / ARC. A factor can describe
  probe behaviour well and still not predict WikiText merge damage.
- Probes come from the MMLU / ARC **test** splits (dev splits are too small).
  `probe_manifest.json` lists every row used; exclude those rows from any
  downstream MMLU / ARC evaluation.
- `ablation_*` reliability needs two ablation runs with different probe seeds.

## Tests

```bash
python -m pytest -q tests
```

## Other MoE models

Qwen1.5/2/3/3.5-MoE, DeepSeek-V2, Mixtral, gpt-oss and Granite-MoE are supported, including shared experts and FP8 / MXFP4 checkpoints. See `MODELS.md` for what fits on one 48 GB GPU and how to run, and `PREREG_MODELS.md` for the planned test.
