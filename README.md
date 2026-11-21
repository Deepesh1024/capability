# capability — measuring what MoE experts (and dense MLP units) do

A clean, standalone package for testing new **capability factors**. It does not
import or modify anything in `CARE-MoE/Experiments-V3`; it only *reads* the
Oracle merge-KL matrices there to validate against.

## Why this exists

The audit of Experiments-V3 found that the original capability vector Cᵢ shows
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
scripts/run_profiles.py  GPU: profiles for chosen layers
scripts/run_ablation.py  GPU: ablation damage for one layer
scripts/run_validate.py  laptop: tests factors against Experiments-V3 Oracle KL
tests/                   15 tests on tiny random OLMoE / Llama models (CPU, no downloads)
```

## Run order (GPU server, e.g. the L40S)

OLMoE-1B-7B needs ~14 GB in bf16, so it cannot run on an 8 GB laptop.

```bash
pip install -r requirements.txt
python scripts/run_profiles.py --model allenai/OLMoE-1B-7B-0924 --layers 0 8 15 --n-per-axis 64
python scripts/run_ablation.py --model allenai/OLMoE-1B-7B-0924 --layer 8 --n-per-axis 32 --probe-seed 1
python scripts/run_ablation.py --model allenai/OLMoE-1B-7B-0924 --layer 8 --n-per-axis 32 --probe-seed 2   # reliability
```

Then, anywhere (copy the `results/` folders back if needed):

```bash
python scripts/run_validate.py --profiles results/<run>/profiles_L8.npz --ablation results/<run>/ablation_L8.npz --oracle-layer middle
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
  text (Experiments-V3 exp1); the probes are MMLU / ARC. A factor can describe
  probe behaviour well and still not predict WikiText merge damage.
- Probes come from the MMLU / ARC **test** splits (dev splits are too small).
  `probe_manifest.json` lists every row used; exclude those rows from any
  downstream MMLU / ARC evaluation.
- `ablation_*` reliability needs two ablation runs with different probe seeds.

## Tests

```bash
python -m pytest -q tests
```
