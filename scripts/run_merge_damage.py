"""Per-axis merge damage for a random sample of expert pairs in one layer (GPU).

Cost: (1 + n_pairs) forward passes per probe batch. Pairs are sampled uniformly
(not chosen by any factor), so every factor is tested on the same unbiased set.

Example (GPU server):
  python scripts/run_merge_damage.py --model allenai/OLMoE-1B-7B-0924 --layer 15 --n-pairs 200
  python scripts/run_merge_damage.py --model allenai/OLMoE-1B-7B-0924 --layer 8  --n-pairs 200
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capfactors.adapters import make_adapters  # noqa: E402
from capfactors.merge import merge_damage, sample_pairs  # noqa: E402
from capfactors.probes import batches, build_probe_set, load_exclusions  # noqa: E402
from capfactors.runio import load_model, new_run_dir, write_manifest  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="allenai/OLMoE-1B-7B-0924")
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--n-pairs", type=int, default=200, help="<= 0 for all pairs")
    p.add_argument("--pair-seed", type=int, default=0)
    p.add_argument("--n-per-axis", type=int, default=32)
    p.add_argument("--probe-seed", type=int, default=3, help="differs from the profile (0) and ablation (1, 2) runs")
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--operator", choices=["weight", "output"], default="weight",
                   help="weight: average parameters (Oracle operator); output: average the two experts' outputs")
    p.add_argument("--exclude-manifest", nargs="*", default=[],
                   help="probe_manifest.json files whose items must not be used (e.g. the profile run's)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results"))
    a = p.parse_args()

    exclude = load_exclusions(a.exclude_manifest)
    probes = build_probe_set(a.n_per_axis, a.probe_seed, exclude=exclude)  # before loading the model: fail fast
    used = {(it.source["dataset"], it.source["config"], it.source["split"], it.source["row"]) for it in probes.items}
    if used & exclude:
        raise SystemExit(f"{len(used & exclude)} probe items overlap the excluded manifests.")

    run = new_run_dir(Path(a.out), f"merge_L{a.layer}" if a.operator == "weight" else f"outmerge_L{a.layer}")
    write_manifest(run, vars(a), {"excluded_items": len(exclude), "overlap_with_excluded": 0})
    probes.save_manifest(run / "probe_manifest.json")
    model, tok = load_model(a.model, a.device)
    ad = make_adapters(model)[a.layer]
    pairs = sample_pairs(ad.n_units, a.n_pairs, a.pair_seed)

    res = merge_damage(model, ad, batches(probes, tok, a.batch_size, a.max_len, a.device),
                       len(probes.axis_names), pairs, operator=a.operator)
    np.savez_compressed(run / f"merge_L{a.layer}.npz", kind=ad.kind, **res)
    print(f"Saved per-axis merge damage for {len(pairs)} pairs in layer {a.layer} to {run}")


if __name__ == "__main__":
    main()
