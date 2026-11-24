"""Factor 1: per-axis ablation damage (one unit removed at a time) for one layer.

Cost: (1 + n_units) forward passes per probe batch. Use a smaller probe set
than for profiles, e.g. --n-per-axis 32.

Example (GPU server):
  python scripts/run_ablation.py --model allenai/OLMoE-1B-7B-0924 --layer 8 --n-per-axis 32
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capfactors.adapters import make_adapters  # noqa: E402
from capfactors.factors import ablation_damage  # noqa: E402
from capfactors.probes import batches, build_probe_set, load_exclusions  # noqa: E402
from capfactors.runio import load_model, new_run_dir, write_manifest  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="allenai/OLMoE-1B-7B-0924")
    p.add_argument("--layer", type=int, default=8)
    p.add_argument("--units", type=int, nargs="*", default=None, help="default: all units of the layer")
    p.add_argument("--n-per-axis", type=int, default=32)
    p.add_argument("--probe-seed", type=int, default=1, help="use a different seed from the profile run")
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--dense-groups", type=int, default=64)
    p.add_argument("--no-shared", action="store_true", help="skip removing the shared expert(s)")
    p.add_argument("--exclude-manifest", nargs="*", default=[],
                   help="probe_manifest.json files whose items must not be used (e.g. the profile run's)")
    p.add_argument("--quant", choices=["none", "fp8"], default="none",
                   help="fp8: quantise on load (for models too large for the GPU in bf16)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results"))
    a = p.parse_args()

    exclude = load_exclusions(a.exclude_manifest)
    probes = build_probe_set(a.n_per_axis, a.probe_seed, exclude=exclude)  # before loading the model: fail fast
    used = {(it.source["dataset"], it.source["config"], it.source["split"], it.source["row"]) for it in probes.items}
    if used & exclude:
        raise SystemExit(f"{len(used & exclude)} probe items overlap the excluded manifests.")

    run = new_run_dir(Path(a.out), f"ablation_L{a.layer}")
    write_manifest(run, vars(a), {"excluded_items": len(exclude), "overlap_with_excluded": 0})
    probes.save_manifest(run / "probe_manifest.json")
    model, tok = load_model(a.model, a.device, quant=a.quant)
    adapters = make_adapters(model, a.dense_groups)

    res = ablation_damage(model, adapters[a.layer],
                          batches(probes, tok, a.batch_size, a.max_len, a.device),
                          len(probes.axis_names), a.units, shared=not a.no_shared)
    np.savez_compressed(run / f"ablation_L{a.layer}.npz", kind=adapters[a.layer].kind, **res)
    print(f"Saved ablation damage for layer {a.layer} to {run}")


if __name__ == "__main__":
    main()
