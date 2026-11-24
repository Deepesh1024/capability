"""Factors 2-4: output profiles on the correct expert input (one pass over the probe set).

Example (GPU server):
  python scripts/run_profiles.py --model allenai/OLMoE-1B-7B-0924 --layers 0 8 15 --n-per-axis 64
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capfactors.adapters import make_adapters  # noqa: E402
from capfactors.factors import extract_profiles  # noqa: E402
from capfactors.probes import build_probe_set, batches  # noqa: E402
from capfactors.runio import load_model, new_run_dir, write_manifest  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="allenai/OLMoE-1B-7B-0924")
    p.add_argument("--layers", type=int, nargs="+", default=[0, 8, 15])
    p.add_argument("--n-per-axis", type=int, default=64)
    p.add_argument("--probe-seed", type=int, default=0)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--dense-groups", type=int, default=64)
    p.add_argument("--quant", choices=["none", "fp8"], default="none",
                   help="fp8: quantise on load (for models too large for the GPU in bf16)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results"))
    a = p.parse_args()

    run = new_run_dir(Path(a.out), "profiles")
    write_manifest(run, vars(a))
    model, tok = load_model(a.model, a.device, quant=a.quant)
    adapters = make_adapters(model, a.dense_groups)
    probes = build_probe_set(a.n_per_axis, a.probe_seed)
    probes.save_manifest(run / "probe_manifest.json")

    prof = extract_profiles(model, adapters, a.layers,
                            batches(probes, tok, a.batch_size, a.max_len, a.device), len(probes.axis_names))
    for li, arrs in prof.items():
        np.savez_compressed(run / f"profiles_L{li}.npz", kind=adapters[li].kind, **arrs)
    print(f"Saved profiles for layers {sorted(prof)} to {run}")


if __name__ == "__main__":
    main()
