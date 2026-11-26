"""Substitution: the local effect of removing each expert when the router re-chooses (PREREG_SUBSTITUTION.md).

One pass over the profile questions (probe seed 0). For each layer, expert and category (two halves):
  removal_sq / removal_norm  mean over all tokens of |block output without e - with e|^2 / |...|, where
                             the router re-chooses among the rest exactly as in the pruning runs
  drop_sq / drop_norm        the same for the lost contribution w_e * E_e(x) if nothing took over
Before saving, every layer's local effect is checked against removing the expert in the live block
(`check`, max relative error); the run stops if it exceeds --max-check-error.

Example (GPU server):
  python scripts/run_substitution.py --model Qwen/Qwen3-30B-A3B-FP8 --layers 0 12 24 36 47 --batch-size 4
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capfactors.adapters import make_adapters  # noqa: E402
from capfactors.factors import extract_substitution  # noqa: E402
from capfactors.probes import batches, build_probe_set  # noqa: E402
from capfactors.runio import load_model, new_run_dir, write_manifest  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--layers", type=int, nargs="+", required=True)
    p.add_argument("--n-per-axis", type=int, default=64)
    p.add_argument("--probe-seed", type=int, default=0)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--quant", choices=["none", "fp8"], default="none")
    p.add_argument("--max-check-error", type=float, default=0.15,
                   help="allowance for bf16 / FP8 rounding in the local-vs-live check (a wrong routing rule "
                        "gives errors of order 1)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results"))
    a = p.parse_args()

    run = new_run_dir(Path(a.out), "subst")
    write_manifest(run, vars(a))
    model, tok = load_model(a.model, a.device, quant=a.quant)
    adapters = make_adapters(model)
    probes = build_probe_set(a.n_per_axis, a.probe_seed)
    probes.save_manifest(run / "probe_manifest.json")

    out = extract_substitution(model, adapters, a.layers,
                               batches(probes, tok, a.batch_size, a.max_len, a.device), len(probes.axis_names),
                               max_check_error=a.max_check_error)
    bad = {li: float(r["check"]) for li, r in out.items() if not float(r["check"]) <= a.max_check_error}
    if bad or sorted(out) != sorted(a.layers):
        raise SystemExit(f"FAILED: check errors {bad}; layers done {sorted(out)} of {sorted(a.layers)}")
    for li, arrs in out.items():
        np.savez_compressed(run / f"subst_L{li}.npz", **arrs)
    print(f"ALL OK. Saved substitution data for layers {sorted(out)} to {run}")


if __name__ == "__main__":
    main()
