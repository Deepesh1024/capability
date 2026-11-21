"""Test every factor against Oracle merge KL (from Experiments-V3, read-only).

Reports, per factor: split-half reliability, Spearman with merge damage (expert
bootstrap CI), usage-alone Spearman, and partial Spearman given usage. Runs on
a laptop: it only reads .npz / .csv files.

Example:
  python scripts/run_validate.py --profiles results/<run>/profiles_L8.npz \
      --ablation results/<run>/ablation_L8.npz --oracle-layer middle
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capfactors.validate import (  # noqa: E402
    ORACLE_LAYER_INDEX, ablation_predictors, evaluate_against_target, factor_distances, half,
    load_oracle_matrix, pool_halves, split_half_reliability,
)

DEFAULT_EXP = Path.home() / "Desktop" / "CARE-MoE" / "Experiments-V3"


def fmt_ci(ci):
    return f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci and np.isfinite(ci[0]) else "n/a"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--profiles", type=Path, required=True)
    p.add_argument("--ablation", type=Path, default=None)
    p.add_argument("--oracle-layer", choices=list(ORACLE_LAYER_INDEX), default="middle")
    p.add_argument("--experiments-dir", type=Path, default=DEFAULT_EXP)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--out", type=Path, default=None, help="default: next to --profiles")
    a = p.parse_args()

    prof = dict(np.load(a.profiles, allow_pickle=False))
    prof.pop("kind", None)
    target = load_oracle_matrix(a.experiments_dir, a.oracle_layer)
    E = target.shape[0]
    if prof["mean_norm"].shape[1] != E:
        raise SystemExit(f"Profile has {prof['mean_norm'].shape[1]} units, oracle matrix has {E}.")

    pooled = pool_halves(prof)
    usage = pooled["usage"].mean(1) if "usage" in pooled else None
    D_all = factor_distances(pooled)
    D_h0, D_h1 = factor_distances(half(prof, 0)), factor_distances(half(prof, 1))

    rows = {}
    for name, D in D_all.items():
        r = evaluate_against_target(D, target, usage, n_boot=a.n_boot)
        r["split_half_reliability"] = split_half_reliability(D_h0[name], D_h1[name])
        rows[name] = r

    if a.ablation is not None:
        abl = dict(np.load(a.ablation, allow_pickle=False))
        units = abl["units"]
        for name, D in ablation_predictors(abl).items():
            r = evaluate_against_target(D, target, usage, units=units, n_boot=a.n_boot)
            r["split_half_reliability"] = None  # needs two ablation runs with different probe seeds
            rows[name] = r

    out = a.out or a.profiles.with_name(a.profiles.stem + f"_validate_{a.oracle_layer}")
    out.with_suffix(".json").write_text(json.dumps(rows, indent=1))

    lines = [
        f"# Factor validation vs Oracle merge KL ({a.oracle_layer} layer)",
        "",
        "Positive Spearman = larger factor distance goes with more merge damage. "
        "Partial = after removing usage_i + usage_j. CIs resample experts (95%).",
        "",
        "| Factor | Pairs | Split-half rel. | Spearman | 95% CI | Usage alone | Partial given usage | 95% CI |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in rows.items():
        rel = "n/a" if r["split_half_reliability"] is None else f"{r['split_half_reliability']:.3f}"
        lines.append(
            f"| {name} | {r['n_pairs']} | {rel} | {r['spearman']:+.3f} | {fmt_ci(r['spearman_ci'])} | "
            f"{r.get('usage_alone', float('nan')):+.3f} | {r.get('partial_given_usage', float('nan')):+.3f} | "
            f"{fmt_ci(r.get('partial_ci'))} |")
    lines += ["", "Exploratory: several factors are tested on the same target; no multiple-comparison correction."]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
