"""Test every factor against Oracle merge KL (from the earlier experiment repository, read-only).

Reports, per factor: split-half reliability, Spearman with merge damage (expert
bootstrap CI), each usage control's own Spearman, and the partial Spearman given
the controls. Runs on a laptop: it only reads .npz / .csv / .json files.

Usage control (--usage-source):
  wikitext (default)  routing frequency on the WikiText-2 text the Oracle KL was measured on
  probe               mean router probability on the probe set (does NOT match the target's text)
  both                partial removes both

Example:
  python scripts/run_validate.py --profiles results/<run>/profiles_L8.npz \
      --ablation results/<run>/ablation_L8.npz --oracle-layer middle
"""

import os
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capfactors.validate import (  # noqa: E402
    ORACLE_LAYER_INDEX, ablation_predictors, evaluate_against_target, factor_distances, half,
    load_oracle_matrix, load_wikitext_usage, pool_halves, split_half_reliability, usage_matrix,
)

DEFAULT_EXP = Path(os.environ.get("EXTERNAL_EXPERIMENTS", "external_experiments"))


def fmt_ci(ci):
    return f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci and np.isfinite(ci[0]) else "n/a"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--profiles", type=Path, required=True)
    p.add_argument("--ablation", type=Path, default=None)
    p.add_argument("--oracle-layer", choices=list(ORACLE_LAYER_INDEX), default="middle")
    p.add_argument("--usage-source", choices=["wikitext", "probe", "both"], default="wikitext")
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
    controls = {}
    if a.usage_source in ("probe", "both"):
        if "usage" not in pooled:
            raise SystemExit("Probe usage is only available for MoE profiles.")
        controls["usage_probe"] = usage_matrix(pooled["usage"].mean(1))
    if a.usage_source in ("wikitext", "both"):
        controls["usage_wikitext"] = usage_matrix(load_wikitext_usage(a.experiments_dir, a.oracle_layer))

    D_all = factor_distances(pooled)
    D_h0, D_h1 = factor_distances(half(prof, 0)), factor_distances(half(prof, 1))

    rows = {}
    for name, D in D_all.items():
        r = evaluate_against_target(D, target, controls, n_boot=a.n_boot)
        r["split_half_reliability"] = split_half_reliability(D_h0[name], D_h1[name])
        rows[name] = r

    if a.ablation is not None:
        abl = dict(np.load(a.ablation, allow_pickle=False))
        units = abl["units"]
        for name, D in ablation_predictors(abl).items():
            r = evaluate_against_target(D, target, controls, units=units, n_boot=a.n_boot)
            r["split_half_reliability"] = None  # needs two ablation runs with different probe seeds
            rows[name] = r

    suffix = f"_validate_{a.oracle_layer}" + ("" if a.usage_source == "wikitext" else f"_{a.usage_source}")
    out = a.out or a.profiles.with_name(a.profiles.stem + suffix)
    out.with_suffix(".json").write_text(json.dumps(rows, indent=1))

    cnames = list(controls)
    head_ctrl = " | ".join(f"{c} alone" for c in cnames)
    lines = [
        f"# Factor validation vs Oracle merge KL ({a.oracle_layer} layer; controls: {', '.join(cnames)})",
        "",
        "Positive Spearman = larger factor distance goes with more merge damage. "
        "Partial = after removing the usage control(s) (usage_i + usage_j). CIs resample experts (95%).",
        "",
        f"| Factor | Pairs | Split-half rel. | Spearman | 95% CI | {head_ctrl} | Partial given controls | 95% CI |",
        "|---|---|---|---|---|" + "---|" * len(cnames) + "---|---|",
    ]
    for name, r in rows.items():
        rel = "n/a" if r["split_half_reliability"] is None else f"{r['split_half_reliability']:.3f}"
        ctrl = " | ".join(f"{r['control_alone'][c]:+.3f}" for c in cnames)
        lines.append(
            f"| {name} | {r['n_pairs']} | {rel} | {r['spearman']:+.3f} | {fmt_ci(r['spearman_ci'])} | {ctrl} | "
            f"{r['partial_given_controls']:+.3f} | {fmt_ci(r.get('partial_ci'))} |")
    lines += ["", "Exploratory: several factors are tested on the same target; no multiple-comparison correction."]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
