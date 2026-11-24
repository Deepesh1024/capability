"""Shared expert vs routed experts: is the always-on expert a generalist? (laptop)

Inputs per layer: an ablation file with `shared_kl` (run_ablation.py on a model with shared
experts) and, optionally, the profile file of the same layer (for the shared gate).

Per layer:
  - totals: KL damage of removing the shared expert(s) vs each routed expert (summed over categories);
  - specialisation: each component's per-category damage divided by the mean routed-expert damage
    in that category (so the "average routed expert" has a flat profile and category difficulty
    cancels); spread = coefficient of variation across categories (std / mean). Low = generalist;
  - the shared expert's percentile among the routed experts' spreads, and the split-half
    agreement of its normalised profile (Spearman across categories).

Pre-registered tests (PREREG_MODELS.md): S1 shared spread below the median routed spread;
S2 shared removal costs more than removing any single routed expert.

Example:
  python scripts/run_shared_analysis.py --layer 12 results/<a>/ablation_L12.npz results/<p>/profiles_L12.npz \
      --out results/shared_qwen15
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def spread(P):
    """Coefficient of variation across categories (last axis)."""
    return P.std(-1) / np.maximum(P.mean(-1), 1e-30)


def analyse(abl: dict, prof: dict | None = None) -> dict:
    K, s = abl["kl"], abl["shared_kl"]                       # [E, A], [A]
    ref = np.maximum(K.mean(0), 1e-30)                       # mean routed damage per category
    routed_cv, shared_cv = spread(K / ref), float(spread(s / ref))
    tot, stot = K.sum(1), float(s.sum())
    halves = []
    for h in (0, 1):
        Kh = abl["kl_halves"][h]
        halves.append(abl["shared_kl_halves"][h] / np.maximum(Kh.mean(0), 1e-30))
    res = {
        "n_routed": int(K.shape[0]),
        "shared_total_kl": stot,
        "routed_total_kl": {"max": float(tot.max()), "median": float(np.median(tot)), "min": float(tot.min())},
        "shared_over_max_routed": stot / max(float(tot.max()), 1e-30),
        "shared_spread": shared_cv,
        "routed_spread": {"median": float(np.median(routed_cv)), "q25": float(np.quantile(routed_cv, 0.25)),
                          "q75": float(np.quantile(routed_cv, 0.75))},
        "shared_spread_percentile": float((routed_cv < shared_cv).mean()),
        "shared_profile_split_half": float(spearmanr(halves[0], halves[1])[0]),
        "S1_generalist": bool(shared_cv < np.median(routed_cv)),
        "S2_costliest": bool(stot > tot.max()),
    }
    if prof is not None and "shared_gate" in prof:
        tok = prof["tokens"]
        res["shared_gate_mean"] = float((prof["shared_gate"] * tok).sum() / tok.sum())
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layer", nargs="+", action="append", required=True, metavar="L ABLATION [PROFILES]")
    p.add_argument("--out", type=Path, required=True, help="output path without extension")
    a = p.parse_args()

    results = {}
    for spec in a.layer:
        L, abl_path = int(spec[0]), spec[1]
        abl = dict(np.load(abl_path))
        if "shared_kl" not in abl:
            raise SystemExit(f"{abl_path} has no shared_kl (model without shared experts, or --no-shared).")
        if len(abl["units"]) != abl["kl"].shape[0]:
            raise SystemExit("Ablation must cover all routed experts.")
        prof = dict(np.load(spec[2])) if len(spec) > 2 else None
        results[L] = analyse(abl, prof)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(results, indent=1))
    lines = ["# Shared expert vs routed experts", "",
             "Spread = coefficient of variation across categories of the damage profile, after dividing each "
             "category by the mean routed-expert damage (low = generalist). Percentile = share of routed experts "
             "with a lower spread than the shared expert.", "",
             "| Layer | Shared / max routed (total KL) | Shared spread | Routed spread median [q25, q75] | "
             "Percentile | Split-half (shared profile) | Gate | S1 | S2 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for L, r in sorted(results.items()):
        rs = r["routed_spread"]
        gate = f"{r['shared_gate_mean']:.2f}" if "shared_gate_mean" in r else "–"
        lines.append(f"| {L} | {r['shared_over_max_routed']:.2f}× | {r['shared_spread']:.3f} | {rs['median']:.3f} "
                     f"[{rs['q25']:.3f}, {rs['q75']:.3f}] | {r['shared_spread_percentile']:.0%} | "
                     f"{r['shared_profile_split_half']:+.2f} | {gate} | {'yes' if r['S1_generalist'] else 'no'} | "
                     f"{'yes' if r['S2_costliest'] else 'no'} |")
    a.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
