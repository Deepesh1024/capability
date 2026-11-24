"""Does a cheap profile predict the pruning fingerprint (what the model loses per category when ONE
expert is removed)? (laptop)

PRIMARY (see PREREG_PRUNING.md): for layers 12-15, every non-routing predictor, score beyond all
routing, expert-permutation p, Holm across all (layer x predictor) tests.
Reported per layer: noise ceiling (split-half agreement of the fingerprint), the room left beyond
routing, and each predictor's score raw and beyond routing.

Example:
  python scripts/run_validate_ablation.py \
      --layer 8  results/<p>/profiles_L8.npz  results/<a8>/ablation_L8.npz \
      --layer 15 results/<p>/profiles_L15.npz results/<a15>/ablation_L15.npz --out results/pruning_analysis
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capfactors.expert_analysis import ROUTING, evaluate_layer  # noqa: E402
from capfactors.validate import pool_halves  # noqa: E402


def holm(ps):
    ps = np.asarray(ps, dtype=float)
    order = np.argsort(ps)
    adj, running = np.empty_like(ps), 0.0
    for rank, k in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[k]))
        adj[k] = running
    return adj


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layer", nargs=3, action="append", required=True, metavar=("L", "PROFILES", "ABLATION"))
    p.add_argument("--primary-layers", type=int, nargs="*", default=[12, 13, 14, 15])
    p.add_argument("--row-normalize", action="store_true",
                   help="predictors and routing controls as per-expert shares, like the target (corrected "
                        "analysis; the pruning pre-registration used the default)")
    p.add_argument("--primary-predictors", nargs="*", default=None,
                   help="restrict the Holm family to these predictors (default: all non-routing predictors)")
    p.add_argument("--n-perm", type=int, default=2000)
    p.add_argument("--out", type=Path, required=True, help="output path without extension")
    a = p.parse_args()

    results = {}
    for L, prof_path, abl_path in a.layer:
        prof = dict(np.load(prof_path, allow_pickle=False))
        prof.pop("kind", None)
        abl = dict(np.load(abl_path, allow_pickle=False))
        abl.pop("kind", None)
        if "kl_halves" not in abl:
            raise SystemExit(f"{abl_path} has no kl_halves; rerun run_ablation.py with the current code.")
        if len(abl["units"]) != abl["kl"].shape[0]:
            raise SystemExit("Ablation must cover all experts.")
        results[int(L)] = evaluate_layer(pool_halves(prof), abl, a.n_perm, a.row_normalize)

    fam = [(L, n) for L in results if L in a.primary_layers
           for n in results[L]["predictors"]
           if n not in ROUTING and (a.primary_predictors is None or n in a.primary_predictors)]
    for (L, n), ph in zip(fam, holm([results[L]["predictors"][n]["beyond_routing"]["p_perm"] for L, n in fam])):
        results[L]["predictors"][n]["beyond_routing"]["p_holm"] = float(ph)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(results, indent=1, default=float))

    lines = ["# Pruning fingerprint: what does the model lose per category when one expert is removed?", "",
             f"Inputs: {'all per-expert shares (row-normalized)' if a.row_normalize else 'raw predictors (pre-registered analysis)'}.", "",
             "Scores: mean over experts of the Spearman correlation across the 10 categories between the predictor "
             "and the expert's damage shares (z-scored per category across experts). 'Halves' scores are averaged "
             "over the two disjoint probe halves, so they are directly comparable with the ceiling. p: expert "
             f"permutation against the pooled fingerprint; Holm across the primary family (layers "
             f"{a.primary_layers}, {', '.join(a.primary_predictors) if a.primary_predictors else 'non-routing predictors'}, "
             "beyond routing).", ""]
    lines += ["## Ceiling and routing", "",
              "Split-half = agreement of the two noisy halves; bound ≈ √split-half is the most a noise-free "
              "predictor can reach against one half. Room beyond routing = split-half agreement after routing "
              "is removed.", "",
              "| Layer | Split-half | ≈ Bound | Room beyond routing | usage | share | routing / bound |",
              "|---|---|---|---|---|---|---|"]
    for L, r in sorted(results.items()):
        c, pr = r["ceiling"], r["predictors"]
        best = max(pr["usage"]["raw"]["score_halves"], pr["share"]["raw"]["score_halves"])
        lines.append(f"| {L} | {c['raw']['score']:+.3f} | {c['raw']['bound']:.3f} | {c['beyond_routing']['score']:+.3f} "
                     f"(p {c['beyond_routing']['p_perm']:.3f}) | {pr['usage']['raw']['score_halves']:+.3f} | "
                     f"{pr['share']['raw']['score_halves']:+.3f} | {best / max(c['raw']['bound'], 1e-9):.0%} |")
    lines += ["", "## Predictors beyond all routing (primary family marked *)", "",
              "| Layer | Predictor | Raw | Beyond routing | p (experts) | Holm p |", "|---|---|---|---|---|---|"]
    for L, r in sorted(results.items()):
        for n, v in r["predictors"].items():
            if n in ROUTING:
                continue
            br = v["beyond_routing"]
            star = "*" if L in a.primary_layers else ""
            holm_txt = f"{br['p_holm']:.4f}" if "p_holm" in br else "–"
            lines.append(f"| {L}{star} | {n} | {v['raw']['score_halves']:+.3f} | {br['score_halves']:+.3f} | "
                         f"{br['p_perm']:.4f} | {holm_txt} |")
    a.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
