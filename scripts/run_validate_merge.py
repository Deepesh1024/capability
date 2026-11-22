"""Analyse per-axis merge damage: do factors predict WHICH categories a merge hurts? (laptop)

Primary test (fixed before looking at results): the profile test given usage
("which axes, beyond per-axis routing"), Holm-corrected across predictors.
Secondary: the same without the control, and the total-damage test.

Example:
  python scripts/run_validate_merge.py --merge results/<run>/merge_L15.npz \
      --profiles results/<run>/profiles_L15.npz --oracle-layer last
  python scripts/run_validate_merge.py --merge results/<run>/merge_L8.npz \
      --profiles results/<run>/profiles_L8.npz --ablation results/<run>/ablation_L8.npz --oracle-layer middle
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capfactors.axis_analysis import axis_predictors, profile_score, total_damage, total_test  # noqa: E402
from capfactors.validate import (  # noqa: E402
    ORACLE_LAYER_INDEX, ablation_predictors, factor_distances, load_oracle_matrix, pool_halves, usage_matrix,
)

DEFAULT_EXP = Path.home() / "Desktop" / "CARE-MoE" / "Experiments-V3"


def holm(ps):
    ps = np.asarray(ps, dtype=float)
    order = np.argsort(ps)
    adj, running = np.empty_like(ps), 0.0
    for rank, k in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[k]))
        adj[k] = running
    return adj


def ci(c):
    return f"[{c[0]:+.3f}, {c[1]:+.3f}]"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--merge", type=Path, required=True)
    p.add_argument("--profiles", type=Path, required=True)
    p.add_argument("--ablation", type=Path, default=None)
    p.add_argument("--oracle-layer", choices=list(ORACLE_LAYER_INDEX), default=None,
                   help="optional cross-check against the WikiText Oracle KL on the same pairs")
    p.add_argument("--experiments-dir", type=Path, default=DEFAULT_EXP)
    p.add_argument("--n-perm", type=int, default=2000)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()

    mg = dict(np.load(a.merge, allow_pickle=False))
    pairs, Y, tokens = mg["pairs"], mg["kl"], mg["tokens"]
    prof = dict(np.load(a.profiles, allow_pickle=False))
    prof.pop("kind", None)
    pooled = pool_halves(prof)
    abl = None
    if a.ablation is not None:
        abl = dict(np.load(a.ablation, allow_pickle=False))
        abl.pop("kind", None)
        if len(abl["units"]) != abl["kl"].shape[0]:
            raise SystemExit("Ablation run must cover all units for the merge analysis.")

    res = {"n_pairs": int(len(pairs)), "profile": {}, "total": {}}
    lines = [f"# Per-axis merge damage: {a.merge.parent.name} ({len(pairs)} random pairs)", ""]

    # --- sanity / cross-check
    tot = total_damage(Y, tokens)
    if a.oracle_layer:
        O = load_oracle_matrix(a.experiments_dir, a.oracle_layer)
        r = float(spearmanr(tot, O[pairs[:, 0], pairs[:, 1]])[0])
        res["oracle_agreement"] = r
        lines += [f"Total probe merge damage vs WikiText Oracle KL on the same pairs: Spearman {r:+.3f}", ""]
    shares = Y / Y.sum(1, keepdims=True)
    res["axis_mean_share"] = shares.mean(0).tolist()

    # --- profile test
    X = axis_predictors(pooled, pairs, abl)
    Z = X.get("usage_sum")
    rows = {}
    for name, M in X.items():
        r_raw = profile_score(M, Y, None, a.n_perm, a.n_perm, seed=0)
        r_ctl = profile_score(M, Y, Z, a.n_perm, a.n_perm, seed=0) if (Z is not None and name != "usage_sum") else None
        rows[name] = {"raw": r_raw, "given_usage": r_ctl}
    ctl_names = [n for n in rows if rows[n]["given_usage"] is not None]
    if ctl_names:
        for n, ph in zip(ctl_names, holm([rows[n]["given_usage"]["p_perm"] for n in ctl_names])):
            rows[n]["given_usage"]["p_holm"] = float(ph)
    res["profile"] = rows
    lines += [
        "## Which categories does a merge hurt? (profile test)",
        "",
        "Score = mean over pairs of the Spearman correlation, across the 10 axes, between the predictor and "
        "the share of the pair's damage on each axis (both z-scored per axis across pairs). "
        "0 = no information. 'Given usage' removes per-axis usage (usage_i,a + usage_j,a) first. "
        "p: permutation of pairs; Holm across the controlled tests (primary).",
        "",
        "| Predictor | Score | 95% CI | p | Given usage | 95% CI | p | Holm p |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for n, r in rows.items():
        g = r["given_usage"]
        gtxt = (f"{g['score']:+.3f} | {ci(g['ci'])} | {g['p_perm']:.4f} | {g['p_holm']:.4f}" if g
                else "– | – | – | –")
        lines.append(f"| {n} | {r['raw']['score']:+.3f} | {ci(r['raw']['ci'])} | {r['raw']['p_perm']:.4f} | {gtxt} |")

    # --- total test
    D = factor_distances(pooled)
    if abl is not None:
        D.update(ablation_predictors(abl))
    controls = {"usage_probe": usage_matrix(pooled["usage"].mean(1))} if "usage" in pooled else {}
    trows = {n: total_test(M, pairs, tot, controls, a.n_perm) for n, M in D.items()}
    res["total"] = trows
    lines += [
        "", "## How much does a merge hurt? (total probe damage)", "",
        "Pair-level factor distance vs token-weighted total KL on the probe text. Control = probe usage, "
        "which matches this target's text. p: relabel experts of the predictor.",
        "",
        "| Factor | Spearman | p | Usage alone | Partial given usage | p |",
        "|---|---|---|---|---|---|",
    ]
    for n, r in trows.items():
        ua = r.get("control_alone", {}).get("usage_probe", float("nan"))
        lines.append(f"| {n} | {r['spearman']:+.3f} | {r['p_perm']:.4f} | {ua:+.3f} | "
                     f"{r.get('partial', float('nan')):+.3f} | {r.get('partial_p_perm', float('nan')):.4f} |")
    lines += ["", "Pairs share experts, so pair-bootstrap CIs in the profile test are somewhat optimistic; "
                  "rely on the permutation p-values."]

    out = a.out or a.merge.with_name(a.merge.stem + "_analysis")
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=float))
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
