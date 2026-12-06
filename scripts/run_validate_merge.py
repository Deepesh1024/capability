"""Analyse per-axis merge damage: do factors predict WHICH categories a merge hurts? (laptop)

PRIMARY (pre-registered, see PREREGISTRATION.md): profile test with the strong routing
control (usage, share, and their nonlinear forms removed), expert-level permutation p,
Holm across predictors.
Secondary: the same with usage only (pair permutation), and the total-damage test with
pair-level routing controls (expert relabelling p).

Example:
  python scripts/run_validate_merge.py --merge results/<run>/merge_L15.npz \
      --profiles results/<run>/profiles_L15.npz --oracle-layer last
"""

import os
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capfactors.axis_analysis import (  # noqa: E402
    axis_predictors, pair_routing_controls, profile_score, routing_controls, total_damage, total_test,
)
from capfactors.validate import (  # noqa: E402
    ORACLE_LAYER_INDEX, ablation_predictors, factor_distances, load_oracle_matrix, pool_halves,
)

DEFAULT_EXP = Path(os.environ.get("EXTERNAL_EXPERIMENTS", "external_experiments"))
ROUTING = {"usage_sum", "share_sum"}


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
    if "usage" not in pooled:
        raise SystemExit("Merge analysis needs MoE profiles (routing controls).")
    E = pooled["mean_norm"].shape[0]
    abl = None
    if a.ablation is not None:
        abl = dict(np.load(a.ablation, allow_pickle=False))
        abl.pop("kind", None)
        if len(abl["units"]) != abl["kl"].shape[0]:
            raise SystemExit("Ablation run must cover all units for the merge analysis.")

    res = {"n_pairs": int(len(pairs)), "profile": {}, "total": {}}
    lines = [f"# Per-axis merge damage: {a.merge.parent.name} ({len(pairs)} random pairs)", ""]

    tot = total_damage(Y, tokens)
    if a.oracle_layer:
        O = load_oracle_matrix(a.experiments_dir, a.oracle_layer)
        r = float(spearmanr(tot, O[pairs[:, 0], pairs[:, 1]])[0])
        res["oracle_agreement"] = r
        lines += [f"Total probe merge damage vs WikiText Oracle KL on the same pairs: Spearman {r:+.3f}", ""]
    res["axis_mean_share"] = (Y / Y.sum(1, keepdims=True)).mean(0).tolist()

    # --- profile test
    X = axis_predictors(pooled, pairs, abl)
    Z_weak, Z_strong = routing_controls(X, strong=False), routing_controls(X, strong=True)

    def perm_fn_for(name):
        def f(q):
            pp = {k: v[q] for k, v in pooled.items()}
            aa = None if abl is None else {"kl": abl["kl"][q]}
            return axis_predictors(pp, pairs, aa)[name]
        return f

    rows = {}
    for name, M in X.items():
        r = {"raw": profile_score(M, Y, None, a.n_perm, a.n_perm, seed=0)}
        if name not in ROUTING:
            r["given_usage"] = profile_score(M, Y, Z_weak, a.n_perm, a.n_perm, seed=0)
            r["primary"] = profile_score(M, Y, Z_strong, a.n_perm, a.n_perm, seed=0,
                                         perm_fn=perm_fn_for(name), n_units=E)
        rows[name] = r
    prim = [n for n in rows if "primary" in rows[n]]
    for n, ph in zip(prim, holm([rows[n]["primary"]["p_perm"] for n in prim])):
        rows[n]["primary"]["p_holm"] = float(ph)
    res["profile"] = rows
    lines += [
        "## Which categories does a merge hurt? (profile test)",
        "",
        "Score = mean over pairs of the Spearman correlation, across the 10 axes, between the predictor and "
        "the share of the pair's damage on each axis (both z-scored per axis across pairs). 0 = no information.",
        "**Primary** = all routing removed (usage, share, usage², log usage, log share), p from relabelling "
        "experts (2000 permutations), Holm across predictors. Secondary = usage only, p from permuting pairs.",
        "",
        "| Predictor | Raw score | p | Given usage | p | **Primary: given all routing** | 95% CI | p (experts) | Holm p |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for n, r in rows.items():
        base = f"| {n} | {r['raw']['score']:+.3f} | {r['raw']['p_perm']:.4f} | "
        if "primary" in r:
            g, pr = r["given_usage"], r["primary"]
            lines.append(base + f"{g['score']:+.3f} | {g['p_perm']:.4f} | **{pr['score']:+.3f}** | {ci(pr['ci'])} | "
                                f"{pr['p_perm']:.4f} | {pr['p_holm']:.4f} |")
        else:
            lines.append(base + "– | – | (routing baseline) | – | – | – |")

    # --- total test
    D = factor_distances(pooled)
    if abl is not None:
        D.update(ablation_predictors(abl))
    controls = pair_routing_controls(pooled, E)
    trows = {n: total_test(M, pairs, tot, controls, a.n_perm) for n, M in D.items()}
    res["total"] = trows
    lines += [
        "", "## How much does a merge hurt? (total probe damage)", "",
        "Pair-level factor distance vs token-weighted total KL on the probe text. Controls (probe text, matching "
        "the target): usage_i+usage_j, share_i+share_j, |usage_i−usage_j|. p: relabel experts of the predictor.",
        "",
        "| Factor | Spearman | p | Usage-sum alone | Partial given routing | p |",
        "|---|---|---|---|---|---|",
    ]
    for n, r in trows.items():
        lines.append(f"| {n} | {r['spearman']:+.3f} | {r['p_perm']:.4f} | {r['control_alone']['usage_sum']:+.3f} | "
                     f"{r['partial']:+.3f} | {r['partial_p_perm']:.4f} |")
    lines += ["", "Pair-bootstrap CIs are somewhat optimistic because pairs share experts; "
                  "use the expert-permutation p-values."]

    out = a.out or a.merge.with_name(a.merge.stem + "_analysis")
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=float))
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
