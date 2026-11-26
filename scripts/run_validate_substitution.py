"""Does the local removal effect with substitution predict the pruning fingerprint beyond routing?
(PREREG_SUBSTITUTION.md, laptop)

Same scoring as run_validate_ablation.py --row-normalize: per-expert shares, z-scored per category,
mean Spearman over experts; routing controls usage, share, usage^2, log usage, log share; p by expert
permutation; Holm across the layers given for the primary predictor `removal_sq`.
Also: substitution against no substitution (removal_sq vs drop_sq beyond routing), paired by expert
(two-sided sign-flip), and how much of the lost contribution the substitutes recover.

Example:
  python scripts/run_validate_substitution.py \
      --layer 12 results/<p>/profiles_L12.npz results/<s>/subst_L12.npz results/<a>/ablation_L12.npz \
      --out results/subst_qwen3
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capfactors.axis_analysis import _residualise, _row_spearman, _zcols, profile_score, row_shares  # noqa: E402
from capfactors.expert_analysis import ceilings, strong_routing  # noqa: E402
from capfactors.validate import pool_halves  # noqa: E402

PRIMARY = "removal_sq"
SUBST = ("removal_sq", "removal_norm", "drop_sq", "drop_norm")


def load(path):
    d = dict(np.load(path, allow_pickle=False))
    d.pop("kind", None)
    return d


def holm(ps):
    ps = np.asarray(ps, dtype=float)
    adj, running = np.empty_like(ps), 0.0
    for rank, k in enumerate(np.argsort(ps)):
        running = max(running, min(1.0, (len(ps) - rank) * ps[k]))
        adj[k] = running
    return adj


def per_expert_beyond(X, K, Z):
    """Per-expert beyond-routing scores, exactly as profile_score computes them before averaging."""
    S = K / np.maximum(K.sum(1, keepdims=True), 1e-30)
    Zs = [_zcols(z) for z in Z]
    return _row_spearman(_residualise(_zcols(row_shares(X)), Zs), _residualise(_zcols(S), Zs))


def signflip(d, n_perm, seed=0):
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(seed)
    null = np.array([(d * rng.choice((-1.0, 1.0), size=len(d))).mean() for _ in range(n_perm)])
    return float(d.mean()), float((np.sum(np.abs(null) >= abs(d.mean())) + 1) / (n_perm + 1))


def evaluate(prof, sub, abl, n_perm):
    if not np.array_equal(sub["tokens"], prof["tokens"]):
        raise SystemExit("profiles and substitution runs did not see the same tokens (different questions?)")
    pooled = pool_halves(prof)
    w = sub["tokens"] / sub["tokens"].sum(0)                          # [2, A]
    P = {k: (sub[k] * w[:, None, :]).sum(0) for k in SUBST}
    P["forced_norm"] = pooled["mean_norm"]
    Z = strong_routing(pooled, row_normalize=True)
    K0, K1 = abl["kl_halves"]
    res = {"ceiling": ceilings(abl, Z, row_normalize=True), "predictors": {}}
    for name, X in P.items():
        r = {}
        for tag, ctl in (("raw", None), ("beyond_routing", Z)):
            pr = profile_score(X, abl["kl"], ctl, n_perm, 1, seed=0, row_normalize=True)
            halves = [profile_score(X, K, ctl, 0, 1, seed=0, row_normalize=True)["score"] for K in (K0, K1)]
            r[tag] = {"score_halves": float(np.mean(halves)), "score_pooled": pr["score"], "p_perm": pr["p_perm"]}
        res["predictors"][name] = r
    diff, p = signflip(per_expert_beyond(P["removal_sq"], abl["kl"], Z)
                       - per_expert_beyond(P["drop_sq"], abl["kl"], Z), n_perm)
    res["substitution_vs_drop"] = {"diff": diff, "p": p}
    res["recovered"] = float(1.0 - P["removal_sq"].sum() / max(P["drop_sq"].sum(), 1e-30))
    res["check"] = float(sub["check"])
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layer", nargs=4, action="append", required=True, metavar=("L", "PROFILES", "SUBST", "ABLATION"))
    p.add_argument("--n-perm", type=int, default=2000)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    res = {int(L): evaluate(load(pp), load(sp), load(ap), a.n_perm) for L, pp, sp, ap in a.layer}
    for L, ph in zip(res, holm([res[L]["predictors"][PRIMARY]["beyond_routing"]["p_perm"] for L in res])):
        res[L]["predictors"][PRIMARY]["beyond_routing"]["p_holm"] = float(ph)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=float))
    lines = ["# Substitution: local removal effect against the pruning fingerprint", "",
             f"Primary: `{PRIMARY}` beyond routing, Holm across layers {sorted(res)}. Scores as in "
             "run_validate_ablation.py --row-normalize ('halves' scores, comparable with the bound).", "",
             "| Layer | Split-half | ≈ Bound | Room beyond routing | Recovered by substitutes | "
             "Substitution vs drop, beyond routing (p) | Local check |", "|---|---|---|---|---|---|---|"]
    for L, r in sorted(res.items()):
        c, sd = r["ceiling"], r["substitution_vs_drop"]
        lines.append(f"| {L} | {c['raw']['score']:+.3f} | {c['raw']['bound']:.3f} | "
                     f"{c['beyond_routing']['score']:+.3f} (p {c['beyond_routing']['p_perm']:.3f}) | "
                     f"{r['recovered']:.0%} | {sd['diff']:+.3f} ({sd['p']:.4f}) | {r['check']:.1e} |")
    lines += ["", "| Layer | Predictor | Raw | Beyond routing | p (experts) | Holm p |", "|---|---|---|---|---|---|"]
    for L, r in sorted(res.items()):
        for n, v in r["predictors"].items():
            br = v["beyond_routing"]
            holm_txt = f"{br['p_holm']:.4f}" if "p_holm" in br else "–"
            lines.append(f"| {L} | {n}{' *' if n == PRIMARY else ''} | {v['raw']['score_halves']:+.3f} | "
                         f"{br['score_halves']:+.3f} | {br['p_perm']:.4f} | {holm_txt} |")
    a.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
