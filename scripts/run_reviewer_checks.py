"""Checks requested by the Interp4Science reviewers (KQDt #2), on the pruning-fingerprint data. (laptop)

1. Spectrum: is the 10-category response-strength matrix (experts x categories) mostly ONE
   per-expert scale factor? Singular-value shares, raw and after removing each expert's scale.
2. Scale removal: does `forced_norm` still predict the pruning fingerprint beyond routing when
   (a) each expert's row is divided by its own mean, and (b) the rank-1 part (scale x common
   profile) is removed entirely?
3. One-number baseline: per-expert *total* pruning damage vs a single mean-norm value, against
   routing (Spearman, and partial given usage + share with expert-permutation p).

Example:
  python scripts/run_reviewer_checks.py \
      --layer 8 results/<p>/profiles_L8.npz results/<a8>/ablation_L8.npz ... --out results/reviewer_checks
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capfactors.axis_analysis import profile_score, total_damage  # noqa: E402
from capfactors.expert_analysis import expert_predictors, strong_routing  # noqa: E402
from capfactors.validate import partial_spearman, pool_halves  # noqa: E402


def spectrum(M):
    s = np.linalg.svd(M, compute_uv=False)
    e = s ** 2 / (s ** 2).sum()
    eff_rank = float(np.exp(-(e * np.log(e + 1e-300)).sum()))
    return {"top1_share": float(e[0]), "top3_share": float(e[:3].sum()), "effective_rank": eff_rank}


def remove_rank1(M):
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    return M - s[0] * np.outer(U[:, 0], Vt[0])


def perm_partial(x, y, Z, n_perm, rng):
    obs = partial_spearman(x, y, Z)
    cnt = sum(abs(partial_spearman(x[rng.permutation(len(x))], y, Z)) >= abs(obs) for _ in range(n_perm))
    return float(obs), float((cnt + 1) / (n_perm + 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layer", nargs=3, action="append", required=True, metavar=("L", "PROFILES", "ABLATION"))
    p.add_argument("--n-perm", type=int, default=2000)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rng = np.random.default_rng(0)

    res = {}
    for L, pp, ap in a.layer:
        prof = {k: v for k, v in np.load(pp).items() if k != "kind"}
        abl = {k: v for k, v in np.load(ap).items() if k != "kind"}
        pooled = pool_halves(prof)
        P = expert_predictors(pooled)
        N = P["forced_norm"]                                 # [E, A]
        row_mean = N.mean(1, keepdims=True)
        r = {"spectrum_raw": spectrum(N), "spectrum_scale_removed": spectrum(N / row_mean - 1.0), "profile": {}}
        # (a) as pre-registered: raw predictor, raw routing controls
        # (b) consistent: predictor and routing controls as per-expert shares, like the target
        # (c) as (b) after removing the rank-1 part (scale x common profile) of the predictor
        variants = {"forced_norm": (N, strong_routing(P), False),
                    "scale_removed": (N, strong_routing(P, row_normalize=True), True),
                    "rank1_removed": (remove_rank1(N / row_mean), strong_routing(P, row_normalize=True), False)}
        for name, (X, Z, rn) in variants.items():
            s = profile_score(X, abl["kl"], Z, a.n_perm, 500, seed=0, row_normalize=rn)
            r["profile"][name] = {"beyond_routing": s["score"], "p_perm": s["p_perm"]}
        # one-number baseline on total pruning damage
        tot = total_damage(abl["kl"], abl["tokens"])
        u, sh = pooled["usage"].mean(1), pooled["share"].mean(1)
        mean_norm = N.mean(1)
        Zt = np.column_stack([u, sh])
        r["total"] = {"usage": float(spearmanr(u, tot)[0]), "share": float(spearmanr(sh, tot)[0]),
                      "mean_norm": float(spearmanr(mean_norm, tot)[0])}
        r["total"]["mean_norm_partial"], r["total"]["mean_norm_partial_p"] = perm_partial(
            mean_norm, tot, Zt, a.n_perm, rng)
        res[int(L)] = r

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    lines = ["# Reviewer checks (KQDt #2): is response strength just one per-expert scale factor?", "",
             "## 1. Spectrum of the experts x categories response-strength matrix", "",
             "| Layer | Top-1 share (raw) | Effective rank (raw) | Top-1 share (scale removed) | "
             "Effective rank (scale removed) |", "|---|---|---|---|---|"]
    for L, r in sorted(res.items()):
        sr, ss = r["spectrum_raw"], r["spectrum_scale_removed"]
        lines.append(f"| {L} | {sr['top1_share']:.1%} | {sr['effective_rank']:.2f} | "
                     f"{ss['top1_share']:.1%} | {ss['effective_rank']:.2f} |")
    lines += ["", "## 2. Does the category-specific part predict the pruning fingerprint beyond routing?", "",
              "Profile test against the pooled fingerprint, all routing removed, expert permutation. "
              "'As pre-registered' uses raw predictor and controls; 'scale removed' turns the predictor and the "
              "routing controls into per-expert shares like the target; 'rank-1 removed' also removes the "
              "common category profile.", "",
              "| Layer | As pre-registered | p | Scale removed | p | Rank-1 removed | p |", "|---|---|---|---|---|---|---|"]
    for L, r in sorted(res.items()):
        pr = r["profile"]
        lines.append(f"| {L} | {pr['forced_norm']['beyond_routing']:+.3f} | {pr['forced_norm']['p_perm']:.4f} | "
                     f"{pr['scale_removed']['beyond_routing']:+.3f} | {pr['scale_removed']['p_perm']:.4f} | "
                     f"{pr['rank1_removed']['beyond_routing']:+.3f} | {pr['rank1_removed']['p_perm']:.4f} |")
    lines += ["", "## 3. One-number baseline: total pruning damage per expert", "",
              "| Layer | usage | share | mean norm (1 number) | mean norm beyond usage+share | p |",
              "|---|---|---|---|---|---|"]
    for L, r in sorted(res.items()):
        t = r["total"]
        lines.append(f"| {L} | {t['usage']:+.3f} | {t['share']:+.3f} | {t['mean_norm']:+.3f} | "
                     f"{t['mean_norm_partial']:+.3f} | {t['mean_norm_partial_p']:.4f} |")
    lines += ["", "Exploratory checks requested in review; not part of a pre-registration."]
    a.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
