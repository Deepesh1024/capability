"""Capability evidence on existing data (exploratory; not pre-registered; list fixed before running).

Same scoring as run_validate_ablation.py --row-normalize. For every layer of every model:
  A  pooled score beyond routing for forced_norm and drop_sq, expert-bootstrap 95% CI, permutation p
     (20000) and the score in null standard deviations (z);
  B  the same score and p separately against each item half (in 8 of 10 categories the halves are
     different MMLU subjects), for forced_norm and drop_sq;
  C  held-out experts (5-fold x 5): routing against routing + forced_norm, + drop_sq, + both;
     paired sign-flip by expert (10000);
  D  single predictors, pooled fingerprint: drop_sq and forced_norm against usage and share.
p values are per layer and uncorrected except where Holm is stated (A and B: across each model's layers).
All five models are reported.
  python scripts/run_capability_evidence.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from capfactors.axis_analysis import _residualise, _row_spearman, _zcols, row_shares  # noqa: E402
from capfactors.expert_analysis import expert_predictors, strong_routing  # noqa: E402
from capfactors.validate import pool_halves  # noqa: E402
from run_combined_cv import cv_scores  # noqa: E402
from run_validate_ablation import holm  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

R = ROOT / "results"
OL = {**{L: "20261121T141434" for L in (0, 8, 15)}, **{L: "20261122T130547" for L in (12, 13, 14)}}
OL = {L: OL.get(L, "20261123T172704") for L in range(16)}
AB = {"olmoe": dict(zip(range(16), "172908 173457 174050 174642 175232 175820 180411 181000 181551 182145 182734 183325 183918 184514 185105 185656".split()))}
MODELS = {
    "olmoe": [(L, f"{OL[L]}_profiles", f"20261123T{AB['olmoe'][L]}_ablation_L{L}", "20261126T114910_subst") for L in range(16)],
    "qwen15": [(L, "20261124T074336_profiles", f"20261124T{t}_ablation_L{L}", "20261126T115604_subst")
               for L, t in ((0, "074546"), (6, "075500"), (12, "080405"), (18, "081313"), (23, "082219"))],
    "dsv2lite": [(L, "20261124T083140_profiles", f"20261124T{t}_ablation_L{L}", "20261126T120544_subst")
                 for L, t in ((1, "083352"), (7, "084446"), (13, "085535"), (20, "090622"), (26, "091713"))],
    "gptoss": [(L, "20261124T125126_profiles", f"20261124T{t}_ablation_L{L}", "20261126T121617_subst")
               for L, t in ((0, "143229"), (6, "144731"), (12, "150236"), (18, "151742"), (23, "153243"))],
    "qwen3": [(L, "20261124T154743_profiles", f"20261124T{t}_ablation_L{L}", "20261126T114104_subst")
              for L, t in ((0, "155213"), (12, "163653"), (24, "172133"), (36, "180542"), (47, "184928"))],
}


def load(p):
    d = dict(np.load(p, allow_pickle=False))
    d.pop("kind", None)
    return d


def ranks(M):
    r = np.apply_along_axis(rankdata, 1, M)
    r = r - r.mean(1, keepdims=True)
    return r / np.sqrt((r ** 2).sum(1, keepdims=True))


def test(X, K, Z, n_perm, seed=0):
    """Score, expert-permutation p, z and bootstrap CI; identical statistic to profile_score."""
    S = K / np.maximum(K.sum(1, keepdims=True), 1e-30)
    Zs = [_zcols(z) for z in Z] if Z else None
    prep = lambda M: _residualise(_zcols(M), Zs) if Zs else _zcols(M)   # noqa: E731
    C = ranks(prep(row_shares(X))) @ ranks(prep(S)).T                    # [E, E]; row = predictor expert
    per = np.diag(C)
    score = per.mean()
    rng = np.random.default_rng(seed)
    E = len(per)
    null = np.array([C[rng.permutation(E), np.arange(E)].mean() for _ in range(n_perm)])
    boot = np.array([rng.choice(per, E).mean() for _ in range(5000)])
    return {"score": float(score), "p": float((np.sum(np.abs(null) >= abs(score)) + 1) / (n_perm + 1)),
            "z": float((score - null.mean()) / null.std()), "ci": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
            "positive_experts": float((per > 0).mean())}


def signflip(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    d = d[np.isfinite(d)]
    null = (d * rng.choice((-1.0, 1.0), size=(n, len(d)))).mean(1)
    return float(d.mean()), float((np.sum(np.abs(null) >= abs(d.mean())) + 1) / (n + 1))


def layer(L, prof, abl, sub, n_perm=20000):
    pr, K_, sb = load(R / prof / f"profiles_L{L}.npz"), load(R / abl / f"ablation_L{L}.npz"), load(R / sub / f"subst_L{L}.npz")
    assert np.array_equal(sb["tokens"], pr["tokens"])
    pooled = pool_halves(pr)
    P = expert_predictors(pooled)
    w = sb["tokens"] / sb["tokens"].sum(0)
    P["drop_sq"] = (sb["drop_sq"] * w[:, None, :]).sum(0)
    Z = strong_routing(P, row_normalize=True)
    K, halves = K_["kl"], K_["kl_halves"]
    r = {"experts": int(K.shape[0]), "A": {}, "B": {}, "C": {}, "D": {}}
    for x in ("forced_norm", "drop_sq"):
        r["A"][x] = test(P[x], K, Z, n_perm)
        r["B"][x] = [test(P[x], h, Z, n_perm) for h in halves]
    Y = _zcols(K / np.maximum(K.sum(1, keepdims=True), 1e-30))
    base = [_zcols(z) for z in Z]
    f = {x: _zcols(row_shares(P[x])) for x in ("forced_norm", "drop_sq")}
    cv = {"routing": cv_scores(base, Y), "+forced_norm": cv_scores(base + [f["forced_norm"]], Y),
          "+drop_sq": cv_scores(base + [f["drop_sq"]], Y), "+both": cv_scores(base + list(f.values()), Y)}
    r["C"] = {"routing": float(np.nanmean(cv["routing"]))}
    for k in ("+forced_norm", "+drop_sq", "+both"):
        g, p = signflip(cv[k] - cv["routing"])
        r["C"][k] = {"score": float(np.nanmean(cv[k])), "gain": g, "p": p}
    one = {x: _row_spearman(_zcols(row_shares(P[x])), _zcols(K / np.maximum(K.sum(1, keepdims=True), 1e-30)))
           for x in ("forced_norm", "drop_sq", "usage", "share")}
    r["D"] = {x: float(np.nanmean(v)) for x, v in one.items()}
    for x in ("drop_sq", "forced_norm"):
        for b in ("usage", "share"):
            r["D"][f"{x}-{b}"] = signflip(one[x] - one[b])
    return r


def main():
    res = {m: {L: layer(L, *a) for L, *a in ls} for m, ls in MODELS.items()}
    for m, d in res.items():
        for x in ("forced_norm", "drop_sq"):
            for r, h in zip(d.values(), holm([r["A"][x]["p"] for r in d.values()])):
                r["A"][x]["p_holm"] = float(h)
            for i in (0, 1):
                for r, h in zip(d.values(), holm([r["B"][x][i]["p"] for r in d.values()])):
                    r["B"][x][i]["p_holm"] = float(h)
    (R / "capability_evidence.json").write_text(json.dumps(res, indent=1))
    ok = lambda t: t["score"] > 0 and t["p_holm"] < .05   # noqa: E731
    for m, d in res.items():
        L = list(d.values())
        n = len(L)
        print(f"\n== {m} ({n} layers)")
        for x in ("forced_norm", "drop_sq"):
            A = [r["A"][x] for r in L]
            print(f"A {x}: mean {np.mean([a['score'] for a in A]):+.3f}, z {min(a['z'] for a in A):.1f}..{max(a['z'] for a in A):.1f}, "
                  f"CI>0 {sum(a['ci'][0] > 0 for a in A)}/{n}, Holm {sum(map(ok, A))}/{n}, experts>0 {np.mean([a['positive_experts'] for a in A]):.0%}"
                  f" | B half0 {sum(ok(r['B'][x][0]) for r in L)}/{n} (mean {np.mean([r['B'][x][0]['score'] for r in L]):+.3f}), "
                  f"half1 {sum(ok(r['B'][x][1]) for r in L)}/{n} (mean {np.mean([r['B'][x][1]['score'] for r in L]):+.3f}), both {sum(ok(r['B'][x][0]) and ok(r['B'][x][1]) for r in L)}/{n}")
        print("C routing %.3f" % np.mean([r["C"]["routing"] for r in L]) + "".join(
            f" | {k} {np.mean([r['C'][k]['score'] for r in L]):.3f} gain {np.mean([r['C'][k]['gain'] for r in L]):+.3f} "
            f"(better {sum(r['C'][k]['gain'] > 0 and r['C'][k]['p'] < .05 for r in L)}, worse {sum(r['C'][k]['gain'] < 0 and r['C'][k]['p'] < .05 for r in L)})"
            for k in ("+forced_norm", "+drop_sq", "+both")))
        print("D " + ", ".join(f"{x} {np.mean([r['D'][x] for r in L]):.3f}" for x in ("drop_sq", "forced_norm", "usage", "share")) + " | " + ", ".join(
            f"{x} > both {sum(all(r['D'][f'{x}-{b}'][0] > 0 and r['D'][f'{x}-{b}'][1] < .05 for b in ('usage', 'share')) for r in L)}, < both "
            f"{sum(all(r['D'][f'{x}-{b}'][0] < 0 and r['D'][f'{x}-{b}'][1] < .05 for b in ('usage', 'share')) for r in L)}" for x in ("drop_sq", "forced_norm")))


if __name__ == "__main__":
    main()
