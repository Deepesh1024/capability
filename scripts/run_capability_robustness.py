"""Robustness and negative controls for the capability claims (exploratory; list fixed before running).

Scoring as in run_capability_evidence.test (pooled profiles, expert permutation). For every layer:
  N1  calibration: random (log-normal, i.i.d.) predictors; share with p < 0.05 and score > 0 (200 draws);
  N2  routing in disguise: deterministic nonlinear functions of routing alone (cubes, square roots,
      products, ranks, tanh); score and p beyond routing for each; none should look like capability;
  N3  routing in disguise, predictable part: cross-fitted gradient-boosted routing->capability prediction
      used as predictor (can only contain routing);
  S1  stronger controls: the 5 registered controls + cubes, square roots, product, ranks;
  S2  flexible controls, cross-fitted by expert: gradient-boosted trees on routing features predict both the
      predictor and the capability profile; residual against residual (partialling out);
  S3  leave one category out (min and number of layers-categories with score > 0);
  S4  damage measured by loss change (mean cross-entropy increase) instead of KL;
  S5  Pearson instead of Spearman within expert;
  S6  drop the 10% of experts with the largest total damage.
Predictors: forced_norm and drop_sq. All five models reported, including failures.
  python scripts/run_capability_robustness.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from capfactors.axis_analysis import _residualise, _zcols, row_shares  # noqa: E402
from capfactors.expert_analysis import expert_predictors, strong_routing  # noqa: E402
from capfactors.validate import pool_halves  # noqa: E402
from run_capability_evidence import MODELS, R, load, ranks  # noqa: E402
from run_validate_ablation import holm  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

NPERM = 5000


def shares(K):
    return K / np.maximum(K.sum(1, keepdims=True), 1e-30)


def score_from(x, s, n_perm=NPERM, seed=0, pearson=False):
    """x, s: prepared [E, A] residual matrices."""
    f = (lambda M: (lambda D: D / np.sqrt(np.maximum((D ** 2).sum(1, keepdims=True), 1e-30)))(M - M.mean(1, keepdims=True))) if pearson else ranks
    C = f(x) @ f(s).T
    per = np.diag(C)
    rng = np.random.default_rng(seed)
    E = len(per)
    null = np.array([C[rng.permutation(E), np.arange(E)].mean() for _ in range(n_perm)])
    sc = per.mean()
    return {"score": float(sc), "p": float((np.sum(np.abs(null) >= abs(sc)) + 1) / (n_perm + 1))}


def prep(M, Z):
    return _residualise(_zcols(M), [_zcols(z) for z in Z]) if Z else _zcols(M)


def test(X, Y, Z, **k):
    return score_from(prep(row_shares(X), Z), prep(Y, Z), **k)


def disguises(u, sh):
    rk = lambda M: np.apply_along_axis(rankdata, 0, M)   # noqa: E731
    return {"usage^3": u ** 3, "sqrt usage": np.sqrt(u), "sqrt share": np.sqrt(sh), "share^2": sh ** 2, "usage*share": u * sh,
            "rank usage": rk(u), "rank share": rk(sh), "tanh usage": np.tanh(4 * u), "usage^1.5": u ** 1.5}


def flex_features(u, sh):
    E, A = u.shape
    rk = lambda M: np.apply_along_axis(rankdata, 0, M)   # noqa: E731
    own = [np.broadcast_to(M.mean(1, keepdims=True), (E, A)) for M in (u, sh)]
    cells = [u, sh, np.log(np.maximum(u, 1e-12)), np.log(sh + 1e-6), rk(u), rk(sh), *own]
    return np.concatenate([np.stack(cells, -1).reshape(E * A, -1), np.tile(np.eye(A), (E, 1))], 1)


def crossfit(F, T, E, A, folds=5):
    from sklearn.ensemble import HistGradientBoostingRegressor
    ei = np.repeat(np.arange(E), A)
    pred = np.zeros(E * A)
    perm = np.random.default_rng(0).permutation(E)
    for k in range(folds):
        te = np.isin(ei, perm[k::folds])
        pred[te] = HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=8, learning_rate=.07, random_state=0).fit(F[~te], T[~te]).predict(F[te])
    return pred.reshape(E, A)


def layer(L, prof, abl, sub):
    pr, K_, sb = load(R / prof / f"profiles_L{L}.npz"), load(R / abl / f"ablation_L{L}.npz"), load(R / sub / f"subst_L{L}.npz")
    P = expert_predictors(pool_halves(pr))
    w = sb["tokens"] / sb["tokens"].sum(0)
    P["drop_sq"] = (sb["drop_sq"] * w[:, None, :]).sum(0)
    Z = strong_routing(P, row_normalize=True)
    u, sh = row_shares(P["usage"]), row_shares(P["share"])
    Y = shares(K_["kl"])
    E, A = Y.shape
    rk = lambda M: np.apply_along_axis(rankdata, 0, M)   # noqa: E731
    Zs = Z + [u ** 3, np.sqrt(u), np.sqrt(sh), u * sh, rk(u), rk(sh)]
    out = {"experts": E, "base": {x: test(P[x], Y, Z) for x in ("forced_norm", "drop_sq")}}

    rng = np.random.default_rng(1)
    hits = [test(np.exp(rng.normal(size=(E, A))), Y, Z, n_perm=500, seed=i) for i in range(200)]
    out["N1_false_positive"] = float(np.mean([h["p"] < .05 and h["score"] > 0 for h in hits]))
    out["N1_two_sided"] = float(np.mean([h["p"] < .05 for h in hits]))
    out["N2"] = {k: test(v, Y, Z, n_perm=2000) for k, v in disguises(u, sh).items()}
    F = flex_features(u, sh)
    yz = _zcols(Y)
    gy = crossfit(F, yz.ravel(), E, A)
    out["N3_routing_prediction"] = score_from(gy, _zcols(Y) - 0)
    out["N3_beyond_routing"] = test(np.exp(gy), Y, Z)
    for x in ("forced_norm", "drop_sq"):
        X = row_shares(P[x])
        xz = _zcols(X)
        gx = crossfit(F, xz.ravel(), E, A)
        o = {"S1_strong_controls": test(P[x], Y, Zs), "S2_crossfit": score_from(xz - gx, yz - gy)}
        loo = [test(np.delete(P[x], c, 1), np.delete(K_["kl"], c, 1) / np.maximum(np.delete(K_["kl"], c, 1).sum(1, keepdims=True), 1e-30),
                    [np.delete(z, c, 1) for z in Z], n_perm=1) for c in range(A)]
        o["S3_leave_one_out"] = {"min": float(min(t["score"] for t in loo)), "positive": int(sum(t["score"] > 0 for t in loo))}
        d = np.maximum(K_["dce"], 0)
        o["S4_loss"] = test(P[x], shares(d), Z)
        o["S5_pearson"] = test(P[x], Y, Z, pearson=True)
        keep = np.argsort(K_["kl"].sum(1))[: int(np.floor(.9 * E))]
        o["S6_drop_top10"] = test(P[x][keep], Y[keep], [z[keep] for z in Z])
        out[x] = o
    return out


def main():
    res = {m: {L: layer(L, *a) for L, *a in ls} for m, ls in MODELS.items()}
    for m, d in res.items():
        for x in ("forced_norm", "drop_sq"):
            for key in ("S1_strong_controls", "S2_crossfit", "S4_loss", "S5_pearson", "S6_drop_top10"):
                for r, h in zip(d.values(), holm([r[x][key]["p"] for r in d.values()])):
                    r[x][key]["p_holm"] = float(h)
        for k in next(iter(d.values()))["N2"]:
            for r, h in zip(d.values(), holm([r["N2"][k]["p"] for r in d.values()])):
                r["N2"][k]["p_holm"] = float(h)
        for k in ("N3_beyond_routing",):
            for r, h in zip(d.values(), holm([r[k]["p"] for r in d.values()])):
                r[k]["p_holm"] = float(h)
        for x in ("forced_norm", "drop_sq"):
            for r, h in zip(d.values(), holm([r["base"][x]["p"] for r in d.values()])):
                r["base"][x]["p_holm"] = float(h)
    (R / "capability_robustness.json").write_text(json.dumps(res, indent=1))
    ok = lambda t: t["score"] > 0 and t["p_holm"] < .05   # noqa: E731
    for m, d in res.items():
        L = list(d.values())
        n = len(L)
        print(f"\n== {m} ({n} layers, {L[0]['experts']} experts)")
        print(f"N1 false-positive rate (one-sided direction, p<.05): {np.mean([r['N1_false_positive'] for r in L]):.3f}; two-sided {np.mean([r['N1_two_sided'] for r in L]):.3f}")
        print("N2 routing in disguise, layers passing (mean score): " + "; ".join(
            f"{k} {sum(ok(r['N2'][k]) for r in L)}/{n} ({np.mean([r['N2'][k]['score'] for r in L]):+.2f})" for k in L[0]["N2"]))
        print(f"N3 cross-fitted routing prediction beyond routing: {sum(ok(r['N3_beyond_routing']) for r in L)}/{n} ({np.mean([r['N3_beyond_routing']['score'] for r in L]):+.3f})")
        for x in ("forced_norm", "drop_sq"):
            print(f"{x}: base {sum(ok(r['base'][x]) for r in L)}/{n} ({np.mean([r['base'][x]['score'] for r in L]):+.3f})" + "".join(
                f" | {k} {sum(ok(r[x][k]) for r in L)}/{n} ({np.mean([r[x][k]['score'] for r in L]):+.3f})"
                for k in ("S1_strong_controls", "S2_crossfit", "S4_loss", "S5_pearson", "S6_drop_top10"))
                + f" | S3 leave-one-out positive in {sum(r[x]['S3_leave_one_out']['positive'] for r in L)}/{10 * n}, min {min(r[x]['S3_leave_one_out']['min'] for r in L):+.2f}")


if __name__ == "__main__":
    main()
