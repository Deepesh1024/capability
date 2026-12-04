"""Checks requested by an external review of the CPAL draft (exploratory; list fixed before running).

All on existing data, laptop, same scoring as run_capability_evidence.test unless stated. All five models.
  R1  held-out prediction, fold-safe: every standardisation fitted on training experts only; 5 folds x 20
      repeats; routing-only, routing + extra nonlinear routing (nonlinear baseline), and each with response
      strength, local contribution, or both added. Paired gain per expert, sign-flip p (10,000), expert
      bootstrap 95% CI, and spread of the mean gain across repeats.
  R2  synthetic routing-only targets: capability replaced by nonlinear functions of routing with
      multiplicative noise (4 generators x 100 draws per layer); the real response strength and local
      contribution are tested on them with the full pipeline (500 permutations). Rate of score > 0 and p < 0.05.
  R3  stratified permutation: experts permuted only within quartiles of overall routing frequency.
  R4  routing-aware controls for local contribution: beyond the 5 controls plus response strength,
      router-weighted output norm, routed contribution and a router-weight proxy (usage / share);
      unsquared local contribution (drop_norm) beyond the 5 controls.
  R5  magnitude: total damage per expert (sum over categories) against total response strength / local
      contribution, beyond log total usage and log total share (rank partial correlation, expert permutation).
      Profile entropy reported for shared and routed experts.
  R6  loss-based damage, alternatives to clipping: absolute value, per-expert shift to minimum zero, and
      signed (row-centred, no shares).
  R7  shared experts, matched: spread and noise-corrected spread against the 10% of routed experts with the
      largest total damage; entropy.
  python scripts/run_review_checks.py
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
from run_capability_evidence import MODELS, R, load, ranks, signflip  # noqa: E402
from run_validate_ablation import holm  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

rk = lambda M: np.apply_along_axis(rankdata, 0, M)   # noqa: E731


def shares(K):
    return K / np.maximum(np.abs(K).sum(1, keepdims=True), 1e-30)


def prepz(M, Z):
    return _residualise(_zcols(M), [_zcols(z) for z in Z]) if Z else _zcols(M)


def score(x, s, n_perm, seed=0, strata=None):
    C = ranks(x) @ ranks(s).T
    per = np.diag(C)
    E = len(per)
    rng = np.random.default_rng(seed)
    sc = per.mean()
    null = np.empty(n_perm)
    for b in range(n_perm):
        if strata is None:
            pi = rng.permutation(E)
        else:
            pi = np.arange(E)
            for g in np.unique(strata):
                idx = np.where(strata == g)[0]
                pi[idx] = rng.permutation(idx)
        null[b] = C[pi, np.arange(E)].mean()
    return {"score": float(sc), "p": float((np.sum(np.abs(null) >= abs(sc)) + 1) / (n_perm + 1))}


def test(X, Y, Z, n_perm=5000, row=True, **k):
    return score(prepz(row_shares(X) if row else X, Z), prepz(Y, Z), n_perm, **k)


# ---------------------------------------------------------------- R1 fold-safe held-out prediction
def cv_safe(feats, Y, folds=5, repeats=20, seed=0):
    """feats: list of [E, A]; Y: [E, A] (shares). Standardisation per category fitted on training experts."""
    E, A = Y.shape
    F = np.stack(feats, -1)
    out, means = np.zeros(E), []
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        perm = rng.permutation(E)
        sc = np.empty(E)
        for f in range(folds):
            te = perm[f::folds]
            tr = np.setdiff1d(perm, te)
            mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-12
            ym, ys = Y[tr].mean(0), Y[tr].std(0) + 1e-12
            Ftr, Fte = (F[tr] - mu) / sd, (F[te] - mu) / sd
            Ytr, Yte = (Y[tr] - ym) / ys, (Y[te] - ym) / ys
            Xtr = np.column_stack([np.ones(len(tr) * A), Ftr.reshape(-1, F.shape[-1])])
            beta = np.linalg.lstsq(Xtr, Ytr.ravel(), rcond=None)[0]
            pred = (np.column_stack([np.ones(len(te) * A), Fte.reshape(-1, F.shape[-1])]) @ beta).reshape(len(te), A)
            sc[te] = _row_spearman(pred, Yte)
        out += sc
        means.append(sc)
    return out / repeats, np.array(means)


def r1(P, Y):
    base = strong_routing(P, row_normalize=True)
    u, sh = row_shares(P["usage"]), row_shares(P["share"])
    extra = [u ** 3, np.sqrt(u), np.sqrt(sh), u * sh, rk(u), rk(sh)]
    fn, dr = row_shares(P["forced_norm"]), row_shares(P["drop_sq"])
    res = {}
    for bname, B in (("routing", base), ("nonlinear", base + extra)):
        b, bm = cv_safe(B, Y)
        res[bname] = float(np.nanmean(b))
        for name, add in (("+response", [fn]), ("+local", [dr]), ("+both", [fn, dr])):
            s, sm = cv_safe(B + add, Y)
            d = s - b
            g, p = signflip(d)
            rng = np.random.default_rng(1)
            boot = [np.nanmean(rng.choice(d[np.isfinite(d)], len(d))) for _ in range(5000)]
            rep = np.nanmean(sm - bm, 1)
            res[f"{bname}{name}"] = {"score": float(np.nanmean(s)), "gain": g, "p": p, "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                                     "rel": g / max(abs(float(np.nanmean(b))), 1e-9), "repeat_sd": float(rep.std()), "repeat_min": float(rep.min())}
    return res


# ---------------------------------------------------------------- R2 synthetic routing-only targets
def generators(P, rng):
    u, sh = row_shares(P["usage"]), row_shares(P["share"])
    U = P["usage"].mean(1, keepdims=True) + 0 * u
    S = P["share"].mean(1, keepdims=True) + 0 * u
    feats = np.stack([_zcols(f) for f in (u, sh, np.log(np.maximum(u, 1e-12)), np.log(sh + 1e-6), rk(u), rk(sh), U, S)], -1)
    W1, W2 = rng.normal(size=(feats.shape[-1], 16)), rng.normal(size=16)
    a = rng.uniform(.5, 2, size=u.shape[1])
    return {
        "power": u ** 1.5 * sh ** .5,
        "exp": np.exp(1.5 * _zcols(u)),
        "mlp": np.log1p(np.exp(np.tanh(feats @ W1) @ W2 / 4)),
        "category": u ** a[None, :],
    }


def r2(P, n_draw=100):
    Z = strong_routing(P, row_normalize=True)
    out = {}
    for gname in ("power", "exp", "mlp", "category"):
        hits = {"forced_norm": [], "drop_sq": []}
        for d in range(n_draw):
            rng = np.random.default_rng(1000 + d)
            g = generators(P, rng)[gname]
            Ysyn = shares(g * np.exp(.5 * rng.normal(size=g.shape)))
            for x in hits:
                t = test(P[x], Ysyn, Z, n_perm=500, seed=d)
                hits[x].append(t["score"] > 0 and t["p"] < .05)
        out[gname] = {x: float(np.mean(v)) for x, v in hits.items()}
    return out


# ---------------------------------------------------------------- R7 shared experts
def spread(Pm):
    return Pm.std(-1) / np.maximum(Pm.mean(-1), 1e-30)


def corrected(h0, h1):
    d0 = h0 / np.maximum(h0.mean(-1, keepdims=True), 1e-30) - 1
    d1 = h1 / np.maximum(h1.mean(-1, keepdims=True), 1e-30) - 1
    return np.sqrt(np.maximum((d0 * d1).mean(-1), 0))


def entropy(K):
    p = shares(np.maximum(K, 0))
    return -(np.where(p > 0, p * np.log(np.maximum(p, 1e-30)), 0)).sum(-1) / np.log(K.shape[-1])


def r7(ab):
    K, s = ab["kl"], ab["shared_kl"]
    ref = np.maximum(K.mean(0), 1e-30)
    tot = K.sum(1)
    top = np.argsort(tot)[-max(1, int(round(.1 * len(tot)))):]
    rs, ss = spread(K / ref), float(spread(s / ref))
    h = [ab["kl_halves"][i] / np.maximum(ab["kl_halves"][i].mean(0), 1e-30) for i in (0, 1)]
    hs = [ab["shared_kl_halves"][i] / np.maximum(ab["kl_halves"][i].mean(0), 1e-30) for i in (0, 1)]
    rc, sc = corrected(*h), float(corrected(*hs))
    ent = entropy(K)
    return {"shared_spread": ss, "top10_spread_median": float(np.median(rs[top])), "pct_vs_top10": float((rs[top] < ss).mean()),
            "shared_corr": sc, "corr_median": float(np.median(rc)), "corr_pct": float((rc < sc).mean()), "corr_top10_pct": float((rc[top] < sc).mean()),
            "shared_entropy": float(entropy(s[None])[0]), "routed_entropy_median": float(np.median(ent)), "top10_entropy_median": float(np.median(ent[top])),
            "shared_total_over_top10_median": float(s.sum() / np.median(tot[top]))}


def layer(L, prof, abl, sub):
    pr, ab, sb = load(R / prof / f"profiles_L{L}.npz"), load(R / abl / f"ablation_L{L}.npz"), load(R / sub / f"subst_L{L}.npz")
    P = expert_predictors(pool_halves(pr))
    w = sb["tokens"] / sb["tokens"].sum(0)
    P["drop_sq"] = (sb["drop_sq"] * w[:, None, :]).sum(0)
    P["drop_norm"] = (sb["drop_norm"] * w[:, None, :]).sum(0)
    Z = strong_routing(P, row_normalize=True)
    K = ab["kl"]
    Y = shares(K)
    E = K.shape[0]
    res = {"experts": E}
    res["R1"] = r1(P, Y)
    res["R2"] = r2(P)
    freq = P["share"].mean(1)
    strata = np.digitize(freq, np.quantile(freq, [.25, .5, .75]))
    res["R3"] = {x: test(P[x], Y, Z, strata=strata) for x in ("forced_norm", "drop_sq")}
    wproxy = P["usage"] / np.maximum(P["share"], 1e-12)
    Zr = Z + [row_shares(P["forced_norm"]), row_shares(P["rw_norm"]), row_shares(P["routed_contribution"]), row_shares(wproxy)]
    res["R4"] = {"drop_sq_beyond_all": test(P["drop_sq"], Y, Zr), "drop_norm": test(P["drop_norm"], Y, Z),
                 "drop_sq_beyond_response": test(P["drop_sq"], Y, Z + [row_shares(P["forced_norm"])])}
    tz = np.column_stack([rankdata(np.log(P["usage"].sum(1))), rankdata(np.log(P["share"].sum(1)))])
    tz = (tz - tz.mean(0)) / tz.std(0)
    rt = lambda v: (lambda r: r - tz @ np.linalg.lstsq(tz, r, rcond=None)[0])(rankdata(v) - rankdata(v).mean())   # noqa: E731
    yt = rt(K.sum(1))
    rng = np.random.default_rng(0)
    res["R5"] = {}
    for x in ("forced_norm", "drop_sq"):
        xt = rt(P[x].sum(1))
        c = float(np.corrcoef(xt, yt)[0, 1])
        null = np.array([np.corrcoef(xt[rng.permutation(E)], yt)[0, 1] for _ in range(5000)])
        res["R5"][x] = {"partial": c, "p": float((np.sum(np.abs(null) >= abs(c)) + 1) / 5001)}
    res["R5"]["entropy_median"] = float(np.median(entropy(K)))
    d = ab["dce"]
    res["R6"] = {x: {"clip": test(P[x], shares(np.maximum(d, 0)), Z), "abs": test(P[x], shares(np.abs(d)), Z),
                     "shift": test(P[x], shares(d - d.min(1, keepdims=True)), Z),
                     "signed": test(P[x], d - d.mean(1, keepdims=True), Z)} for x in ("forced_norm", "drop_sq")}
    if "shared_kl" in ab:
        res["R7"] = r7(ab)
    return res


def main():
    res = {m: {L: layer(L, *a) for L, *a in ls} for m, ls in MODELS.items()}
    for m, d in res.items():
        Ls = list(d.values())
        for x in ("forced_norm", "drop_sq"):
            for r, h in zip(Ls, holm([r["R3"][x]["p"] for r in Ls])):
                r["R3"][x]["p_holm"] = float(h)
            for k in ("clip", "abs", "shift", "signed"):
                for r, h in zip(Ls, holm([r["R6"][x][k]["p"] for r in Ls])):
                    r["R6"][x][k]["p_holm"] = float(h)
            for r, h in zip(Ls, holm([r["R5"][x]["p"] for r in Ls])):
                r["R5"][x]["p_holm"] = float(h)
        for k in ("drop_sq_beyond_all", "drop_norm", "drop_sq_beyond_response"):
            for r, h in zip(Ls, holm([r["R4"][k]["p"] for r in Ls])):
                r["R4"][k]["p_holm"] = float(h)
    (R / "review_checks.json").write_text(json.dumps(res, indent=1))
    ok = lambda t: t["score"] > 0 and t["p_holm"] < .05   # noqa: E731
    for m, d in res.items():
        Ls = list(d.values())
        n = len(Ls)
        print(f"\n== {m} ({n} layers)")
        for b in ("routing", "nonlinear"):
            print(f"R1 {b} base {np.mean([r['R1'][b] for r in Ls]):.3f}: " + "; ".join(
                f"{k} gain {np.mean([r['R1'][b + k]['gain'] for r in Ls]):+.3f} (rel {np.mean([r['R1'][b + k]['rel'] for r in Ls]):+.0%}; better {sum(r['R1'][b + k]['gain'] > 0 and r['R1'][b + k]['p'] < .05 for r in Ls)}, worse {sum(r['R1'][b + k]['gain'] < 0 and r['R1'][b + k]['p'] < .05 for r in Ls)}, CI>0 {sum(r['R1'][b + k]['ci'][0] > 0 for r in Ls)}/{n}, repeat sd {np.mean([r['R1'][b + k]['repeat_sd'] for r in Ls]):.3f}, min repeat {min(r['R1'][b + k]['repeat_min'] for r in Ls):+.3f})"
                for k in ("+response", "+local", "+both")))
        print("R2 synthetic false-pass rate: " + "; ".join(f"{g} resp {np.mean([r['R2'][g]['forced_norm'] for r in Ls]):.3f} local {np.mean([r['R2'][g]['drop_sq'] for r in Ls]):.3f}" for g in Ls[0]["R2"]))
        print("R3 stratified: " + ", ".join(f"{x} {sum(ok(r['R3'][x]) for r in Ls)}/{n}" for x in ("forced_norm", "drop_sq")))
        print("R4: " + ", ".join(f"{k} {sum(ok(r['R4'][k]) for r in Ls)}/{n} ({np.mean([r['R4'][k]['score'] for r in Ls]):+.3f})" for k in ("drop_sq_beyond_all", "drop_sq_beyond_response", "drop_norm")))
        print("R5 total damage partial: " + ", ".join(f"{x} {np.mean([r['R5'][x]['partial'] for r in Ls]):+.2f} sig {sum(r['R5'][x]['partial'] > 0 and r['R5'][x]['p_holm'] < .05 for r in Ls)}/{n}" for x in ("forced_norm", "drop_sq")) + f"; entropy median {np.mean([r['R5']['entropy_median'] for r in Ls]):.3f}")
        print("R6 loss: " + " | ".join(f"{x}: " + ", ".join(f"{k} {sum(ok(r['R6'][x][k]) for r in Ls)}/{n}" for k in ("clip", "abs", "shift", "signed")) for x in ("forced_norm", "drop_sq")))
        if "R7" in Ls[0]:
            for L_, r in d.items():
                q = r["R7"]
                print(f"  R7 L{L_}: spread {q['shared_spread']:.3f} vs top10 median {q['top10_spread_median']:.3f} (pct {q['pct_vs_top10']:.0%}); corrected {q['shared_corr']:.3f} vs median {q['corr_median']:.3f} (pct {q['corr_pct']:.0%}, vs top10 {q['corr_top10_pct']:.0%}); entropy {q['shared_entropy']:.3f} vs routed {q['routed_entropy_median']:.3f} top10 {q['top10_entropy_median']:.3f}; total/top10 {q['shared_total_over_top10_median']:.1f}x")


if __name__ == "__main__":
    main()
