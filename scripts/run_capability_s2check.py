"""Does the flexible control S2 remove routing in disguise? (added AFTER seeing the robustness results; exploratory)

The same nonlinear routing-only predictors as N2 are scored with the S2 procedure (cross-fitted gradient
boosting removes routing from predictor and capability) and with S1. If they pass often, S2 is not a stronger test.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from capfactors.axis_analysis import _zcols, row_shares  # noqa: E402
from capfactors.expert_analysis import expert_predictors, strong_routing  # noqa: E402
from capfactors.validate import pool_halves  # noqa: E402
from run_capability_evidence import MODELS, R, load  # noqa: E402
from run_capability_robustness import crossfit, disguises, flex_features, rankdata, score_from, shares, test  # noqa: E402
from run_validate_ablation import holm  # noqa: E402


def layer(L, prof, abl, sub):
    P = expert_predictors(pool_halves(load(R / prof / f"profiles_L{L}.npz")))
    K = load(R / abl / f"ablation_L{L}.npz")["kl"]
    Z = strong_routing(P, row_normalize=True)
    u, sh = row_shares(P["usage"]), row_shares(P["share"])
    Y = shares(K)
    E, A = Y.shape
    rk = lambda M: np.apply_along_axis(rankdata, 0, M)   # noqa: E731
    Zs = Z + [u ** 3, np.sqrt(u), np.sqrt(sh), u * sh, rk(u), rk(sh)]
    F = flex_features(u, sh)
    yz = _zcols(Y)
    gy = crossfit(F, yz.ravel(), E, A)
    out = {}
    for k, v in disguises(u, sh).items():
        xz = _zcols(row_shares(v))
        gx = crossfit(F, xz.ravel(), E, A)
        out[k] = {"S2": score_from(xz - gx, yz - gy, n_perm=2000), "S1": test(v, Y, Zs, n_perm=2000)}
    return out


res = {m: {L: layer(L, *a) for L, *a in ls} for m, ls in MODELS.items()}
for m, d in res.items():
    for k in next(iter(d.values())):
        for s in ("S1", "S2"):
            for r, h in zip(d.values(), holm([r[k][s]["p"] for r in d.values()])):
                r[k][s]["p_holm"] = float(h)
(R / "capability_s2check.json").write_text(json.dumps(res, indent=1))
ok = lambda t: t["score"] > 0 and t["p_holm"] < .05   # noqa: E731
for m, d in res.items():
    L = list(d.values())
    n = len(L)
    for s in ("S1", "S2"):
        print(m, s, "; ".join(f"{k} {sum(ok(r[k][s]) for r in L)}/{n} ({np.mean([r[k][s]['score'] for r in L]):+.2f})" for k in L[0]),
              "| total", sum(ok(r[k][s]) for r in L for k in r), "/", n * len(L[0]))
