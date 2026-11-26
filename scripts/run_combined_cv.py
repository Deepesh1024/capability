"""Router + capability: does adding a capability measure to routing predict the pruning fingerprint of
UNSEEN experts better than routing alone? (exploratory, laptop; not pre-registered)

Per layer, cells are (expert, category). As in the main analysis, every feature is turned into per-expert
shares and z-scored per category across experts, and so is the target (damage shares).
Models, each a linear regression with intercept fitted on the cells of the training experts only:
  routing             usage, share, usage^2, log usage, log share   (the main analysis's routing controls)
  routing+forced_norm routing + forced_norm  (capability: output strength when the expert is forced on)
  routing+rw_norm     routing + rw_norm      (output strength when routed; free at inference)
Experts are split into 5 folds (repeated 5 times with different splits). Each held-out expert gets the
Spearman correlation across categories between its predicted and its actual damage profile, averaged
over repeats. Comparison: paired by expert, two-sided sign-flip test.

Example:
  python scripts/run_combined_cv.py --layer qwen3 12 results/<p> results/<a12> ... --out results/combined_cv
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capfactors.axis_analysis import _row_spearman, _zcols, row_shares  # noqa: E402
from capfactors.expert_analysis import expert_predictors, strong_routing  # noqa: E402
from capfactors.validate import pool_halves  # noqa: E402

MODELS = {"routing": [], "routing+forced_norm": ["forced_norm"], "routing+rw_norm": ["rw_norm"]}


def load(path):
    d = dict(np.load(path, allow_pickle=False))
    d.pop("kind", None)
    return d


def cv_scores(feats: list[np.ndarray], Y: np.ndarray, folds=5, repeats=5, seed=0) -> np.ndarray:
    """Per-expert held-out score, averaged over repeats. feats: list of [E, A]; Y: [E, A]."""
    E, A = Y.shape
    F = np.stack(feats, -1)                                   # [E, A, k]
    out = np.zeros(E)
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        perm = rng.permutation(E)
        pred = np.empty_like(Y)
        for f in range(folds):
            test = perm[f::folds]
            train = np.setdiff1d(perm, test)
            Xtr = np.column_stack([np.ones(len(train) * A), F[train].reshape(-1, F.shape[-1])])
            beta = np.linalg.lstsq(Xtr, Y[train].ravel(), rcond=None)[0]
            Xte = np.column_stack([np.ones(len(test) * A), F[test].reshape(-1, F.shape[-1])])
            pred[test] = (Xte @ beta).reshape(len(test), A)
        out += _row_spearman(pred, Y)
    return out / repeats


def signflip(d, n_perm, rng):
    d = d[np.isfinite(d)]
    null = np.array([(d * rng.choice((-1.0, 1.0), size=len(d))).mean() for _ in range(n_perm)])
    return float(d.mean()), float((np.sum(np.abs(null) >= abs(d.mean())) + 1) / (n_perm + 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layer", nargs=4, action="append", required=True, metavar=("MODEL", "L", "PROFILES", "ABLATION"))
    p.add_argument("--n-perm", type=int, default=2000)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    rng = np.random.default_rng(0)
    res = {}
    for model, L, pdir, adir in a.layer:
        pooled = pool_halves(load(Path(pdir) / f"profiles_L{L}.npz"))
        P = expert_predictors(pooled)
        K = load(Path(adir) / f"ablation_L{L}.npz")["kl"]
        Y = _zcols(K / np.maximum(K.sum(1, keepdims=True), 1e-30))
        routing = [_zcols(z) for z in strong_routing(pooled, row_normalize=True)]
        s = {name: cv_scores(routing + [_zcols(row_shares(P[x])) for x in extra], Y)
             for name, extra in MODELS.items()}
        r = {name: float(np.nanmean(v)) for name, v in s.items()}
        for name in ("routing+forced_norm", "routing+rw_norm"):
            r[f"gain_{name}"], r[f"p_{name}"] = signflip(s[name] - s["routing"], a.n_perm, rng)
        r["experts"] = int(K.shape[0])
        res.setdefault(model, {})[L] = r

    lines = ["| Model | Layer | Experts | routing | routing + forced_norm | gain (p) | routing + rw_norm | gain (p) |",
             "|---|---|---|---|---|---|---|---|"]
    for model, layers in res.items():
        for L, r in layers.items():
            lines.append(f"| {model} | {L} | {r['experts']} | {r['routing']:+.3f} | {r['routing+forced_norm']:+.3f} | "
                         f"{r['gain_routing+forced_norm']:+.3f} ({r['p_routing+forced_norm']:.4f}) | "
                         f"{r['routing+rw_norm']:+.3f} | {r['gain_routing+rw_norm']:+.3f} ({r['p_routing+rw_norm']:.4f}) |")
    lines += ["", "| Model | Layers | routing | + forced_norm | layers sig. better / worse | + rw_norm | "
              "layers sig. better / worse |", "|---|---|---|---|---|---|---|"]
    for model, layers in res.items():
        R = list(layers.values())

        def count(n, sign):
            return sum(sign * r[f"gain_{n}"] > 0 and r[f"p_{n}"] < 0.05 for r in R)
        lines.append(f"| {model} | {len(R)} | {np.mean([r['routing'] for r in R]):+.3f} | "
                     f"{np.mean([r['routing+forced_norm'] for r in R]):+.3f} | "
                     f"{count('routing+forced_norm', 1)} / {count('routing+forced_norm', -1)} | "
                     f"{np.mean([r['routing+rw_norm'] for r in R]):+.3f} | "
                     f"{count('routing+rw_norm', 1)} / {count('routing+rw_norm', -1)} |")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    a.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
