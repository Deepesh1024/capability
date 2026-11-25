"""Head-to-head: does the capability measure (forced_norm) on its own predict the pruning fingerprint as
well as routing on its own? (exploratory, laptop; not pre-registered, run after the M2 results)

Per layer, every predictor is scored the way the main analysis scores it raw (row shares, z-scored per
category across experts, Spearman across the 10 categories for each expert) against the pooled
fingerprint. The comparison is paired by expert: d_e = score_e(forced_norm) - score_e(routing), with a
sign-flip permutation test over experts (two-sided). Routing is `usage` (how often the router picks the
expert per category) and `share` (its mean routing weight per category).

Example:
  python scripts/run_head_to_head.py --layer qwen3 12 results/<p> results/<a12> ... --out results/head_to_head
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capfactors.axis_analysis import _row_spearman, _zcols, row_shares  # noqa: E402
from capfactors.expert_analysis import expert_predictors  # noqa: E402
from capfactors.validate import pool_halves  # noqa: E402

NAMES = ("forced_norm", "usage", "share", "routed_contribution")


def load(path):
    d = dict(np.load(path, allow_pickle=False))
    d.pop("kind", None)
    return d


def per_expert(X, K):
    S = K / np.maximum(K.sum(1, keepdims=True), 1e-30)
    return _row_spearman(_zcols(row_shares(X)), _zcols(S))


def paired(a, b, n_perm, rng):
    d = a - b
    d = d[np.isfinite(d)]
    obs = d.mean()
    null = np.array([(d * rng.choice((-1.0, 1.0), size=len(d))).mean() for _ in range(n_perm)])
    return float(obs), float((np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layer", nargs=4, action="append", required=True, metavar=("MODEL", "L", "PROFILES", "ABLATION"))
    p.add_argument("--n-perm", type=int, default=2000)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    rng = np.random.default_rng(0)
    res = {}
    for model, L, pdir, adir in a.layer:
        P = expert_predictors(pool_halves(load(Path(pdir) / f"profiles_L{L}.npz")))
        K = load(Path(adir) / f"ablation_L{L}.npz")["kl"]
        s = {n: per_expert(P[n], K) for n in NAMES}
        r = {n: float(np.nanmean(v)) for n, v in s.items()}
        for base in ("usage", "share"):
            r[f"fn_minus_{base}"], r[f"p_vs_{base}"] = paired(s["forced_norm"], s[base], a.n_perm, rng)
        r["experts"] = int(K.shape[0])
        res.setdefault(model, {})[L] = r

    lines = ["| Model | Layer | Experts | `forced_norm` | usage | share | routed_contribution | "
             "fn − usage (p) | fn − share (p) |", "|---|---|---|---|---|---|---|---|---|"]
    for model, layers in res.items():
        for L, r in layers.items():
            lines.append(f"| {model} | {L} | {r['experts']} | {r['forced_norm']:+.3f} | {r['usage']:+.3f} | "
                         f"{r['share']:+.3f} | {r['routed_contribution']:+.3f} | "
                         f"{r['fn_minus_usage']:+.3f} ({r['p_vs_usage']:.4f}) | "
                         f"{r['fn_minus_share']:+.3f} ({r['p_vs_share']:.4f}) |")
    lines += ["", "| Model | Layers | mean `forced_norm` | mean usage | mean share | fn sig. better than both | "
              "fn sig. worse than both |", "|---|---|---|---|---|---|---|"]
    for model, layers in res.items():
        R = list(layers.values())
        better = sum(r["fn_minus_usage"] > 0 and r["p_vs_usage"] < 0.05 and r["fn_minus_share"] > 0
                     and r["p_vs_share"] < 0.05 for r in R)
        worse = sum(r["fn_minus_usage"] < 0 and r["p_vs_usage"] < 0.05 and r["fn_minus_share"] < 0
                    and r["p_vs_share"] < 0.05 for r in R)
        lines.append(f"| {model} | {len(R)} | {np.mean([r['forced_norm'] for r in R]):+.3f} | "
                     f"{np.mean([r['usage'] for r in R]):+.3f} | {np.mean([r['share'] for r in R]):+.3f} | "
                     f"{better} | {worse} |")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    a.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
