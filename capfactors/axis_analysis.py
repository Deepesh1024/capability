"""Does a factor predict WHICH capability categories a merge damages?

Target: per-pair, per-axis merge damage Y [P, A] (from merge.merge_damage).

Profile test ("which axes"):
  1. Y -> per-pair damage shares (each row sums to 1), so total damage is removed.
  2. Shares and the per-axis predictor X [P, A] are z-scored per axis across pairs,
     so an axis that is always damaged more (or always "far") cannot drive the score.
  3. Score = mean over pairs of the Spearman correlation across the A axes.
  4. Optional control Z [P, A] (e.g. per-axis usage): both sides are residualised on Z
     (pooled linear fit) before step 3.
  p-value: permute pairs of the (residualised) predictor. CI: bootstrap pairs.

Total test ("how much"): pair-level factor distance vs total probe merge damage,
with probe usage as control (here it matches the target's text), Mantel-style
p-value (relabel experts of the predictor).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, spearmanr

from .validate import partial_spearman


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n == 0, 1.0, n)


def axis_predictors(pooled: dict, pairs: np.ndarray, abl: dict | None = None) -> dict[str, np.ndarray]:
    """Per-pair, per-axis predictors [P, A]. `usage_sum` is the routing baseline."""
    i, j = pairs[:, 0], pairs[:, 1]
    out = {}
    U = _unit(pooled["mean_vec"])
    out["direction"] = 1.0 - (U[i] * U[j]).sum(-1)
    if "rw_vec" in pooled:
        R = _unit(pooled["rw_vec"])
        out["rw_direction"] = 1.0 - (R[i] * R[j]).sum(-1)
    n = pooled["mean_norm"]
    out["norm_diff"] = np.abs(n[i] - n[j]) / np.maximum(n[i] + n[j], 1e-30)
    if "usage" in pooled:
        out["usage_sum"] = pooled["usage"][i] + pooled["usage"][j]
        out["share_sum"] = pooled["share"][i] + pooled["share"][j]
    if abl is not None:
        K = abl["kl"]
        out["ablation_sum"] = K[i] + K[j]
        out["ablation_min"] = np.minimum(K[i], K[j])
    return out


def _zcols(M):
    sd = M.std(0, keepdims=True)
    return (M - M.mean(0, keepdims=True)) / np.where(sd == 0, 1.0, sd)


def _residualise(M, Z):
    """Remove the pooled linear effect of Z from M (both [P, A], already z-scored per axis)."""
    z, m = Z.ravel(), M.ravel()
    denom = (z * z).sum()
    beta = (z * m).sum() / denom if denom > 0 else 0.0
    return M - beta * Z


def _row_spearman(X, Y):
    rx = np.apply_along_axis(rankdata, 1, X)
    ry = np.apply_along_axis(rankdata, 1, Y)
    rx = rx - rx.mean(1, keepdims=True)
    ry = ry - ry.mean(1, keepdims=True)
    den = np.sqrt((rx ** 2).sum(1) * (ry ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (rx * ry).sum(1) / den, np.nan)


def profile_score(X, Y, Z=None, n_perm=2000, n_boot=2000, seed=0) -> dict:
    """Mean within-pair Spearman between predictor X and damage shares Y across axes."""
    S = Y / np.maximum(Y.sum(1, keepdims=True), 1e-30)
    Xz, Sz = _zcols(X), _zcols(S)
    if Z is not None:
        Zz = _zcols(Z)
        Xz, Sz = _residualise(Xz, Zz), _residualise(Sz, Zz)
    per_pair = _row_spearman(Xz, Sz)
    score = float(np.nanmean(per_pair))
    rng = np.random.default_rng(seed)
    null = np.array([np.nanmean(_row_spearman(Xz[rng.permutation(len(Xz))], Sz)) for _ in range(n_perm)])
    p = float((np.sum(np.abs(null) >= abs(score)) + 1) / (n_perm + 1))
    valid = per_pair[np.isfinite(per_pair)]
    boots = [rng.choice(valid, size=len(valid)).mean() for _ in range(n_boot)]
    return {"score": score, "ci": (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))),
            "p_perm": p, "n_pairs": int(len(valid))}


def total_damage(Y: np.ndarray, tokens: np.ndarray) -> np.ndarray:
    """Token-weighted mean KL over all axes, per pair."""
    w = tokens / tokens.sum()
    return (Y * w[None, :]).sum(1)


def total_test(D: np.ndarray, pairs: np.ndarray, total: np.ndarray, controls: dict[str, np.ndarray],
               n_perm=2000, seed=0) -> dict:
    """Pair-level predictor matrix D [E, E] vs total damage of the sampled pairs."""
    i, j = pairs[:, 0], pairs[:, 1]
    x = D[i, j]
    out = {"spearman": float(spearmanr(x, total)[0])}
    rng = np.random.default_rng(seed)
    E = D.shape[0]

    def perm_p(stat, obs):
        cnt = 0
        for _ in range(n_perm):
            q = rng.permutation(E)
            if abs(stat(D[q][:, q][i, j])) >= abs(obs):
                cnt += 1
        return float((cnt + 1) / (n_perm + 1))

    out["p_perm"] = perm_p(lambda v: spearmanr(v, total)[0], out["spearman"])
    if controls:
        Zc = np.column_stack([C[i, j] for C in controls.values()])
        out["control_alone"] = {k: float(spearmanr(C[i, j], total)[0]) for k, C in controls.items()}
        out["partial"] = partial_spearman(x, total, Zc)
        out["partial_p_perm"] = perm_p(lambda v: partial_spearman(v, total, Zc), out["partial"])
    return out
