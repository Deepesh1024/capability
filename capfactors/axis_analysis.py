"""Does a factor predict WHICH capability categories a merge damages?

Target: per-pair, per-axis merge damage Y [P, A] (from merge.merge_damage).

Profile test ("which axes"):
  1. Y -> per-pair damage shares (each row sums to 1), so total damage is removed.
  2. Shares and the per-axis predictor X [P, A] are z-scored per axis across pairs,
     so an axis that is always damaged more (or always "far") cannot drive the score.
  3. Score = mean over pairs of the Spearman correlation across the A axes.
  4. Optional controls Z (e.g. per-axis routing, see routing_controls): both sides are
     residualised on them (pooled linear fit) before step 3.
  p-value: relabel experts of the predictor (preferred; pairs share experts) or permute
  pairs. CI: bootstrap pairs (somewhat optimistic).

Total test ("how much"): pair-level factor distance vs total probe merge damage,
with probe-text routing controls (matching the target's text), Mantel-style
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


def _residualise(M, Zs):
    """Remove the pooled linear effect of the controls Zs (list of [P, A], z-scored per axis) from M."""
    Zf = np.column_stack([z.ravel() for z in Zs])
    beta = np.linalg.lstsq(Zf, M.ravel(), rcond=None)[0]
    return M - (Zf @ beta).reshape(M.shape)


def routing_controls(X: dict[str, np.ndarray], strong: bool = True) -> list[np.ndarray]:
    """Per-axis routing controls for the profile test.

    weak:   usage_sum only.
    strong: usage_sum, share_sum, usage_sum^2, log usage_sum, log share_sum - removes linear and
            simple nonlinear routing effects (the pre-registered primary control).
    """
    u = X["usage_sum"]
    if not strong:
        return [u]
    sh = X["share_sum"]
    return [u, sh, u ** 2, np.log(np.maximum(u, 1e-12)), np.log(sh + 1e-6)]


def _row_spearman(X, Y):
    rx = np.apply_along_axis(rankdata, 1, X)
    ry = np.apply_along_axis(rankdata, 1, Y)
    rx = rx - rx.mean(1, keepdims=True)
    ry = ry - ry.mean(1, keepdims=True)
    den = np.sqrt((rx ** 2).sum(1) * (ry ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (rx * ry).sum(1) / den, np.nan)


def row_shares(M):
    """Each row divided by its sum of absolute values: removes the per-row (per-expert / per-pair) scale."""
    return M / np.maximum(np.abs(M).sum(1, keepdims=True), 1e-30)


def profile_score(X, Y, Z=None, n_perm=2000, n_boot=2000, seed=0, perm_fn=None, n_units=None,
                  row_normalize=False) -> dict:
    """Mean within-pair Spearman between predictor X and damage shares Y across axes.

    Z: None, one control [P, A], or a list of controls (removed together).
    row_normalize: also turn X into row shares, like the target. Without it a strong per-row scale
      factor in X distorts the per-axis z-scoring. Controls are used as given: build them from row
      shares too (expert_analysis.strong_routing(..., row_normalize=True)). Added after the pruning
      pre-registration (default False keeps the pre-registered analysis unchanged).
    Null distribution:
      perm_fn is None -> permute pairs of the prepared predictor;
      perm_fn given   -> expert-level permutation: perm_fn(q) must return X recomputed with the
                         expert labels of the predictor's features relabelled by q (length n_units).
                         This respects that pairs share experts (preferred).
    """
    S = Y / np.maximum(Y.sum(1, keepdims=True), 1e-30)
    norm = row_shares if row_normalize else (lambda M: M)
    Zs = None if Z is None else [_zcols(z) for z in (Z if isinstance(Z, list) else [Z])]

    def prep(M, is_x=True):
        Mz = _zcols(norm(M) if is_x else M)
        return _residualise(Mz, Zs) if Zs else Mz

    Xz, Sz = prep(X), prep(S, is_x=False)
    per_pair = _row_spearman(Xz, Sz)
    score = float(np.nanmean(per_pair))
    rng = np.random.default_rng(seed)
    if perm_fn is None:
        null = np.array([np.nanmean(_row_spearman(Xz[rng.permutation(len(Xz))], Sz)) for _ in range(n_perm)])
    else:
        null = np.array([np.nanmean(_row_spearman(prep(perm_fn(rng.permutation(n_units))), Sz))
                         for _ in range(n_perm)])
    p = float((np.sum(np.abs(null) >= abs(score)) + 1) / (n_perm + 1))
    valid = per_pair[np.isfinite(per_pair)]
    boots = [rng.choice(valid, size=len(valid)).mean() for _ in range(n_boot)]
    return {"score": score, "ci": (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))),
            "p_perm": p, "null": "expert" if perm_fn is not None else "pair", "n_pairs": int(len(valid))}


def pair_routing_controls(pooled: dict, E: int) -> dict[str, np.ndarray]:
    """Pair-level [E, E] routing controls for the total-damage test (strong set)."""
    u = pooled["usage"].mean(1)
    sh = pooled["share"].mean(1)
    return {"usage_sum": u[:, None] + u[None, :], "share_sum": sh[:, None] + sh[None, :],
            "usage_absdiff": np.abs(u[:, None] - u[None, :])}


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
