"""Turn factors into pairwise distances and test them against merge damage.

Rules this module enforces (from the the earlier experiment repository audit):
  * The target (Oracle merge KL) is never used to build a predictor.
  * Every factor is reported both raw and after controlling for usage
    (partial Spearman), because usage alone already predicts merge damage.
  * Confidence intervals resample experts, not pairs (pairs share experts).
  * Every factor's reliability is reported (split-half agreement of its
    pairwise distances), so an unstable instrument is visible.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

ORACLE_LAYER_INDEX = {"first": 0, "middle": 8, "last": 15}  # the earlier experiment repository exp1 mapping for OLMoE (16 layers)


# ---------------------------------------------------------------- distances
def _unit(v, axis=-1):
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.where(n == 0, 1.0, n)


def dist_euclid(F_):
    """Pairwise Euclidean distance between rows of F_ [E, d]."""
    d = F_[:, None, :] - F_[None, :, :]
    return np.sqrt((d ** 2).sum(-1))


def dist_mean_cosine(V):
    """V [E, A, H]: mean over axes of (1 - cosine) between per-axis vectors."""
    U = _unit(V)
    cos = np.einsum("iah,jah->ija", U, U)
    return (1.0 - cos).mean(-1)


def factor_distances(prof_half: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Pairwise distance matrices for one half (or the pooled data) of a layer's profiles."""
    D = {
        "norm_profile": dist_euclid(_unit(prof_half["mean_norm"])),   # old CARE C_i, corrected input
        "direction": dist_mean_cosine(prof_half["mean_vec"]),
    }
    if "rw_vec" in prof_half:
        D["rw_direction"] = dist_mean_cosine(prof_half["rw_vec"])
        D["share_profile"] = dist_euclid(_unit(prof_half["share"]))
    return D


def pool_halves(prof: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Token-weighted pooling of the two halves into one profile."""
    tok = prof["tokens"]                             # [2, A]
    w = tok / tok.sum(0, keepdims=True)              # [2, A]
    out = {
        "mean_vec": (prof["mean_vec"] * w[:, None, :, None]).sum(0),
        "mean_norm": (prof["mean_norm"] * w[:, None, :]).sum(0),
    }
    if "usage" in prof:
        mass = prof["usage"] * tok[:, None, :]        # [2, E, A] router mass
        tot = np.maximum(mass.sum(0), 1e-30)
        out["rw_vec"] = (prof["rw_vec"] * mass[..., None]).sum(0) / tot[..., None]
        out["usage"] = mass.sum(0) / tok.sum(0)[None, :]
        out["share"] = (prof["share"] * w[:, None, :]).sum(0)
    return out


def half(prof, h):
    return {k: (v[h] if k != "tokens" else v) for k, v in prof.items()}


def ablation_predictors(abl: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Pair-level predictors from per-unit ablation damage vectors (only ablated units are valid)."""
    K = abl["kl"]
    tot = K.sum(1)
    return {
        "ablation_profile": dist_euclid(_unit(K)),                    # which axes each unit serves
        "ablation_min_total": np.minimum(tot[:, None], tot[None, :]),  # damage of the less important unit
        "ablation_sum_total": tot[:, None] + tot[None, :],
    }


# -------------------------------------------------------------- statistics
def _pairs(E, keep=None):
    iu = np.triu_indices(E, 1)
    if keep is None:
        return iu
    k = set(int(x) for x in keep)
    m = np.array([(i in k and j in k) for i, j in zip(*iu)])
    return iu[0][m], iu[1][m]


def partial_spearman(x, y, z):
    """Spearman correlation of x and y after removing (rank-)linear effects of z [n] or [n, k]."""
    rx, ry = rankdata(x), rankdata(y)
    Z = np.column_stack([np.ones(len(x))] + [rankdata(c) for c in np.atleast_2d(np.asarray(z).T)])
    res = lambda r: r - Z @ np.linalg.lstsq(Z, r, rcond=None)[0]
    ex, ey = res(rx), res(ry)
    den = np.sqrt((ex ** 2).sum() * (ey ** 2).sum())
    return float((ex * ey).sum() / den) if den > 0 else float("nan")


def expert_bootstrap(stat_fn, experts, n_boot=2000, seed=0):
    """95% percentile CI resampling experts; stat_fn(list_of_expert_ids) -> float."""
    rng = np.random.default_rng(seed)
    experts = np.asarray(experts)
    vals = []
    for _ in range(n_boot):
        s = rng.choice(experts, size=len(experts), replace=True)
        v = stat_fn(s)
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < n_boot * 0.5:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _pairs_from_sample(s):
    """All ordered-by-position pairs among a bootstrap sample (duplicates allowed, self-pairs dropped)."""
    s = np.asarray(s)
    i, j = np.triu_indices(len(s), 1)
    a, b = s[i], s[j]
    keep = a != b
    return a[keep], b[keep]


def usage_matrix(usage: np.ndarray) -> np.ndarray:
    """Pair-level usage control: usage_i + usage_j."""
    return usage[:, None] + usage[None, :]


def evaluate_against_target(D_pred: np.ndarray, target: np.ndarray, controls: dict[str, np.ndarray] | None,
                            units=None, n_boot=2000, seed=0) -> dict:
    """Spearman between a predictor and the target, and partial Spearman given all control matrices.

    controls: {name: [E, E] matrix}, e.g. {"usage_wikitext": usage_matrix(u)}. Each control's own
    Spearman with the target is reported; the partial removes all controls together.
    """
    E = target.shape[0]
    units = np.arange(E) if units is None else np.asarray(units)
    i, j = _pairs(E, units)
    x, y = D_pred[i, j], target[i, j]
    out = {"n_pairs": int(len(x)), "spearman": float(spearmanr(x, y)[0])}

    def boot_rho(s):
        p = _pairs_from_sample(s)
        return spearmanr(D_pred[p], target[p])[0] if len(p[0]) > 3 else np.nan

    out["spearman_ci"] = expert_bootstrap(boot_rho, units, n_boot, seed)
    if controls:
        names = list(controls)
        out["controls"] = names
        out["control_alone"] = {n: float(spearmanr(controls[n][i, j], y)[0]) for n in names}
        Z = lambda p: np.column_stack([controls[n][p] for n in names])  # noqa: E731
        out["partial_given_controls"] = partial_spearman(x, y, Z((i, j)))

        def boot_partial(s):
            p = _pairs_from_sample(s)
            return partial_spearman(D_pred[p], target[p], Z(p)) if len(p[0]) > 5 else np.nan

        out["partial_ci"] = expert_bootstrap(boot_partial, units, n_boot, seed)
    return out


def split_half_reliability(D0: np.ndarray, D1: np.ndarray, units=None) -> float:
    """Spearman agreement of the pairwise distances computed from two disjoint probe halves."""
    i, j = _pairs(D0.shape[0], units)
    return float(spearmanr(D0[i, j], D1[i, j])[0])


# ---------------------------------------------------------------- targets
def load_oracle_matrix(experiments_dir: Path, layer_name: str) -> np.ndarray:
    """Read the earlier experiment repository results/exp3b/oracle_distance_matrix_<layer>.csv (read-only)."""
    import pandas as pd
    path = Path(experiments_dir) / "results" / "exp3b" / f"oracle_distance_matrix_{layer_name}.csv"
    M = pd.read_csv(path).to_numpy(dtype=float)
    if M.shape[0] != M.shape[1]:
        raise ValueError(f"Oracle matrix is not square: {M.shape} ({path})")
    if not np.allclose(M, M.T, atol=1e-12):
        raise ValueError(f"Oracle matrix is not symmetric ({path})")
    return M


def load_wikitext_usage(experiments_dir: Path, layer_name: str, seq_len: int = 512) -> np.ndarray:
    """Per-expert routing frequency on the WikiText-2 calibration text the Oracle KL was measured on.

    Read from the earlier experiment repository results/exp1/output.json (expert_specialization[<layer>_S<seq_len>]).
    This is the usage control that matches the Oracle target's text; probe usage does not.
    """
    import json
    path = Path(experiments_dir) / "results" / "exp1" / "output.json"
    spec = json.loads(path.read_text())["expert_specialization"][f"{layer_name}_S{seq_len}"]
    return np.array([spec[f"E{e}"]["routing_frequency"] for e in range(len(spec))], dtype=float)
