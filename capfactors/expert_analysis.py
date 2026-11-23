"""Single-expert test: does a cheap profile predict what the model loses when ONE expert is pruned?

Ground truth ("pruning fingerprint"): per-axis KL damage when expert e is removed and the
router re-chooses among the rest (factors.ablation_damage), kept for two disjoint probe halves.

Noise ceiling: how well half 0 predicts half 1 (and vice versa). No predictor can beat it.
Room beyond routing: the same ceiling after all routing is removed - the reliable signal that
routing cannot explain, i.e. the most a capability measure could add.
"""

from __future__ import annotations

import numpy as np

from .axis_analysis import profile_score

ROUTING = ("usage", "share")


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n == 0, 1.0, n)


def _uniqueness(V):
    """1 - max cosine to any other expert, per axis. V [E, A, H] -> [E, A].

    High = no other expert writes a similar output on this axis, so re-routing cannot cover for it.
    """
    U = _unit(V)
    cos = np.einsum("iah,jah->aij", U, U)              # [A, E, E]
    E = V.shape[0]
    cos[:, np.arange(E), np.arange(E)] = -np.inf
    return 1.0 - cos.max(-1).T                          # [E, A]


def expert_predictors(pooled: dict) -> dict[str, np.ndarray]:
    """Per-expert, per-axis predictors [E, A]. `usage` and `share` are the routing baselines."""
    out = {"forced_norm": pooled["mean_norm"], "uniqueness_dir": _uniqueness(pooled["mean_vec"])}
    if "usage" in pooled:
        rw_norm = np.linalg.norm(pooled["rw_vec"], axis=-1)
        out.update({
            "usage": pooled["usage"],
            "share": pooled["share"],
            "rw_norm": rw_norm,
            "routed_contribution": pooled["usage"] * rw_norm,
            "uniqueness_rw": _uniqueness(pooled["rw_vec"]),
        })
    return out


def strong_routing(P: dict) -> list[np.ndarray]:
    u, sh = P["usage"], P["share"]
    return [u, sh, u ** 2, np.log(np.maximum(u, 1e-12)), np.log(sh + 1e-6)]


def ceilings(abl: dict, Z, n_perm=500) -> dict:
    """Split-half agreement of the pruning fingerprint, raw and beyond routing (both directions averaged)."""
    K0, K1 = abl["kl_halves"]
    out = {}
    for name, ctl in (("raw", None), ("beyond_routing", Z)):
        a = profile_score(K0, K1, ctl, n_perm, 200, seed=0)
        b = profile_score(K1, K0, ctl, n_perm, 200, seed=1)
        out[name] = {"score": 0.5 * (a["score"] + b["score"]), "p_perm": max(a["p_perm"], b["p_perm"])}
    return out


def evaluate_layer(pooled: dict, abl: dict, n_perm=2000) -> dict:
    """Score every predictor against the pruning fingerprint.

    score_halves: mean of the scores against each half (comparable to the ceiling).
    p values: expert permutation against the pooled fingerprint (rows of X are experts).
    """
    P = expert_predictors(pooled)
    Z = strong_routing(P)
    K0, K1 = abl["kl_halves"]
    res = {"ceiling": ceilings(abl, Z), "predictors": {}}
    for name, X in P.items():
        r = {}
        for tag, ctl in (("raw", None), ("beyond_routing", None if name in ROUTING else Z)):
            if tag == "beyond_routing" and name in ROUTING:
                continue
            pooled_r = profile_score(X, abl["kl"], ctl, n_perm, 500, seed=0)
            halves = [profile_score(X, K, ctl, 0, 50, seed=0)["score"] for K in (K0, K1)]
            r[tag] = {"score_halves": float(np.mean(halves)), "score_pooled": pooled_r["score"],
                      "p_perm": pooled_r["p_perm"]}
        res["predictors"][name] = r
    return res
