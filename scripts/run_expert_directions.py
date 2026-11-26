"""Inside an expert: WHAT does it write for each category, not just how much? (exploratory, laptop)

Uses the saved per-category mean output vectors (`mean_vec`, [half, expert, category, hidden]): each
expert forced on every question token of a category, its outputs averaged. All similarities are taken
ACROSS the two disjoint question halves, so noise does not inflate them.

Per expert:
  reliability   cos(v_half0[e, a], v_half1[e, a]) averaged over categories: how reproducible the
                expert's output direction is for one category (the ceiling for the next two).
  same job      cos(v_half0[e, a], v_half1[e, b]) for a != b, divided by reliability. 1 = the expert writes
                the same direction for every category (one job, only its size changes); lower = it
                writes different things for different categories.
Per layer, between experts:
  overlap       cross-half cos between two experts' outputs for the same category, divided by the
                reliability: 1 = experts write the same thing, 0 = unrelated.
Links (Spearman; p by permuting expert labels, two-sided):
  routing link  do experts that the router sends the same categories to write similar outputs?
                (pairwise routing-profile similarity vs pairwise output similarity, Mantel test)
  job vs damage do experts with one job (high 'same job') have flatter damage profiles?
                ('same job' vs the spread of the expert's damage across categories)
Each is computed raw and 'centred': the average over all experts for that category and half removed
first, so a direction shared by every expert does not count as similarity.

Example:
  python scripts/run_expert_directions.py --layer qwen3 12 results/<p> results/<a12> ... --out results/expert_directions
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capfactors.validate import pool_halves  # noqa: E402


def load(path):
    d = dict(np.load(path, allow_pickle=False))
    d.pop("kind", None)
    return d


def unit(V):
    n = np.linalg.norm(V, axis=-1, keepdims=True)
    return V / np.where(n == 0, 1.0, n)


def mantel(A, B, n_perm, rng):
    iu = np.triu_indices(A.shape[0], 1)
    obs = spearmanr(A[iu], B[iu])[0]
    null = []
    for _ in range(n_perm):
        q = rng.permutation(A.shape[0])
        null.append(spearmanr(A[np.ix_(q, q)][iu], B[iu])[0])
    return float(obs), float((np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1))


def perm_spearman(x, y, n_perm, rng):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    obs = spearmanr(x, y)[0]
    null = [spearmanr(rng.permutation(x), y)[0] for _ in range(n_perm)]
    return float(obs), float((np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1))


def analyse(prof, kl, centred, n_perm, rng):
    V = prof["mean_vec"].astype(np.float64)                       # [2, E, A, H]
    if centred:
        V = V - V.mean(1, keepdims=True)
    U0, U1 = unit(V[0]), unit(V[1])                               # [E, A, H]
    E, A, _ = U0.shape
    C = np.einsum("eah,ebh->eab", U0, U1)                         # expert e: half0 cat a vs half1 cat b
    C = 0.5 * (C + C.transpose(0, 2, 1))
    rel = C[:, np.arange(A), np.arange(A)].mean(1)                # [E]
    off = (C.sum((1, 2)) - C[:, np.arange(A), np.arange(A)].sum(1)) / (A * (A - 1))
    same_job = off / np.where(rel > 0, rel, np.nan)
    X = np.einsum("eah,fah->efa", U0, U1)                         # experts e, f, same category
    X = 0.5 * (X + X.transpose(1, 0, 2)).mean(-1)                 # [E, E]
    pair_rel = np.sqrt(np.outer(np.maximum(rel, 1e-9), np.maximum(rel, 1e-9)))
    overlap = X / pair_rel
    iu = np.triu_indices(E, 1)
    pooled = pool_halves(prof)
    u = pooled["usage"] / np.maximum(pooled["usage"].sum(1, keepdims=True), 1e-30)
    R = np.corrcoef(u)                                            # routing-profile similarity [E, E]
    route_link = mantel(R, X, n_perm, rng)
    S = kl / np.maximum(kl.sum(1, keepdims=True), 1e-30)
    damage_spread = S.std(1) / np.maximum(S.mean(1), 1e-30)
    job_damage = perm_spearman(same_job, damage_spread, n_perm, rng)
    return {
        "reliability": float(np.median(rel)),
        "same_job_median": float(np.nanmedian(same_job)),
        "same_job_q25": float(np.nanpercentile(same_job, 25)),
        "same_job_q75": float(np.nanpercentile(same_job, 75)),
        "overlap_median": float(np.median(overlap[iu])),
        "routing_link": route_link[0], "routing_link_p": route_link[1],
        "job_vs_damage": job_damage[0], "job_vs_damage_p": job_damage[1],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layer", nargs=4, action="append", required=True, metavar=("MODEL", "L", "PROFILES", "ABLATION"))
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    rng = np.random.default_rng(0)
    res = {}
    for model, L, pdir, adir in a.layer:
        prof = load(Path(pdir) / f"profiles_L{L}.npz")
        kl = load(Path(adir) / f"ablation_L{L}.npz")["kl"]
        res.setdefault(model, {})[L] = {tag: analyse(prof, kl, tag == "centred", a.n_perm, rng)
                                        for tag in ("raw", "centred")}
        print(model, L, "done", flush=True)

    lines = []
    for tag in ("raw", "centred"):
        lines += [f"## {tag}", "", "| Model | Layer | Direction reliability | Same job (median, IQR) | "
                  "Overlap between experts | Routing link (p) | Same job vs damage spread (p) |",
                  "|---|---|---|---|---|---|---|"]
        for model, layers in res.items():
            for L, rr in layers.items():
                r = rr[tag]
                lines.append(f"| {model} | {L} | {r['reliability']:.3f} | {r['same_job_median']:.2f} "
                             f"({r['same_job_q25']:.2f}–{r['same_job_q75']:.2f}) | {r['overlap_median']:+.2f} | "
                             f"{r['routing_link']:+.2f} ({r['routing_link_p']:.3f}) | "
                             f"{r['job_vs_damage']:+.2f} ({r['job_vs_damage_p']:.3f}) |")
        lines.append("")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    a.out.with_suffix(".md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
