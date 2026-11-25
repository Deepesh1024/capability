"""Does quantisation change the pruning fingerprint or the forced_norm profile? (PREREG_FP8.md, laptop)

For each layer, compares a quantised run with a reference run on the same questions:
  damage agreement   quantised fingerprint scored against the reference one, next to the reference
                     split-half (how well two halves of the same precision agree) and its bound
  forced_norm agr.   quantised forced_norm profile scored against the reference one, next to the
                     reference profile's own split-half reliability
All scores use the main analysis's scoring (row-normalised, per-category z-scores, mean Spearman over
experts). Stops if the two runs did not use identical questions.

Reading it: both runs see the same questions, so with no quantisation effect the agreements are close
to 1 (only floating-point noise differs). The split-halves compare two different sets of questions in
one precision; agreement below the split-half means quantisation changes the result more than
switching to another half of the questions does.

Example:
  python scripts/run_quant_compare.py \
      --layer 8 results/<ref_p> results/<ref_a8> results/<q_p> results/<q_a8> --out results/fp8_compare
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capfactors.axis_analysis import profile_score  # noqa: E402


def score(X, Y):
    return profile_score(X, Y, None, n_perm=0, n_boot=1, seed=0, row_normalize=True)["score"]


def load(path):
    d = dict(np.load(path, allow_pickle=False))
    d.pop("kind", None)
    return d


def same_questions(dir_a: Path, dir_b: Path) -> bool:
    return (json.loads((dir_a / "probe_manifest.json").read_text())["items"]
            == json.loads((dir_b / "probe_manifest.json").read_text())["items"])


def compare_layer(L, ref_p, ref_a, q_p, q_a) -> dict:
    for a, b in ((ref_p, q_p), (ref_a, q_a)):
        if not same_questions(a, b):
            raise SystemExit(f"layer {L}: {a} and {b} used different questions")
    rp, qp = load(ref_p / f"profiles_L{L}.npz"), load(q_p / f"profiles_L{L}.npz")
    ra, qa = load(ref_a / f"ablation_L{L}.npz"), load(q_a / f"ablation_L{L}.npz")
    if not np.array_equal(ra["units"], qa["units"]):
        raise SystemExit(f"layer {L}: the two pruning runs removed different experts")
    R0, R1 = ra["kl_halves"]
    split = 0.5 * (score(R0, R1) + score(R1, R0))
    f0, f1 = rp["mean_norm"]
    tok_r, tok_q = rp["tokens"], qp["tokens"]
    fn_ref = (rp["mean_norm"] * (tok_r / tok_r.sum(0))[:, None, :]).sum(0)
    fn_q = (qp["mean_norm"] * (tok_q / tok_q.sum(0))[:, None, :]).sum(0)
    return {
        "damage_split_half_ref": split,
        "damage_bound_ref": float(np.sqrt(max(split, 0.0))),
        "damage_agreement": score(qa["kl"], ra["kl"]),
        "total_damage_ratio": float(qa["kl"].sum() / ra["kl"].sum()),
        "forced_norm_split_half_ref": 0.5 * (score(f0, f1) + score(f1, f0)),
        "forced_norm_agreement": score(fn_q, fn_ref),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layer", nargs=5, action="append", required=True,
                   metavar=("L", "REF_PROFILES", "REF_ABLATION", "Q_PROFILES", "Q_ABLATION"))
    p.add_argument("--out", type=Path, required=True, help="output path without extension")
    a = p.parse_args()

    res = {L: compare_layer(L, *map(Path, rest)) for L, *rest in a.layer}
    lines = ["| Layer | Damage split-half (ref) | ≈ Bound | Damage agreement, quantised vs ref | "
             "Total damage, quantised / ref | `forced_norm` split-half (ref) | `forced_norm` agreement |",
             "|---|---|---|---|---|---|---|"]
    for L, r in res.items():
        lines.append(f"| {L} | {r['damage_split_half_ref']:+.3f} | {r['damage_bound_ref']:.3f} | "
                     f"{r['damage_agreement']:+.3f} | {r['total_damage_ratio']:.2f}× | "
                     f"{r['forced_norm_split_half_ref']:+.3f} | {r['forced_norm_agreement']:+.3f} |")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=float))
    a.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
