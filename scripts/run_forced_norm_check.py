"""Why does forced_norm add nothing beyond routing in some models? (exploratory, laptop)

Per model and layer, with the same scoring as run_validate_ablation.py --row-normalize:
  reliability          forced_norm profile, half 0 against half 1 (profile questions)
  reliability beyond   the same after removing routing: how reliable the non-routing part is
  overlap with usage   forced_norm scored against usage (how much it copies routing)
  room / fn beyond     room beyond routing in the pruning fingerprint and forced_norm's score beyond
                       routing, read from that model's analysis JSON

Example:
  python scripts/run_forced_norm_check.py \
      --model qwen3 results/<p>/ results/m2_qwen3.json 0 12 24 36 47 --out results/forced_norm_check
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capfactors.axis_analysis import profile_score  # noqa: E402
from capfactors.expert_analysis import strong_routing  # noqa: E402
from capfactors.validate import pool_halves  # noqa: E402


def score(X, Y, Z=None):
    return profile_score(X, Y, Z, n_perm=0, n_boot=1, seed=0, row_normalize=True)["score"]


def check_layer(prof: dict) -> dict:
    f0, f1 = prof["mean_norm"][0], prof["mean_norm"][1]
    pooled = pool_halves(prof)
    Z = strong_routing(pooled, row_normalize=True)
    return {
        "experts": int(f0.shape[0]),
        "reliability": 0.5 * (score(f0, f1) + score(f1, f0)),
        "reliability_beyond_routing": 0.5 * (score(f0, f1, Z) + score(f1, f0, Z)),
        "overlap_with_usage": score(pooled["mean_norm"], pooled["usage"]),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", nargs="+", action="append", required=True,
                   metavar="NAME PROFILE_DIR ANALYSIS_JSON LAYER...")
    p.add_argument("--out", type=Path, required=True, help="output path without extension")
    a = p.parse_args()

    results, lines = {}, [
        "| Model | Layer | Experts | Reliability | Reliability beyond routing | Overlap with usage | "
        "Room beyond routing | `forced_norm` beyond routing |", "|---|---|---|---|---|---|---|---|"]
    for name, pdir, js, *layers in a.model:
        ana = json.loads(Path(js).read_text())
        for L in layers:
            prof = dict(np.load(Path(pdir) / f"profiles_L{L}.npz", allow_pickle=False))
            prof.pop("kind", None)
            r = check_layer(prof)
            r["room_beyond_routing"] = ana[L]["ceiling"]["beyond_routing"]["score"]
            r["forced_norm_beyond_routing"] = ana[L]["predictors"]["forced_norm"]["beyond_routing"]["score_halves"]
            results.setdefault(name, {})[L] = r
            lines.append(f"| {name} | {L} | {r['experts']} | {r['reliability']:+.3f} | "
                         f"{r['reliability_beyond_routing']:+.3f} | {r['overlap_with_usage']:+.3f} | "
                         f"{r['room_beyond_routing']:+.3f} | {r['forced_norm_beyond_routing']:+.3f} |")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(results, indent=1, default=float))
    a.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
