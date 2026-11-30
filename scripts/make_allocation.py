"""Bit-width / pruning plan for every condition of PREREG_MIXED_PRECISION.md (laptop; no model needed).

From a model's profile runs (router statistics on the profile questions) and a target domain, writes one
JSON plan with, per layer:
  tiered       16 bit (important), 8 bit (lower of a near pair), 4 bit (the rest)   - the proposal
  two_tier     16 bit (important), 4 bit (the rest): the proposal without the 8-bit rule
  random_s<k>  the same numbers of 16 / 8 / 4-bit experts as `tiered`, assigned at random (3 seeds)
  prune        keep the most-selected experts at 16 bit and remove the rest, so that expert memory matches
               `tiered` in that layer; the router re-chooses among the kept experts
  uniform8     every expert 8 bit;  uniform4  every expert 4 bit
Memory: expert weights only (attention etc. stay 16 bit in every condition), with per-group scale and zero.

Example:
  python scripts/make_allocation.py --target math --profile 0 results/<p>/profiles_L0.npz ... \
      --out allocations/olmoe_math.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capfactors.probes import AXIS_NAMES  # noqa: E402
from capfactors.quantize import mem_fraction, plan_layer_from_stats  # noqa: E402
from capfactors.validate import pool_halves  # noqa: E402


def plan_layer(prof, target, coverage, near_corr, seeds=(0, 1, 2)):
    P = pool_halves(prof)
    return plan_layer_from_stats(prof["share"], P["share"], P["usage"], target, coverage, near_corr, seeds=seeds)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", required=True, choices=AXIS_NAMES)
    p.add_argument("--profile", nargs=2, action="append", required=True, metavar=("L", "PROFILES_NPZ"))
    p.add_argument("--coverage", type=float, default=0.8)
    p.add_argument("--near-corr", type=float, default=0.9)
    p.add_argument("--model", default="allenai/OLMoE-1B-7B-0924")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    target = AXIS_NAMES.index(a.target)
    conds: dict[str, dict[str, list[int]]] = {}
    layers = {}
    for L, path in a.profile:
        prof = dict(np.load(path, allow_pickle=False))
        prof.pop("kind", None)
        plan, t = plan_layer(prof, target, a.coverage, a.near_corr)
        for name, bits in plan.items():
            conds.setdefault(name, {})[str(int(L))] = bits
        layers[str(int(L))] = {"important": t["important"], "demoted": t["demoted"], "profile": path}
    memory = {name: float(np.mean([mem_fraction(b) for b in per.values()])) for name, per in conds.items()}
    plan = {"model": a.model, "target": a.target, "target_index": target, "coverage": a.coverage,
            "near_corr": a.near_corr, "conditions": conds, "memory_vs_16bit_experts": memory, "layers": layers}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(plan, indent=1))
    n16 = [b.count(16) for b in conds["tiered"].values()]
    n8 = sum(b.count(8) for b in conds["tiered"].values())
    print(f"{a.target}: 16-bit experts per layer {np.mean(n16):.1f} (min {min(n16)}, max {max(n16)}), "
          f"8-bit experts in total {n8}")
    for name, f in memory.items():
        print(f"  {name:10s} expert memory {f:.1%} of 16-bit")


if __name__ == "__main__":
    main()
