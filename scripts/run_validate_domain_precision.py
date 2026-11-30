"""Analysis for PREREG_DOMAIN_PRECISION.md (laptop).

Per target (math, code), KL to the original model, paired by item, two-sided sign-flip test (10000 flips):
  D1  tiered vs prune at matched memory, target-domain items
  D2  tiered vs prune, all other items (other domain + WikiText-2)
  D3  tiered vs random allocation (mean of 3 seeds), target-domain items
  D4  tiered vs uniform 8-bit (less memory), target-domain items
  L2  tiered_loud vs tiered, target-domain items
Target-independent:
  L1  uniform4_loud vs uniform4, all items
Descriptive: perplexity per evaluation set and memory for every condition; uniform4_loud against uniform8.

Example:
  python scripts/run_validate_domain_precision.py results/<run>_domainprec --out results/domainprec_analysis
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capfactors.domains import EVAL_DOMAIN, EVAL_SETS  # noqa: E402


def signflip(d, n=10000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    null = np.array([(d * rng.choice((-1.0, 1.0), size=len(d))).mean() for _ in range(n)])
    return float(d.mean()), float((np.sum(np.abs(null) >= abs(d.mean())) + 1) / (n + 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    r = dict(np.load(a.run / "domainprec.npz"))
    summary = json.loads((a.run / "summary.json").read_text())
    plans = {t: json.loads((a.run / f"plan_{t}.json").read_text()) for t in ("math", "code")}
    axis = r["axis"]
    dom = np.array([EVAL_DOMAIN[EVAL_SETS[i]] for i in axis])

    def cmp(x, y, sel):      # positive = x closer to the original than y
        return signflip(r[f"{y}/kl"][sel] - r[f"{x}/kl"][sel])

    res = {"L1 uniform4_loud vs uniform4 (all items)": cmp("uniform4_loud", "uniform4", np.ones(len(axis), bool))}
    lines = ["# Domain-aware mixed precision on math and code data", "",
             "Positive difference = the first condition is closer to the original model (lower KL).", "",
             "| Test | KL difference | p |", "|---|---|---|",
             f"| L1 uniform4_loud vs uniform4 (all items) | {res['L1 uniform4_loud vs uniform4 (all items)'][0]:+.5f} | "
             f"{res['L1 uniform4_loud vs uniform4 (all items)'][1]:.4f} |"]
    for t, pl in plans.items():
        tgt = dom == t
        r[f"{t}/random/kl"] = np.mean([r[f"{t}/random_s{s}/kl"] for s in (0, 1, 2)], 0)
        tests = {
            f"D1 {t}: tiered vs prune (target)": cmp(f"{t}/tiered", f"{t}/prune", tgt),
            f"D2 {t}: tiered vs prune (other)": cmp(f"{t}/tiered", f"{t}/prune", ~tgt),
            f"D3 {t}: tiered vs random (target)": cmp(f"{t}/tiered", f"{t}/random", tgt),
            f"D4 {t}: tiered vs uniform8 (target)": cmp(f"{t}/tiered", "uniform8", tgt),
            f"L2 {t}: tiered_loud vs tiered (target)": cmp(f"{t}/tiered_loud", f"{t}/tiered", tgt),
        }
        res.update(tests)
        lines += [f"| {k} | {v[0]:+.5f} | {v[1]:.4f} |" for k, v in tests.items()]

    sets = list(summary["original"]["ppl"])
    lines += ["", "## Perplexity per evaluation set", "",
              "| Condition | Memory, math plan | Memory, code plan | " + " | ".join(sets) + " |",
              "|---|---|---|" + "---|" * len(sets),
              "| original | 100% | 100% | " + " | ".join(f"{summary['original']['ppl'][s]:.3f}" for s in sets) + " |"]
    for key, v in summary.items():
        if key == "original":
            continue
        name = key.split("/")[-1]
        mm = plans["math"]["memory_vs_16bit_experts"].get(name) if not key.startswith("code/") else None
        mc = plans["code"]["memory_vs_16bit_experts"].get(name) if not key.startswith("math/") else None
        f = lambda m: f"{m:.1%}" if m is not None else "–"   # noqa: E731
        lines.append(f"| {key} | {f(mm)} | {f(mc)} | " + " | ".join(f"{v['ppl'][s]:.3f}" for s in sets) + " |")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps({k: {"mean_diff": v[0], "p": v[1]} for k, v in res.items()},
                                                     indent=1))
    a.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
