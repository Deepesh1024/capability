"""Analysis for PREREG_MIXED_PRECISION.md (laptop).

Per target domain, paired by question (two-sided sign-flip test, 10000 flips), on mean KL to the
original model:
  MP1  tiered vs prune at matched memory, target-domain questions
  MP2  tiered vs prune at matched memory, all other questions
  MP3  tiered vs random allocation (mean of the 3 random seeds), target-domain questions
  MP4  tiered vs uniform 8-bit (which uses less memory), target-domain questions
Descriptive: the 8-bit rule (tiered vs two_tier), uniform 4-bit, accuracy per condition, memory.

Example:
  python scripts/run_validate_mixed_precision.py results/<run>_mixedprec --out results/mixedprec_analysis
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capfactors.probes import AXIS_NAMES  # noqa: E402


def signflip(d, n=10000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    null = np.array([(d * rng.choice((-1.0, 1.0), size=len(d))).mean() for _ in range(n)])
    return float(d.mean()), float((np.sum(np.abs(null) >= abs(d.mean())) + 1) / (n + 1))


def compare(r, a, b, sel):
    """Mean of KL(b) - KL(a) on the selected questions: positive = a is closer to the original."""
    return signflip(r[f"{b}/kl"][sel] - r[f"{a}/kl"][sel])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    r = dict(np.load(a.run / "mixedprec.npz"))
    plans = [d for d in (json.loads(f.read_text()) for f in sorted(a.run.glob("*.json"))) if "conditions" in d]
    if not plans:
        raise SystemExit(f"no plan files (allocations) in {a.run}")
    axis = r["axis"]
    res, lines = {}, ["# Mixed-precision experts against pruning and uniform quantisation", ""]
    for pl in plans:
        t = pl["target"]
        tgt = axis == AXIS_NAMES.index(t)
        name = lambda c: c if c.startswith("uniform") else f"{t}/{c}"   # noqa: E731
        r[f"{t}/random/kl"] = np.mean([r[f"{t}/random_s{s}/kl"] for s in (0, 1, 2)], 0)
        tests = {
            "MP1 tiered vs prune (target)": compare(r, name("tiered"), name("prune"), tgt),
            "MP2 tiered vs prune (other domains)": compare(r, name("tiered"), name("prune"), ~tgt),
            "MP3 tiered vs random (target)": compare(r, name("tiered"), f"{t}/random", tgt),
            "MP4 tiered vs uniform 8-bit (target)": compare(r, name("tiered"), "uniform8", tgt),
            "8-bit rule: two_tier vs tiered (target)": compare(r, name("two_tier"), name("tiered"), tgt),
        }
        mem = pl["memory_vs_16bit_experts"]
        rows = []
        for c in ("tiered", "two_tier", "prune", "random_s0", "random_s1", "random_s2", "uniform8", "uniform4"):
            k = name(c)
            rows.append((c, mem[c], r[f"{k}/kl"][tgt].mean(), r[f"{k}/kl"][~tgt].mean(),
                         r[f"{k}/correct"][tgt].mean(), r[f"{k}/correct"][~tgt].mean()))
        res[t] = {"tests": {k: {"mean_diff": v[0], "p": v[1]} for k, v in tests.items()},
                  "conditions": {c[0]: dict(zip(("memory", "kl_target", "kl_other", "acc_target", "acc_other"),
                                                map(float, c[1:]))) for c in rows},
                  "original_acc": {"target": float(r["original/correct"][tgt].mean()),
                                   "other": float(r["original/correct"][~tgt].mean())}}
        lines += [f"## Target: {t} ({int(tgt.sum())} target questions, {int((~tgt).sum())} others)", "",
                  "Positive difference = the first condition is closer to the original model (lower KL).", "",
                  "| Test | KL difference | p |", "|---|---|---|"]
        lines += [f"| {k} | {v[0]:+.5f} | {v[1]:.4f} |" for k, v in tests.items()]
        o = res[t]["original_acc"]
        lines += ["", f"Original accuracy: target {o['target']:.3f}, other {o['other']:.3f}.", "",
                  "| Condition | Expert memory | KL target | KL other | Accuracy target | Accuracy other |",
                  "|---|---|---|---|---|---|"]
        lines += [f"| {c} | {m:.1%} | {kt:.4f} | {ko:.4f} | {at:.3f} | {ao:.3f} |" for c, m, kt, ko, at, ao in rows]
        lines.append("")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    a.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
