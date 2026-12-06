"""Domain-aware mixed precision on math and code data (PREREG_DOMAIN_PRECISION.md, GPU).

1. Calibration: router statistics (selection rate, usage) and routed output energy on calibration text for
   math (GSM8K train), code (CodeParrot Python) and general text (WikiText-2 train).
2. Plans: the pre-registered rule turns the statistics into bits per expert for every condition, for the
   targets math and code. The plans are written to the run folder BEFORE any evaluation.
3. Evaluation: for every condition, KL to the original and token NLL per item on GSM8K test, MATH test,
   MBPP test, HumanEval and WikiText-2 test (standard chunks).
Checks that stop the run: the local substitution check in calibration, the untouched copy matches the
original, every pruning hook fires.

Example:
  python scripts/run_domain_precision.py
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from capfactors.adapters import make_adapters  # noqa: E402
from capfactors.domains import (CALIB_DOMAINS, EVAL_SETS, calibration_texts, chunk_batches,  # noqa: E402
                                eval_texts, text_batches)
from capfactors.evaluate import question_metrics, wikitext_chunks  # noqa: E402
from capfactors.factors import extract_profiles, extract_substitution  # noqa: E402
from capfactors.quantize import mem_fraction, plan_layer_from_stats, prune_experts, quantize_expert_  # noqa: E402
from capfactors.runio import load_model, new_run_dir, write_manifest  # noqa: E402
from capfactors.validate import pool_halves  # noqa: E402
from run_mixed_precision import restore  # noqa: E402

TARGETS = ["math", "code"]


def sweep_profile(L: int) -> str:
    """The OLMoE sweep's MMLU profiles (10 categories), used for the near-pair similarity, as before."""
    d = ("20261121T141434" if L in (0, 8, 15) else "20261122T130547" if L in (12, 13, 14) else "20261123T172704")
    return f"results/{d}_profiles/profiles_L{L}.npz"


def make_plans(prof, sub, sim_usage, layers, model, coverage, near_corr, loud_factor, targets=TARGETS,
               domains=CALIB_DOMAINS):
    """The pre-registered rule: calibration statistics -> bits per expert per condition, per target."""
    plans = {}
    for target in targets:
        ti = domains.index(target)
        conds, info = {}, {}
        for L in layers:
            P = pool_halves(prof[L])
            w = sub[L]["tokens"] / sub[L]["tokens"].sum(0)
            energy = (sub[L]["drop_sq"] * w[:, None, :]).sum(0).sum(1)
            plan, t = plan_layer_from_stats(prof[L]["share"], P["share"], sim_usage[L], ti, coverage, near_corr,
                                            energy=energy, loud_factor=loud_factor)
            for name, bits in plan.items():
                conds.setdefault(name, {})[str(L)] = bits
            info[str(L)] = {"important": t["important"], "demoted": t["demoted"], "loud": t["loud"]}
        mem = {n: float(np.mean([mem_fraction(b) for b in per.values()])) for n, per in conds.items()}
        plans[target] = {"model": model, "target": target, "conditions": conds, "memory_vs_16bit_experts": mem,
                         "layers": info, "coverage": coverage, "near_corr": near_corr, "loud_factor": loud_factor}
    return plans


def evaluate_conditions(base, work, base_ads, work_ads, conds, eb, set_names):
    """KL and NLL per item for the original and every condition; stops on a failed check."""
    out, summary = {}, {}
    q = question_metrics(base, work, iter(eb))
    if np.abs(q["kl"]).max() > 1e-6:
        raise SystemExit("FAILED: untouched copy differs from the original")
    for k in ("axis", "sid", "nll_base", "ntok"):
        out[k] = q[k]

    def ppl(nll):
        return {s: math.exp(nll[out["axis"] == i].sum() / out["ntok"][out["axis"] == i].sum())
                for i, s in enumerate(set_names) if (out["axis"] == i).any()}
    summary["original"] = {"ppl": ppl(out["nll_base"])}
    print("original: " + ", ".join(f"{s} {v:.3f}" for s, v in summary["original"]["ppl"].items())
          + "; copy check passed", flush=True)
    for key, per in conds.items():
        restore(work_ads, base_ads)
        pruned = {int(L): [u for u, b in enumerate(bits) if b == 0] for L, bits in per.items()}
        for L, bits in per.items():
            for u, b in enumerate(bits):
                if 0 < b < 16:
                    quantize_expert_(work_ads[int(L)], u, b)
        with prune_experts(work_ads, pruned) as states:
            qm = question_metrics(base, work, iter(eb))
        if any(st["calls"] == 0 for st in states):
            raise SystemExit(f"FAILED: a pruning hook never ran in {key}")
        if not np.array_equal(qm["sid"], out["sid"]):
            raise SystemExit("item order changed between passes")
        out[f"{key}/kl"], out[f"{key}/nll"] = qm["kl"], qm["nll_comp"]
        summary[key] = {"ppl": ppl(qm["nll_comp"]), "mean_kl": float(qm["kl"].mean())}
        print(f"{key}: " + ", ".join(f"{s} {v:.3f}" for s, v in summary[key]["ppl"].items())
              + f"; mean KL {qm['kl'].mean():.4f}", flush=True)
    restore(work_ads, base_ads)
    return out, summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="allenai/OLMoE-1B-7B-0924")
    p.add_argument("--calib-n", type=int, default=256)
    p.add_argument("--eval-n", type=int, default=500)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--coverage", type=float, default=0.8)
    p.add_argument("--near-corr", type=float, default=0.9)
    p.add_argument("--loud-factor", type=float, default=10.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results"))
    a = p.parse_args()

    calib, calib_manifest = calibration_texts(a.calib_n, seed=0)
    evals, eval_manifest = eval_texts(a.eval_n, seed=1)
    run = new_run_dir(Path(a.out), "domainprec")
    write_manifest(run, vars(a))
    (run / "data_manifest.json").write_text(json.dumps({"calibration": calib_manifest, "evaluation": eval_manifest}))

    base, tok = load_model(a.model, a.device)
    ads = make_adapters(base)
    layers = [i for i, ad in enumerate(ads) if ad.kind != "dense"]
    sim_paths = {L: sweep_profile(L) for L in layers}
    for L, f in sim_paths.items():
        if not Path(f).exists():
            raise SystemExit(f"missing similarity profile {f} (run from the VM copy of the repo)")

    # 1. calibration
    cb = lambda: text_batches([calib[d] for d in CALIB_DOMAINS], tok, a.batch_size, a.max_len, a.device)  # noqa: E731
    prof = extract_profiles(base, ads, layers, cb(), len(CALIB_DOMAINS))
    sub = extract_substitution(base, ads, layers, cb(), len(CALIB_DOMAINS))
    np.savez_compressed(run / "calibration.npz", **{f"L{L}/{k}": prof[L][k] for L in layers
                                                     for k in ("tokens", "share", "usage")},
                        **{f"L{L}/drop_sq": sub[L]["drop_sq"] for L in layers})
    print("calibration done; local checks", {L: f"{float(sub[L]['check']):.1e}" for L in layers}, flush=True)

    # 2. plans (written before any evaluation)
    sim_usage = {}
    for L, f in sim_paths.items():
        sim = dict(np.load(f, allow_pickle=False))
        sim.pop("kind", None)
        sim_usage[L] = pool_halves(sim)["usage"]
    plans = make_plans(prof, sub, sim_usage, layers, a.model, a.coverage, a.near_corr, a.loud_factor)
    for target, pl in plans.items():
        (run / f"plan_{target}.json").write_text(json.dumps(pl, indent=1))
        print(f"plan {target}: " + ", ".join(f"{n} {m:.1%}" for n, m in pl["memory_vs_16bit_experts"].items()),
              flush=True)

    # 3. evaluation
    work, _ = load_model(a.model, a.device)
    work_ads = make_adapters(work)
    wiki = wikitext_chunks(tok, 512, 128)
    text_sets = [evals[s] for s in EVAL_SETS if s != "wikitext"]
    n_text = sum(len(t) for t in text_sets)
    eb = list(text_batches(text_sets, tok, a.batch_size, a.max_len, a.device)) + \
        list(chunk_batches(wiki, EVAL_SETS.index("wikitext"), 4, a.device, first_sid=n_text))

    conds = {}
    for target in TARGETS:
        for name, per in plans[target]["conditions"].items():
            conds[name if name.startswith("uniform") else f"{target}/{name}"] = per
    out, summary = evaluate_conditions(base, work, ads, work_ads, conds, eb, EVAL_SETS)

    np.savez_compressed(run / "domainprec.npz", **out)
    (run / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"ALL OK. Saved to {run}")


if __name__ == "__main__":
    main()
