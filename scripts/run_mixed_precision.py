"""Mixed-precision experts against pruning and uniform quantisation (PREREG_MIXED_PRECISION.md, GPU).

Loads the model twice: an untouched original and a working copy. For every condition in the plans
(allocations/*.json), the working copy's expert weights are restored from the original, then quantised
(simulated, per expert) or pruned (router re-chooses), and evaluated on the fingerprint questions
(probe seed 6, the OLMoE sweep's exclusions):
  per question: mean KL(original || compressed) over its tokens, and whether the answer letter is right.
Sanity checks run first and stop the run if they fail: the restored copy matches the original exactly,
and every pruning hook fires.

Example:
  python scripts/run_mixed_precision.py --plans allocations/olmoe_math.json allocations/olmoe_law.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capfactors.adapters import make_adapters  # noqa: E402
from capfactors.evaluate import answer_correct, question_kl  # noqa: E402
from capfactors.probes import batches, build_probe_set, load_exclusions  # noqa: E402
from capfactors.quantize import expert_weights, prune_experts, quantize_expert_  # noqa: E402
from capfactors.runio import load_model, new_run_dir, write_manifest  # noqa: E402

EXCLUDE = ["results/20261121T141434_profiles/probe_manifest.json",
           "results/20261123T154907_ablation_L8/probe_manifest.json"]


@torch.no_grad()
def restore(work_ads, base_ads):
    for wa, ba in zip(work_ads, base_ads):
        if wa.kind == "dense":
            continue
        for u in range(wa.n_units):
            for w, b in zip(expert_weights(wa, u), expert_weights(ba, u)):
                w.data.copy_(b.data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plans", nargs="+", required=True)
    p.add_argument("--n-per-axis", type=int, default=64)
    p.add_argument("--probe-seed", type=int, default=6)
    p.add_argument("--exclude-manifest", nargs="*", default=EXCLUDE)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results"))
    a = p.parse_args()

    plans = [json.loads(Path(f).read_text()) for f in a.plans]
    models = {pl["model"] for pl in plans}
    if len(models) != 1:
        raise SystemExit(f"all plans must be for one model, got {models}")
    exclude = load_exclusions(a.exclude_manifest)
    probes = build_probe_set(a.n_per_axis, a.probe_seed, exclude=exclude)
    used = {(it.source["dataset"], it.source["config"], it.source["split"], it.source["row"]) for it in probes.items}
    if used & exclude:
        raise SystemExit("probe items overlap the excluded manifests")

    run = new_run_dir(Path(a.out), "mixedprec")
    write_manifest(run, vars(a), {"plans": {f: pl["target"] for f, pl in zip(a.plans, plans)}})
    probes.save_manifest(run / "probe_manifest.json")
    for f in a.plans:
        (run / Path(f).name).write_text(Path(f).read_text())
    model_id = models.pop()
    base, tok = load_model(model_id, a.device)
    work, _ = load_model(model_id, a.device)
    base_ads, work_ads = make_adapters(base), make_adapters(work)
    bt = list(batches(probes, tok, a.batch_size, a.max_len, a.device))
    texts = [it.text for it in probes.items]

    # conditions: name -> ("bits" | "prune", {layer: [per-expert bits]}); uniform ones only once
    conds = {}
    for pl in plans:
        for name, per in pl["conditions"].items():
            key = name if name.startswith("uniform") else f"{pl['target']}/{name}"
            conds[key] = per

    out = {}
    axes, sids, kl0 = question_kl(base, work, iter(bt))
    if np.abs(kl0).max() > 1e-6:
        raise SystemExit(f"FAILED: untouched copy differs from the original (max KL {np.abs(kl0).max():.2e})")
    out["axis"], out["sid"] = axes, sids
    out["original/correct"] = answer_correct(base, tok, texts, a.batch_size, a.device, a.max_len)
    print(f"original: accuracy {out['original/correct'].mean():.3f}; copy check passed", flush=True)

    for key, per in conds.items():
        restore(work_ads, base_ads)
        pruned = {int(L): [u for u, b in enumerate(bits) if b == 0] for L, bits in per.items()}
        for L, bits in per.items():
            for u, b in enumerate(bits):
                if 0 < b < 16:
                    quantize_expert_(work_ads[int(L)], u, b)
        with prune_experts(work_ads, pruned) as states:
            _, s2, kl = question_kl(base, work, iter(bt))
            ok = answer_correct(work, tok, texts, a.batch_size, a.device, a.max_len)
        if any(st["calls"] == 0 for st in states):
            raise SystemExit(f"FAILED: a pruning hook never ran in {key}")
        if not np.array_equal(s2, sids):
            raise SystemExit("question order changed between passes")
        out[f"{key}/kl"], out[f"{key}/correct"] = kl, ok
        print(f"{key}: mean KL {kl.mean():.4f}, accuracy {ok.mean():.3f}", flush=True)
    restore(work_ads, base_ads)

    np.savez_compressed(run / "mixedprec.npz", **out)
    print(f"ALL OK. Saved to {run}")


if __name__ == "__main__":
    main()
