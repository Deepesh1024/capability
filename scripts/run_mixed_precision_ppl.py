"""Perplexity for every condition of the mixed-precision run (descriptive; not in PREREG_MIXED_PRECISION.md).

Same plans, quantiser, pruning and questions as scripts/run_mixed_precision.py. Adds:
  WikiText-2 test perplexity with a standard protocol (128 non-overlapping chunks of 512 tokens);
  perplexity on the fingerprint questions, per category (from summed token NLL);
and recomputes mean KL per question, which must match the pre-registered run.
Checks (stop on failure): the untouched copy matches the original (KL and perplexity), every pruning
hook fires.

Example:
  python scripts/run_mixed_precision_ppl.py --plans allocations/olmoe_math.json allocations/olmoe_law.json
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
from capfactors.evaluate import chunk_nll, question_metrics, wikitext_chunks  # noqa: E402
from capfactors.probes import AXIS_NAMES, batches, build_probe_set, load_exclusions  # noqa: E402
from capfactors.quantize import prune_experts, quantize_expert_  # noqa: E402
from capfactors.runio import load_model, new_run_dir, write_manifest  # noqa: E402
from run_mixed_precision import EXCLUDE, restore  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plans", nargs="+", required=True)
    p.add_argument("--n-per-axis", type=int, default=64)
    p.add_argument("--probe-seed", type=int, default=6)
    p.add_argument("--exclude-manifest", nargs="*", default=EXCLUDE)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--wiki-seq-len", type=int, default=512)
    p.add_argument("--wiki-chunks", type=int, default=128)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results"))
    a = p.parse_args()

    plans = [json.loads(Path(f).read_text()) for f in a.plans]
    models = {pl["model"] for pl in plans}
    if len(models) != 1:
        raise SystemExit(f"all plans must be for one model, got {models}")
    exclude = load_exclusions(a.exclude_manifest)
    probes = build_probe_set(a.n_per_axis, a.probe_seed, exclude=exclude)

    run = new_run_dir(Path(a.out), "mixedprec_ppl")
    write_manifest(run, vars(a), {"plans": {f: pl["target"] for f, pl in zip(a.plans, plans)}})
    probes.save_manifest(run / "probe_manifest.json")
    for f in a.plans:
        (run / Path(f).name).write_text(Path(f).read_text())
    model_id = models.pop()
    base, tok = load_model(model_id, a.device)
    work, _ = load_model(model_id, a.device)
    base_ads, work_ads = make_adapters(base), make_adapters(work)
    bt = list(batches(probes, tok, a.batch_size, a.max_len, a.device))
    wiki = wikitext_chunks(tok, a.wiki_seq_len, a.wiki_chunks)
    print(f"WikiText-2: {len(wiki)} chunks of {a.wiki_seq_len} tokens", flush=True)

    conds = {}
    for pl in plans:
        for name, per in pl["conditions"].items():
            conds[name if name.startswith("uniform") else f"{pl['target']}/{name}"] = per

    out, summary = {}, {}
    q = question_metrics(base, work, iter(bt))
    nb, nt = chunk_nll(base, wiki, 4, a.device)
    nw, _ = chunk_nll(work, wiki, 4, a.device)
    if np.abs(q["kl"]).max() > 1e-6 or abs(nb - nw) > 1e-6 * abs(nb):
        raise SystemExit("FAILED: untouched copy differs from the original")
    for k in ("axis", "sid", "nll_base", "ntok"):
        out[k] = q[k]
    summary["original"] = {"wikitext_ppl": math.exp(nb / nt)}
    print(f"original: WikiText-2 perplexity {math.exp(nb / nt):.4f}; copy check passed", flush=True)

    for key, per in conds.items():
        restore(work_ads, base_ads)
        pruned = {int(L): [u for u, b in enumerate(bits) if b == 0] for L, bits in per.items()}
        for L, bits in per.items():
            for u, b in enumerate(bits):
                if 0 < b < 16:
                    quantize_expert_(work_ads[int(L)], u, b)
        with prune_experts(work_ads, pruned) as states:
            qm = question_metrics(base, work, iter(bt))
            nll, n = chunk_nll(work, wiki, 4, a.device)
        if any(st["calls"] == 0 for st in states):
            raise SystemExit(f"FAILED: a pruning hook never ran in {key}")
        if not np.array_equal(qm["sid"], out["sid"]):
            raise SystemExit("question order changed between passes")
        out[f"{key}/kl"], out[f"{key}/nll"] = qm["kl"], qm["nll_comp"]
        summary[key] = {"wikitext_ppl": math.exp(nll / n), "mean_kl": float(qm["kl"].mean())}
        print(f"{key}: WikiText-2 perplexity {math.exp(nll / n):.4f}, mean KL {qm['kl'].mean():.4f}", flush=True)
    restore(work_ads, base_ads)

    # perplexity on the fingerprint questions, per category
    for key in ["original"] + list(conds):
        nll = out["nll_base"] if key == "original" else out[f"{key}/nll"]
        summary[key]["question_ppl"] = {AXIS_NAMES[c]: math.exp(nll[out["axis"] == c].sum() / out["ntok"][out["axis"] == c].sum())
                                        for c in range(len(AXIS_NAMES))}
    np.savez_compressed(run / "mixedprec_ppl.npz", **out)
    (run / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"ALL OK. Saved to {run}")


if __name__ == "__main__":
    main()
