"""Check a real model before any long run (GPU server, a few minutes).

For the chosen layers, on real text:
  1. our router rule picks the same experts with the same weights as the model's router;
  2. routed units (+ shared expert) add up to the layer's real MoE output;
  3. removing an expert changes the model output and the removal hook really runs;
  4. removing the shared expert(s) changes the output.
Prints GPU memory and the time of one forward pass, to estimate the cost of the real runs.
Exits non-zero if any check fails.

Example:
  python scripts/smoke_model.py --model Qwen/Qwen1.5-MoE-A2.7B --layers 0 12 23
  python scripts/smoke_model.py --model Qwen/Qwen3-30B-A3B-FP8 --layers 0 24 47
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capfactors.adapters import capture_mlp_inputs, make_adapters  # noqa: E402
from capfactors.runio import load_model  # noqa: E402

CUDA = torch.cuda.is_available()


def gib(f):
    return f"{f() / 2**30:.1f} GiB" if CUDA else "n/a"


TEXT = ("The mitochondria is the powerhouse of the cell. In 1789 the French Revolution began. "
        "Let x be a real number such that x^2 = 4; then x = 2 or x = -2. The court held that the "
        "contract was void. def add(a, b): return a + b")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--layers", type=int, nargs="+", required=True)
    p.add_argument("--quant", choices=["none", "fp8"], default="none")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    t0 = time.time()
    model, tok = load_model(a.model, a.device, a.dtype, quant=a.quant)
    print(f"loaded in {time.time() - t0:.0f}s; GPU memory {gib(torch.cuda.memory_allocated)}")
    ads = make_adapters(model)
    print(f"{len(ads)} layers; kinds: {sorted({x.kind for x in ads})}")
    enc = tok([TEXT] * 4, return_tensors="pt").to(a.device)

    failures = []
    for li in a.layers:
        ad = ads[li]
        if ad.kind == "dense":
            print(f"layer {li}: dense MLP, skipped")
            continue
        got = {}
        with capture_mlp_inputs(ads, [li], lambda _l, x: got.setdefault("x", x.detach())):
            with torch.no_grad():
                t1 = time.time()
                base = model(**enc).logits.float()
                if CUDA:
                    torch.cuda.synchronize()
                dt = time.time() - t1
        x = got["x"].reshape(-1, got["x"].shape[-1])
        with torch.no_grad():
            out = ad.mlp(x[None])
            out = (out[0] if isinstance(out, tuple) else out)[0].float()
            _, top_i, top_w = ad.routing(x)
            ro = dict(zip(ad.router_spec.order, ad._router()(x)))
            same = torch.equal(ro["i"].sort(-1).values, top_i.sort(-1).values)
            rec = torch.zeros_like(out)
            for j in range(top_i.shape[1]):
                for u in top_i[:, j].unique().tolist():
                    rows = (top_i[:, j] == u).nonzero(as_tuple=True)[0]
                    rec[rows] += top_w[rows, j, None] * ad.unit_forward(u, x[rows]).float()
            if ad.has_shared:
                rec += ad.shared_forward(x).float()
            rel = float((rec - out).norm() / out.norm())
            u0 = int(top_i[0, 0])
            with ad.ablate([u0]) as st:
                abl = model(**enc).logits.float()
            moved = float((abl - base).abs().max())
            line = (f"layer {li}: experts={ad.n_units} top_k={ad.top_k} shared={ad.has_shared} | "
                    f"same choice as router: {same} | reconstruction rel. error {rel:.1e} | "
                    f"remove expert {u0}: hook calls {st['calls']}, max logit change {moved:.3f}")
            dts = sorted({str(q.dtype).replace("torch.", "") for q in ad.mlp.parameters()})
            line += f" | weight dtypes {','.join(dts)}"
            ok = same and rel < 2e-2 and st["calls"] > 0 and moved > 0
            if a.quant == "fp8":
                ok = ok and any("float8" in d for d in dts)   # the experts really are FP8
            if ad.has_shared:
                with ad.ablate_shared() as ss:
                    sh = model(**enc).logits.float()
                smoved = float((sh - base).abs().max())
                line += f" | remove shared: hook calls {ss['calls']}, max logit change {smoved:.3f}"
                ok = ok and ss["calls"] > 0 and smoved > 0
        print(line + f" | forward {dt * 1000:.0f} ms | {'OK' if ok else 'FAIL'}")
        if not ok:
            failures.append(li)
    print(f"peak GPU memory {gib(torch.cuda.max_memory_allocated)}")
    if failures:
        raise SystemExit(f"FAILED layers: {failures}")
    print("ALL OK")


if __name__ == "__main__":
    main()
