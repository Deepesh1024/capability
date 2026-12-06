"""Per-axis merge damage: which capability categories does merging two experts hurt?

Merge operator = the one behind the the earlier experiment repository Oracle KL (exp1 run_oracle_pair):
in ONE layer, both expert slots i and j are overwritten with 0.5 * (W_i + W_j)
(computed in the model dtype); the router is left unchanged. Weights are
restored exactly afterwards.

For each pair and probe axis we record
  kl  [P, A]  mean KL(P_base || P_merged) over next-token positions of that axis
  dce [P, A]  mean change in next-token cross-entropy
MoE only: merging dense neuron groups is not defined here.
"""

from __future__ import annotations

import contextlib

import numpy as np
import torch
import torch.nn.functional as F

from .adapters import LayerAdapter


@contextlib.contextmanager
def merge_pair(adapter: LayerAdapter, i: int, j: int):
    """Temporarily replace experts i and j with their uniform parameter average."""
    if i == j:
        raise ValueError("Cannot merge an expert with itself.")
    if adapter.kind == "moe_fused":
        params = [adapter.mlp.experts.gate_up_proj, adapter.mlp.experts.down_proj]
        saved = [(P, P.data[i].clone(), P.data[j].clone()) for P in params]
        with torch.no_grad():
            for P, wi, wj in saved:
                avg = 0.5 * (wi + wj)
                P.data[i].copy_(avg)
                P.data[j].copy_(avg)
        try:
            yield
        finally:
            with torch.no_grad():
                for P, wi, wj in saved:
                    P.data[i].copy_(wi)
                    P.data[j].copy_(wj)
    elif adapter.kind == "moe_list":
        ei, ej = adapter.mlp.experts[i], adapter.mlp.experts[j]
        saved = [(pi, pj, pi.data.clone(), pj.data.clone()) for pi, pj in zip(ei.parameters(), ej.parameters())]
        with torch.no_grad():
            for pi, pj, wi, wj in saved:
                avg = 0.5 * (wi + wj)
                pi.data.copy_(avg)
                pj.data.copy_(avg)
        try:
            yield
        finally:
            with torch.no_grad():
                for pi, pj, wi, wj in saved:
                    pi.data.copy_(wi)
                    pj.data.copy_(wj)
    else:
        raise NotImplementedError("Merge damage is defined for MoE layers only.")


@contextlib.contextmanager
def output_merge_pair(adapter: LayerAdapter, i: int, j: int):
    """Functional merge: experts i and j both return 0.5 * (E_i(x) + E_j(x)); weights and router unchanged.

    This is the merge a perfect, function-preserving operator would produce. Comparing its damage
    with weight averaging separates "is capability similarity informative?" from "does weight
    averaging preserve function?".
    """
    if i == j:
        raise ValueError("Cannot merge an expert with itself.")
    if adapter.kind == "moe_list":
        ei, ej = adapter.mlp.experts[i], adapter.mlp.experts[j]
        state = {"busy": False}

        def make_hook(other):
            def hook(_mod, args, out):
                if state["busy"]:
                    return None
                state["busy"] = True
                try:
                    return 0.5 * (out + other(*args))
                finally:
                    state["busy"] = False
            return hook

        handles = [ei.register_forward_hook(make_hook(ej)), ej.register_forward_hook(make_hook(ei))]
    elif adapter.kind == "moe_fused":
        busy = {"on": False}  # unit_forward calls the experts module itself: do not re-enter

        def hook(_mod, args, kwargs, out):
            if busy["on"]:
                return None
            names = ("hidden_states", "top_k_index", "top_k_weights")
            vals = list(args) + [kwargs[n] for n in names[len(args):]]
            h, top_i, top_w = vals[:3]
            out = out.clone()
            for a, b in ((i, j), (j, i)):
                hit = top_i == a                              # [N, k]
                tok = hit.any(-1).nonzero(as_tuple=True)[0]
                if tok.numel() == 0:
                    continue
                w = (top_w * hit).sum(-1)[tok]                # gate weight of expert a on those tokens
                x = h[tok]
                busy["on"] = True
                try:
                    corr = 0.5 * (adapter.unit_forward(b, x).float() - adapter.unit_forward(a, x).float())
                finally:
                    busy["on"] = False
                out.index_add_(0, tok, (w[:, None].float() * corr).to(out.dtype))
            return out

        handles = [adapter.mlp.experts.register_forward_hook(hook, with_kwargs=True)]
    else:
        raise NotImplementedError("Merge damage is defined for MoE layers only.")
    try:
        yield
    finally:
        for hd in handles:
            hd.remove()


OPERATORS = {"weight": merge_pair, "output": output_merge_pair}


def sample_pairs(n_units: int, n_pairs: int, seed: int) -> np.ndarray:
    """Uniform random pairs (i < j) without replacement; n_pairs <= 0 means all pairs."""
    iu = np.stack(np.triu_indices(n_units, 1), axis=1)
    if n_pairs <= 0 or n_pairs >= len(iu):
        return iu
    rng = np.random.default_rng(seed)
    return iu[np.sort(rng.choice(len(iu), size=n_pairs, replace=False))]


@torch.no_grad()
def merge_damage(model, adapter: LayerAdapter, batch_iter, n_axes: int, pairs: np.ndarray,
                 operator: str = "weight") -> dict:
    """Per-axis damage of merging each pair (one pair at a time) with the given operator."""
    op = OPERATORS[operator]
    P = len(pairs)
    kl = np.zeros((P, n_axes))
    dce = np.zeros((P, n_axes))
    count = np.zeros(n_axes)
    model.eval()
    for a, _sids, ids, mask in batch_iter:
        m = mask[:, 1:].bool() & mask[:, :-1].bool()
        labels = ids[:, 1:][m]
        base_lp = F.log_softmax(model(input_ids=ids, attention_mask=mask).logits[:, :-1][m].float(), -1)
        base_ce = -base_lp.gather(1, labels[:, None]).squeeze(1)
        p_base = base_lp.exp()
        count[a] += labels.numel()
        for k, (i, j) in enumerate(pairs):
            with op(adapter, int(i), int(j)):
                lp = F.log_softmax(model(input_ids=ids, attention_mask=mask).logits[:, :-1][m].float(), -1)
            kl[k, a] += float((p_base * (base_lp - lp)).sum())
            dce[k, a] += float((-lp.gather(1, labels[:, None]).squeeze(1) - base_ce).sum())
    if (count == 0).any():
        raise ValueError(f"Some axes have no tokens: {count}")
    return {"pairs": np.asarray(pairs), "kl": kl / count, "dce": dce / count, "tokens": count,
            "operator": np.array(operator)}
