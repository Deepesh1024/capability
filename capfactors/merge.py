"""Per-axis merge damage: which capability categories does merging two experts hurt?

Merge operator = the one behind the Experiments-V3 Oracle KL (exp1 run_oracle_pair):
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


def sample_pairs(n_units: int, n_pairs: int, seed: int) -> np.ndarray:
    """Uniform random pairs (i < j) without replacement; n_pairs <= 0 means all pairs."""
    iu = np.stack(np.triu_indices(n_units, 1), axis=1)
    if n_pairs <= 0 or n_pairs >= len(iu):
        return iu
    rng = np.random.default_rng(seed)
    return iu[np.sort(rng.choice(len(iu), size=n_pairs, replace=False))]


@torch.no_grad()
def merge_damage(model, adapter: LayerAdapter, batch_iter, n_axes: int, pairs: np.ndarray) -> dict:
    """Per-axis damage of merging each pair (one pair at a time)."""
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
            with merge_pair(adapter, int(i), int(j)):
                lp = F.log_softmax(model(input_ids=ids, attention_mask=mask).logits[:, :-1][m].float(), -1)
            kl[k, a] += float((p_base * (base_lp - lp)).sum())
            dce[k, a] += float((-lp.gather(1, labels[:, None]).squeeze(1) - base_ce).sum())
    if (count == 0).any():
        raise ValueError(f"Some axes have no tokens: {count}")
    return {"pairs": np.asarray(pairs), "kl": kl / count, "dce": dce / count, "tokens": count}
