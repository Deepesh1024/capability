"""Per-expert mixed precision (PREREG_MIXED_PRECISION.md).

Simulated ("fake") quantisation: each expert weight matrix is rounded to b bits with asymmetric
round-to-nearest per group of `GROUP` input weights and written back in the model's dtype. This gives
the accuracy of a b-bit expert; the memory is accounted for separately (`expert_bits`).

Tiers for a target domain, from a profile run (router statistics on the profile questions):
  importance  router selection rate on the target domain (`share`: fraction of the domain's tokens whose
              top-k contains the expert)
  important   the smallest set of experts that receives `coverage` of the domain's selections -> 16 bit
  near pair   two important experts whose category profiles (router usage across all categories) correlate
              >= `near_corr` and whose order on the target flips between the two question halves: the
              router cannot rank them reliably. The lower-ranked one -> 8 bit (each expert at most once)
  the rest    -> 4 bit
"""

from __future__ import annotations

import contextlib

import numpy as np
import torch

from .adapters import LayerAdapter

GROUP = 128
SCALE_BITS = 32  # one fp16 scale + one fp16 zero point per group


@torch.no_grad()
def fake_quant_(w: torch.Tensor, bits: int, group: int = GROUP) -> torch.Tensor:
    """Round w in place to `bits` bits, asymmetric, per group of `group` along the last dimension."""
    if bits >= 16:
        return w
    shape = w.shape
    if shape[-1] % group:
        raise ValueError(f"last dimension {shape[-1]} is not a multiple of the group size {group}")
    x = w.reshape(-1, group).float()
    lo, hi = x.min(1, keepdim=True).values, x.max(1, keepdim=True).values
    qmax = 2 ** bits - 1
    scale = ((hi - lo) / qmax).clamp_min(1e-12)
    zero = torch.round(-lo / scale)
    q = torch.clamp(torch.round(x / scale) + zero, 0, qmax)
    w.copy_(((q - zero) * scale).reshape(shape).to(w.dtype))
    return w


def expert_weights(ad: LayerAdapter, u: int) -> list[torch.Tensor]:
    """The weight tensors of routed expert u (views into the live model)."""
    if ad.kind == "moe_fused":
        ex = ad.mlp.experts
        return [ex.gate_up_proj[u], ex.down_proj[u]]
    if ad.kind == "moe_list":
        ex = ad.mlp.experts[u]
        mods = [getattr(ex, n) for n in ("gate_proj", "up_proj", "down_proj", "w1", "w2", "w3") if hasattr(ex, n)]
        return [m.weight for m in mods]
    raise ValueError("dense layers have no experts")


def quantize_expert_(ad: LayerAdapter, u: int, bits: int, group: int = GROUP) -> None:
    for w in expert_weights(ad, u):
        fake_quant_(w.data, bits, group)


def expert_numel(ad: LayerAdapter, u: int) -> int:
    return sum(w.numel() for w in expert_weights(ad, u))


def expert_bits(bits: int, numel: int, group: int = GROUP) -> float:
    """Storage in bits for one expert: weights plus per-group scale and zero point; 0 bits = pruned."""
    if bits == 0:
        return 0.0
    if bits >= 16:
        return 16.0 * numel
    return bits * numel + SCALE_BITS * numel / group


@contextlib.contextmanager
def prune_experts(adapters: list[LayerAdapter], pruned: dict[int, list[int]]):
    """Remove experts in several layers at once; the router re-chooses among the rest."""
    with contextlib.ExitStack() as stack:
        states = [stack.enter_context(adapters[li].ablate(units)) for li, units in pruned.items() if units]
        yield states


def tiers(share_halves: np.ndarray, share: np.ndarray, usage: np.ndarray, target: int, coverage: float = 0.8,
          near_corr: float = 0.9) -> dict:
    """Bit-width per expert for one layer.

    share_halves [2, E, A]: router selection rate per question half; share [E, A] and usage [E, A]: the
    same pooled over both halves (token-weighted). Returns {"bits": [E] (16 / 8 / 4), "important",
    "demoted", "rank": [E] (0 = most selected)}.
    """
    s = share[:, target]
    order = np.argsort(-s, kind="stable")
    cum = np.cumsum(s[order]) / max(s.sum(), 1e-30)
    k = int(np.searchsorted(cum, coverage) + 1)
    important = [int(e) for e in order[:k]]
    prof = usage / np.maximum(usage.sum(1, keepdims=True), 1e-30)
    C = np.corrcoef(prof)
    s0, s1 = share_halves[0][:, target], share_halves[1][:, target]
    pairs = []
    for x, i in enumerate(important):
        for j in important[x + 1:]:
            if C[i, j] >= near_corr and np.sign(s0[i] - s0[j]) != np.sign(s1[i] - s1[j]):
                pairs.append((C[i, j], i, j))
    demoted: set[int] = set()
    for _, i, j in sorted(pairs, reverse=True):
        if i in demoted or j in demoted:
            continue
        demoted.add(i if s[i] < s[j] else j)
    bits = np.full(len(s), 4, dtype=int)
    bits[important] = 16
    bits[sorted(demoted)] = 8
    rank = np.empty(len(s), dtype=int)
    rank[order] = np.arange(len(s))
    return {"bits": bits.tolist(), "important": important, "demoted": sorted(demoted), "rank": rank.tolist()}


def mem_fraction(bits) -> float:
    """Expert memory relative to 16 bit, for experts of equal size."""
    return float(np.mean([expert_bits(b, 1.0) for b in bits]) / 16.0)


def loud_experts(energy: np.ndarray, factor: float = 10.0) -> list[int]:
    """Experts whose routed output energy is at least `factor` times the layer's median."""
    return [int(e) for e in np.nonzero(energy >= factor * np.median(energy))[0]]


def plan_layer_from_stats(share_halves, share, usage_sim, target, coverage=0.8, near_corr=0.9,
                          energy=None, loud_factor=10.0, seeds=(0, 1, 2)) -> tuple[dict, dict]:
    """Bits per expert for every condition in one layer (16 / 8 / 4, 0 = pruned).

    share_halves [2, E, A] / share [E, A]: router selection rate on the calibration domains;
    usage_sim [E, A']: router usage across categories, for the near-pair similarity;
    energy [E]: routed output energy (if given, adds the `*_loud` conditions: loud experts kept at 16 bit).
    """
    t = tiers(share_halves, share, usage_sim, target, coverage, near_corr)
    bits = np.array(t["bits"])
    E = len(bits)
    out = {"tiered": bits.tolist(), "two_tier": np.where(bits == 8, 16, bits).tolist(),
           "uniform8": [8] * E, "uniform4": [4] * E}
    for k in seeds:
        out[f"random_s{k}"] = np.random.default_rng(1000 + k).permutation(bits).tolist()
    m = int(round(mem_fraction(bits) * E))
    keep = set(np.argsort(np.array(t["rank"]))[:m].tolist())
    out["prune"] = [16 if e in keep else 0 for e in range(E)]
    if energy is not None:
        loud = loud_experts(np.asarray(energy), loud_factor)
        t["loud"] = loud
        for name in ("tiered", "uniform4"):
            b = np.array(out[name])
            b[loud] = 16
            out[f"{name}_loud"] = b.tolist()
    return out, t
