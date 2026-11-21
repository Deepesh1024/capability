"""Model adapters: a uniform view of "units" (MoE experts or dense neuron groups).

An adapter answers four questions for one decoder layer:
  - how many units does the layer have?
  - what does unit u output for a normalized input x?            (unit_forward)
  - how much routing weight does each unit get for x?            (routing)
  - how do we remove unit(s) from the live model?                (ablate)

Supported layouts:
  - MoE, fused experts (transformers >= 5 OLMoE: experts.gate_up_proj [E, 2I, H],
    experts.down_proj [E, H, I]) with a top-k router module returning
    (logits, scores, indices).
  - MoE, nn.ModuleList experts with gate_proj/up_proj/down_proj (or w1/w3/w2),
    and a router that is either such a top-k module or a plain nn.Linear.
  - Dense gated MLP (gate_proj/up_proj/down_proj, e.g. Llama/Qwen/Mistral): the
    intermediate neurons are split into `n_groups` contiguous groups, each group
    treated as one unit. Contiguous grouping is arbitrary (neurons have no
    natural order); it is a fixed, documented choice.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Return the list of decoder layers of a causal LM."""
    for path in ("model.layers", "transformer.h", "gpt_neox.layers", "model.decoder.layers"):
        obj = model
        try:
            for name in path.split("."):
                obj = getattr(obj, name)
        except AttributeError:
            continue
        if isinstance(obj, nn.ModuleList):
            return obj
    raise ValueError("Could not find decoder layers on this model.")


@dataclass
class LayerAdapter:
    layer_idx: int
    mlp: nn.Module
    kind: str  # "moe_fused" | "moe_list" | "dense"
    n_units: int
    n_groups: int | None = None  # dense only

    # ------------------------------------------------------------------ units
    @torch.no_grad()
    def unit_forward(self, u: int, x: torch.Tensor) -> torch.Tensor:
        """Output of unit u for normalized input x [N, H]. Returns [N, H] (input dtype)."""
        if self.kind == "moe_fused":
            ex = self.mlp.experts
            gate, up = F.linear(x, ex.gate_up_proj[u]).chunk(2, dim=-1)
            return F.linear(ex.act_fn(gate) * up, ex.down_proj[u])
        if self.kind == "moe_list":
            ex = self.mlp.experts[u]
            if hasattr(ex, "gate_proj"):
                return ex.down_proj(ex.act_fn(ex.gate_proj(x)) * ex.up_proj(x))
            if hasattr(ex, "w1"):
                act = getattr(ex, "act_fn", F.silu)
                return ex.w2(act(ex.w1(x)) * ex.w3(x))
            return ex(x)
        # dense: neuron group u
        sl = self._group_slice(u)
        m = self.mlp
        g = F.linear(x, m.gate_proj.weight[sl], None if m.gate_proj.bias is None else m.gate_proj.bias[sl])
        v = F.linear(x, m.up_proj.weight[sl], None if m.up_proj.bias is None else m.up_proj.bias[sl])
        return F.linear(m.act_fn(g) * v, m.down_proj.weight[:, sl])  # down bias belongs to no group

    def _group_slice(self, u: int) -> slice:
        inter = self.mlp.down_proj.weight.shape[1]
        size = inter // self.n_groups
        start = u * size
        end = inter if u == self.n_groups - 1 else start + size
        return slice(start, end)

    # ---------------------------------------------------------------- routing
    def _router(self) -> nn.Module:
        r = getattr(self.mlp, "gate", None)
        return r if r is not None else getattr(self.mlp, "router")

    @property
    def top_k(self) -> int | None:
        if self.kind == "dense":
            return None
        r = self._router()
        return int(getattr(r, "top_k", getattr(self.mlp, "top_k", 0)))

    @property
    def norm_topk_prob(self) -> bool:
        r = self._router()
        return bool(getattr(r, "norm_topk_prob", getattr(self.mlp, "norm_topk_prob", False)))

    @torch.no_grad()
    def routing(self, x: torch.Tensor):
        """For normalized input x [N, H] return (probs [N, E] float32, topk_idx [N, k], topk_w [N, k]).

        For dense layers every group is always active with weight 1: returns (None, None, None).
        """
        if self.kind == "dense":
            return None, None, None
        r = self._router()
        logits = F.linear(x, r.weight, getattr(r, "bias", None))
        probs = torch.softmax(logits.float(), dim=-1)
        top_w, top_i = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        return probs, top_i, top_w

    # --------------------------------------------------------------- ablation
    @contextlib.contextmanager
    def ablate(self, units: list[int]):
        """Remove `units` from the live model for the duration of the context.

        MoE: the router can no longer select the units; the remaining top-k are
        re-chosen and (if the model normalizes) re-normalized, as if the experts
        had been deleted. Dense: the neuron group's activations are zeroed.
        """
        units = list(units)
        if self.kind == "dense":
            slices = [self._group_slice(u) for u in units]

            def pre_hook(_mod, args):
                h = args[0].clone()
                for sl in slices:
                    h[..., sl] = 0
                return (h,) + tuple(args[1:])

            handle = self.mlp.down_proj.register_forward_pre_hook(pre_hook)
        else:
            router = self._router()
            adapter = self

            def hook(mod, args, output):
                if isinstance(output, torch.Tensor):  # plain Linear router: mask logits
                    out = output.clone()
                    out[..., units] = float("-inf")
                    return out
                if isinstance(output, tuple) and len(output) == 3:  # (logits, scores, indices)
                    h = args[0].reshape(-1, router.weight.shape[1])
                    logits = F.linear(h, router.weight, getattr(router, "bias", None))
                    logits[:, units] = float("-inf")
                    probs = torch.softmax(logits, dtype=torch.float, dim=-1)
                    top_w, top_i = torch.topk(probs, adapter.top_k, dim=-1)
                    if adapter.norm_topk_prob:
                        top_w = top_w / top_w.sum(dim=-1, keepdim=True)
                    return logits, top_w.to(logits.dtype), top_i
                raise TypeError(f"Unsupported router output type {type(output)}; extend LayerAdapter.ablate.")

            handle = router.register_forward_hook(hook)
        try:
            yield
        finally:
            handle.remove()


def make_adapters(model: nn.Module, dense_groups: int = 64) -> list[LayerAdapter]:
    """Build one adapter per decoder layer."""
    adapters = []
    for i, layer in enumerate(decoder_layers(model)):
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            mlp = getattr(layer, "block_sparse_moe", None)
        if mlp is None:
            raise ValueError(f"Layer {i} has no mlp / block_sparse_moe module.")
        experts = getattr(mlp, "experts", None)
        if experts is not None and hasattr(experts, "gate_up_proj"):
            adapters.append(LayerAdapter(i, mlp, "moe_fused", int(experts.gate_up_proj.shape[0])))
        elif experts is not None and isinstance(experts, nn.ModuleList):
            adapters.append(LayerAdapter(i, mlp, "moe_list", len(experts)))
        elif hasattr(mlp, "gate_proj") and hasattr(mlp, "down_proj"):
            inter = mlp.down_proj.weight.shape[1]
            if inter < dense_groups:
                raise ValueError(f"intermediate size {inter} < dense_groups {dense_groups}")
            adapters.append(LayerAdapter(i, mlp, "dense", dense_groups, n_groups=dense_groups))
        else:
            raise ValueError(f"Unsupported MLP type at layer {i}: {type(mlp)}")
    return adapters


@contextlib.contextmanager
def capture_mlp_inputs(adapters: list[LayerAdapter], layers: list[int], callback):
    """Call callback(layer_idx, x) with the exact tensor each selected `mlp` receives.

    For pre-norm transformers (OLMoE, Llama, Qwen, Mixtral) this is the
    post-attention normalized state - the input the experts really see.
    """
    handles = []
    for li in layers:
        ad = adapters[li]

        def pre_hook(_mod, args, _li=li):
            callback(_li, args[0])

        handles.append(ad.mlp.register_forward_pre_hook(pre_hook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()
