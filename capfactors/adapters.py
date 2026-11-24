"""Model adapters: a uniform view of "units" (MoE experts or dense neuron groups).

An adapter answers four questions for one decoder layer:
  - how many units does the layer have?
  - what does unit u output for a normalized input x?            (unit_forward)
  - how much routing weight does each unit get for x?            (routing)
  - how do we remove unit(s) from the live model?                (ablate)

Supported layouts:
  - MoE, fused experts (transformers >= 5: an `experts` module holding 3D weights, called as
    experts(x, top_k_index, top_k_weights)). A unit's output is obtained by calling that module
    with the unit as the only choice and weight 1, so the model's own expert code is used
    (biases, clamped activations, FP8 / MXFP4 storage included).
    Routers are re-implemented per family (ROUTERS) so that experts can be removed before
    top-k selection; tests check each rule reproduces the router exactly.
  - Shared experts (Qwen1.5/2/3.5-MoE `shared_expert` with a sigmoid `shared_expert_gate`,
    DeepSeek-V2 `shared_experts`): always-on components, kept apart from the routed units
    (shared_forward / shared_weight / ablate_shared).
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


@dataclass(frozen=True)
class RouterSpec:
    rule: str                 # "softmax_topk" | "deepseek_v2" | "topk_softmax"
    order: str = "lwi"        # output tuple order: l=logits, w=top-k weights, i=top-k indices
    fp32_linear: bool = False  # logits computed from float32 input and weight
    force_norm: bool = False  # always renormalise the top-k weights (Mixtral)


# Router classes whose selection rule is reproduced exactly (see tests). Removing an expert =
# setting its logit to -inf before the rule, i.e. deleting its router row.
ROUTERS = {
    "OlmoeTopKRouter": RouterSpec("softmax_topk"),
    "Qwen2MoeTopKRouter": RouterSpec("softmax_topk"),
    "Qwen3MoeTopKRouter": RouterSpec("softmax_topk"),
    "Qwen3_5MoeTopKRouter": RouterSpec("softmax_topk", force_norm=True),
    "MixtralTopKRouter": RouterSpec("softmax_topk", force_norm=True),
    "DeepseekV2TopkRouter": RouterSpec("deepseek_v2", fp32_linear=True),
    "GptOssTopKRouter": RouterSpec("topk_softmax"),
    "GraniteMoeTopKRouter": RouterSpec("topk_softmax", order="iwl"),
}


@dataclass
class LayerAdapter:
    layer_idx: int
    mlp: nn.Module
    kind: str  # "moe_fused" | "moe_list" | "dense"
    n_units: int
    n_groups: int | None = None  # dense only
    shared: nn.Module | None = None       # always-on shared expert(s), MoE only
    shared_gate: nn.Module | None = None  # sigmoid gate of the shared expert (Qwen-MoE), or None

    @property
    def has_shared(self) -> bool:
        return self.shared is not None

    # ------------------------------------------------------------------ units
    @torch.no_grad()
    def unit_forward(self, u: int, x: torch.Tensor) -> torch.Tensor:
        """Output of unit u for normalized input x [N, H]. Returns [N, H] (input dtype)."""
        if self.kind == "moe_fused":
            idx = torch.full((x.shape[0], 1), u, dtype=torch.long, device=x.device)
            w = torch.ones((x.shape[0], 1), dtype=x.dtype, device=x.device)
            return self.mlp.experts(x, idx, w).to(x.dtype)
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
        if self.router_spec is not None and self.router_spec.force_norm:
            return True
        return bool(getattr(r, "norm_topk_prob", getattr(self.mlp, "norm_topk_prob", False)))

    @property
    def router_spec(self) -> RouterSpec | None:
        if self.kind == "dense":
            return None
        r = self._router()
        spec = ROUTERS.get(type(r).__name__)
        if spec is None and type(r) is not nn.Linear:
            raise NotImplementedError(
                f"Router {type(r).__name__} is not supported: add its selection rule to ROUTERS and a test.")
        return spec  # None = plain nn.Linear router (the MoE block applies softmax / top-k itself)

    def _logits(self, h: torch.Tensor) -> torch.Tensor:
        r = self._router()
        spec = self.router_spec
        if spec is not None and spec.fp32_linear:
            b = getattr(r, "bias", None)
            return F.linear(h.float(), r.weight.float(), None if b is None else b.float())
        return F.linear(h, r.weight, getattr(r, "bias", None))

    def _select(self, logits: torch.Tensor):
        """Apply the router's own top-k rule to (possibly masked) logits -> (top_w, top_i)."""
        spec = self.router_spec
        rule = "softmax_topk" if spec is None else spec.rule
        k = self.top_k
        if rule == "softmax_topk":
            probs = torch.softmax(logits, dtype=torch.float, dim=-1)
            top_w, top_i = torch.topk(probs, k, dim=-1)
            if self.norm_topk_prob:
                top_w = top_w / top_w.sum(dim=-1, keepdim=True)
            return top_w, top_i
        if rule == "deepseek_v2":
            r = self._router()
            scores = logits.float().softmax(dim=-1)
            if r.topk_method == "group_limited_greedy":
                E = scores.shape[-1]
                g = scores.view(-1, r.num_group, E // r.num_group).max(dim=-1).values
                gi = torch.topk(g, k=r.topk_group, dim=-1, sorted=False)[1]
                gm = torch.zeros_like(g).scatter_(1, gi, 1)
                sm = gm.unsqueeze(-1).expand(-1, r.num_group, E // r.num_group).reshape(-1, E)
                scores = scores.masked_fill(~sm.bool(), 0.0)
            elif r.topk_method != "greedy":
                raise NotImplementedError(f"DeepSeek topk_method {r.topk_method}")
            top_w, top_i = torch.topk(scores, k=k, dim=-1, sorted=False)
            return top_w * r.routed_scaling_factor, top_i
        if rule == "topk_softmax":
            top_v, top_i = torch.topk(logits, k, dim=-1)
            return torch.softmax(top_v, dim=-1), top_i
        raise ValueError(rule)

    @torch.no_grad()
    def routing(self, x: torch.Tensor):
        """For normalized input x [N, H] return (probs [N, E] float32, topk_idx [N, k], topk_w [N, k]).

        probs = softmax over all routed experts (the usage measure); the top-k choice and weights
        follow the model's own router rule. Dense layers: (None, None, None).
        """
        if self.kind == "dense":
            return None, None, None
        logits = self._logits(x)
        probs = torch.softmax(logits.float(), dim=-1)
        top_w, top_i = self._select(logits)
        return probs, top_i, top_w.float()

    # ---------------------------------------------------------- shared experts
    @torch.no_grad()
    def shared_weight(self, x: torch.Tensor) -> torch.Tensor:
        """Per-token weight of the shared expert(s) [N] float32: sigmoid gate, or 1 if ungated."""
        if self.shared_gate is None:
            return torch.ones(x.shape[0], dtype=torch.float32, device=x.device)
        return torch.sigmoid(self.shared_gate(x).float()).squeeze(-1)

    @torch.no_grad()
    def shared_forward(self, x: torch.Tensor, gated: bool = True) -> torch.Tensor:
        """Output of the shared expert(s) for x [N, H]; gated=True includes the gate, as in the model."""
        out = self.shared(x)
        if gated and self.shared_gate is not None:
            out = torch.sigmoid(self.shared_gate(x)) * out
        return out

    @contextlib.contextmanager
    def ablate_shared(self):
        """Remove the shared expert(s): their contribution to the layer output becomes zero."""
        state = {"calls": 0}

        def hook(_m, _a, out):
            state["calls"] += 1
            return torch.zeros_like(out)

        handle = self.shared.register_forward_hook(hook)
        try:
            yield state
        finally:
            handle.remove()

    # --------------------------------------------------------------- ablation
    @contextlib.contextmanager
    def ablate(self, units: list[int]):
        """Remove `units` from the live model for the duration of the context.

        MoE: the router can no longer select the units; the remaining top-k are
        re-chosen and (if the model normalizes) re-normalized, as if the experts
        had been deleted. Dense: the neuron group's activations are zeroed.
        """
        units = list(units)
        state = {"calls": 0}  # how often the removal hook ran (0 = the model bypassed it)
        if self.kind == "dense":
            slices = [self._group_slice(u) for u in units]

            def pre_hook(_mod, args):
                state["calls"] += 1
                h = args[0].clone()
                for sl in slices:
                    h[..., sl] = 0
                return (h,) + tuple(args[1:])

            handle = self.mlp.down_proj.register_forward_pre_hook(pre_hook)
        else:
            router = self._router()
            adapter = self

            def hook(mod, args, output):
                state["calls"] += 1
                if isinstance(output, torch.Tensor):  # plain Linear router: mask logits
                    out = output.clone()
                    out[..., units] = float("-inf")
                    return out
                spec = adapter.router_spec
                if isinstance(output, tuple) and len(output) == 3 and spec is not None:
                    got = dict(zip(spec.order, output))
                    h = args[0].reshape(-1, router.weight.shape[1])
                    logits = adapter._logits(h)
                    logits[:, units] = float("-inf")
                    top_w, top_i = adapter._select(logits)
                    new = {"l": logits.to(got["l"].dtype), "w": top_w.to(got["w"].dtype),
                           "i": top_i.to(got["i"].dtype)}
                    return tuple(new[c] for c in spec.order)
                raise TypeError(f"Unsupported router output {type(output)}; extend LayerAdapter.ablate.")

            handle = router.register_forward_hook(hook)
        try:
            yield state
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
        shared = getattr(mlp, "shared_expert", None)
        if shared is None:
            shared = getattr(mlp, "shared_experts", None)
        sgate = getattr(mlp, "shared_expert_gate", None)
        if experts is not None and hasattr(experts, "gate_up_proj"):
            n = int(getattr(experts, "num_experts", experts.gate_up_proj.shape[0]))
            adapters.append(LayerAdapter(i, mlp, "moe_fused", n, shared=shared, shared_gate=sgate))
        elif experts is not None and isinstance(experts, nn.ModuleList):
            adapters.append(LayerAdapter(i, mlp, "moe_list", len(experts), shared=shared, shared_gate=sgate))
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
