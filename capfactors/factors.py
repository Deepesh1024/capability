"""Factor extraction: output profiles (one pass) and per-axis ablation damage.

Profiles (one forward pass over the probe set, every unit run on every valid token):
  mean_vec   [E, A, H]  mean output vector per axis                     (direction factor)
  mean_norm  [E, A]     mean output norm per axis   (= old CARE C_i, but on the correct input)
  rw_vec     [E, A, H]  router-probability-weighted mean output vector  (MoE only)
  usage      [E, A]     mean router probability per axis                (MoE only)
  share      [E, A]     fraction of tokens whose top-k includes the unit (MoE only)
  shared_mean_vec  [A, H], shared_mean_norm [A]  ungated output of the shared expert(s), if any
  shared_gate      [A]     mean gate weight of the shared expert(s) (1 if ungated)
All are kept separately for two halves of the probe set (even / odd sample id)
so that the reliability of every factor can be measured (split-half).

Ablation (one extra forward per unit per batch):
  kl   [E, A]  mean KL(P_base || P_without_unit) per axis, next-token distributions
  dce  [E, A]  mean change in next-token cross-entropy per axis
  shared_kl / shared_dce [A] (and _halves): the same for removing the shared expert(s), if any
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .adapters import LayerAdapter, capture_mlp_inputs


class _ProfileState:
    def __init__(self, adapters, layers, n_axes):
        self.adapters, self.layers, self.A = adapters, layers, n_axes
        self.acc: dict[int, dict[str, torch.Tensor]] = {}
        self.tokens = torch.zeros(2, n_axes, dtype=torch.float64)
        self.axis = None
        self.valid = None   # [B, T] bool
        self.half = None    # [B] long (0/1)

    def _alloc(self, li, H, device):
        E = self.adapters[li].n_units
        z = lambda *s: torch.zeros(*s, dtype=torch.float32, device=device)
        self.acc[li] = {"vec": z(2, E, self.A, H), "norm": z(2, E, self.A)}
        if self.adapters[li].kind != "dense":
            self.acc[li].update({"rw_vec": z(2, E, self.A, H), "mass": z(2, E, self.A), "share": z(2, E, self.A)})
        if self.adapters[li].has_shared:
            self.acc[li].update({"sh_vec": z(2, self.A, H), "sh_norm": z(2, self.A), "sh_gate": z(2, self.A)})

    @torch.no_grad()
    def __call__(self, li, x):
        ad: LayerAdapter = self.adapters[li]
        if li not in self.acc:
            self._alloc(li, x.shape[-1], x.device)
        acc, a = self.acc[li], self.axis
        xv = x[self.valid]                                        # [N, H]
        hv = self.half[:, None].expand_as(self.valid)[self.valid]  # [N]
        sel = [hv == 0, hv == 1]
        probs, top_i, _ = ad.routing(xv)
        if probs is not None:
            hit = torch.zeros_like(probs).scatter_(1, top_i, 1.0)
            for h in (0, 1):
                acc["mass"][h, :, a] += probs[sel[h]].sum(0)
                acc["share"][h, :, a] += hit[sel[h]].sum(0)
        for u in range(ad.n_units):
            out = ad.unit_forward(u, xv).float()                  # [N, H]
            nrm = out.norm(dim=-1)
            for h in (0, 1):
                acc["vec"][h, u, a] += out[sel[h]].sum(0)
                acc["norm"][h, u, a] += nrm[sel[h]].sum()
                if probs is not None:
                    w = probs[sel[h], u]
                    acc["rw_vec"][h, u, a] += (w[:, None] * out[sel[h]]).sum(0)
        if ad.has_shared:
            out = ad.shared_forward(xv, gated=False).float()
            g = ad.shared_weight(xv)
            nrm = out.norm(dim=-1)
            for h in (0, 1):
                acc["sh_vec"][h, a] += out[sel[h]].sum(0)
                acc["sh_norm"][h, a] += nrm[sel[h]].sum()
                acc["sh_gate"][h, a] += g[sel[h]].sum()


@torch.no_grad()
def extract_profiles(model, adapters, layers, batch_iter, n_axes) -> dict[int, dict[str, np.ndarray]]:
    """Run the probe set once and return per-layer profile arrays (halves kept, axis-means taken)."""
    st = _ProfileState(adapters, layers, n_axes)
    model.eval()
    with capture_mlp_inputs(adapters, layers, st):
        for a, sids, ids, mask in batch_iter:
            st.axis = a
            st.valid = mask.bool()
            st.half = torch.tensor([s % 2 for s in sids], device=ids.device)
            for h in (0, 1):
                st.tokens[h, a] += float(st.valid[st.half == h].sum())
            model(input_ids=ids, attention_mask=mask)

    tok = st.tokens.numpy()                          # [2, A]
    if (tok == 0).any():
        raise ValueError(f"Some (half, axis) cells have no tokens: {tok}")
    out = {}
    for li, acc in st.acc.items():
        c = {k: v.double().cpu().numpy() for k, v in acc.items()}
        res = {
            "tokens": tok,
            "mean_vec": c["vec"] / tok[:, None, :, None],
            "mean_norm": c["norm"] / tok[:, None, :],
        }
        if "mass" in c:
            mass = np.maximum(c["mass"], 1e-30)
            res["rw_vec"] = c["rw_vec"] / mass[..., None]
            res["usage"] = c["mass"] / tok[:, None, :]
            res["share"] = c["share"] / tok[:, None, :]
        if "sh_vec" in c:
            res["shared_mean_vec"] = c["sh_vec"] / tok[:, :, None]
            res["shared_mean_norm"] = c["sh_norm"] / tok
            res["shared_gate"] = c["sh_gate"] / tok
        out[li] = res
    return out


def _check_fired(state):
    if state["calls"] == 0:
        raise RuntimeError("The removal hook never ran: this model's MoE forward bypasses the router / shared "
                           "module (e.g. fused MXFP4 kernels). Load the model dequantised.")


@torch.no_grad()
def ablation_damage(model, adapter: LayerAdapter, batch_iter, n_axes, units=None, shared=True):
    """Per-axis damage when each unit is removed, one unit at a time.

    Also kept separately for two disjoint halves of the probe set (even / odd sample id):
    kl_halves [2, E, A], dce_halves [2, E, A], tokens_halves [2, A]. The agreement between the
    halves is the noise ceiling for any predictor of the per-axis damage profile.
    shared: also remove the shared expert(s) on their own, if the layer has them (one extra forward).
    """
    do_shared = shared and adapter.has_shared
    skl = np.zeros((2, n_axes))
    sdce = np.zeros((2, n_axes))
    units = list(range(adapter.n_units)) if units is None else list(units)
    E = adapter.n_units
    kl = np.zeros((2, E, n_axes))
    dce = np.zeros((2, E, n_axes))
    count = np.zeros((2, n_axes))
    model.eval()
    for a, sids, ids, mask in batch_iter:
        m = (mask[:, 1:].bool() & mask[:, :-1].bool())
        labels = ids[:, 1:][m]
        half = torch.tensor([s % 2 for s in sids], device=ids.device)[:, None].expand_as(m)[m]  # per position
        sel = [half == 0, half == 1]
        base_lp = F.log_softmax(model(input_ids=ids, attention_mask=mask).logits[:, :-1][m].float(), -1)
        base_ce = -base_lp.gather(1, labels[:, None]).squeeze(1)
        p_base = base_lp.exp()
        for h in (0, 1):
            count[h, a] += float(sel[h].sum())
        for u in units:
            with adapter.ablate([u]) as st:
                lp = F.log_softmax(model(input_ids=ids, attention_mask=mask).logits[:, :-1][m].float(), -1)
            _check_fired(st)
            kl_tok = (p_base * (base_lp - lp)).sum(-1)
            dce_tok = -lp.gather(1, labels[:, None]).squeeze(1) - base_ce
            for h in (0, 1):
                kl[h, u, a] += float(kl_tok[sel[h]].sum())
                dce[h, u, a] += float(dce_tok[sel[h]].sum())
        if do_shared:
            with adapter.ablate_shared() as st:
                lp = F.log_softmax(model(input_ids=ids, attention_mask=mask).logits[:, :-1][m].float(), -1)
            _check_fired(st)
            kl_tok = (p_base * (base_lp - lp)).sum(-1)
            dce_tok = -lp.gather(1, labels[:, None]).squeeze(1) - base_ce
            for h in (0, 1):
                skl[h, a] += float(kl_tok[sel[h]].sum())
                sdce[h, a] += float(dce_tok[sel[h]].sum())
    tot = count.sum(0)
    if (tot == 0).any():
        raise ValueError(f"Some axes have no tokens: {tot}")
    safe = np.where(count == 0, 1.0, count)
    res = {"kl": kl.sum(0) / tot, "dce": dce.sum(0) / tot, "tokens": tot, "units": np.array(units),
           "kl_halves": kl / safe[:, None, :], "dce_halves": dce / safe[:, None, :], "tokens_halves": count}
    if do_shared:
        res.update({"shared_kl": skl.sum(0) / tot, "shared_dce": sdce.sum(0) / tot,
                    "shared_kl_halves": skl / safe, "shared_dce_halves": sdce / safe})
    return res


# ----------------------------------------------------------------------------- substitution
@torch.no_grad()
def removal_deltas(ad: LayerAdapter, x: torch.Tensor, O: torch.Tensor | None = None):
    """Local effect of removing each routed expert, with the router re-choosing (substitution).

    For normalized MoE input x [N, H] and each routed expert e, on the tokens whose top-k contains e,
    yields (e, rows [n], delta [n, H], drop [n, H]) in float32:
      delta = block output without e - block output with e (router re-chooses among the rest and
              re-normalises, exactly as LayerAdapter.ablate does in the live model);
      drop  = -w_e * E_e(x): the contribution that is lost if nothing takes over.
    The shared expert(s) are not affected by removing a routed expert, so they cancel.
    O: optional precomputed unit outputs [E, N, H] (float32).
    """
    logits = ad._logits(x)
    top_w, top_i = ad._select(logits)
    top_w = top_w.float()
    if O is None:
        O = torch.stack([ad.unit_forward(u, x).float() for u in range(ad.n_units)])
    N, E = logits.shape
    W_old = torch.zeros(N, E, dtype=torch.float32, device=x.device).scatter_(1, top_i, top_w)
    for e in range(ad.n_units):
        lg = logits.clone()
        lg[:, e] = float("-inf")
        new_w, new_i = ad._select(lg)
        dW = torch.zeros_like(W_old).scatter_(1, new_i, new_w.float()) - W_old   # [N, E]
        # affected tokens: e was chosen, the chosen set changed (group-limited routing), or the weights
        # moved (routers without top-k renormalisation give every token's experts e's lost probability)
        rows = (dW != 0).any(1).nonzero(as_tuple=True)[0]
        if len(rows) == 0:
            continue
        d = dW[rows]
        cols = (d != 0).any(0).nonzero(as_tuple=True)[0]
        delta = torch.einsum("nc,cnh->nh", d[:, cols], O[cols][:, rows])
        yield e, rows, delta, -W_old[rows, e, None] * O[e, rows]


class _SubstState:
    KEYS = ("removal_sq", "removal_norm", "drop_sq", "drop_norm")

    def __init__(self, adapters, layers, n_axes, max_check_error):
        self.adapters, self.layers, self.A = adapters, layers, n_axes
        self.max_check_error = max_check_error
        self.acc: dict[int, dict[str, torch.Tensor]] = {}
        self.tokens = torch.zeros(2, n_axes, dtype=torch.float64)
        self.check: dict[int, float] = {}   # layer -> max relative error of delta against the live block
        self.axis = self.valid = self.half = None
        self.busy = False                    # the check calls the block, whose input hook calls us

    @torch.no_grad()
    def __call__(self, li, x):
        ad: LayerAdapter = self.adapters[li]
        if ad.kind == "dense" or self.busy:
            return
        if li not in self.acc:
            self.acc[li] = {k: torch.zeros(2, ad.n_units, self.A, dtype=torch.float64, device=x.device)
                            for k in self.KEYS}
        acc, a = self.acc[li], self.axis
        xv = x[self.valid]
        hv = self.half[:, None].expand_as(self.valid)[self.valid]
        O = torch.stack([ad.unit_forward(u, xv).float() for u in range(ad.n_units)])
        for e, rows, delta, drop in removal_deltas(ad, xv, O):
            h = hv[rows]
            for name, v in (("removal", delta), ("drop", drop)):
                sq = (v.double() ** 2).sum(-1)
                nr = sq.sqrt()
                for hh in (0, 1):
                    m = h == hh
                    acc[f"{name}_sq"][hh, e, a] += sq[m].sum()
                    acc[f"{name}_norm"][hh, e, a] += nr[m].sum()
        if li not in self.check:   # once per layer: delta must equal the live block's change
            self.busy = True
            try:
                self.check[li] = _check_deltas(ad, xv, O)
            finally:
                self.busy = False
            print(f"layer {li}: local-vs-live check, max relative error {self.check[li]:.1e}", flush=True)
            if not self.check[li] <= self.max_check_error:   # stop at once, not after the whole pass
                raise RuntimeError(f"layer {li}: local removal effect does not match the live block "
                                   f"(error {self.check[li]:.2e} > {self.max_check_error})")


def _block(ad, x):
    out = ad.mlp(x[None])
    return (out[0] if isinstance(out, tuple) else out)[0].float()


@torch.no_grad()
def _check_deltas(ad: LayerAdapter, x: torch.Tensor, O: torch.Tensor, n_experts: int = 3) -> float:
    """Max relative error of removal_deltas against removing the expert in the live block, on the
    tokens that used the expert (there the change is large, so bf16 / FP8 rounding of the block
    output does not dominate)."""
    base = _block(ad, x)
    _, top_i, _ = ad.routing(x)
    worst, done = 0.0, 0
    for e, rows, delta, _ in removal_deltas(ad, x, O):
        used = (top_i[rows] == e).any(1)
        if not used.any():
            continue
        with ad.ablate([e]) as st:
            true = _block(ad, x) - base
        _check_fired(st)
        t, d = true[rows][used], delta[used]
        worst = max(worst, float((t - d).norm() / t.norm().clamp_min(1e-12)))
        done += 1
        if done == n_experts:
            break
    return worst


@torch.no_grad()
def extract_substitution(model, adapters, layers, batch_iter, n_axes,
                         max_check_error: float = 0.15) -> dict[int, dict[str, np.ndarray]]:
    """Per layer, per expert and category (two halves): mean over ALL tokens of the local removal effect
    with substitution (removal_*) and without (drop_*), as squared norm and norm. Tokens whose top-k
    does not contain the expert count as zero, like the pruning fingerprint averages over all tokens.
    Also returns `check`: the max relative error of the local effect against the live block."""
    st = _SubstState(adapters, layers, n_axes, max_check_error)
    model.eval()
    with capture_mlp_inputs(adapters, layers, st):
        for a, sids, ids, mask in batch_iter:
            st.axis = a
            st.valid = mask.bool()
            st.half = torch.tensor([s % 2 for s in sids], device=ids.device)
            for h in (0, 1):
                st.tokens[h, a] += float(st.valid[st.half == h].sum())
            model(input_ids=ids, attention_mask=mask)
    tok = st.tokens.numpy()
    if (tok == 0).any():
        raise ValueError(f"Some (half, axis) cells have no tokens: {tok}")
    return {li: {"tokens": tok, "check": np.array(st.check[li]),
                 **{k: v.cpu().numpy() / tok[:, None, :] for k, v in acc.items()}}
            for li, acc in st.acc.items()}
