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
