"""Other MoE families on tiny random models (CPU, no downloads).

For every supported router family: our re-implemented rule picks the same experts with the same
weights as the model's own router, routed units (+ shared expert) add up to the block output,
removing experts never selects them, and removing nothing changes nothing.

Run:  python -m pytest -q tests
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from capfactors.adapters import make_adapters  # noqa: E402
from capfactors.factors import ablation_damage, extract_profiles, extract_substitution, removal_deltas  # noqa: E402
from capfactors.probes import synthetic_batches  # noqa: E402

VOCAB, H, N_AXES = 128, 32, 4
BASE = dict(vocab_size=VOCAB, hidden_size=H, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=64)
DSV2 = dict(num_key_value_heads=4, kv_lora_rank=16, q_lora_rank=None, qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=8,
            intermediate_size=128, moe_intermediate_size=16, n_routed_experts=8, num_experts_per_tok=2)


def _config(family):
    import transformers as T
    if family == "qwen2moe":
        return T.Qwen2MoeConfig(**BASE, intermediate_size=48, moe_intermediate_size=16,
                                shared_expert_intermediate_size=24, num_experts=8, num_experts_per_tok=2)
    if family == "qwen3moe":
        return T.Qwen3MoeConfig(**BASE, intermediate_size=48, moe_intermediate_size=16, num_experts=8,
                                num_experts_per_tok=2, norm_topk_prob=True, head_dim=8)
    if family == "qwen3_5moe":  # hybrid: linear-attention and full-attention layers, gated shared expert
        return T.Qwen3_5MoeTextConfig(**BASE, moe_intermediate_size=16, shared_expert_intermediate_size=24,
                                      num_experts=8, num_experts_per_tok=2, head_dim=8,
                                      layer_types=["linear_attention", "full_attention"],
                                      linear_num_key_heads=2, linear_num_value_heads=4,
                                      linear_key_head_dim=8, linear_value_head_dim=8)
    if family == "mixtral":
        return T.MixtralConfig(**BASE, intermediate_size=16, num_local_experts=8, num_experts_per_tok=2)
    if family == "deepseekv2":  # DeepSeek-V2-Lite layout: dense first layer, 2 shared experts, greedy
        return T.DeepseekV2Config(**{**BASE, **DSV2}, n_shared_experts=2, first_k_dense_replace=1,
                                  routed_scaling_factor=1.5, topk_method="greedy", n_group=1, topk_group=1)
    if family == "deepseekv2_grouped":
        return T.DeepseekV2Config(**{**BASE, **DSV2}, n_shared_experts=1, first_k_dense_replace=0,
                                  routed_scaling_factor=2.0, topk_method="group_limited_greedy",
                                  n_group=4, topk_group=2)
    if family == "gptoss":
        return T.GptOssConfig(**BASE, intermediate_size=16, num_local_experts=8, num_experts_per_tok=2,
                              head_dim=8, layer_types=["full_attention"] * 2)
    if family == "granitemoe":
        return T.GraniteMoeConfig(**BASE, intermediate_size=16, num_local_experts=8, num_experts_per_tok=2)
    raise ValueError(family)


FAMILIES = ["qwen2moe", "qwen3moe", "qwen3_5moe", "mixtral", "deepseekv2", "deepseekv2_grouped", "gptoss", "granitemoe"]
SHARED = {"qwen2moe", "qwen3_5moe", "deepseekv2", "deepseekv2_grouped"}


def tiny(family, seed=0):
    from transformers import AutoModelForCausalLM
    torch.manual_seed(seed)
    m = AutoModelForCausalLM.from_config(_config(family)).float().eval()
    with torch.no_grad():  # routers and some biases are zero-initialised: make everything non-trivial
        for p in m.parameters():
            p.normal_(0, 0.2)
    return m


def moe_adapter(m):
    return [a for a in make_adapters(m) if a.kind != "dense"][-1]


def block(ad, x):
    out = ad.mlp(x[None])
    return (out[0] if isinstance(out, tuple) else out)[0]


def router_out(ad, x):
    return dict(zip(ad.router_spec.order, ad._router()(x)))


@pytest.mark.parametrize("family", FAMILIES)
def test_rule_matches_model_router(family):
    ad = moe_adapter(tiny(family))
    x = torch.randn(50, H)
    _, top_i, top_w = ad.routing(x)
    got = router_out(ad, x)
    o_ref, o_us = got["i"].argsort(-1), top_i.argsort(-1)
    assert torch.equal(got["i"].gather(-1, o_ref), top_i.gather(-1, o_us))
    assert torch.allclose(got["w"].float().gather(-1, o_ref), top_w.gather(-1, o_us), atol=1e-6)


@pytest.mark.parametrize("family", FAMILIES)
def test_units_and_shared_reconstruct_block(family):
    ad = moe_adapter(tiny(family))
    assert ad.has_shared == (family in SHARED)
    x = torch.randn(30, H)
    _, top_i, top_w = ad.routing(x)
    rec = torch.zeros_like(x)
    for n in range(x.shape[0]):
        for j in range(top_i.shape[1]):
            rec[n] += top_w[n, j] * ad.unit_forward(int(top_i[n, j]), x[n:n + 1])[0]
    if ad.has_shared:
        rec += ad.shared_forward(x)
    assert torch.allclose(rec, block(ad, x), atol=1e-5)


@pytest.mark.parametrize("family", FAMILIES)
def test_ablation_hook(family):
    ad = moe_adapter(tiny(family))
    x = torch.randn(60, H)
    ref = block(ad, x)
    with ad.ablate([]):  # the hook path with nothing removed reproduces the model exactly
        assert torch.allclose(block(ad, x), ref, atol=1e-6)
    with ad.ablate([0, 3]):
        chosen = router_out(ad, x)["i"]
        assert not ((chosen == 0) | (chosen == 3)).any()
        assert not torch.allclose(block(ad, x), ref)
    assert torch.allclose(block(ad, x), ref, atol=1e-6)  # hook removed


@pytest.mark.parametrize("family", sorted(SHARED))
def test_ablate_shared_leaves_routed_part(family):
    ad = moe_adapter(tiny(family))
    x = torch.randn(20, H)
    full = block(ad, x)
    with ad.ablate_shared():
        routed = block(ad, x)
    assert torch.allclose(full - routed, ad.shared_forward(x), atol=1e-5)
    g = ad.shared_weight(x)
    if family.startswith("qwen"):
        assert torch.allclose(ad.shared_forward(x), g[:, None] * ad.shared_forward(x, gated=False), atol=1e-6)
    else:
        assert torch.equal(g, torch.ones_like(g))


def test_fused_unit_forward_matches_direct_formula_olmoe():
    """Calling the experts module equals the formula used for the OLMoE results."""
    from transformers import OlmoeConfig, OlmoeForCausalLM
    torch.manual_seed(0)
    m = OlmoeForCausalLM(OlmoeConfig(**BASE, intermediate_size=16, num_experts=8,
                                     num_experts_per_tok=2)).float().eval()
    ad = make_adapters(m)[1]
    ex = ad.mlp.experts
    x = torch.randn(10, H)
    for u in range(8):
        g, v = F.linear(x, ex.gate_up_proj[u]).chunk(2, dim=-1)
        assert torch.allclose(ad.unit_forward(u, x), F.linear(ex.act_fn(g) * v, ex.down_proj[u]), atol=1e-6)


def test_unsupported_router_raises():
    import transformers as T
    m = T.AutoModelForCausalLM.from_config(
        T.PhimoeConfig(**BASE, intermediate_size=16, num_local_experts=4, num_experts_per_tok=2)).eval()
    ad = make_adapters(m)[0]
    with pytest.raises(NotImplementedError):
        ad.routing(torch.randn(3, H))


@pytest.mark.parametrize("family", ["qwen2moe", "qwen3_5moe", "deepseekv2"])
def test_profiles_and_ablation_include_shared(family):
    m = tiny(family)
    ads = make_adapters(m)
    bt = list(synthetic_batches(N_AXES, 4, 10, VOCAB, 2, 0))
    prof = extract_profiles(m, ads, [1], iter(bt), N_AXES)[1]
    E = ads[1].n_units
    assert prof["mean_norm"].shape == (2, E, N_AXES)
    assert prof["shared_mean_vec"].shape == (2, N_AXES, H)
    assert prof["shared_mean_norm"].shape == (2, N_AXES) and (prof["shared_mean_norm"] > 0).all()
    gate = prof["shared_gate"]
    assert ((gate > 0) & (gate < 1)).all() if family.startswith("qwen") else np.allclose(gate, 1)
    abl = ablation_damage(m, ads[1], iter(bt), N_AXES, units=[0, 1])
    assert abl["shared_kl"].shape == (N_AXES,) and (abl["shared_kl"] > 0).all()
    assert abl["shared_kl_halves"].shape == (2, N_AXES)
    w = abl["tokens_halves"] / abl["tokens_halves"].sum(0)
    assert np.allclose((abl["shared_kl_halves"] * w).sum(0), abl["shared_kl"])
    assert "shared_kl" not in ablation_damage(m, ads[1], iter(bt), N_AXES, units=[0], shared=False)


def test_ablation_refuses_when_router_is_bypassed():
    """Like fused MXFP4 kernels: the MoE forward skips the router module, so removal cannot apply."""
    m = tiny("qwen3moe")
    ads = make_adapters(m)
    ads[1].mlp.forward = lambda h: torch.zeros_like(h)
    bt = list(synthetic_batches(N_AXES, 2, 8, VOCAB, 2, 0))
    with pytest.raises(RuntimeError, match="bypasses"):
        ablation_damage(m, ads[1], iter(bt), N_AXES, units=[0])


def test_shared_analysis_cli(tmp_path):
    import subprocess
    m = tiny("qwen2moe")
    ads = make_adapters(m)
    bt = list(synthetic_batches(N_AXES, 4, 10, VOCAB, 2, 0))
    prof = extract_profiles(m, ads, [1], iter(bt), N_AXES)[1]
    abl = ablation_damage(m, ads[1], iter(bt), N_AXES)
    np.savez(tmp_path / "abl.npz", **abl)
    np.savez(tmp_path / "prof.npz", **prof)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_shared_analysis.py"), "--layer", "1",
                        str(tmp_path / "abl.npz"), str(tmp_path / "prof.npz"), "--out", str(tmp_path / "out")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    import json
    res = json.loads((tmp_path / "out.json").read_text())["1"]
    assert res["n_routed"] == 8 and 0 <= res["shared_spread_percentile"] <= 1 and 0 < res["shared_gate_mean"] < 1
    assert res["shared_total_kl"] == pytest.approx(float(abl["shared_kl"].sum()))


@pytest.mark.parametrize("family", FAMILIES)
def test_removal_deltas_match_live_block(family):
    """The local removal effect (with substitution) equals removing the expert in the real block."""
    ad = moe_adapter(tiny(family))
    x = torch.randn(40, H)
    base = block(ad, x)
    _, top_i, top_w = ad.routing(x)
    seen = set()
    for e, rows, delta, drop in removal_deltas(ad, x):
        seen.add(e)
        with ad.ablate([e]):
            true = block(ad, x) - base
        assert torch.allclose(delta, true[rows], atol=1e-5)
        rest = torch.ones(x.shape[0], dtype=torch.bool)
        rest[rows] = False
        assert torch.allclose(true[rest], torch.zeros_like(true[rest]), atol=1e-6)
        w_e = (top_w[rows] * (top_i[rows] == e)).sum(1)
        assert torch.allclose(drop, -w_e[:, None] * ad.unit_forward(e, x[rows]), atol=1e-5)
        assert ((top_i == e).any(1).nonzero(as_tuple=True)[0][:, None] == rows[None]).any(1).all()
    assert set(top_i.unique().tolist()) <= seen


@pytest.mark.parametrize("family", ["qwen2moe", "qwen3moe", "deepseekv2", "gptoss"])
def test_extract_substitution(family):
    m = tiny(family)
    ads = make_adapters(m)
    bt = list(synthetic_batches(N_AXES, 4, 10, VOCAB, 2, 0))
    out = extract_substitution(m, ads, [1], iter(bt), N_AXES)[1]
    E = ads[1].n_units
    for k in ("removal_sq", "removal_norm", "drop_sq", "drop_norm"):
        assert out[k].shape == (2, E, N_AXES) and (out[k] >= 0).all()
    assert out["removal_sq"].sum() > 0 and float(out["check"]) < 1e-4
    prof = extract_profiles(m, ads, [1], iter(bt), N_AXES)[1]
    assert np.array_equal(out["tokens"], prof["tokens"])


def test_removal_deltas_match_live_block_olmoe():
    from transformers import OlmoeConfig, OlmoeForCausalLM
    torch.manual_seed(0)
    m = OlmoeForCausalLM(OlmoeConfig(**BASE, intermediate_size=16, num_experts=8,
                                     num_experts_per_tok=2)).float().eval()
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.2)
    ad = make_adapters(m)[1]
    x = torch.randn(40, H)
    base = block(ad, x)
    for e, rows, delta, _ in removal_deltas(ad, x):
        with ad.ablate([e]):
            true = block(ad, x) - base
        assert torch.allclose(delta, true[rows], atol=1e-5)
        rest = torch.ones(x.shape[0], dtype=torch.bool)
        rest[rows] = False
        assert torch.allclose(true[rest], torch.zeros_like(true[rest]), atol=1e-6)


def test_validate_substitution_cli(tmp_path):
    """End to end on a tiny model: profiles, substitution and pruning runs -> the analysis script."""
    import subprocess
    m = tiny("qwen3moe")
    ads = make_adapters(m)
    bt = list(synthetic_batches(N_AXES, 6, 10, VOCAB, 2, 0))
    np.savez(tmp_path / "p.npz", kind="moe_fused", **extract_profiles(m, ads, [1], iter(bt), N_AXES)[1])
    np.savez(tmp_path / "s.npz", **extract_substitution(m, ads, [1], iter(bt), N_AXES)[1])
    np.savez(tmp_path / "a.npz", kind="moe_fused", **ablation_damage(m, ads[1], iter(bt), N_AXES))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/run_validate_substitution.py"), "--n-perm", "20",
                        "--layer", "1", str(tmp_path / "p.npz"), str(tmp_path / "s.npz"), str(tmp_path / "a.npz"),
                        "--out", str(tmp_path / "out")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    import json
    res = json.loads((tmp_path / "out.json").read_text())["1"]
    assert "p_holm" in res["predictors"]["removal_sq"]["beyond_routing"]
    assert set(res["predictors"]) == {"removal_sq", "removal_norm", "drop_sq", "drop_norm", "forced_norm"}
