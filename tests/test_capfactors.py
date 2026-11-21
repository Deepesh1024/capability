"""Tests on tiny random models (CPU, no downloads).

Run:  python -m pytest -q tests
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from capfactors.adapters import capture_mlp_inputs, decoder_layers, make_adapters  # noqa: E402
from capfactors.factors import ablation_damage, extract_profiles  # noqa: E402
from capfactors.probes import synthetic_batches  # noqa: E402
from capfactors.validate import (  # noqa: E402
    evaluate_against_target, factor_distances, half, load_oracle_matrix, partial_spearman,
    pool_halves, split_half_reliability,
)

N_AXES, VOCAB = 4, 128


def tiny_olmoe(norm_topk=False, seed=0):
    from transformers import OlmoeConfig, OlmoeForCausalLM
    torch.manual_seed(seed)
    cfg = OlmoeConfig(vocab_size=VOCAB, hidden_size=32, intermediate_size=16, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, num_experts=8, num_experts_per_tok=2,
                      norm_topk_prob=norm_topk, max_position_embeddings=64)
    m = OlmoeForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for layer in decoder_layers(m):
            layer.mlp.gate.weight.normal_(0, 0.5)  # router is zero-initialised; make routing non-trivial
    return m


def tiny_llama(seed=0):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64)
    return LlamaForCausalLM(cfg).float().eval()


def batches(per_axis=6, seq_len=12, bs=3, seed=0):
    return list(synthetic_batches(N_AXES, per_axis, seq_len, VOCAB, bs, seed))


# ------------------------------------------------------------------ adapters
@pytest.mark.parametrize("norm_topk", [False, True])
def test_moe_units_reconstruct_block_output(norm_topk):
    m = tiny_olmoe(norm_topk)
    ad = make_adapters(m)[1]
    assert ad.kind == "moe_fused" and ad.n_units == 8 and ad.top_k == 2
    x = torch.randn(2, 5, 32)
    ref = ad.mlp(x).reshape(-1, 32)
    xf = x.reshape(-1, 32)
    _, top_i, top_w = ad.routing(xf)
    rec = torch.zeros_like(xf)
    for n in range(xf.shape[0]):
        for k in range(ad.top_k):
            rec[n] += top_w[n, k] * ad.unit_forward(int(top_i[n, k]), xf[n:n + 1])[0]
    torch.testing.assert_close(rec, ref, rtol=1e-5, atol=1e-5)


def test_dense_groups_reconstruct_mlp_output():
    m = tiny_llama()
    ad = make_adapters(m, dense_groups=8)[0]
    assert ad.kind == "dense" and ad.n_units == 8
    x = torch.randn(3, 32)
    rec = sum(ad.unit_forward(g, x) for g in range(8))
    torch.testing.assert_close(rec, ad.mlp(x), rtol=1e-5, atol=1e-5)


def test_captured_input_is_post_attention_norm_output():
    m = tiny_olmoe()
    ads = make_adapters(m)
    layer = decoder_layers(m)[1]
    seen, normed = {}, {}
    h = layer.post_attention_layernorm.register_forward_hook(lambda _m, _a, o: normed.setdefault("x", o))
    ids = torch.randint(0, VOCAB, (2, 7))
    with capture_mlp_inputs(ads, [1], lambda li, x: seen.setdefault(li, x)):
        m(input_ids=ids)
    h.remove()
    torch.testing.assert_close(seen[1], normed["x"])
    # and it is NOT the raw residual stream that the old CARE probe used
    hs = m(input_ids=ids, output_hidden_states=True).hidden_states[1]
    assert not torch.allclose(seen[1], hs)


@pytest.mark.parametrize("norm_topk", [False, True])
def test_moe_ablation(norm_topk):
    m = tiny_olmoe(norm_topk)
    ad = make_adapters(m)[1]
    ids = torch.randint(0, VOCAB, (2, 9))
    base = m(input_ids=ids).logits
    with ad.ablate([]):  # the hook must reproduce the original router exactly
        torch.testing.assert_close(m(input_ids=ids).logits, base)
    picked = []
    with ad.ablate([3, 5]):
        # registered after the ablation hook, so it sees the modified indices
        h = ad.mlp.gate.register_forward_hook(lambda _m, _a, o: picked.append(o[2].clone()))
        abl = m(input_ids=ids).logits
        h.remove()
    assert not torch.isin(picked[0], torch.tensor([3, 5])).any()
    assert not torch.allclose(abl, base)
    torch.testing.assert_close(m(input_ids=ids).logits, base)  # hook removed


def test_dense_ablation_all_groups_zeroes_mlp():
    m = tiny_llama()
    ad = make_adapters(m, dense_groups=8)[0]
    out = {}
    h = ad.mlp.register_forward_hook(lambda _m, _a, o: out.setdefault("y", o))
    with ad.ablate(list(range(8))):
        m(input_ids=torch.randint(0, VOCAB, (1, 6)))
    h.remove()
    assert torch.count_nonzero(out["y"]) == 0


# ------------------------------------------------------------------- factors
def test_profiles_moe():
    m = tiny_olmoe()
    ads = make_adapters(m)
    bl = batches()
    prof = extract_profiles(m, ads, [0, 1], iter(bl), N_AXES)
    p = prof[1]
    assert p["mean_vec"].shape == (2, 8, N_AXES, 32)
    assert p["mean_norm"].shape == (2, 8, N_AXES)
    expected = np.zeros((2, N_AXES))
    for a, sids, _ids, mask in bl:
        for s, row in zip(sids, mask):
            expected[s % 2, a] += row.sum().item()
    np.testing.assert_allclose(p["tokens"], expected)
    np.testing.assert_allclose(p["usage"].sum(1), 1.0, atol=1e-5)   # router probs sum to 1
    np.testing.assert_allclose(p["share"].sum(1), 2.0, atol=1e-5)   # top-2 per token
    for k in ("mean_vec", "mean_norm", "rw_vec"):
        assert np.isfinite(p[k]).all()


def test_profile_mean_norm_matches_manual():
    m = tiny_olmoe()
    ads = make_adapters(m)
    bl = batches(per_axis=2, bs=2)
    prof = extract_profiles(m, ads, [1], iter(bl), N_AXES)
    a, sids, ids, mask = bl[0]  # axis 0; sample 0 -> half 0
    xs = {}
    with capture_mlp_inputs(ads, [1], lambda li, x: xs.setdefault(li, x)):
        m(input_ids=ids[:1], attention_mask=mask[:1])
    xv = xs[1][mask[:1].bool()]
    manual = ads[1].unit_forward(4, xv).norm(dim=-1).mean().item()
    assert abs(prof[1]["mean_norm"][0, 4, 0] - manual) < 1e-4


def test_profiles_dense():
    m = tiny_llama()
    ads = make_adapters(m, dense_groups=8)
    prof = extract_profiles(m, ads, [0], iter(batches()), N_AXES)
    assert "usage" not in prof[0] and prof[0]["mean_vec"].shape == (2, 8, N_AXES, 32)


def test_ablation_damage_moe():
    m = tiny_olmoe()
    ad = make_adapters(m)[1]
    res = ablation_damage(m, ad, iter(batches()), N_AXES, units=[0, 1, 2])
    assert res["kl"].shape == (8, N_AXES)
    assert (res["kl"][:3] > 0).all() and (res["kl"][3:] == 0).all()
    assert (res["kl"] >= -1e-7).all()


# ---------------------------------------------------------------- validation
def test_partial_spearman_removes_confounder():
    rng = np.random.default_rng(0)
    z = rng.normal(size=2000)
    x = z + 0.3 * rng.normal(size=2000)
    y = z + 0.3 * rng.normal(size=2000)
    from scipy.stats import spearmanr
    assert spearmanr(x, y)[0] > 0.8
    assert abs(partial_spearman(x, y, z)) < 0.1


def test_evaluate_recovers_perfect_predictor():
    rng = np.random.default_rng(1)
    F_ = rng.normal(size=(16, 3))
    D = np.sqrt(((F_[:, None] - F_[None]) ** 2).sum(-1))
    usage = rng.uniform(size=16)
    r = evaluate_against_target(D, D, usage, n_boot=200)
    assert r["spearman"] == pytest.approx(1.0)
    assert r["partial_given_usage"] > 0.95
    assert r["spearman_ci"][0] > 0.9
    assert split_half_reliability(D, D) == pytest.approx(1.0)


def test_validate_cli_end_to_end(tmp_path):
    m = tiny_olmoe()
    ads = make_adapters(m)
    prof = extract_profiles(m, ads, [1], iter(batches()), N_AXES)[1]
    np.savez(tmp_path / "profiles_L1.npz", kind="moe_fused", **prof)
    abl = ablation_damage(m, ads[1], iter(batches()), N_AXES)
    np.savez(tmp_path / "ablation_L1.npz", kind="moe_fused", **abl)
    # fake Experiments-V3 layout with a symmetric 8x8 target
    pooled = pool_halves(prof)
    T = factor_distances(pooled)["direction"]
    exp = tmp_path / "exp" / "results" / "exp3b"
    exp.mkdir(parents=True)
    import pandas as pd
    pd.DataFrame(T, columns=[f"E{i}" for i in range(8)]).to_csv(exp / "oracle_distance_matrix_middle.csv", index=False)
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_validate.py"),
                          "--profiles", str(tmp_path / "profiles_L1.npz"),
                          "--ablation", str(tmp_path / "ablation_L1.npz"),
                          "--experiments-dir", str(tmp_path / "exp"), "--n-boot", "100"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "| direction |" in out.stdout and "+1.000" in out.stdout
    assert (tmp_path / "profiles_L1_validate_middle.md").exists()
    assert set(half(prof, 0)) == set(prof)


EXP = Path.home() / "Desktop" / "CARE-MoE" / "Experiments-V3"


@pytest.mark.skipif(not (EXP / "results" / "exp3b").exists(), reason="Experiments-V3 not present")
def test_real_oracle_matrix_reads():
    M = load_oracle_matrix(EXP, "middle")
    assert M.shape == (64, 64) and np.allclose(np.diag(M), 0)
