"""Tests on tiny random models (CPU, no downloads).

Run:  python -m pytest -q tests
"""

import os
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
from capfactors.axis_analysis import axis_predictors, profile_score  # noqa: E402
from capfactors.merge import merge_damage, merge_pair, sample_pairs  # noqa: E402
from capfactors.validate import (  # noqa: E402
    evaluate_against_target, factor_distances, half, load_oracle_matrix, load_wikitext_usage,
    partial_spearman, pool_halves, split_half_reliability, usage_matrix,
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
    r = evaluate_against_target(D, D, {"u": usage_matrix(usage), "u2": usage_matrix(rng.uniform(size=16))},
                                n_boot=200)
    assert r["spearman"] == pytest.approx(1.0)
    assert r["partial_given_controls"] > 0.95 and set(r["control_alone"]) == {"u", "u2"}
    assert r["spearman_ci"][0] > 0.9
    assert split_half_reliability(D, D) == pytest.approx(1.0)


def _fake_experiments_dir(tmp_path, T):
    """Minimal the earlier experiment repository layout: an 8x8 Oracle matrix and exp1 WikiText usage."""
    import json
    import pandas as pd
    exp = tmp_path / "exp"
    (exp / "results" / "exp3b").mkdir(parents=True)
    (exp / "results" / "exp1").mkdir(parents=True)
    pd.DataFrame(T, columns=[f"E{i}" for i in range(8)]).to_csv(
        exp / "results" / "exp3b" / "oracle_distance_matrix_middle.csv", index=False)
    rng = np.random.default_rng(3)
    spec = {f"E{e}": {"routing_frequency": float(rng.uniform())} for e in range(8)}
    (exp / "results" / "exp1" / "output.json").write_text(json.dumps({"expert_specialization": {"middle_S512": spec}}))
    return exp


def test_validate_cli_end_to_end(tmp_path):
    m = tiny_olmoe()
    ads = make_adapters(m)
    prof = extract_profiles(m, ads, [1], iter(batches()), N_AXES)[1]
    np.savez(tmp_path / "profiles_L1.npz", kind="moe_fused", **prof)
    abl = ablation_damage(m, ads[1], iter(batches()), N_AXES)
    np.savez(tmp_path / "ablation_L1.npz", kind="moe_fused", **abl)
    T = factor_distances(pool_halves(prof))["direction"]
    exp = _fake_experiments_dir(tmp_path, T)
    assert load_wikitext_usage(exp, "middle").shape == (8,)
    for src, name in [("wikitext", "profiles_L1_validate_middle.md"), ("both", "profiles_L1_validate_middle_both.md")]:
        out = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_validate.py"),
                              "--profiles", str(tmp_path / "profiles_L1.npz"),
                              "--ablation", str(tmp_path / "ablation_L1.npz"), "--usage-source", src,
                              "--experiments-dir", str(exp), "--n-boot", "100"],
                             capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        assert "| direction |" in out.stdout and "+1.000" in out.stdout
        assert (tmp_path / name).exists()
    assert "usage_probe alone" in out.stdout and "usage_wikitext alone" in out.stdout
    assert set(half(prof, 0)) == set(prof)


# --------------------------------------------------------------- merge damage
def test_merge_pair_averages_and_restores():
    m = tiny_olmoe()
    ad = make_adapters(m)[1]
    ex = ad.mlp.experts
    g0, d0 = ex.gate_up_proj.data.clone(), ex.down_proj.data.clone()
    ids = torch.randint(0, VOCAB, (2, 9))
    base = m(input_ids=ids).logits
    with merge_pair(ad, 2, 6):
        avg = 0.5 * (g0[2] + g0[6])
        torch.testing.assert_close(ex.gate_up_proj.data[2], avg)
        torch.testing.assert_close(ex.gate_up_proj.data[6], avg)
        torch.testing.assert_close(ex.gate_up_proj.data[0], g0[0])  # others untouched
        assert not torch.allclose(m(input_ids=ids).logits, base)
    assert torch.equal(ex.gate_up_proj.data, g0) and torch.equal(ex.down_proj.data, d0)  # bitwise restore
    with pytest.raises(ValueError):
        with merge_pair(ad, 3, 3):
            pass


def test_sample_pairs():
    p = sample_pairs(8, 10, seed=1)
    assert p.shape == (10, 2) and (p[:, 0] < p[:, 1]).all() and len({tuple(r) for r in p}) == 10
    assert np.array_equal(p, sample_pairs(8, 10, seed=1))
    assert len(sample_pairs(8, 0, seed=1)) == 28


def test_merge_damage_matches_manual_kl():
    import torch.nn.functional as F
    m = tiny_olmoe()
    ad = make_adapters(m)[1]
    bl = batches(per_axis=3, bs=3)
    pairs = np.array([[0, 1], [2, 5]])
    res = merge_damage(m, ad, iter(bl), N_AXES, pairs)
    assert res["kl"].shape == (2, N_AXES) and (res["kl"] > 0).all()
    a, _s, ids, mask = bl[0]  # the only batch of axis 0
    mm = mask[:, 1:].bool() & mask[:, :-1].bool()
    lb = F.log_softmax(m(input_ids=ids, attention_mask=mask).logits[:, :-1][mm].float(), -1)
    with merge_pair(ad, 2, 5):
        lm = F.log_softmax(m(input_ids=ids, attention_mask=mask).logits[:, :-1][mm].float(), -1)
    manual = (lb.exp() * (lb - lm)).sum(-1).mean().item()
    assert abs(res["kl"][1, 0] - manual) < 1e-6


def test_profile_score_detects_signal_and_control():
    rng = np.random.default_rng(0)
    P, A = 300, 10
    X = rng.uniform(size=(P, A))
    offsets = rng.uniform(1, 5, size=A)  # some axes always hurt more: must not matter
    Y = offsets * np.exp(2 * X) * rng.uniform(0.5, 2, size=(P, 1))
    r = profile_score(X, Y, n_perm=200, n_boot=200)
    assert r["score"] > 0.6 and r["p_perm"] < 0.01
    noise = profile_score(rng.uniform(size=(P, A)), Y, n_perm=200, n_boot=200)
    assert abs(noise["score"]) < 0.1
    # damage driven by a control Z; X is a noisy copy of Z -> raw signal, nothing beyond Z
    Z = rng.uniform(size=(P, A))
    Yz = offsets * np.exp(3 * Z)
    Xz = Z + 0.3 * rng.normal(size=(P, A))
    assert profile_score(Xz, Yz, n_perm=200, n_boot=200)["score"] > 0.5
    assert abs(profile_score(Xz, Yz, Z, n_perm=200, n_boot=200)["score"]) < 0.15


def test_pick_round_robin_respects_exclusions(tmp_path):
    import json
    from capfactors.probes import load_exclusions, pick_round_robin
    pools = [("cais/mmlu", "a", [5, 1, 9, 3, 7]), ("cais/mmlu", "b", [2, 8, 0])]
    full = pick_round_robin(pools, 6, "test")
    assert full == [("cais/mmlu", "a", 5), ("cais/mmlu", "b", 2), ("cais/mmlu", "a", 1),
                    ("cais/mmlu", "b", 8), ("cais/mmlu", "a", 9), ("cais/mmlu", "b", 0)]
    man = tmp_path / "probe_manifest.json"
    man.write_text(json.dumps({"items": [{"axis": 0, "source": {"dataset": "cais/mmlu", "config": "a",
                                                                 "split": "test", "row": 1}},
                                         {"axis": 0, "source": {"dataset": "cais/mmlu", "config": "b",
                                                                 "split": "test", "row": 2}}]}))
    ex = load_exclusions([man])
    picked = pick_round_robin(pools, 6, "test", ex)
    assert ("cais/mmlu", "a", 1) not in picked and ("cais/mmlu", "b", 2) not in picked
    assert len(picked) == 6 and len(set(picked)) == 6
    assert pick_round_robin(pools, 6, "validation", ex) == full  # exclusions are split-specific


def test_profile_score_expert_permutation_and_multi_controls():
    rng = np.random.default_rng(5)
    E, A = 24, 10
    feat = rng.normal(size=(E, A))
    pairs = sample_pairs(E, 0, seed=0)
    i, j = pairs[:, 0], pairs[:, 1]
    make = lambda f: np.abs(f[i] - f[j])  # noqa: E731
    X = make(feat)
    Y = np.exp(2 * X) * rng.uniform(1, 3, size=A)
    r = profile_score(X, Y, [rng.uniform(size=X.shape), rng.uniform(size=X.shape)], n_perm=200, n_boot=100,
                      perm_fn=lambda q: make(feat[q]), n_units=E)
    assert r["null"] == "expert" and r["score"] > 0.5 and r["p_perm"] < 0.01
    null = profile_score(make(rng.normal(size=(E, A))), Y, None, n_perm=200, n_boot=100,
                         perm_fn=lambda q: make(rng.normal(size=(E, A))[q]), n_units=E)
    assert null["p_perm"] > 0.01


def test_output_merge_matches_manual_and_restores():
    from capfactors.merge import output_merge_pair
    m = tiny_olmoe()
    ad = make_adapters(m)[1]
    x = torch.randn(2, 7, 32)
    ref = ad.mlp(x)
    xf = x.reshape(-1, 32)
    _, top_i, top_w = ad.routing(xf)
    i, j = 1, 4
    avg = lambda z: 0.5 * (ad.unit_forward(i, z) + ad.unit_forward(j, z))  # noqa: E731
    expected = torch.zeros_like(xf)
    for n in range(xf.shape[0]):
        for k in range(ad.top_k):
            e = int(top_i[n, k])
            f = avg(xf[n:n + 1])[0] if e in (i, j) else ad.unit_forward(e, xf[n:n + 1])[0]
            expected[n] += top_w[n, k] * f
    with output_merge_pair(ad, i, j):
        got = ad.mlp(x).reshape(-1, 32)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ad.mlp(x), ref)  # hook removed
    ids = torch.randint(0, VOCAB, (2, 9))
    res = merge_damage(m, ad, iter(batches()), N_AXES, np.array([[1, 4]]), operator="output")
    assert str(res["operator"]) == "output" and (res["kl"] > 0).all()


def test_ablation_halves_pool_to_total():
    m = tiny_olmoe()
    ad = make_adapters(m)[1]
    res = ablation_damage(m, ad, iter(batches(per_axis=6, bs=3)), N_AXES)
    c = res["tokens_halves"]
    assert (c > 0).all() and np.allclose(c.sum(0), res["tokens"])
    pooled = (res["kl_halves"] * c[:, None, :]).sum(0) / c.sum(0)
    np.testing.assert_allclose(pooled, res["kl"], rtol=1e-6)


def test_uniqueness_and_validate_ablation_cli(tmp_path):
    from capfactors.expert_analysis import _uniqueness, expert_predictors
    V = np.random.default_rng(0).normal(size=(5, 3, 8))
    V[3] = V[1]
    U = _uniqueness(V)
    assert U.shape == (5, 3) and np.allclose(U[1], 0) and np.allclose(U[3], 0) and (U[0] > 0).all()
    m = tiny_olmoe()
    ads = make_adapters(m)
    prof = extract_profiles(m, ads, [1], iter(batches()), N_AXES)[1]
    assert set(expert_predictors(pool_halves(prof))) >= {"usage", "share", "uniqueness_rw", "routed_contribution"}
    np.savez(tmp_path / "profiles_L1.npz", kind="moe_fused", **prof)
    abl = ablation_damage(m, ads[1], iter(batches(per_axis=6, bs=3)), N_AXES)
    np.savez(tmp_path / "ablation_L1.npz", kind="moe_fused", **abl)
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_validate_ablation.py"),
                          "--layer", "1", str(tmp_path / "profiles_L1.npz"), str(tmp_path / "ablation_L1.npz"),
                          "--primary-layers", "1", "--n-perm", "30", "--out", str(tmp_path / "pruning")],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "## Ceiling and routing" in out.stdout and "| 1* | uniqueness_rw |" in out.stdout
    assert (tmp_path / "pruning.md").exists()


def test_row_normalize_removes_per_row_scale():
    rng = np.random.default_rng(2)
    E, A = 60, 10
    prof = rng.uniform(0.5, 1.5, size=(E, A))
    Y = prof * rng.uniform(1, 100, size=(E, 1))           # target with a per-expert scale
    X = prof * rng.uniform(1, 1000, size=(E, 1))          # predictor with a different, huge per-expert scale
    raw = profile_score(X, Y, None, 50, 50)["score"]
    rn = profile_score(X, Y, None, 50, 50, row_normalize=True)["score"]
    assert rn > 0.99 and rn > raw                          # identical profiles once scale is removed


def test_validate_merge_cli_end_to_end(tmp_path):
    m = tiny_olmoe()
    ads = make_adapters(m)
    prof = extract_profiles(m, ads, [1], iter(batches()), N_AXES)[1]
    np.savez(tmp_path / "profiles_L1.npz", kind="moe_fused", **prof)
    abl = ablation_damage(m, ads[1], iter(batches()), N_AXES)
    np.savez(tmp_path / "ablation_L1.npz", kind="moe_fused", **abl)
    pairs = sample_pairs(8, 0, seed=0)
    mg = merge_damage(m, ads[1], iter(batches()), N_AXES, pairs)
    np.savez(tmp_path / "merge_L1.npz", kind="moe_fused", **mg)
    X = axis_predictors(pool_halves(prof), pairs, abl)
    assert set(X) >= {"direction", "rw_direction", "usage_sum", "ablation_sum"}
    exp = _fake_experiments_dir(tmp_path, factor_distances(pool_halves(prof))["direction"])
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_validate_merge.py"),
                          "--merge", str(tmp_path / "merge_L1.npz"), "--profiles", str(tmp_path / "profiles_L1.npz"),
                          "--ablation", str(tmp_path / "ablation_L1.npz"), "--oracle-layer", "middle",
                          "--experiments-dir", str(exp), "--n-perm", "50"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "## Which categories" in out.stdout and "| ablation_sum |" in out.stdout
    assert "Primary: given all routing" in out.stdout and "(routing baseline)" in out.stdout
    assert (tmp_path / "merge_L1_analysis.md").exists()


EXP = Path(os.environ.get("EXTERNAL_EXPERIMENTS", "external_experiments"))


@pytest.mark.skipif(not (EXP / "results" / "exp3b").exists(), reason="the earlier experiment repository not present")
def test_real_oracle_matrix_reads():
    M = load_oracle_matrix(EXP, "middle")
    assert M.shape == (64, 64) and np.allclose(np.diag(M), 0)
