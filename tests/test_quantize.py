"""Mixed-precision experts: simulated quantisation, tiers, multi-layer pruning, per-question evaluation."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from capfactors.adapters import make_adapters  # noqa: E402
from capfactors.evaluate import answer_prompt, question_kl  # noqa: E402
from capfactors.probes import synthetic_batches  # noqa: E402
from capfactors.quantize import (expert_bits, expert_weights, fake_quant_, prune_experts,  # noqa: E402
                                 quantize_expert_, tiers)
from test_architectures import BASE, H, N_AXES, VOCAB, block, moe_adapter, tiny  # noqa: E402


def test_fake_quant_levels_and_error():
    torch.manual_seed(0)
    w = torch.randn(64, 256)
    errs = {}
    for b in (2, 4, 8):
        q = fake_quant_(w.clone(), b)
        for g in q.reshape(-1, 128):
            assert len(torch.unique(g)) <= 2 ** b
        errs[b] = float((q - w).norm() / w.norm())
    assert errs[8] < errs[4] < errs[2] and errs[8] < 0.01
    assert torch.equal(fake_quant_(w.clone(), 16), w)
    with pytest.raises(ValueError):
        fake_quant_(torch.randn(4, 100), 4)


def _olmoe():
    from transformers import OlmoeConfig, OlmoeForCausalLM
    torch.manual_seed(0)
    m = OlmoeForCausalLM(OlmoeConfig(**BASE, intermediate_size=16, num_experts=8,
                                     num_experts_per_tok=2)).float().eval()
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.2)
    return m


@pytest.mark.parametrize("which", ["olmoe", "mixtral", "qwen3moe"])
def test_quantize_expert_changes_only_that_expert(which):
    m = _olmoe() if which == "olmoe" else tiny(which)
    ad = [a for a in make_adapters(m) if a.kind != "dense"][-1]
    before = [[w.clone() for w in expert_weights(ad, u)] for u in range(ad.n_units)]
    quantize_expert_(ad, 3, 4, group=8)
    for u in range(ad.n_units):
        same = all(torch.equal(w, b) for w, b in zip(expert_weights(ad, u), before[u]))
        assert same == (u != 3)


def test_expert_bits_accounting():
    assert expert_bits(16, 1024) == 16 * 1024
    assert expert_bits(0, 1024) == 0
    assert expert_bits(4, 1024) == 4 * 1024 + 32 * 1024 / 128


def test_tiers_rules():
    E, A = 6, 3
    share = np.zeros((E, A))
    share[:, 0] = [0.40, 0.30, 0.29, 0.005, 0.003, 0.002]
    halves = np.stack([share.copy(), share.copy()])
    halves[0, 1, 0], halves[0, 2, 0] = 0.31, 0.28    # experts 1 and 2 swap order between halves
    halves[1, 1, 0], halves[1, 2, 0] = 0.28, 0.31
    usage = np.ones((E, A))
    usage[1] = usage[2] = [3, 1, 1]                    # 1 and 2 have the same category profile
    usage[0] = [1, 3, 1]
    t = tiers(halves, share, usage, 0, coverage=0.8, near_corr=0.9)
    assert set(t["important"]) == {0, 1, 2}
    assert t["demoted"] == [2]                         # the lower-ranked of the near pair
    assert t["bits"] == [16, 16, 8, 4, 4, 4]
    usage[2] = [1, 1, 3]                               # no longer near: no demotion
    assert tiers(halves, share, usage, 0)["demoted"] == []


def test_prune_experts_several_layers():
    m = tiny("qwen3moe")
    ads = make_adapters(m)
    x = torch.randn(30, H)
    ref = block(ads[1], x)
    _, top_i, _ = ads[1].routing(x)
    used = int(top_i[0, 0])                            # an expert layer 1 really uses
    with prune_experts(ads, {0: [0, 1], 1: [used]}) as states:
        assert len(states) == 2
        block(ads[0], x)                               # run both pruned layers
        assert not torch.allclose(block(ads[1], x), ref)
    assert all(st["calls"] > 0 for st in states)
    assert torch.allclose(block(ads[1], x), ref, atol=1e-6)


def test_question_kl_zero_for_same_model_and_positive_after_quant():
    m, m2 = _olmoe(), _olmoe()
    bt = list(synthetic_batches(N_AXES, 3, 10, VOCAB, 2, 0))
    axes, sids, kl = question_kl(m, m2, iter(bt))
    assert len(kl) == N_AXES * 3 and np.abs(kl).max() < 1e-6
    ad = make_adapters(m2)[1]
    for u in range(ad.n_units):
        quantize_expert_(ad, u, 2, group=8)
    _, _, kl2 = question_kl(m, m2, iter(bt))
    assert (kl2 > 0).all()


def test_answer_prompt_formats():
    t = "Question: What is 2+2?\nA. 3\nB. 4\nC. 5\nD. 6\nAnswer: B. 4"
    prompt, labels, gold = answer_prompt(t)
    assert prompt.endswith("D. 6\nAnswer:") and labels == list("ABCD") and gold == "B"
    t2 = "Question: Pick one.\n1. x\n2. y\n3. z\n4. w\nAnswer: 3. z"
    assert answer_prompt(t2)[1:] == (["1", "2", "3", "4"], "3")
    with pytest.raises(ValueError):
        answer_prompt("Question: q\nA. a\nB. b\nAnswer: C. c")


def test_allocation_plan_matches_memory():
    sys.path.insert(0, str(ROOT / "scripts"))
    from make_allocation import mem_fraction, plan_layer
    rng = np.random.default_rng(0)
    E, A = 64, 10
    share = rng.dirichlet(np.ones(E) * 0.3, size=A).T * 8
    usage = share / 8
    prof = {"share": np.stack([share * 0.98, share * 1.02]), "usage": np.stack([usage, usage]),
            "tokens": np.ones((2, A)) * 100, "mean_norm": np.ones((2, E, A)), "mean_vec": np.ones((2, E, A, 4)),
            "rw_vec": np.ones((2, E, A, 4))}
    plan, t = plan_layer(prof, 0, 0.8, 0.9)
    assert abs(mem_fraction(plan["prune"]) - mem_fraction(plan["tiered"])) <= 1 / E
    assert sorted(plan["random_s0"]) == sorted(plan["tiered"]) and plan["random_s0"] != plan["tiered"]
    kept = [e for e, b in enumerate(plan["prune"]) if b == 16]
    assert set(kept) <= set(np.argsort(np.array(t["rank"]))[:len(kept)])


def test_validate_mixed_precision_cli(tmp_path):
    """The analysis runs on a fake result folder and finds a planted effect."""
    import json
    import subprocess
    conds = ["tiered", "two_tier", "prune", "random_s0", "random_s1", "random_s2"]
    plan = {"target": "math", "conditions": {c: {"0": [16]} for c in conds + ["uniform8", "uniform4"]},
            "memory_vs_16bit_experts": {c: 0.5 for c in conds + ["uniform8", "uniform4"]}}
    (tmp_path / "olmoe_math.json").write_text(json.dumps(plan))
    (tmp_path / "manifest.json").write_text(json.dumps({"args": {}}))
    rng = np.random.default_rng(0)
    Q = 200
    out = {"axis": np.repeat(np.arange(10), Q // 10), "sid": np.arange(Q), "original/correct": rng.random(Q) < 0.5}
    for c in conds:
        out[f"math/{c}/kl"] = rng.random(Q) * 0.1 + (0.5 if c == "prune" else 0.0)
        out[f"math/{c}/correct"] = rng.random(Q) < 0.5
    for c in ("uniform8", "uniform4"):
        out[f"{c}/kl"], out[f"{c}/correct"] = rng.random(Q) * 0.1, rng.random(Q) < 0.5
    np.savez(tmp_path / "mixedprec.npz", **out)
    r = subprocess.run([sys.executable, str(ROOT / "scripts/run_validate_mixed_precision.py"), str(tmp_path),
                        "--out", str(tmp_path / "an")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    res = json.loads((tmp_path / "an.json").read_text())["math"]["tests"]
    assert res["MP1 tiered vs prune (target)"]["mean_diff"] > 0.3 and res["MP1 tiered vs prune (target)"]["p"] < 0.01
    assert res["MP3 tiered vs random (target)"]["p"] > 0.01


def test_chunk_tokens_matches_care_protocol():
    from capfactors.evaluate import chunk_tokens
    t = torch.arange(2000)
    ch = chunk_tokens(t, 512, 128)
    assert [int(c[0]) for c in ch] == [0, 512, 1024] and all(len(c) == 512 for c in ch)
    assert len(chunk_tokens(t, 512, 2)) == 2


def test_chunk_nll_and_question_metrics():
    import torch.nn.functional as F
    from capfactors.evaluate import chunk_nll, question_metrics
    m, m2 = _olmoe(), _olmoe()
    ad = make_adapters(m2)[1]
    for u in range(ad.n_units):
        quantize_expert_(ad, u, 2, group=8)
    chunks = [torch.randint(0, VOCAB, (12,)) for _ in range(5)]
    nll, n = chunk_nll(m, chunks, 2, "cpu")
    ref = sum(float(F.cross_entropy(m(input_ids=c[None]).logits[0, :-1].float(), c[1:], reduction="sum"))
              for c in chunks)
    assert n == 5 * 11 and abs(nll - ref) < 1e-3 * ref
    bt = list(synthetic_batches(N_AXES, 3, 10, VOCAB, 2, 0))
    q = question_metrics(m, m2, iter(bt))
    _, _, kl = question_kl(m, m2, iter(bt))
    assert np.allclose(q["kl"], kl, atol=1e-7) and (q["nll_comp"] > 0).all()
    q0 = question_metrics(m, m, iter(bt))
    assert np.allclose(q0["kl"], 0, atol=1e-6) and np.allclose(q0["nll_base"], q0["nll_comp"])
