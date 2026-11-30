"""Domain-aware mixed precision: batching, loud experts, plan building and evaluation on a tiny model."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "scripts")]

from capfactors.adapters import make_adapters  # noqa: E402
from capfactors.domains import EVAL_SETS, chunk_batches, text_batches  # noqa: E402
from capfactors.factors import extract_profiles, extract_substitution  # noqa: E402
from capfactors.probes import synthetic_batches  # noqa: E402
from capfactors.quantize import loud_experts, plan_layer_from_stats, quantize_expert_  # noqa: E402
from test_architectures import VOCAB  # noqa: E402
from test_quantize import _olmoe  # noqa: E402


class FakeTok:
    pad_token, eos_token, padding_side, truncation_side = None, "<eos>", "right", "right"

    def __call__(self, texts, return_tensors, padding, truncation, max_length):
        ids = [[1 + (ord(c) % 50) for c in t][:max_length] for t in texts]
        n = max(len(x) for x in ids)
        return {"input_ids": torch.tensor([x + [0] * (n - len(x)) for x in ids]),
                "attention_mask": torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x in ids])}


def test_text_and_chunk_batches():
    bt = list(text_batches([["ab", "abc", "a"], ["xyz", "x"]], FakeTok(), 2, 8, "cpu"))
    assert [b[0] for b in bt] == [0, 0, 1]
    assert [s for b in bt for s in b[1]] == [0, 1, 2, 3, 4]
    assert bt[0][2].shape == (2, 3) and bt[0][3][0].tolist() == [1, 1, 0]
    cb = list(chunk_batches([torch.arange(6)] * 3, 4, 2, "cpu", first_sid=5))
    assert [b[1] for b in cb] == [[5, 6], [7]] and cb[0][3].all() and cb[0][0] == 4


def test_loud_experts_and_conditions():
    energy = np.array([1, 1, 1, 1, 50, 1, 12, 1.0])
    assert loud_experts(energy, 10) == [4, 6]
    rng = np.random.default_rng(0)
    E, A = 8, 3
    share = rng.dirichlet(np.ones(E), size=A).T * 2
    plan, t = plan_layer_from_stats(np.stack([share, share]), share, rng.random((E, 10)), 0, energy=energy)
    assert t["loud"] == [4, 6]
    assert [b for e, b in enumerate(plan["uniform4_loud"])] == [4, 4, 4, 4, 16, 4, 16, 4]
    for e in range(E):
        assert plan["tiered_loud"][e] == (16 if e in (4, 6) else plan["tiered"][e])


def test_make_plans_and_evaluate_conditions_tiny(monkeypatch):
    import run_domain_precision as rdp
    base, work = _olmoe(), _olmoe()
    ads, wads = make_adapters(base), make_adapters(work)
    layers = [0, 1]
    calib = list(synthetic_batches(3, 4, 10, VOCAB, 2, 0))
    prof = extract_profiles(base, ads, layers, iter(calib), 3)
    sub = extract_substitution(base, ads, layers, iter(calib), 3)
    sim = {L: np.random.default_rng(L).random((ads[L].n_units, 10)) for L in layers}
    plans = rdp.make_plans(prof, sub, sim, layers, "tiny", 0.8, 0.9, 10.0)
    assert set(plans) == {"math", "code"}
    for pl in plans.values():
        assert {"tiered", "prune", "uniform4_loud", "tiered_loud", "random_s2"} <= set(pl["conditions"])
        assert abs(pl["memory_vs_16bit_experts"]["prune"] - pl["memory_vs_16bit_experts"]["tiered"]) < 0.13
    monkeypatch.setattr(rdp, "quantize_expert_", lambda ad, u, b: quantize_expert_(ad, u, b, group=8))
    conds = {"math/tiered": plans["math"]["conditions"]["tiered"], "math/prune": plans["math"]["conditions"]["prune"]}
    eb = list(synthetic_batches(5, 2, 10, VOCAB, 2, 0))
    out, summary = rdp.evaluate_conditions(base, work, ads, wads, conds, eb, EVAL_SETS)
    assert set(summary) == {"original", "math/tiered", "math/prune"}
    assert (out["math/prune/kl"] > 0).any() and len(out["math/tiered/kl"]) == len(out["sid"])
    assert all(torch.equal(w, b) for w, b in zip(work.parameters(), base.parameters()))   # restored at the end


def test_validate_domain_precision_cli(tmp_path):
    rng = np.random.default_rng(0)
    names = ["tiered", "two_tier", "prune", "random_s0", "random_s1", "random_s2", "tiered_loud"]
    axis = np.repeat(np.arange(5), 40)
    out = {"axis": axis, "sid": np.arange(len(axis)), "nll_base": rng.random(len(axis)) + 1,
           "ntok": np.full(len(axis), 10)}
    summary = {"original": {"ppl": {s: 5.0 for s in EVAL_SETS}}}
    for t in ("math", "code"):
        for n in names:
            out[f"{t}/{n}/kl"] = rng.random(len(axis)) * 0.1 + (0.5 if n == "prune" else 0)
            summary[f"{t}/{n}"] = {"ppl": {s: 5.5 for s in EVAL_SETS}}
        mem = {n: 0.6 for n in names + ["uniform8", "uniform4", "uniform4_loud"]}
        (tmp_path / f"plan_{t}.json").write_text(json.dumps({"memory_vs_16bit_experts": mem}))
    for n in ("uniform8", "uniform4", "uniform4_loud"):
        out[f"{n}/kl"] = rng.random(len(axis)) * 0.1
        summary[n] = {"ppl": {s: 5.2 for s in EVAL_SETS}}
    np.savez(tmp_path / "domainprec.npz", **out)
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/run_validate_domain_precision.py"), str(tmp_path),
                        "--out", str(tmp_path / "an")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    res = json.loads((tmp_path / "an.json").read_text())
    assert res["D1 math: tiered vs prune (target)"]["mean_diff"] > 0.3
    assert res["D1 math: tiered vs prune (target)"]["p"] < 0.01
