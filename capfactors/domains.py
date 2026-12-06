"""Domain datasets for domain-aware compression (PREREG_DOMAIN_PRECISION.md).

Calibration text sets the compression plan; evaluation text measures it. They always come from different
splits or different datasets:
  calibration  math: GSM8K train          code: CodeParrot (clean, valid) Python files   general: WikiText-2 train
  evaluation   math: GSM8K test, MATH test   code: MBPP test, HumanEval   general: WikiText-2 test (standard chunks)
Every sampled row is recorded (dataset, config, split, row) in a manifest.
"""

from __future__ import annotations

import random

import torch

CALIB_DOMAINS = ["math", "code", "general"]
EVAL_SETS = ["gsm8k", "math_comp", "mbpp", "humaneval", "wikitext"]
EVAL_DOMAIN = {"gsm8k": "math", "math_comp": "math", "mbpp": "code", "humaneval": "code", "wikitext": "general"}
MATH_SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
                 "prealgebra", "precalculus"]


def _sample(n_rows: int, n: int, rng: random.Random) -> list[int]:
    idx = list(range(n_rows))
    rng.shuffle(idx)
    return idx[:n]


def calibration_texts(n_per_domain: int = 256, seed: int = 0) -> tuple[dict[str, list[str]], list[dict]]:
    from datasets import load_dataset
    rng = random.Random(seed)
    texts, manifest = {}, []
    ds = load_dataset("openai/gsm8k", "main", split="train")
    rows = _sample(len(ds), n_per_domain, rng)
    texts["math"] = [ds[r]["question"] + "\n" + ds[r]["answer"] for r in rows]
    manifest += [{"domain": "math", "dataset": "openai/gsm8k", "config": "main", "split": "train", "row": r} for r in rows]
    ds = load_dataset("codeparrot/codeparrot-clean-valid", split="train")
    rows = _sample(len(ds), n_per_domain, rng)
    texts["code"] = [ds[r]["content"] for r in rows]
    manifest += [{"domain": "code", "dataset": "codeparrot/codeparrot-clean-valid", "config": None, "split": "train",
                  "row": r} for r in rows]
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    long_rows = [i for i, t in enumerate(ds["text"]) if len(t) >= 400]
    picked = [long_rows[i] for i in _sample(len(long_rows), n_per_domain, rng)]
    texts["general"] = [ds[r]["text"] for r in picked]
    manifest += [{"domain": "general", "dataset": "Salesforce/wikitext", "config": "wikitext-2-raw-v1",
                  "split": "train", "row": r} for r in picked]
    return texts, manifest


def eval_texts(n_per_set: int = 500, seed: int = 1) -> tuple[dict[str, list[str]], list[dict]]:
    """Text evaluation sets (WikiText-2 is chunked separately, see evaluate.wikitext_chunks)."""
    from datasets import load_dataset
    rng = random.Random(seed)
    texts, manifest = {}, []
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = _sample(len(ds), n_per_set, rng)
    texts["gsm8k"] = [ds[r]["question"] + "\n" + ds[r]["answer"] for r in rows]
    manifest += [{"set": "gsm8k", "dataset": "openai/gsm8k", "config": "main", "split": "test", "row": r} for r in rows]
    pool = []
    for subj in MATH_SUBJECTS:
        d = load_dataset("EleutherAI/hendrycks_math", subj, split="test")
        pool += [(subj, i, d[i]["problem"] + "\n" + d[i]["solution"]) for i in range(len(d))]
    picked = [pool[i] for i in _sample(len(pool), n_per_set, rng)]
    texts["math_comp"] = [t for _, _, t in picked]
    manifest += [{"set": "math_comp", "dataset": "EleutherAI/hendrycks_math", "config": s, "split": "test", "row": i}
                 for s, i, _ in picked]
    ds = load_dataset("google-research-datasets/mbpp", "full", split="test")
    rows = _sample(len(ds), n_per_set, rng)
    texts["mbpp"] = [ds[r]["text"] + "\n" + ds[r]["code"] for r in rows]
    manifest += [{"set": "mbpp", "dataset": "google-research-datasets/mbpp", "config": "full", "split": "test",
                  "row": r} for r in rows]
    ds = load_dataset("openai/openai_humaneval", split="test")
    texts["humaneval"] = [ds[r]["prompt"] + ds[r]["canonical_solution"] for r in range(len(ds))]
    manifest += [{"set": "humaneval", "dataset": "openai/openai_humaneval", "config": None, "split": "test", "row": r}
                 for r in range(len(ds))]
    return texts, manifest


def text_batches(texts_by_axis: list[list[str]], tokenizer, batch_size: int, max_len: int, device):
    """Yield (axis, sample_ids, input_ids, attention_mask) like probes.batches; one axis per batch, right padding.
    Sample ids run over all texts, so halves (sid % 2) alternate within each axis."""
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "right"
    sid = 0
    for a, texts in enumerate(texts_by_axis):
        for s in range(0, len(texts), batch_size):
            chunk = texts[s:s + batch_size]
            enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
            yield a, list(range(sid, sid + len(chunk))), enc["input_ids"].to(device), enc["attention_mask"].to(device)
            sid += len(chunk)


def chunk_batches(chunks: list[torch.Tensor], axis: int, batch_size: int, device, first_sid: int = 0):
    """Full-length token chunks (no padding) in the same batch format."""
    for s in range(0, len(chunks), batch_size):
        ids = torch.stack(chunks[s:s + batch_size]).to(device)
        yield axis, list(range(first_sid + s, first_sid + s + len(ids))), ids, torch.ones_like(ids)
