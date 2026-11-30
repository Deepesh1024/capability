"""Evaluation of a compressed model against the original, per question (PREREG_MIXED_PRECISION.md).

question_kl: mean over a question's next-token positions of KL(P_original || P_compressed), on the full
             question text (as in the pruning fingerprints).
answer_correct: whether the model puts the most probability on the correct option letter after
             "Answer:" (prompt = question + options, without the answer).
"""

from __future__ import annotations

import re

import numpy as np
import torch
import torch.nn.functional as F

_OPT = re.compile(r"^([A-Z0-9])\. ", re.M)


@torch.no_grad()
def question_kl(base, comp, batch_iter):
    """Returns (axis [Q], sample id [Q], mean KL per question [Q])."""
    axes, sids, kls = [], [], []
    for a, sid, ids, mask in batch_iter:
        m = (mask[:, 1:].bool() & mask[:, :-1].bool())
        lp0 = F.log_softmax(base(input_ids=ids, attention_mask=mask).logits[:, :-1].float(), -1)
        lp1 = F.log_softmax(comp(input_ids=ids, attention_mask=mask).logits[:, :-1].float(), -1)
        kl = (lp0.exp() * (lp0 - lp1)).sum(-1) * m
        per_q = kl.sum(1) / m.sum(1).clamp_min(1)
        axes += [a] * len(sid)
        sids += list(sid)
        kls += per_q.double().cpu().tolist()
    return np.array(axes), np.array(sids), np.array(kls)


def answer_prompt(text: str) -> tuple[str, list[str], str]:
    """Split a probe text into (prompt ending in 'Answer:', option labels, correct label)."""
    head, ans = text.rsplit("\nAnswer: ", 1)
    labels = _OPT.findall(head.split("\n", 1)[1] if "\n" in head else head)
    gold = ans.split(".", 1)[0].strip()
    if gold not in labels:
        raise ValueError(f"gold label {gold!r} not among options {labels}")
    return head + "\nAnswer:", labels, gold


def option_token_ids(tokenizer, labels) -> list[int]:
    ids = []
    for lab in labels:
        t = tokenizer.encode(" " + lab, add_special_tokens=False)
        if len(t) != 1:
            raise ValueError(f"option label {lab!r} is not a single token ({t})")
        ids.append(t[0])
    return ids


@torch.no_grad()
def answer_correct(model, tokenizer, texts, batch_size, device, max_len=256):
    """[Q] booleans: the correct letter has the highest logit among the question's option letters."""
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    side = tokenizer.truncation_side
    tokenizer.truncation_side = "left"   # long questions lose their start, never the final "Answer:"
    parsed = [answer_prompt(t) for t in texts]
    out = []
    for s in range(0, len(parsed), batch_size):
        chunk = parsed[s:s + batch_size]
        enc = tokenizer([c[0] for c in chunk], return_tensors="pt", padding=True, truncation=True,
                        max_length=max_len).to(device)
        logits = model(**enc).logits.float()
        last = enc["attention_mask"].sum(1) - 1
        for r, (_, labels, gold) in enumerate(chunk):
            ids = option_token_ids(tokenizer, labels)
            scores = logits[r, last[r], ids]
            out.append(labels[int(scores.argmax())] == gold)
    tokenizer.truncation_side = side
    return np.array(out)


# ----------------------------------------------------------------------------- perplexity
def chunk_tokens(tokens: torch.Tensor, seq_len: int = 512, n_chunks: int = 128) -> list[torch.Tensor]:
    """Contiguous non-overlapping chunks, exactly as CARE-COM's WikiText-2 protocol
    (benchmark/OLMoE-1B-7B/core/evaluate.py: range(0, min(len - seq_len, n * seq_len), seq_len))."""
    return [tokens[i:i + seq_len] for i in range(0, min(len(tokens) - seq_len, n_chunks * seq_len), seq_len)]


def wikitext_chunks(tokenizer, seq_len: int = 512, n_chunks: int = 128) -> list[torch.Tensor]:
    """WikiText-2 (raw) test split joined with blank lines, tokenized once, cut into chunks."""
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    tokens = tokenizer("\n\n".join(ds["text"]), return_tensors="pt")["input_ids"][0]
    return chunk_tokens(tokens, seq_len, n_chunks)


@torch.no_grad()
def chunk_nll(model, chunks: list[torch.Tensor], batch_size: int, device) -> tuple[float, int]:
    """Summed next-token negative log-likelihood and token count over full chunks (no padding)."""
    total, n = 0.0, 0
    for s in range(0, len(chunks), batch_size):
        ids = torch.stack(chunks[s:s + batch_size]).to(device)
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[:, :-1].float()
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="sum")
        total += float(nll)
        n += ids[:, 1:].numel()
    return total, n


@torch.no_grad()
def question_metrics(base, comp, batch_iter):
    """Per question: axis, sample id, mean KL(base || comp), summed NLL of base and comp, token count."""
    out = {k: [] for k in ("axis", "sid", "kl", "nll_base", "nll_comp", "ntok")}
    for a, sid, ids, mask in batch_iter:
        m = (mask[:, 1:].bool() & mask[:, :-1].bool())
        labels = ids[:, 1:]
        lp0 = F.log_softmax(base(input_ids=ids, attention_mask=mask).logits[:, :-1].float(), -1)
        lp1 = F.log_softmax(comp(input_ids=ids, attention_mask=mask).logits[:, :-1].float(), -1)
        kl = (lp0.exp() * (lp0 - lp1)).sum(-1) * m
        nll0 = -lp0.gather(-1, labels[..., None]).squeeze(-1) * m
        nll1 = -lp1.gather(-1, labels[..., None]).squeeze(-1) * m
        cnt = m.sum(1)
        out["axis"] += [a] * len(sid)
        out["sid"] += list(sid)
        out["kl"] += (kl.sum(1) / cnt.clamp_min(1)).double().cpu().tolist()
        out["nll_base"] += nll0.sum(1).double().cpu().tolist()
        out["nll_comp"] += nll1.sum(1).double().cpu().tolist()
        out["ntok"] += cnt.cpu().tolist()
    return {k: np.array(v) for k, v in out.items()}
