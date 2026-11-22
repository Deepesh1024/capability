"""Probe set: fixed, seeded, recorded samples for each capability axis.

The axes follow the audited CARE-COM probe definition (ICLR 2027 submission,
Appendix B, Table 5): nine MMLU subject groups plus ARC-Challenge.

Every sampled row is written to the manifest (dataset, config, split, row
index), so the exact probe set can be rebuilt and so these items can be
excluded from any later downstream evaluation.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path

import torch

AXES: dict[str, list[tuple[str, str]]] = {
    "math": [("cais/mmlu", "high_school_mathematics"), ("cais/mmlu", "college_mathematics")],
    "physics": [("cais/mmlu", "college_physics"), ("cais/mmlu", "astronomy")],
    "bio_med": [("cais/mmlu", "anatomy"), ("cais/mmlu", "college_medicine")],
    "cs_eng": [("cais/mmlu", "college_computer_science"), ("cais/mmlu", "machine_learning")],
    "law": [("cais/mmlu", "professional_law"), ("cais/mmlu", "jurisprudence")],
    "history": [("cais/mmlu", "high_school_european_history"), ("cais/mmlu", "high_school_world_history")],
    "phil_logic": [("cais/mmlu", "philosophy")],
    "biz_econ": [("cais/mmlu", "econometrics"), ("cais/mmlu", "high_school_macroeconomics")],
    "psych_soc": [("cais/mmlu", "professional_psychology"), ("cais/mmlu", "sociology")],
    "reasoning": [("allenai/ai2_arc", "ARC-Challenge")],
}
AXIS_NAMES = list(AXES)
LETTERS = "ABCDEFGH"


@dataclass
class ProbeItem:
    axis: int
    text: str
    source: dict  # dataset, config, split, row


@dataclass
class ProbeSet:
    items: list[ProbeItem]
    axis_names: list[str] = field(default_factory=lambda: list(AXIS_NAMES))
    seed: int = 0

    def by_axis(self, a: int) -> list[ProbeItem]:
        return [it for it in self.items if it.axis == a]

    def save_manifest(self, path: Path) -> None:
        path.write_text(json.dumps({
            "seed": self.seed,
            "axis_names": self.axis_names,
            "items": [{"axis": it.axis, "source": it.source} for it in self.items],
        }, indent=1))


def _format_mmlu(row) -> str:
    choices = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(row["choices"]))
    ans = int(row["answer"])
    return f"Question: {row['question']}\n{choices}\nAnswer: {LETTERS[ans]}. {row['choices'][ans]}"


def _format_arc(row) -> str:
    labels, texts = row["choices"]["label"], row["choices"]["text"]
    choices = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
    ans = row["answerKey"]
    return f"Question: {row['question']}\n{choices}\nAnswer: {ans}. {texts[labels.index(ans)]}"


def load_exclusions(manifest_paths) -> set[tuple]:
    """(dataset, config, split, row) keys of every item listed in earlier probe_manifest.json files."""
    keys = set()
    for p in manifest_paths or []:
        for it in json.loads(Path(p).read_text())["items"]:
            s = it["source"]
            keys.add((s["dataset"], s["config"], s["split"], int(s["row"])))
    return keys


def pick_round_robin(pools, n_per_axis: int, split: str, exclude: set | None = None):
    """pools: [(ds_name, cfg, shuffled_row_ids)]. Round-robin across subjects, skipping excluded rows.

    Returns [(ds_name, cfg, row)]. Excluded rows are dropped *after* shuffling, so the order of the
    remaining rows does not depend on what was excluded.
    """
    exclude = exclude or set()
    pools = [(d, c, [r for r in idx if (d, c, split, r) not in exclude]) for d, c, idx in pools]
    picked, k = [], 0
    while len(picked) < n_per_axis and any(k < len(p[2]) for p in pools):
        for d, c, idx in pools:
            if k < len(idx) and len(picked) < n_per_axis:
                picked.append((d, c, idx[k]))
        k += 1
    return picked


def build_probe_set(n_per_axis: int = 64, seed: int = 0, split: str = "test", exclude: set | None = None) -> ProbeSet:
    """Download and sample `n_per_axis` items per axis, balanced across the axis' subjects.

    `exclude`: keys from load_exclusions(); those rows are never used (e.g. to keep the probes of a
    merge-damage run disjoint from the probes the profiles were computed on).
    """
    from datasets import load_dataset

    rng = random.Random(seed)
    items: list[ProbeItem] = []
    for a, (axis, sources) in enumerate(AXES.items()):
        datasets_, pools = {}, []
        for ds_name, cfg in sources:
            ds = load_dataset(ds_name, cfg, split=split)
            idx = list(range(len(ds)))
            rng.shuffle(idx)
            datasets_[(ds_name, cfg)] = ds
            pools.append((ds_name, cfg, idx))
        picked = pick_round_robin(pools, n_per_axis, split, exclude)
        if len(picked) < n_per_axis:
            raise ValueError(f"Axis {axis}: only {len(picked)} rows left after exclusions (wanted {n_per_axis}).")
        for ds_name, cfg, row_i in picked:
            row = datasets_[(ds_name, cfg)][row_i]
            text = _format_arc(row) if ds_name.endswith("ai2_arc") else _format_mmlu(row)
            items.append(ProbeItem(a, text, {"dataset": ds_name, "config": cfg, "split": split, "row": row_i}))
    return ProbeSet(items, seed=seed)


def batches(probes: ProbeSet, tokenizer, batch_size: int, max_len: int, device):
    """Yield (axis, sample_ids, input_ids, attention_mask); each batch holds one axis only."""
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    for a in range(len(probes.axis_names)):
        ids = [i for i, it in enumerate(probes.items) if it.axis == a]
        for s in range(0, len(ids), batch_size):
            chunk = ids[s:s + batch_size]
            enc = tokenizer([probes.items[i].text for i in chunk], return_tensors="pt",
                            padding=True, truncation=True, max_length=max_len)
            yield a, chunk, enc["input_ids"].to(device), enc["attention_mask"].to(device)


def synthetic_batches(n_axes: int, per_axis: int, seq_len: int, vocab: int, batch_size: int, seed: int = 0):
    """Random-token batches for tests (no downloads). Axis k uses a distinct token range."""
    g = torch.Generator().manual_seed(seed)
    sid = 0
    span = max(vocab // n_axes, 2)
    for a in range(n_axes):
        for s in range(0, per_axis, batch_size):
            n = min(batch_size, per_axis - s)
            ids = torch.randint(a * span, min((a + 1) * span, vocab), (n, seq_len), generator=g)
            mask = torch.ones_like(ids)
            if n > 1:
                mask[-1, seq_len // 2:] = 0  # one padded row per batch
            yield a, list(range(sid, sid + n)), ids, mask
            sid += n
