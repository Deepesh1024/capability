"""Model loading and run-folder bookkeeping."""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import torch


def load_model(model_id: str, device: str, dtype: str = "bfloat16"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tdtype = getattr(torch, dtype)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=tdtype)
    except TypeError:  # older transformers
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=tdtype)
    model.to(device).eval()
    tok = AutoTokenizer.from_pretrained(model_id)
    return model, tok


def new_run_dir(root: Path, name: str) -> Path:
    d = Path(root) / f"{time.strftime('%Y%m%dT%H%M%S')}_{name}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def write_manifest(run_dir: Path, args: dict, extra: dict | None = None) -> None:
    import transformers
    info = {
        "args": args,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    if extra:
        info.update(extra)
    (run_dir / "manifest.json").write_text(json.dumps(info, indent=1, default=str))
