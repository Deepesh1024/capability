"""Model loading and run-folder bookkeeping."""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import torch


def load_model(model_id: str, device: str, dtype: str = "bfloat16", quant: str = "none"):
    """quant: "none" (as stored / dtype), or "fp8" = quantise on load to block-wise FP8
    (transformers FineGrainedFP8: also compresses fused MoE experts; needs a GPU with compute
    capability >= 8.9, e.g. L40S / H100). Checkpoints that are already quantised (e.g. an
    official -FP8 release, or gpt-oss MXFP4) load with their own config and need quant="none".
    Note: bitsandbytes 4/8-bit only replaces nn.Linear and leaves fused 3D experts in full
    precision, so it does not shrink MoE models in transformers >= 5; it is not offered here.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tdtype = getattr(torch, dtype)
    dmap = {"": device} if isinstance(device, str) and (device == "cuda" or device.startswith("cuda:")) else device
    if quant == "fp8":
        from transformers import FineGrainedFP8Config
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=tdtype, device_map=dmap,
                                                     quantization_config=FineGrainedFP8Config())
        return model.eval(), AutoTokenizer.from_pretrained(model_id)
    if quant != "none":
        raise ValueError(f"unknown quant {quant!r}")
    from transformers import AutoConfig
    qc = getattr(AutoConfig.from_pretrained(model_id), "quantization_config", None)
    if qc is not None:
        method = qc.get("quant_method") if isinstance(qc, dict) else getattr(qc, "quant_method", None)
        kw = {}
        if str(method) == "mxfp4":
            # The MXFP4 kernels replace the whole MoE forward and bypass the router module, so expert
            # removal could not be applied; load it dequantised (bf16, ~42 GB for gpt-oss-20b).
            from transformers import Mxfp4Config
            kw["quantization_config"] = Mxfp4Config(dequantize=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=tdtype, device_map=dmap, **kw)
        model = model.to(device)
        return model.eval(), AutoTokenizer.from_pretrained(model_id)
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
