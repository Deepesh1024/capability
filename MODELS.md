# Other MoE models: what is supported, what fits, how to run

The results so far are on OLMoE only. This file lists the MoE models the code now supports, which
ones fit on the L40S (48 GB), and how quantisation interacts with the measurements.

## What changed in the code

- **Router rules per family** (`capfactors/adapters.py`, `ROUTERS`). Removing an expert means
  setting its router logit to −∞ before the model's own top-k rule, i.e. deleting its router
  row. Each rule is tested to choose the same experts with the same weights as the real router.
  Unknown router types raise an error instead of being guessed.
- **Experts are run through the model's own expert module**, so biases, clamped activations
  (gpt-oss) and FP8 storage are handled by the model's code. For OLMoE this equals the earlier
  formula (tested).
- **Shared experts are a separate component.** Profiles now also record the shared expert's
  output and gate (`shared_*` keys). The pruning run also removes the shared expert on its own,
  which adds one forward pass per batch (`shared_kl`, `shared_dce`, with halves). Routed-expert
  arrays and all existing analyses are unchanged.
- **Safety check.** If the removal hook never runs during a forward pass (because the model's
  MoE forward bypasses the router module), the run stops with an error rather than recording
  zero damage.
- `scripts/smoke_model.py` checks a real model before a long run: same choice as the router,
  experts add up to the layer output, and removal actually changes the output.
- `scripts/run_models.sh`: one command per model. `scripts/run_shared_analysis.py`: shared vs
  routed experts.

Tests: 61 pass on tiny random versions of every family (`tests/test_architectures.py`).

## Families

| Family | Router rule | Shared expert | Tested on tiny config |
|---|---|---|---|
| OLMoE | softmax → top-k | – | ✅ |
| Qwen1.5 / Qwen2-MoE | softmax → top-k (optional renorm) | 1, sigmoid-gated | ✅ |
| Qwen3-MoE | softmax → top-k → renorm | – | ✅ |
| Qwen3.5-MoE (hybrid linear attention) | softmax → top-k → renorm | 1, sigmoid-gated | ✅ |
| Mixtral | softmax → top-k → renorm | – | ✅ |
| DeepSeek-V2 (greedy and group-limited) | softmax → top-k × scaling factor | n, always on | ✅ |
| gpt-oss | top-k logits → softmax (with router bias) | – | ✅ |
| Granite-MoE | top-k logits → softmax | – | ✅ |
| Phi-3.5-MoE (sparsemixer), DeepSeek-V3 / Moonlight, ERNIE-4.5, Llama-4 | – | – | not supported (error) |

## Candidate models (sizes from the Hugging Face Hub, 24 Nov 2026)

| Model | Params | Layers / experts / top-k | Shared | On the L40S | Status |
|---|---|---|---|---|---|
| **Qwen1.5-MoE-A2.7B** | 14.3 B | 24 / 60 / 4 | 1 gated | bf16, ~29 GB ✅ | run first |
| **DeepSeek-V2-Lite** | 15.7 B | 27 (layer 0 dense) / 64 / 6 | 2 | bf16, ~31 GB ✅ | run first |
| **gpt-oss-20b** | 20.9 B | 24 / 32 / 4 | – | MXFP4 checkpoint, loaded dequantised: bf16 ~42 GB, tight ✅ | second |
| **Qwen3-30B-A3B-FP8** (official) | 30.5 B | 48 / 128 / 8 | – | FP8 ~31 GB ✅ | second (most-used open MoE) |
| Qwen3.5-35B-A3B-FP8 (official) | 36.0 B | 40 (30 linear-attention) / 256 / 8 | 1 gated | FP8 ~36 GB ✅ | optional: 256 experts make pruning ~10× OLMoE's cost |
| Granite-3.1-3B-A800M | 3.3 B | 32 / 40 / 8 | – | bf16, ~7 GB ✅ | optional, cheap |
| OLMoE-1B-7B-0125 | 6.9 B | 16 / 64 / 8 | – | ✅ | optional (same architecture, newer training) |
| Mixtral-8x7B | 46.7 B | 32 / 8 / 2 | – | FP8 ~47 GB ❌ no room left | supported, does not fit |
| Phi-3.5-MoE | 41.9 B | – | – | FP8 ~42 GB | router not supported |
| Moonlight-16B-A3B, ERNIE-4.5-21B-A3B | 16 B, 22 B | – | yes | ✅ | routers not supported yet (could be added) |

## Quantisation: what works

- **bitsandbytes 4/8-bit does not shrink MoE experts** in transformers ≥ 5. It only replaces
  `nn.Linear` layers, and experts are stored as 3D tensors. Not offered.
- **FP8** (block-wise, `FineGrainedFP8`) compresses experts. It needs compute capability ≥ 8.9,
  which the L40S has.
  - Official `-FP8` checkpoints load as they are.
  - `--quant fp8` quantises a bf16 checkpoint while it loads.
- **MXFP4** (gpt-oss): the fast kernels replace the whole MoE forward and skip the router module,
  so expert removal could not be applied. `load_model` therefore loads MXFP4 checkpoints
  dequantised; the safety check above catches any other bypass.
- A paper-relevant check: run one OLMoE layer with `--quant fp8` and compare its pruning
  fingerprint with the bf16 one. This answers whether the capability measure survives
  compression, which suits CPAL. Whether FP8-on-load works for OLMoE's experts is untested;
  the smoke test shows it.

## Rough cost on the L40S

OLMoE took about 6 minutes per layer (64 experts, 640 questions). Cost scales with the number of
forward passes per batch (experts + 1, + 1 if shared) times the active parameters. Estimates:

| Model | Per layer | 5 layers |
|---|---|---|
| Qwen1.5-MoE-A2.7B | ~12 min | ~1 h |
| DeepSeek-V2-Lite | ~11 min | ~1 h |
| gpt-oss-20b | ~9 min | ~45 min |
| Qwen3-30B-A3B-FP8 | ~30 min | ~2.5 h |
| Qwen3.5-35B-A3B-FP8 | ~1 h or more | 5 h + |

Each estimate is replaced by the forward time the smoke test prints.

## Running on the VM

```bash
cd /home/ubuntu/DEEPESH/capability && git pull
SMOKE_ONLY=1 bash scripts/run_models.sh qwen15
SMOKE_ONLY=1 bash scripts/run_models.sh dsv2lite
```

If both print `ALL OK`, commit `PREREG_MODELS.md` (the commit is the timestamp), then:

```bash
bash scripts/run_models.sh qwen15 && bash scripts/run_models.sh dsv2lite
```

Analysis (laptop, after copying `results/`): `run_validate_ablation.py --row-normalize` per model
as in `PREREG_MODELS.md`, plus `run_shared_analysis.py` for the two shared-expert models.
