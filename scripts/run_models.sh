#!/usr/bin/env bash
# Second-model runs (PREREG_MODELS.md): smoke test, profiles (probe seed 0) and pruning fingerprints
# (probe seed 6, the same questions as the OLMoE sweep) for one model. Stops at the first failure.
#
#   bash scripts/run_models.sh qwen15      # Qwen1.5-MoE-A2.7B      (~1-1.5 h)
#   bash scripts/run_models.sh dsv2lite    # DeepSeek-V2-Lite       (~1-1.5 h)
#   bash scripts/run_models.sh gptoss      # gpt-oss-20b, dequantised to bf16 (~1 h)
#   bash scripts/run_models.sh qwen3       # Qwen3-30B-A3B, official FP8 (~2.5-3 h)
#   bash scripts/run_models.sh olmoefp8    # OLMoE quantised to FP8 on load, layers 4 8 12 (~25 min)
#   SMOKE_ONLY=1 bash scripts/run_models.sh qwen15   # only the smoke test
#   PROFILES=results/<run>_profiles bash scripts/run_models.sh gptoss   # reuse finished profiles,
#                                                                      # run only the ablations
# Batch size only sets how many questions share a forward pass (right padding, per-token sums), so it
# changes results only at floating-point noise level. gpt-oss (201k vocabulary, ~39 GiB of bf16
# weights) runs out of GPU memory at batch 8 and uses 2; Qwen3 uses 4 as a precaution.
# Times are rough estimates scaled from OLMoE (~6 min per layer); the smoke test prints the real
# forward time.
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-}" in
  qwen15)   MODEL=Qwen/Qwen1.5-MoE-A2.7B;      LAYERS="0 6 12 18 23"; QUANT=none; BS=8 ;;
  dsv2lite) MODEL=deepseek-ai/DeepSeek-V2-Lite; LAYERS="1 7 13 20 26"; QUANT=none; BS=8 ;;
  gptoss)   MODEL=openai/gpt-oss-20b;           LAYERS="0 6 12 18 23"; QUANT=none; BS=2 ;;
  qwen3)    MODEL=Qwen/Qwen3-30B-A3B-FP8;       LAYERS="0 12 24 36 47"; QUANT=none; BS=4 ;;
  # PREREG_FP8.md: OLMoE quantised to FP8 on load, against the bf16 sweep (same questions, batch 8).
  olmoefp8) MODEL=allenai/OLMoE-1B-7B-0924;     LAYERS="4 8 12";        QUANT=fp8;  BS=8 ;;
  *) echo "usage: $0 qwen15|dsv2lite|gptoss|qwen3|olmoefp8"; exit 2 ;;
esac

# The OLMoE sweep's exclusions: seed 6 then yields exactly the sweep's questions.
EX=(results/20261121T141434_profiles/probe_manifest.json results/20261123T154907_ablation_L8/probe_manifest.json)
for f in "${EX[@]}"; do [ -f "$f" ] || { echo "missing $f (run from the VM copy of the repo)"; exit 1; }; done

LOG=results/logs; mkdir -p "$LOG"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
read -r -a LS <<< "$LAYERS"
if [ -n "${PROFILES:-}" ]; then
  for L in "${LS[@]}"; do [ -f "$PROFILES/profiles_L$L.npz" ] || { echo "missing $PROFILES/profiles_L$L.npz"; exit 1; }; done
  echo "== reusing profiles in $PROFILES"
else
echo "== smoke $MODEL"
N=${#LS[@]}   # smoke-test the first, middle and last layer
python scripts/smoke_model.py --model "$MODEL" --quant "$QUANT" --layers "${LS[0]}" "${LS[$((N / 2))]}" "${LS[$((N - 1))]}" 2>&1 | tee "$LOG/smoke_$1.log"
[ "${SMOKE_ONLY:-0}" = 1 ] && exit 0

echo "== profiles $MODEL layers $LAYERS"
python scripts/run_profiles.py --model "$MODEL" --quant "$QUANT" --layers "${LS[@]}" --batch-size "$BS" \
    --n-per-axis 64 --probe-seed 0 2>&1 | tee "$LOG/profiles_$1.log"
fi
for L in "${LS[@]}"; do
  echo "== ablation $MODEL layer $L"
  python scripts/run_ablation.py --model "$MODEL" --quant "$QUANT" --layer "$L" --batch-size "$BS" \
      --n-per-axis 64 --probe-seed 6 --exclude-manifest "${EX[@]}" 2>&1 | tee "$LOG/ablation_$1_L$L.log"
done
echo "== done $MODEL"
