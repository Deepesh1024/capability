#!/usr/bin/env bash
# Second-model runs (PREREG_MODELS.md): smoke test, profiles (probe seed 0) and pruning fingerprints
# (probe seed 6, the same questions as the OLMoE sweep) for one model. Stops at the first failure.
#
#   bash scripts/run_models.sh qwen15      # Qwen1.5-MoE-A2.7B      (~1-1.5 h)
#   bash scripts/run_models.sh dsv2lite    # DeepSeek-V2-Lite       (~1-1.5 h)
#   bash scripts/run_models.sh gptoss      # gpt-oss-20b, dequantised to bf16 (~1 h)
#   bash scripts/run_models.sh qwen3       # Qwen3-30B-A3B, official FP8 (~2.5-3 h)
#   SMOKE_ONLY=1 bash scripts/run_models.sh qwen15   # only the smoke test
# Times are rough estimates scaled from OLMoE (~6 min per layer); the smoke test prints the real
# forward time.
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-}" in
  qwen15)   MODEL=Qwen/Qwen1.5-MoE-A2.7B;      LAYERS="0 6 12 18 23"; QUANT=none ;;
  dsv2lite) MODEL=deepseek-ai/DeepSeek-V2-Lite; LAYERS="1 7 13 20 26"; QUANT=none ;;
  gptoss)   MODEL=openai/gpt-oss-20b;           LAYERS="0 6 12 18 23"; QUANT=none ;;
  qwen3)    MODEL=Qwen/Qwen3-30B-A3B-FP8;       LAYERS="0 12 24 36 47"; QUANT=none ;;
  *) echo "usage: $0 qwen15|dsv2lite|gptoss|qwen3"; exit 2 ;;
esac

# The OLMoE sweep's exclusions: seed 6 then yields exactly the sweep's questions.
EX=(results/20261121T141434_profiles/probe_manifest.json results/20261123T154907_ablation_L8/probe_manifest.json)
for f in "${EX[@]}"; do [ -f "$f" ] || { echo "missing $f (run from the VM copy of the repo)"; exit 1; }; done

LOG=results/logs; mkdir -p "$LOG"
read -r -a LS <<< "$LAYERS"
echo "== smoke $MODEL"
python scripts/smoke_model.py --model "$MODEL" --quant "$QUANT" --layers "${LS[0]}" "${LS[2]}" "${LS[4]}" 2>&1 | tee "$LOG/smoke_$1.log"
[ "${SMOKE_ONLY:-0}" = 1 ] && exit 0

echo "== profiles $MODEL layers $LAYERS"
python scripts/run_profiles.py --model "$MODEL" --quant "$QUANT" --layers "${LS[@]}" \
    --n-per-axis 64 --probe-seed 0 2>&1 | tee "$LOG/profiles_$1.log"
for L in "${LS[@]}"; do
  echo "== ablation $MODEL layer $L"
  python scripts/run_ablation.py --model "$MODEL" --quant "$QUANT" --layer "$L" \
      --n-per-axis 64 --probe-seed 6 --exclude-manifest "${EX[@]}" 2>&1 | tee "$LOG/ablation_$1_L$L.log"
done
echo "== done $MODEL"
