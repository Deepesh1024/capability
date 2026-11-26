#!/usr/bin/env bash
# Substitution runs (PREREG_SUBSTITUTION.md): one pass over the profile questions per model, same
# layers and batch sizes as the profile and pruning runs. Stops at the first failure.
#
#   bash scripts/run_substitution.sh qwen3      # the primary test (~15 min after download)
#   bash scripts/run_substitution.sh all        # qwen3, then olmoe, qwen15, dsv2lite, gptoss
set -euo pipefail
cd "$(dirname "$0")/.."
LOG=results/logs; mkdir -p "$LOG"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

one() {
  case "$1" in
    olmoe)    MODEL=allenai/OLMoE-1B-7B-0924;     LAYERS="0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15"; BS=8 ;;
    qwen15)   MODEL=Qwen/Qwen1.5-MoE-A2.7B;      LAYERS="0 6 12 18 23"; BS=8 ;;
    dsv2lite) MODEL=deepseek-ai/DeepSeek-V2-Lite; LAYERS="1 7 13 20 26"; BS=8 ;;
    gptoss)   MODEL=openai/gpt-oss-20b;           LAYERS="0 6 12 18 23"; BS=2 ;;
    qwen3)    MODEL=Qwen/Qwen3-30B-A3B-FP8;       LAYERS="0 12 24 36 47"; BS=4 ;;
    *) echo "usage: $0 qwen3|olmoe|qwen15|dsv2lite|gptoss|all"; exit 2 ;;
  esac
  read -r -a LS <<< "$LAYERS"
  echo "== substitution $MODEL layers $LAYERS"
  python scripts/run_substitution.py --model "$MODEL" --layers "${LS[@]}" --batch-size "$BS" \
      --n-per-axis 64 --probe-seed 0 2>&1 | tee "$LOG/subst_$1.log"
  grep -q "^ALL OK" "$LOG/subst_$1.log" || { echo "substitution run for $1 failed"; exit 1; }
}

if [ "${1:-}" = all ]; then
  for m in qwen3 olmoe qwen15 dsv2lite gptoss; do one "$m"; done
else
  one "${1:-}"
fi
echo "== done"
