#!/usr/bin/env bash
# Optional: generate CALVIN validation clips with one process per GPU, then merge the per-rank H5 files.
# Usage: scripts/calvin/03_generate.sh <step-N.safetensors> <output.h5> [extra mwm.generate flags]
# GPUS="0,1" selects visible GPU indices (physical ids without CUDA_VISIBLE_DEVICES; default: all visible).
# Re-running resumes: finished windows are skipped.
set -euo pipefail
LORA=$1; OUTPUT=$2; shift 2
CONFIG=${CONFIG:-configs/calvin/generate.yaml}
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
resolve_gpus "${GPUS:-}"
WORLD_SIZE=${#GPU_LIST[@]}

pids=()
for RANK in "${!GPU_LIST[@]}"; do
  CUDA_VISIBLE_DEVICES=${GPU_LIST[$RANK]} python -m mwm.generate --config "$CONFIG" --lora "$LORA" \
    --output "$OUTPUT" --rank "$RANK" --world_size "$WORLD_SIZE" "$@" &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then
  echo "A generation rank failed; parts were kept for resume, and no merge was attempted." >&2
  exit "$status"
fi
python -m mwm.generate --config "$CONFIG" --output "$OUTPUT" --merge
exit $status
