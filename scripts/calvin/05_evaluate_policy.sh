#!/usr/bin/env bash
# Closed-loop CALVIN evaluation, sharded over GPUs, then the summary (avg_seq_len) in <output_dir>/summary.json.
# Usage: scripts/calvin/05_evaluate_policy.sh <policy.safetensors> <output_dir> [extra mwm.policy.evaluate flags]
# GPUS="0,1" selects visible GPU indices (physical ids without CUDA_VISIBLE_DEVICES; default: all visible).
# SHARDS_PER_GPU (default 1, ~11–12 GB each) sets the processes per GPU (e.g., 2 on 24 GB GPUs).
# Re-running resumes: finished chains are skipped.
set -euo pipefail
CHECKPOINT=$1; OUTPUT=$2; shift 2
CONFIG=${CONFIG:-configs/calvin/policy_eval.yaml}
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
resolve_gpus "${GPUS:-}"
PER_GPU=${SHARDS_PER_GPU:-1}
[[ $PER_GPU =~ ^[1-9][0-9]*$ ]] || { echo "SHARDS_PER_GPU must be positive" >&2; exit 2; }
NUM_SHARDS=$(( ${#GPU_LIST[@]} * PER_GPU ))
mkdir -p "$OUTPUT"

pids=()
for (( s = 0; s < NUM_SHARDS; s++ )); do
  GPU=${GPU_LIST[$(( s / PER_GPU ))]}
  CUDA_VISIBLE_DEVICES=$GPU EGL_VISIBLE_DEVICES=$GPU python -m mwm.policy.evaluate --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" --output_dir "$OUTPUT" --shard_id "$s" --num_shards "$NUM_SHARDS" "$@" \
    > "$OUTPUT/shard$s.log" 2>&1 &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then
  echo "A policy shard failed; results were kept for resume, and no summary was written." >&2
  exit "$status"
fi
python -m mwm.policy.evaluate --config "$CONFIG" --checkpoint "$CHECKPOINT" --output_dir "$OUTPUT" --aggregate "$@"
exit $status
