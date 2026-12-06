#!/usr/bin/env bash
# GPU_LIST contains physical devices; GPU_ARGS contains producer selectors in the current visibility mask.
# An explicit selector is a logical index when CUDA_VISIBLE_DEVICES is set, otherwise a physical device id.
resolve_gpus() {
  local requested=${1:-} selector index
  local visible=() selectors=()
  GPU_LIST=(); GPU_ARGS=()
  requested=${requested//[[:space:]]/}
  if [[ ${CUDA_VISIBLE_DEVICES+x} ]]; then
    local mask=${CUDA_VISIBLE_DEVICES//[[:space:]]/}
    [[ -n "$mask" && "$mask" != -1 ]] || { echo "CUDA_VISIBLE_DEVICES exposes no GPUs" >&2; return 2; }
    IFS=, read -ra visible <<< "$mask"
    if [[ -n "$requested" ]]; then
      IFS=, read -ra selectors <<< "$requested"
    else
      selectors=("${!visible[@]}")
    fi
    for selector in "${selectors[@]}"; do
      [[ $selector =~ ^[0-9]+$ ]] || { echo "GPU selector '$selector' must index CUDA_VISIBLE_DEVICES" >&2; return 2; }
      index=$((10#$selector))
      (( index < ${#visible[@]} )) || { echo "GPU selector '$selector' is outside CUDA_VISIBLE_DEVICES" >&2; return 2; }
      GPU_LIST+=("${visible[$index]}"); GPU_ARGS+=("$index")
    done
  else
    if [[ -z "$requested" ]]; then
      requested=$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,) || return
    fi
    IFS=, read -ra GPU_LIST <<< "$requested"
    GPU_ARGS=("${GPU_LIST[@]}")
  fi
  [[ ${#GPU_LIST[@]} -gt 0 ]] || { echo "no GPUs selected" >&2; return 2; }
  for selector in "${GPU_LIST[@]}"; do
    [[ -n "$selector" && "$selector" != -1 ]] || { echo "invalid GPU selection" >&2; return 2; }
  done
}
