#!/usr/bin/env bash
# Encode CALVIN H5 prompts and benchmark instructions. The CALVIN configs use this cache.
#   bash scripts/calvin/01_text_cache.sh
set -euo pipefail
H5=${H5:-data/calvin/task_ABC_D_h5}

python -m mwm.data.text_cache --model_root "${MODEL_ROOT:-models}" --output data/calvin/text_cache.safetensors \
    --h5 "$H5"/training_s128_h8_hsv_depth.h5 "$H5"/validation_s128_h8_hsv_depth.h5 \
    --extra_prompts configs/calvin/eval_instructions.json
