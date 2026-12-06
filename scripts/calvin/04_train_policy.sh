#!/usr/bin/env bash
# Train the CALVIN action policy with configs/calvin/policy_train.yaml; extra flags override the config.
#   bash scripts/calvin/04_train_policy.sh                       (4 GPUs, the best recipe)
#   NUM_GPUS=2 bash scripts/calvin/04_train_policy.sh --gradient_accumulation_steps 8   (same 64 windows per step)
# Checkpoints: last/best plus step-N archives (selected, raw and EMA). Four windows x two views per GPU.
# Reads native frames from the raw CALVIN training split (native_dir). CONFIG can select another training config.
set -euo pipefail

accelerate launch --config_file "${ACCELERATE_CONFIG:-configs/accelerate/single_node.yaml}" \
    --num_processes "${NUM_GPUS:-4}" --mixed_precision bf16 ${LAUNCH_ARGS:-} \
    -m mwm.policy.train --config "${CONFIG:-configs/calvin/policy_train.yaml}" "$@"
