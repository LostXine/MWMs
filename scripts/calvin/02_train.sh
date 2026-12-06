#!/usr/bin/env bash
# LoRA training on CALVIN with configs/calvin/train.yaml; extra flags override the config, e.g. --batch_size 8.
#
# One machine:  bash scripts/calvin/02_train.sh
# Reported run (3 machines x 4 GPUs), on every machine:
#   ACCELERATE_CONFIG=configs/accelerate/multi_node.yaml \
#   LAUNCH_ARGS="--machine_rank $MACHINE_RANK --main_process_ip $MAIN_PROCESS_IP" bash scripts/calvin/02_train.sh
# GPU memory per process: DiT + LoRA + AdamW 9.8 GiB and the VAE 1.3 GiB, plus activations (~0.6 GiB per clip with
# gradient checkpointing): batch 1 needs a 16 GB GPU, the reported batch 16 fits 24 GB (RTX A5000).
set -euo pipefail

accelerate launch --config_file "${ACCELERATE_CONFIG:-configs/accelerate/single_node.yaml}" ${LAUNCH_ARGS:-} \
    -m mwm.train --config configs/calvin/train.yaml "$@"
