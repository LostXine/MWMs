# Third-party notices

This repository is released under the MIT License (see `LICENSE`). It adapts code from, and depends on, the projects
below, which keep their own licenses. Where a license could not be checked from a local copy of the project, this file
says "see upstream".

## Code adapted into this repository

### DiffSynth-Studio
- Source: https://github.com/modelscope/DiffSynth-Studio
- License: Apache License 2.0. The full text is in [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt), copied from
  DiffSynth-Studio's `LICENSE` (the standard Apache 2.0 text with the appendix line `Copyright [2023] [Zhongjie Duan]`).
  DiffSynth-Studio has no `NOTICE` file.
- Use: `mwm/models/dit.py`, `vae.py`, `text_encoder.py`, `scheduler.py` and `lora.py`, and `mwm/pipeline.py`, are
  adapted from DiffSynth-Studio's Wan video modules (`wan_video_dit.py`, `wan_video_vae.py`,
  `wan_video_text_encoder.py`, `wan_prompter.py`, `FlowMatchScheduler`, the Wan video pipeline, the trainer's LoRA
  injection and `GeneralLoRALoader`). They are reduced to the Wan2.2-TI2V-5B path and modified. Each of these files
  starts with a comment that names the source and the license.

### CALVIN
- Source: https://github.com/mees/calvin (MIT License, Copyright (c) 2021 Oier Mees)
- Use: `assets/calvin/env/.hydra/merged_config.yaml` is a copy with relative recording directories of the simulator configuration shipped with
  CALVIN's `task_ABC_D/validation` split. `configs/calvin/eval_instructions.json` lists the first entry of each task
  in CALVIN's `new_playtable_validation.yaml`. `mwm/policy/evaluate.py` follows CALVIN's evaluation protocol and
  re-implements the `pyhash.fnv1_32` hash it uses; CALVIN itself is imported from a separate checkout.

### Wan2.2
- Source: https://github.com/Wan-Video/Wan2.2
- Code license: see upstream. The DiffSynth-Studio Wan modules above implement the Wan architecture.

## Models and weights (downloaded separately, not redistributed)

### Wan2.2-TI2V-5B
- Source: https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B
- License: Apache License 2.0, as declared in the model card (`license: apache-2.0`) of the downloaded repository
- Includes the DiT, the Wan2.2 VAE and the umT5-XXL text encoder weights. The CALVIN LoRA adapters use these weights.

### umT5-XXL tokenizer
- Distributed inside the Wan2.2-TI2V-5B repository as `google/umt5-xxl/`, which the model card's Apache-2.0
  declaration covers.
- Original: https://huggingface.co/google/umt5-xxl, license: see upstream.

### RAFT optical flow (torchvision)
- Source: https://github.com/pytorch/vision, `torchvision.models.optical_flow.raft_large`
- License: BSD 3-Clause (checked against the installed torchvision `LICENSE`)
- Use: CALVIN flow (`mwm/data/modalities.py`). The pretrained `Raft_Large_Weights` are downloaded by
  torchvision; weight terms: see upstream.

## Datasets

- CALVIN: https://github.com/mees/calvin

## Python dependencies

Installed dependencies such as PyTorch, accelerate, PEFT, transformers and safetensors are used as libraries and are
not vendored. See each package's license.
