# CALVIN action policy

The policy turns the CALVIN world model into a closed-loop controller. It reads WAN's internal features for the
current observation and predicts a chunk of 17 relative actions. It is trained on CALVIN `task_ABC_D` and evaluated
on the standard long-horizon benchmark in scene D.

**Inputs:** the static and gripper RGB frames, the 15-dim robot state, and the instruction. Simulator depth and
scene state are never read. **Output:** 17 × 7 relative actions (the last dimension is the gripper, sent as ±1).

**VAE preprocessing:** observations now scale to `[-1,1]` in float32 before casting to bf16. The old CALVIN
implementation cast before scaling. Use `--legacy_calvin_normalization` to select that order.

## Training recipe

| Setting | Value |
|---|---|
| Backbone | Wan2.2-TI2V-5B, block 29; continued rank-64 LoRA on q/k/v/o/ffn.0/ffn.2 |
| Initialization | CALVIN rank-32 video LoRA `step-64000`; copy A rows/B columns, extra A random and extra B zero, scale 1 |
| Head | 6 layers, width 768, 12 heads; 16 pooled language tokens; 256 bins; 17-action chunk |
| Feature projection | Linear(3072,768), GELU, Linear(768,768) |
| State | Raw 15-dimensional state plus 4 Fourier bands |
| WAN future noise | Fresh CPU float32 noise per training sample; generator seed `seed*1000+17+rank`; fixed seed 42 for validation/inference |
| Optimization | Head lr 3e-4, decay 0.05; LoRA lr 1e-4, decay 0; cosine OneCycleLR, 150-step warmup, **40,000-step schedule** |
| Batch | 4 windows/GPU × 4 GPUs × 4 accumulation = 64 windows; 2 shifted views per window |
| Augmentation | Native-frame shift 4 px; two views; symmetric KL weight 1.0 |
| EMA | Head and LoRA, decay min(0.999, (1+step)/(10+step)) |
| Seed | 31337 |
| Validation/archive | Every 2,000 steps; 960 of 1,500 validation windows, stride 8, batch 16 |

```bash
bash scripts/calvin/04_train_policy.sh
# Two GPUs, same effective batch:
NUM_GPUS=2 bash scripts/calvin/04_train_policy.sh --gradient_accumulation_steps 8
# Inspect resolved options without data, model weights or GPUs:
python -m mwm.policy.train --config configs/calvin/policy_train.yaml --dry_run
```

Outputs go to `outputs/calvin_policy_best/`. `last.safetensors` holds the better raw/EMA weights at
latest validation, `best.safetensors` minimizes validation MSE, and `step-N.safetensors` preserves the
selected weights at that step. Separate `step-N-raw.safetensors` and `step-N-ema.safetensors` preserve
both alternatives. The example below evaluates the step-16,000 archive. That step was selected using scene-D results.
**Do not set max_steps to 16,000 to reproduce it**: that changes the learning-rate trajectory before step 16,000.

## Model

**Backbone features** (`mwm/policy/backbone.py`):

1. The two camera frames are resized to 128×128 (`cv2.INTER_AREA`). They fill the RGB column of the 2×3 grid; the
   flow and depth cells stay black, exactly like frame 0 of the video model.
2. The grid is VAE-encoded to a first-frame latent `[48,1,16,24]`.
3. That latent goes to latent frame 0 of a 17-frame clip. The other 4 latent frames use fresh per-sample noise
   during best-recipe training and fixed seed-42 noise during validation and rollout.
4. The DiT runs one pass at the first denoising step (t = 1000) with the instruction's T5 context. The output of
   block 29 (the last block), `[5 frames, 96 tokens, 3072]`, is the feature map: the observation plus WAN's first
   guess of the future.

The DiT carries a rank-64 LoRA on `q, k, v, o, ffn.0, ffn.2` of every block. It starts from the rank-32 CALVIN
video LoRA (`step-64000`): the pretrained A rows and B columns are copied, extra A rows keep their random
initialization, and extra B columns are zero. With alpha equal to rank, the initial update is identical to
the pretrained rank-32 update. The adapter keeps training through the action loss. It stays in float32 and
runs under bf16 autocast during training and inference; merging it into bf16 weights changes the features.

**Head** (`mwm/policy/head.py`): a 6-layer, 768-wide transformer (12 heads) with full
self-attention over:

- 16 language tokens: the 512-position T5 context average-pooled to 16 slots
- 480 feature tokens: Linear(3072,768) → GELU → Linear(768,768) (`feature_mlp 1`)
- 1 state token: the raw 15-dimensional robot state plus four Fourier bands, sin/cos(2^k·π·x) for k = 0…3,
  projected to width 768 (`state_fourier 4`)
- 17 learned action queries

Each action query is read out as a classification over 256 uniform bins on [-1, 1] per action dimension. The
training loss is the cross-entropy against the bin holding the target. At inference each dimension takes its most
likely bin's centre: one forward pass, no sampling.
Action targets must be finite. Paired consistency requires an even, nonempty batch and a finite, nonnegative weight.

## Data

`mwm.policy.data.PolicyWindows` reads `training_s128_h8_hsv_depth.h5` (language episodes only; the no-language
episodes are not used) as written by `scripts/calvin/00_prepare_data.py`:

- **Windows.** `(episode, start)` for every `start` in `0 … length − 17`: 785,823 training windows at stride 1.
- **Sample.** The two RGB frames at `start`, `rel_actions[start : start+17]`, `robot_obs[start]`, the instruction.
- **Shift augmentation** (training only). The frames are read at native resolution from the raw CALVIN split
  (`--native_dir`, `episode_XXXXXXX.npz`; H5 frame `start` of an episode is raw frame `attrs["start"] + start`):
  static 200×200, gripper 84×84. Each is replicate-padded by 4 px (static) or 2 px (gripper, the same fraction of its
  width), cropped back to its size at a uniformly random offset, then resized to 128×128 with `cv2.INTER_AREA`
  (`mwm.policy.data.random_shift`). Every window is drawn twice with independent shifts (`--aug_views 2`).
- **Validation.** `validation_s128_h8_hsv_depth.h5` at stride 8 (6,774 windows), 1,500 kept evenly spaced, of which
  960 evenly spaced windows are scored in fixed batches of 16. Batch b goes to rank b mod world size, so the score
  does not depend on the GPU count.

**Why training needs the raw CALVIN split as well as the H5.** The H5 files only hold frames already resized to
128×128, but the shift augmentation is defined on the native frames: pad and crop at 200×200 (static) or 84×84
(gripper), *then* resize. Shifting the 128×128 frames instead would move the image by a different, non-integer amount
in native pixels and interpolate it differently, so it would change the training augmentation. Training therefore reads the two RGB frames of each window from `task_ABC_D/training/episode_XXXXXXX.npz`
(`--native_dir`, `data/calvin/task_ABC_D/training` in the config); everything else (actions, state, validation)
still comes from the H5. The raw split is the one step 00 converts, so keep it on disk after conversion. Only training
needs it: validation, evaluation and inference never shift and read nothing but the H5 or the simulator. Training
without it requires turning the augmentation off (`--aug_shift 0 --aug_views 1 --pair_consistency 0`), which disables paired-view training.

## Optional video diagnostics

CALVIN step 03 generates world-model videos as an optional diagnostic and can be skipped when training or
evaluating the action policy. Neither `mwm.policy.train` nor `mwm.policy.evaluate` needs generated H5 predictions.
See the [CALVIN video workflow](calvin.md#optional-video-generation) for generation details.

## Training checkpoints

Use the commands and settings in [Training recipe](#training-recipe). The effective
batch is checked against 64 windows per optimizer step, before the two shifted views are expanded.
The head is DDP-wrapped; LoRA gradients are averaged separately, and their joint gradient norm is
clipped to 1. Training uses bf16 autocast and DiT gradient checkpointing.
Epoch-end partial accumulation groups are normalized by their actual number of microbatches. Empty training
loaders and validation selections are rejected.

`best.safetensors` is chosen by validation MSE. Archives preserve selected, raw and EMA weights every 2,000 steps.

## Evaluation (`configs/calvin/policy_eval.yaml`, `scripts/calvin/05_evaluate_policy.sh`)

The official CALVIN long-horizon protocol:

- 1000 chains of 5 subtasks from `calvin_agent.evaluation.multistep_sequences.get_sequences`
- at most 360 env steps per subtask
- the instruction is the first validation annotation of the task (`configs/calvin/eval_instructions.json`)
- the score is `avg_seq_len`, the mean number of subtasks completed in a row

CALVIN draws the chains for a given count, so `--episodes 8` evaluates 8 different chains, not the first 8 of the
1000. For a quick check that matches the full benchmark, keep `--episodes 1000` and run one shard of many
(`--num_shards 250 --shard_id 0` runs chains 0, 250, 500 and 750).

The agent plans a 17-step chunk, executes the first 12 actions, then replans. The gripper is sent as +1 if its predicted value is
positive, else −1.

```bash
# New best-recipe training output (requires completing training through step 16000):
# Set SHARDS_PER_GPU (default 1, ~11–12 GB/shard) and GPUS according to your hardware.
SHARDS_PER_GPU=1 bash scripts/calvin/05_evaluate_policy.sh outputs/calvin_policy_best/step-16000.safetensors \
  outputs/calvin_policy_best/eval_step16000_exec12 --execute_steps 12
# Inference-only alternative; keep results separate because the rollout setting changes:
SHARDS_PER_GPU=1 bash scripts/calvin/05_evaluate_policy.sh outputs/calvin_policy_best/step-16000.safetensors \
  outputs/calvin_policy_best/eval_step16000_exec15 --execute_steps 15
```

Each output directory is bound to an immutable `run.json` manifest. Resume rejects changed checkpoint contents,
contexts, simulator inputs, sequences or settings; aggregation validates result identity and requires the exact
expected sequence IDs. Use `--aggregate --allow_partial` only for a labelled partial report. Legacy result files
must be rerun in a new directory. See [evaluation_integrity.md](evaluation_integrity.md) for details.

**Reproducibility.** Every chain depends only on its own id:

- a fresh simulator is built per chain, because pybullet keeps state across `reset`
- torch, numpy and `random` are seeded from `(242 · 1000003 + id) mod 2^31`
- GPU kernels run in deterministic mode
- CALVIN's initial-condition hash (`pyhash.fnv1_32`) is replaced by a bit-exact pure-Python version, because the C
  extension does not build on recent Pythons and shims that differ from it move the blocks

On the same GPU model and software, a re-run reproduces every action (each `seq_NNNNN.json` records a hash of all
actions). Across GPU models, minor floating-point differences can change rollouts and `avg_seq_len`: for example,
re-running MWMs-Plus (step 16,000, `execute_steps=12`) on an NVIDIA RTX A5000 reproduces all 1,000 action hashes and
`4.743`, whereas an RTX 5090 yields `4.721` (`-0.022`, within the `0.025` standard error, with 907/1,000 chains matching
exactly).

**Setup.** Clone CALVIN with its `calvin_env` submodule to `third_party/calvin`
(`git clone --recurse-submodules https://github.com/mees/calvin third_party/calvin`) and `pip install -e ".[calvin]"`.
Nothing from CALVIN is pip-installed: `calvin_env` and `calvin_models` are put on the path, and the evaluation stubs
the modules it does not need (MCIL, rendering helpers, `pyhash`). The simulator is defined by the
`.hydra/merged_config.yaml` of CALVIN's validation split; a copy ships in `assets/calvin/env` (`--env_config`), so the
benchmark needs no CALVIN data.
