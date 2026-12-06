# CALVIN

This page covers the data, training and evaluation for the CALVIN `task_ABC_D` world model. The action policy built
on it is described in [policy.md](policy.md). The README lists the commands step by step.

## Data

### 00: raw split to training H5 (`scripts/calvin/00_prepare_data.py`, `configs/calvin/data.yaml`)

Input: a raw CALVIN split, `task_ABC_D/{training,validation}/episode_XXXXXXX.npz` (one file per frame), and
`lang_annotations/auto_lang_ann.npy`. No-language preparation also requires `ep_start_end_ids.npy` to identify
trajectory resets. One pass writes the final H5; one worker per GPU in `--gpus` runs RAFT.
At least one GPU must be selected. Merging writes a temporary H5 and replaces the destination only after all
shards have been copied successfully; shards are deleted after that replacement.

Episodes, one file per set in `--out_dir` (both by default, one with `--mode lang` or `--mode nolang`):

- **lang** (`<split>_s128_h8_hsv_depth.h5`): one H5 episode per language annotation range, with `language` set to
  its annotation. CALVIN annotation ranges overlap each other, so frames can appear in several episodes.
- **nolang** (`<split>_nolang_s128_h8_hsv_depth.h5`): one H5 episode per maximal unannotated run **within one raw
  trajectory**, if that fragment has at least `--min_frames` frames (default 30). Filtering happens after splitting
  at resets. `language` is `""`, and `episodes.attrs["trajectory_bounded"]` is true. The two sets share no frame.

Each episode has attrs `start`, `end` (inclusive raw frame indices), `length` (T, the number of raw frames) and
`language`. For each camera `c` in {static, gripper}, its T raw frames become T-1 frames at 128×128:

| Key | Type | Content |
|---|---|---|
| `rgb_{c}_rgb` | uint8 `[T-1,128,128,3]` | RGB, `cv2.INTER_AREA` resize |
| `rgb_{c}_hsv` | float32 `[T-1,128,128,3]` | RAFT-large flow from frame t to frame min(t+8, T-1), run on the 128×128 frames in fp16 autocast, encoded as HSV |
| `depth_{c}_norm` | float32 `[T-1,128,128]` | simulator depth, `cv2.INTER_NEAREST` resize, per-frame min-max normalized to [0,1] |
| `rel_actions` | float64 `[T,7]` | CALVIN relative actions (policy targets) |
| `robot_obs` | float64 `[T,15]` | robot state (policy input) |

The flow is encoded as HSV:

- hue = flow angle / 2π
- S = V = |f| / max(max|f|, 8), where the max is over the frame, and the magnitude floor of 8 px equals the frame gap

At load time HSV is converted to RGB (`hsv_to_rgb`, identical to `matplotlib.colors.hsv_to_rgb`), and depth is
repeated to 3 channels. Flow remains float32 through storage, conversion and resizing; it is not quantized to
integer RGB values. When a different output resolution is requested, each cell is resized independently before
the grid is assembled, so interpolation cannot mix cameras or modalities. Output height must be a positive
multiple of 2 and width a positive multiple of 3.

VAE inputs are scaled to `[-1,1]` in float32, then cast to bf16. For the original CALVIN rounding order,
pass `--legacy_calvin_normalization` to `mwm.train` or `mwm.generate`: this casts to bf16 before scaling.
Use the same setting for training and inference.

RAFT fp16 outputs can vary with batch size and GPU. The config sets a batch size of 256.

**Historical artifact sizes** (frames per camera, and uncompressed size at 0.62 MB per frame for both cameras):

| File | Episodes | Frames | Size |
|---|---|---|---|
| `training_s128_h8_hsv_depth.h5` | 17,870 | 1,053,873 | ~656 GB |
| `training_nolang_s128_h8_hsv_depth.h5` | 6,746 | 1,079,560 | ~672 GB |
| `validation_s128_h8_hsv_depth.h5` | 1,087 | 63,706 | ~40 GB |

The historical no-language preparation ignored trajectory resets: 142 of the 6,746 inspected training episodes
cross a boundary. The corrected preparation changes that segmentation and its counts. Regenerate no-language
H5 files and derived artifacts in a new output directory for future training. Existing checkpoints from the paper retain the
old segmentation; this code correction does not retroactively repair their training data. Language-annotated
episodes are unchanged. Training and evaluation do not use a no-language validation file (historically 53
episodes, 92,410 frames).

Intersecting the inspected historical training ranges with the raw trajectory metadata and filtering fragments
at 30 frames gives 6,847 episodes and 1,078,859 stored frames per camera, with no trajectory crossings or annotated
frame overlap. These are metadata-derived counts; the corrected RGB/flow/depth H5 files have not been rebuilt.

### 01: text cache

Run `bash scripts/calvin/01_text_cache.sh` after preparing the CALVIN H5 files. It encodes each distinct
language instruction, the empty prompt, and the 34 instructions in `configs/calvin/eval_instructions.json`.
The script writes `data/calvin/text_cache.safetensors`, which the CALVIN configs use by default.

## Training samples

`mwm.data.calvin.CalvinWindows` turns H5 episodes into 17-frame clips:

- **Windows.** A window starts at every `stride`-th frame of every episode: stride 1 for training, 8 for validation and
  evaluation. A window that runs past the end of its episode repeats the episode's last frame.
- **Grid (2×3, 256×384).**

  |  | RGB | flow | depth |
  |---|---|---|---|
  | top row | `rgb_static_rgb` | `rgb_static_hsv` | `depth_static_norm` |
  | bottom row | `rgb_gripper_rgb` | `rgb_gripper_hsv` | `depth_gripper_norm` |

- **Frame 0 is RGB-only.** The flow and depth cells of frame 0 are zero, so the conditioning frame carries only the two
  camera images.
- **Latents.** Clips are VAE-encoded untiled during training, which gives `[48, 5, 16, 24]` latents. Latent frame 0 is
  the conditioning frame.

**Joint training set.** The reported run trains on `training_nolang_s128_h8_hsv_depth.h5` and
`training_s128_h8_hsv_depth.h5` together, 2,133,433 windows in total. No-language windows use the empty prompt `""`.
At 192 clips per step, one epoch is 11,112 steps.

## Training (`configs/calvin/train.yaml`)

| Setting | Value |
|---|---|
| Base model | Wan2.2-TI2V-5B, frozen; LoRA on DiT `q, k, v, o, ffn.0, ffn.2` |
| LoRA | rank 32, alpha 32, bf16 parameters |
| Optimizer | AdamW, lr 1e-4 (constant), weight decay 0.01 |
| Loss | flow-matching MSE × training weight; one timestep per batch from the 1000-step grid (shift 5); frame 0 target is 0 |
| Batch | 16 per GPU, gradient accumulation 1; reported run 12 GPUs = 192 |
| Precision | bf16 autocast (accelerate config), gradient checkpointing |
| Clips | 17 frames, 256×384, VAE batch 16, untiled |
| Validation | `validation_s128_h8_hsv_depth.h5` at stride 8 (8070 windows), every 2000 steps; logs `val_loss` and per-cell `val_loss/<view>` |
| Checkpoints | every 2000 steps, `step-N.safetensors` (LoRA weights only) |

`--resume step-N.safetensors` loads the LoRA weights and continues counting at N with a fresh AdamW state. Pass a
different `--seed` when resuming. Otherwise the run replays the data order and noise of its first batches.

## Optional video generation

Step 03 is an optional diagnostic for inspecting predicted videos. It is not an input to action-policy training
(step 04) or the closed-loop benchmark (step 05). Generation uses `configs/calvin/generate.yaml`.
GPU launch scripts respect `CUDA_VISIBLE_DEVICES`. With that variable set, `GPUS` selects indices within its
device list; otherwise it selects physical ids. The default is all visible GPUs.

1. **Windows.** One window every 8 frames of every episode in `validation_s128_h8_hsv_depth.h5` (8070 windows). The
   keys are `<h5 stem>/<episode>/<start>`. `--max_windows N` takes the first N in episode order.
2. **Generation** (`mwm.generate`). Frame 0 of the ground-truth clip (RGB cells only) is VAE-encoded as the
   conditioning latent, and the context comes from the text cache. Sampling settings:
   - 20 denoising steps by default (`--num_inference_steps`)
   - CFG scale 1, shift 5, seed 1
   - LoRA merged with alpha 1
   - one clip at a time, since bf16 kernels change with batch size
3. **Output.** Each clip is stored as `episodes/<key>/video` (float32 `[17,256,384,3]`, about 20 MB per clip) plus its
   latents. All 8070 windows take about 160 GB.

Generated clips can be inspected in the H5 output. Generation validates run provenance and merges only
consistent per-rank files. See [evaluation_integrity.md](evaluation_integrity.md) for resume and migration rules.
