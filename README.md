# Motion World Models for Robot Control

**[Xiang Li](https://xxli.me/), [Yichi Zhang](https://scholar.google.com/citations?user=HOCyXzsAAAAJ&hl), [Kanchana Ranasinghe](https://kahnchana.github.io/), [Ryan Burgert](https://ryanndagreat.github.io/), [Michael S. Ryoo](http://michaelryoo.com/)**  
Stony Brook University

[![Papers with Code: #2 on CALVIN ABC→D](https://paperswithcode.co/api/v1/papers/2612.41448/leaderboard-badge.svg?eval=55222&live=1)](https://paperswithcode.co/api/v1/papers/2612.41448/leaderboard-badge-link?eval=55222)

[![Real-robot rollouts: Galaxea A1X pot placement and xArm7 apple pick and place](https://lostxine.github.io/MWMs/assets/xarm/hero_a1x_xarm_merged.jpg)](https://lostxine.github.io/MWMs/assets/xarm/hero_a1x_xarm_merged.mp4)

*Click the preview above to watch the real-robot rollout video (Galaxea A1X pot placement and xArm7 apple pick-and-place): recorded camera views at 1× speed (top) and offline Motion Dreamer predictions of RGB, motion, and depth tiled across views (bottom).*

[Paper](https://arxiv.org/abs/2612.41448) · [Project Page](https://lostxine.github.io/MWMs/) · [Checkpoints (Hugging Face)](https://huggingface.co/variante/MWMs-CALVIN)

Official implementation of **Motion World Models for Robot Control**, covering the CALVIN
**Motion Dreamer** (Stage 1 multimodal video world model) and **Action Expert** (Stage 2 closed-loop policy,
MWMs / MWMs-Plus).

## Training Pipeline

![Two-stage MWM training pipeline](https://lostxine.github.io/MWMs/assets/figures/method_overview.png)

MWMs are trained in two stages while keeping the base [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) DiT, VAE, and text encoder frozen:

- **Stage 1 — Multimodal Video Adaptation (Motion Dreamer):** Fine-tunes the DiT with LoRA via latent flow matching on view-tiled clips that jointly pack camera views with RGB, dense pixel motion (HSV optical flow), and relative depth, conditioned on frame-0 RGB only.
- **Stage 2 — Joint Policy Training (MWMs / MWMs-Plus):** Jointly updates the transformer **Action Expert** and the Stage 1 LoRA on demonstrated action chunks (256 uniform bins per action dimension) with cross-entropy loss and EMA over both modules. **MWMs-Plus** additionally expands the LoRA rank (preserving the initial Stage 1 output), adds Fourier state encodings, resamples future latent noise during training, and adds a symmetric KL consistency loss over paired shifted views.
- **Control-time inference:** Runs one DiT forward pass to extract internal features and directly decodes an action chunk — no video frames are decoded.

## Install

Python 3.10 or newer, and a CUDA build of PyTorch. This source package requires CALVIN data and Wan weights for training. The quickstart generates the text cache and checkpoints locally.

> **Pretrained checkpoints.** The three CALVIN checkpoints are available on Hugging Face at
> [variante/MWMs-CALVIN](https://huggingface.co/variante/MWMs-CALVIN):
> - **Base MWMs Wan2.2 LoRA** (`motion_dreamer_calvin_lora.safetensors`, ~161 MB): Stage 1 Motion Dreamer (`step-64000`)
> - **MWMs** (`mwms_calvin.safetensors`, ~523 MB): fine-tuned from the base MWMs Wan2.2 LoRA; contains both stages (continued rank-32 Motion Dreamer LoRA + Action Expert weights; `4.625` on CALVIN ABC→D)
> - **MWMs-Plus** (`mwms_plus_calvin.safetensors`, ~846 MB): fine-tuned from the base MWMs Wan2.2 LoRA; contains both stages (continued rank-64 Motion Dreamer LoRA + Action Expert weights; `4.743` on RTX A5000 / `4.721` on RTX 5090)
>
> ```bash
> hf download variante/MWMs-CALVIN --local-dir models/MWMs-CALVIN
> ```
>
> When evaluating these released checkpoints, pass `--legacy_calvin_normalization` to match the historical VAE normalization order used during their training. All checkpoints can also be reproduced locally with steps 02 and 04 below.

After cloning or downloading this repository, run the following commands from its root directory:

```bash
pip install -e .              # core: training, generation, CALVIN data preparation
pip install -e ".[calvin]"    # + CALVIN simulator dependencies for the closed-loop policy benchmark
pip install -e ".[dev]"       # + pytest; run the CPU-only tests with: pytest tests/
```

All workflows can run in a single Python environment. The scripts import `mwm`, so install the package before you run them.

**Wan2.2-TI2V-5B weights.** Commands that load Wan components use `--model_root models`, which must contain `Wan-AI/Wan2.2-TI2V-5B/`
(DiT shards, `Wan2.2_VAE.pth`, `models_t5_umt5-xxl-enc-bf16.pth` and the `google/umt5-xxl` tokenizer):

```bash
hf download Wan-AI/Wan2.2-TI2V-5B --local-dir models/Wan-AI/Wan2.2-TI2V-5B
```

## GPU memory

| Job | GPU memory | Notes |
|---|---|---|
| Text cache (umT5 encoder, one prompt at a time) | 12 GB | peak 11.6 GB |
| Generation, batch 1 | 12 GB | two passes: sample all latents, free the DiT, then decode |
| CALVIN LoRA training (VAE encodes on the fly), batch 1 | 16 GB | DiT + LoRA + AdamW 9.8 GiB, VAE 1.3 GiB, plus activations |
| CALVIN LoRA training, batch 16 (reported run) | 24 GB | RTX A5000 |
| CALVIN policy training, best rank 64, 4 windows × 2 views | 24 GB (reported run) | full retraining of this packaged code has not been re-run |
| CALVIN policy benchmark, one shard | ~11–12 GB | two shards per 24 GB RTX A5000 in the reported runs |

### Inference speed

We measured **MWMs-Plus** on an idle RTX 5090 with PyTorch 2.12.1+cu130 on November 8, 2026.
That benchmark used synthetic CALVIN observations, three warm-up plans and two repeats of
30 measured plans (17 predicted actions, 12 used per plan). The [release benchmark](#policy-inference-latency)
covers live text encoding only and uses a longer measurement schedule.

- **Cached text embeddings:** 97.0 ms/plan (**8.1 ms/action**, ~123 Hz effective action rate), 10.85 GiB peak GPU memory.
- **Live text encoding at every plan:** 136.5 ms/plan (**11.4 ms/action**, ~88 Hz effective action rate), 21.43 GiB peak GPU memory.

## Quickstart: CALVIN

The pipeline is numbered by step. It assumes raw CALVIN `task_ABC_D` in `data/calvin/task_ABC_D/{training,validation}`
(downloaded with the [CALVIN repository](https://github.com/mees/calvin)'s dataset script), and it writes H5 files to
`data/calvin/task_ABC_D_h5/`. See [docs/calvin.md](docs/calvin.md) for the data format, disk sizes and the evaluation
protocol.

**00: raw split to training H5.** Writes 128×128 RGB, RAFT flow, normalized depth, actions and robot state for two
disjoint episode sets: language annotation ranges (`<split>_s128_h8_hsv_depth.h5`) and the unannotated stretches of at
least 30 frames (`<split>_nolang_s128_h8_hsv_depth.h5`). Both are written by default; `--mode lang` writes only the
first, which is all that validation needs. It starts one RAFT worker per GPU listed in `--gpus` (indices into
`CUDA_VISIBLE_DEVICES` when it is set, otherwise physical GPU ids):

```bash
RAW=data/calvin/task_ABC_D; H5=data/calvin/task_ABC_D_h5; P="python scripts/calvin/00_prepare_data.py --config configs/calvin/data.yaml --gpus 0,1"
$P --src $RAW/training   --out_dir $H5               # training_s128_h8_hsv_depth.h5 + training_nolang_s128_h8_hsv_depth.h5
$P --src $RAW/validation --out_dir $H5 --mode lang   # validation_s128_h8_hsv_depth.h5
```

**01: T5 text cache.** Encode the prompts from the prepared CALVIN files and the policy benchmark instructions.
The configs use the generated cache at `data/calvin/text_cache.safetensors`.

```bash
bash scripts/calvin/01_text_cache.sh
```

**02: LoRA training (Stage 1: Motion Dreamer multimodal video adaptation)** with `configs/calvin/train.yaml`. Checkpoints go to `outputs/calvin_lora/step-N.safetensors`,
and extra flags override the config:

```bash
# one machine with 4 GPUs
LAUNCH_ARGS="--num_processes 4" bash scripts/calvin/02_train.sh
# reported setting: 3 machines x 4 GPUs x batch 16; run on every machine
ACCELERATE_CONFIG=configs/accelerate/multi_node.yaml \
LAUNCH_ARGS="--machine_rank $MACHINE_RANK --main_process_ip $MAIN_PROCESS_IP" bash scripts/calvin/02_train.sh
```

**Policy workflow:** use steps 00–02 to prepare data and train the video LoRA, then 04–05 to train
and evaluate the action policy. Step **03 is an
optional video diagnostic** and is not a prerequisite for policy training or the closed-loop benchmark.

**03: video generation (optional).** Generates validation windows (one every 8 frames), with one process per GPU:

```bash
# Using the downloaded base Motion Dreamer LoRA:
GPUS=0,1 bash scripts/calvin/03_generate.sh models/MWMs-CALVIN/motion_dreamer_calvin_lora.safetensors \
    outputs/calvin/step-64000.h5 --max_windows 8 --legacy_calvin_normalization
# Or using a locally trained checkpoint from step 02:
# GPUS=0,1 bash scripts/calvin/03_generate.sh outputs/calvin_lora/step-64000.safetensors \
#     outputs/calvin/step-64000.h5 --max_windows 8
```

Leave out `--max_windows` to generate all 8070 windows, which takes about 160 GB. Re-running the command resumes
where it stopped.

`--num_inference_steps` (default 20) and `--seed` (default 1) are generation flags passed through
by the script. Generated clips can be inspected directly in the output H5.

**04: policy training (Stage 2: joint Action Expert and Motion Dreamer training, MWMs-Plus)** with `configs/calvin/policy_train.yaml`: the best observed CALVIN recipe
(rank-64 continued LoRA, feature MLP, four state Fourier bands, random WAN training noise, seed 31337).
The head and LoRA train jointly for a 40k-step schedule at 64 windows per step (4 per GPU on 4 GPUs,
4 accumulation steps). Every window has two shifted views tied by a consistency loss. Keep the raw
CALVIN training split (`native_dir`) after step 00 for native-frame shifts.

Outputs go to `outputs/calvin_policy_best/`: `last`, `best`, and `step-N` safetensors archives.

```bash
# Starting from the downloaded base Motion Dreamer LoRA:
bash scripts/calvin/04_train_policy.sh --lora models/MWMs-CALVIN/motion_dreamer_calvin_lora.safetensors
# Or starting from a locally trained step-02 checkpoint (outputs/calvin_lora/step-64000.safetensors):
bash scripts/calvin/04_train_policy.sh
# Two GPUs, effective batch still 64:
NUM_GPUS=2 bash scripts/calvin/04_train_policy.sh --gradient_accumulation_steps 8
```

**05: closed-loop policy benchmark.** Needs a CALVIN checkout
(`git clone --recurse-submodules https://github.com/mees/calvin third_party/calvin`) and the `[calvin]` extra, but no
CALVIN data (the simulator config ships in `assets/calvin/env`). Runs 1000 chains of 5 subtasks sharded across visible
GPUs (`SHARDS_PER_GPU`, default `1`, ~11–12 GB per shard; set e.g. `SHARDS_PER_GPU=2` on 24 GB GPUs or `GPUS=0,1` to
choose devices) and writes `summary.json` with `avg_seq_len`:

```bash
# Evaluate the downloaded MWMs-Plus checkpoint (or mwms_calvin.safetensors for MWMs):
SHARDS_PER_GPU=1 bash scripts/calvin/05_evaluate_policy.sh models/MWMs-CALVIN/mwms_plus_calvin.safetensors \
  outputs/eval_mwms_plus_exec12 --execute_steps 12 --legacy_calvin_normalization
# Or evaluate a locally trained policy checkpoint from step 04:
# SHARDS_PER_GPU=1 bash scripts/calvin/05_evaluate_policy.sh outputs/calvin_policy_best/step-16000.safetensors \
#   outputs/calvin_policy_best/eval_step16000_exec12 --execute_steps 12
```

Use the same VAE normalization for training and evaluation. The default scales in float32 before casting to bf16.
The historical CALVIN order is available through `--legacy_calvin_normalization` for both workflows.

> **Hardware note on `avg_seq_len`.** Closed-loop rollouts are bit-exact on the same GPU model and software stack,
> but minor floating-point differences across GPU architectures can slightly change `avg_seq_len`. For example,
> evaluating the same MWMs-Plus checkpoint (1,000 chains, `execute_steps=12`) reproduces `4.743` on an NVIDIA RTX A5000
> and yields `4.721` on an RTX 5090 (`-0.022`, within the `0.025` standard error, with 907/1,000 chains matching exactly).

## Policy inference latency

Run the live-text benchmark from the repository root with the core installation,
the Wan2.2-TI2V-5B weights (including T5 and its tokenizer) and the policy checkpoints
listed above. We recommend one idle GPU with at least 24 GB for the policy and T5. No CALVIN simulator,
dataset or text cache is required.

```bash
(
unset CUBLAS_WORKSPACE_CONFIG
export OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
python -m mwm.policy.latency --checkpoint models/MWMs-CALVIN/mwms_calvin.safetensors --legacy_calvin_normalization --output outputs/base.json
python -m mwm.policy.latency --checkpoint models/MWMs-CALVIN/mwms_plus_calvin.safetensors --legacy_calvin_normalization --output outputs/plus.json
)
```

Eager execution is the default. Add `--cuda_graph` to either command for CUDA graph replay.
For example, run MWMs-Plus with the same thread and GPU settings.

```bash
env -u CUBLAS_WORKSPACE_CONFIG OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 \
  python -m mwm.policy.latency --checkpoint models/MWMs-CALVIN/mwms_plus_calvin.safetensors \
  --legacy_calvin_normalization --cuda_graph --output outputs/plus_graph.json
```

Graph mode captures VAE encoding, DiT feature extraction and action prediction once.
Every plan still runs image preprocessing and live T5 encoding, copies fresh inputs
into fixed buffers and returns actions to the CPU. These steps count toward plan latency.
Both modes keep VAE scaling constants and DiT rotary frequencies on the GPU.
Before timing, each checks all 17 predicted actions against the original eager policy for
two observations with different instructions. Capture or parity failures stop the run.
Peak allocated and reserved GPU memory include setup and validation. JSON labels the two modes
`eager_live` and `graph_live`.

The commands use the original normalization for the released checkpoints. Omit
`--legacy_calvin_normalization` for policies trained with the current default. The
closed-loop evaluator uses cached instructions and deterministic kernels, so its timing differs.

Use `--model_root` to specify the directory containing `Wan-AI/`. Omit `--output` for
a console summary only. The summary includes peak PyTorch GPU allocation during
warm-up and timing, including resident weights, plus hashes for the policy checkpoint
and Python source files. The optional JSON file must be new and includes raw
`step_ms[trial][cycle][step]` values. For a short functionality check, use
`--trials 1 --warmup 1 --cycles 2` with a separate output file.

Each of two trials repeats the same seeded synthetic observations at batch size one.
After 20 warm-up cycles, we record 100 cycles per trial. Each cycle starts with an
empty queue. The first call encodes the instruction, predicts 17 actions and returns
the first. The next 11 calls consume queued actions before replanning. We synchronize
CUDA before and after each call and measure wall time, including input preprocessing
and action transfer to the CPU. Model loading, observation generation, networking
and robot motion are outside the timer.

**Plan latency** is the first call in each cycle. The summary reports its mean,
median, nearest-rank 95th percentile and maximum across 200 plans. **Mean action
time** averages all 2,400 calls, including queue reads. Use plan latency to estimate
the wait for a fresh prediction. GPU model, software versions and competing workloads
can change these timings.

## Repository layout

```
LICENSES/Apache-2.0.txt               license of the adapted DiffSynth-Studio code
configs/
  calvin/{data,train,generate}.yaml   CALVIN data preparation, world-model training and optional generation
  calvin/policy_{train,eval}.yaml     Best CALVIN policy recipe and closed-loop benchmark
  calvin/eval_instructions.json       the 34 benchmark instructions (added to the text cache)
  accelerate/{single_node,multi_node}.yaml
assets/calvin/                        CALVIN simulator configuration
mwm/
  models/                             Wan2.2-TI2V-5B DiT, VAE, umT5 encoder, scheduler, LoRA, weight loading
  pipeline.py                         WanTI2V: first-frame conditioning, training loss, sampling
  data/                               modalities (flow/depth), grid, CALVIN windows, text caches
  tasks.py                            shared video task sources, flags and per-rank H5 helpers
  train.py  generate.py               Training and optional video generation CLIs (python -m mwm.<name> --help)
  policy/                             CALVIN action policy: backbone features, head, data, train, agent, evaluate, latency
scripts/calvin/                       00 data, 01 text, 02 world-model training, optional 03 video generation, 04-05 policy
docs/                                 CALVIN data, policy, and evaluation integrity
tests/                                CPU-only tests
```

Every CLI takes `--config <yaml>`. The YAML keys are the flag names, and flags given on the command line override
the config.

## Citation

If you find this code useful in your research, please cite:

```bibtex
@article{li2026motion,
  title={Motion World Models for Robot Control},
  author={Li, Xiang and Zhang, Yichi and Ranasinghe, Kanchana and Burgert, Ryan and Ryoo, Michael S.},
  journal={arXiv preprint arXiv:2612.41448},
  year={2026},
  eprint={2612.41448},
  archivePrefix={arXiv}
}
```

## License

The code is released under the MIT License ([LICENSE](LICENSE)). Model weights, datasets and adapted code from other
projects keep their own licenses. The DiT, VAE, text encoder, scheduler, LoRA and pipeline code (`mwm/models/`,
`mwm/pipeline.py`) is adapted from [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) under the
Apache License 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
