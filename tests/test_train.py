"""CPU tests of mwm.train with a tiny fake DiT/VAE: loop, checkpoints/resume and batch assembly for all data modes.

The 2-process DDP test (gloo) is skipped unless `MWM_DDP_TEST=1`; it re-runs this file under torchrun.
"""

import os
import socket
import subprocess
import sys
import threading
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from accelerate import Accelerator
from accelerate.state import AcceleratorState, GradientState
from safetensors.torch import load_file
from torch.optim.optimizer import register_optimizer_step_post_hook

from mwm import train as T
from mwm.config import as_list, parse_args
from mwm.data.calvin import CALVIN_VIEWS
from mwm.data.text_cache import build_text_cache
from mwm.pipeline import WanTI2V

REPO = Path(__file__).resolve().parents[1]
C = 4  # latent channels of the fake models
PROMPTS = ["", "open the drawer", "push the button"]


def fake_encode(prompts):
    return torch.stack([torch.full((512, 4096), float(len(p)) / 10) for p in prompts]).to(torch.bfloat16)


class TinyDiT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q = torch.nn.Linear(C, C)
        self.k = torch.nn.Linear(4096, C)
        self.calls = 0

    def forward(self, latents, timestep, context, use_gradient_checkpointing=False):
        self.calls += 1
        x = self.q(latents.movedim(1, -1)) + self.k(context).mean(1)[:, None, None, None]
        return x.movedim(-1, 1)


class TinyVAE(torch.nn.Module):
    def encode(self, video):  # [B,3,T,H,W] -> [B,C,(T-1)//4+1,H/16,W/16]
        x = video[:, :, ::4, ::16, ::16]
        return torch.cat([x, x[:, :1]], dim=1)


def tiny_pipe(seed=0, checkpoint=None):
    torch.manual_seed(seed)
    dit = TinyDiT().to(torch.bfloat16)
    return WanTI2V(dit=dit, device="cpu").add_lora(rank=2, target_modules=("q", "k"), checkpoint=checkpoint)


def tiny_vae_pipe():
    return WanTI2V(vae=TinyVAE(), device="cpu")


def new_accelerator(grad_accum=1):
    AcceleratorState._reset_state(True)
    GradientState._reset_state()
    return Accelerator(cpu=True, gradient_accumulation_steps=grad_accum)


@pytest.fixture
def accelerator_factory():
    yield new_accelerator
    AcceleratorState._reset_state(True)
    GradientState._reset_state()


def args_for(argv):
    return parse_args(T.build_parser(), ["--model_root", "unused", "--num_workers", "0", "--lora_rank", "2",
                                         "--lora_targets", "q,k", "--no-gradient_checkpointing", *argv])


def write_calvin_files(root):
    """train.h5 (8 windows), val.h5 (4 windows) and a dict text cache; returns their paths."""
    rng = np.random.default_rng(0)
    paths = []
    for name, lengths in (("train", (5, 3)), ("val", (4,))):
        path = Path(root) / f"{name}.h5"
        with h5py.File(path, "w") as f:
            for i, n in enumerate(lengths):
                ep = f.create_group(f"episodes/{i}")
                ep.attrs["language"] = PROMPTS[i % len(PROMPTS)]
                for cam in ("static", "gripper"):
                    ep[f"rgb_{cam}_rgb"] = rng.integers(0, 256, (n, 16, 16, 3), dtype=np.uint8)
                    ep[f"rgb_{cam}_hsv"] = rng.random((n, 16, 16, 3), dtype=np.float32)
                    ep[f"depth_{cam}_norm"] = rng.random((n, 16, 16), dtype=np.float32)
        paths.append(str(path))
    return paths[0], paths[1], build_text_cache(PROMPTS, fake_encode, Path(root) / "text_cache.safetensors")


@pytest.fixture
def calvin_files(tmp_path):
    return write_calvin_files(tmp_path)


def calvin_argv(train_h5, cache, out_dir, *extra):
    return ["--data", "calvin", "--text_cache", cache, "--output_dir", str(out_dir), "--train_h5", train_h5,
            "--height", "32", "--width", "48", *extra]


def test_helpers():
    assert as_list("a, b,,c") == ["a", "b", "c"] and as_list(["x", " y "]) == ["x", "y"] and as_list(None) == []
    assert as_list(0) == ["0"]
    assert T.resume_step("out/step-64000.safetensors") == 64000
    assert T.resume_step("out/epoch-3.safetensors") == 0 and T.resume_step(None) == 0


def test_calvin_batch_assembly(calvin_files, accelerator_factory):
    train_h5, _, cache = calvin_files
    args = args_for(calvin_argv(train_h5, cache, "x", "--max_steps", "1", "--batch_size", "3", "--vae_batch_size", "2"))
    loader, val, make_inputs = T.make_dataloaders(args, accelerator_factory(), tiny_vae_pipe())
    assert val is None and len(loader.dataset) == 8
    batch = next(iter(loader))
    inputs = make_inputs(batch)
    expected = TinyVAE().encode((batch["video"].float() * 2 - 1).to(torch.bfloat16).permute(0, 4, 1, 2, 3))
    assert inputs["latents"].shape == (3, C, 5, 2, 3) and torch.equal(inputs["latents"], expected)
    assert torch.equal(inputs["context"], fake_encode(batch["prompt"]))
    assert inputs["cell_grid"] == (2, 3) and inputs["cell_names"] == list(CALVIN_VIEWS)
    out = tiny_pipe().training_loss(**inputs)
    assert set(out) == {"loss"} | {f"loss/{v}" for v in CALVIN_VIEWS}


def test_calvin_loop_checkpoints_resume_and_validation(calvin_files, tmp_path, accelerator_factory, capsys):
    train_h5, val_h5, cache = calvin_files
    out_dir = tmp_path / "out"
    common = calvin_argv(train_h5, cache, out_dir, "--val_h5", val_h5, "--val_stride", "2", "--val_steps", "2",
                         "--val_max_batches", "1", "--batch_size", "3", "--vae_batch_size", "2", "--save_steps", "2")
    vae_pipe = tiny_vae_pipe()
    pipe = tiny_pipe()
    # 8 windows / batch 3 = 3 batches per epoch, so 5 steps also cover the epoch wrap-around.
    assert T.train(args_for([*common, "--max_steps", "5"]), pipe, vae_pipe, accelerator_factory()) == 5
    assert pipe.dit.calls == 5 + 2 * 1  # 5 train steps + 2 validation passes of 1 batch
    assert sorted(p.name for p in out_dir.iterdir()) == ["step-2.safetensors", "step-4.safetensors", "step-5.safetensors"]
    assert "step 4: val_loss" in capsys.readouterr().out
    final = load_file(out_dir / "step-5.safetensors")
    assert set(final) == set(pipe.lora_state_dict())
    assert all(".lora_A.default.weight" in k or ".lora_B.default.weight" in k for k in final)
    assert all(torch.equal(v, pipe.lora_state_dict()[k]) for k, v in final.items())
    assert not all(torch.equal(v, load_file(out_dir / "step-2.safetensors")[k]) for k, v in final.items())

    # Resume from step 4: weights restored, counting continues at 4, final checkpoint at 7.
    resumed = tiny_pipe(seed=1, checkpoint=str(out_dir / "step-4.safetensors"))
    ckpt = load_file(out_dir / "step-4.safetensors")
    assert all(torch.equal(v, ckpt[k]) for k, v in resumed.lora_state_dict().items())
    args = args_for([*common, "--max_steps", "7", "--resume", str(out_dir / "step-4.safetensors"), "--val_h5", ""])
    assert T.train(args, resumed, vae_pipe, accelerator_factory()) == 7
    assert resumed.dit.calls == 3
    assert (out_dir / "step-6.safetensors").exists() and (out_dir / "step-7.safetensors").exists()

    # Already at max_steps: nothing runs, nothing is overwritten.
    args = args_for([*common, "--max_steps", "7", "--resume", str(out_dir / "step-7.safetensors")])
    before = (out_dir / "step-7.safetensors").stat().st_mtime_ns
    assert T.train(args, tiny_pipe(), vae_pipe, accelerator_factory()) == 7
    assert (out_dir / "step-7.safetensors").stat().st_mtime_ns == before


def test_validate_mean(calvin_files, accelerator_factory):
    train_h5, val_h5, cache = calvin_files
    args = args_for(calvin_argv(train_h5, cache, "x", "--max_steps", "1", "--val_h5", val_h5, "--val_stride", "1",
                                "--val_max_batches", "2", "--batch_size", "1"))
    accelerator = accelerator_factory()
    _, val, make_inputs = T.make_dataloaders(args, accelerator, tiny_vae_pipe())
    assert len(val.dataset) == 2  # first 2 windows only
    pipe = tiny_pipe()
    torch.manual_seed(5)
    result = T.validate(pipe, val, make_inputs, accelerator)
    torch.manual_seed(5)
    manual = [pipe.training_loss(**make_inputs(b)) for b in val]
    assert set(result) == {"val_loss"} | {f"val_loss/{v}" for v in CALVIN_VIEWS}
    assert result["val_loss"] == pytest.approx(sum(o["loss"].item() for o in manual) / 2)


def test_train_h5_is_required(capsys):
    with pytest.raises(SystemExit):
        T.main(["--model_root", "m", "--text_cache", "c", "--output_dir", "o", "--max_steps", "1"])
    assert "--train_h5 is required" in capsys.readouterr().err


@pytest.mark.parametrize("batch_size, max_steps, calls", [
    (2, 5, 10),  # 4 micro-batches per epoch: every optimizer step uses 2, also across epochs
    (3, 4, 6),   # 3 micro-batches per epoch (3,3,2 windows): 2 + a forced end-of-epoch step with 1, twice
])
def test_calvin_gradient_accumulation_across_epochs(calvin_files, tmp_path, accelerator_factory, batch_size, max_steps,
                                                    calls):
    train_h5, _, cache = calvin_files
    args = args_for(calvin_argv(train_h5, cache, tmp_path / "out", "--batch_size", str(batch_size),
                                "--gradient_accumulation_steps", "2", "--max_steps", str(max_steps), "--save_steps", "100"))
    optimizer_steps = []
    hook = register_optimizer_step_post_hook(lambda *_: optimizer_steps.append(1))
    try:
        pipe = tiny_pipe()
        assert T.train(args, pipe, tiny_vae_pipe(), accelerator_factory(grad_accum=2)) == max_steps
    finally:
        hook.remove()
    assert pipe.dit.calls == calls and len(optimizer_steps) == max_steps


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.skipif(os.environ.get("MWM_DDP_TEST") != "1", reason="set MWM_DDP_TEST=1 to run the 2-process gloo test")
def test_ddp_two_processes(tmp_path):
    env = {**os.environ, "PYTHONPATH": f"{REPO}{os.pathsep}{os.environ.get('PYTHONPATH', '')}", "CUDA_VISIBLE_DEVICES": "",
           "OMP_NUM_THREADS": "1"}
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port", str(free_port()),
           __file__, str(tmp_path)]
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    assert result.stdout.count("DDP OK") == 2


def ddp_worker(root):
    """Train and validate CALVIN on two CPU processes using gloo."""
    from accelerate.utils import DistributedDataParallelKwargs

    acc = Accelerator(cpu=True, gradient_accumulation_steps=2,
                      kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=False)])
    if acc.is_main_process:
        write_calvin_files(root)
    acc.wait_for_everyone()

    def check(pipe, name, step, expected_step, expected_calls):
        weights = torch.cat([v.float().flatten() for v in pipe.lora_state_dict().values()])[None]
        gathered = acc.gather(weights)
        assert step == expected_step and pipe.dit.calls == expected_calls, (name, step, pipe.dit.calls)
        assert torch.equal(gathered[0], gathered[1]), f"{name}: LoRA weights differ between ranks"

    pipe = tiny_pipe()
    args = args_for(calvin_argv(f"{root}/train.h5", f"{root}/text_cache.safetensors", f"{root}/out_calvin", "--val_h5",
                                f"{root}/val.h5", "--val_stride", "1", "--val_steps", "2", "--val_max_batches", "1",
                                "--batch_size", "2", "--max_steps", "4", "--save_steps", "2"))
    # 8 windows over 2 ranks x batch 2 = 2 micro-batches per epoch: 4 steps x 2 + 2 validation batches
    check(pipe, "calvin", T.train(args, pipe, tiny_vae_pipe(), acc), 4, 10)
    if acc.is_main_process:
        assert sorted(os.listdir(f"{root}/out_calvin")) == ["step-2.safetensors", "step-4.safetensors"]
    print("DDP OK", flush=True)


if __name__ == "__main__":
    ddp_worker(sys.argv[1])
