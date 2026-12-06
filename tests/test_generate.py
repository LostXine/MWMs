"""CPU tests for mwm.tasks (task sources, H5 files) and mwm.generate (resume, merge)."""

import h5py
import numpy as np
import pytest
import torch

from mwm import generate, tasks
from mwm.data.calvin import CALVIN_VIEWS
from mwm.data.modalities import hsv_to_rgb
from mwm.provenance import ensure_h5_manifest, run_manifest

CELL = 8  # 2x3 grid of 8x8 cells -> 16x24 clips


def _write_calvin_h5(path, lengths, prompts):
    rng = np.random.default_rng(len(lengths))
    with h5py.File(path, "w") as f:
        for i, (n, prompt) in enumerate(zip(lengths, prompts)):
            ep = f.create_group(f"episodes/{i}")
            ep.attrs["language"] = prompt
            for cam in ("static", "gripper"):
                ep[f"rgb_{cam}_rgb"] = rng.integers(0, 256, (n, CELL, CELL, 3), dtype=np.uint8)
                ep[f"rgb_{cam}_hsv"] = rng.random((n, CELL, CELL, 3), dtype=np.float32)
                ep[f"depth_{cam}_norm"] = rng.random((n, CELL, CELL), dtype=np.float32)


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "val.h5"
    _write_calvin_h5(path, [20, 9], ["open the drawer", "push the button"])
    return tasks.CalvinTasks([str(path)], frame_step=8, num_frames=17, height=2 * CELL, width=3 * CELL)


def _old_regions(h, w):
    """Old script_calculate_metrics.infer_regions for 6 and 9 keys."""
    mid_h, w3, h3 = h // 2, w // 3, h // 3
    six = [(0, mid_h, 0, w3), (0, mid_h, w3, 2 * w3), (0, mid_h, 2 * w3, w),
           (mid_h, h, 0, w3), (mid_h, h, w3, 2 * w3), (mid_h, h, 2 * w3, w)]
    nine = [(r * h3, h if r == 2 else (r + 1) * h3, c * w3, w if c == 2 else (c + 1) * w3)
            for r in range(3) for c in range(3)]
    return six, nine


def _old_gt_region(path, episode, key, start, frames):
    """Old metrics_common.load_gt_episode_window + get_gt_frames_batch for one view."""
    with h5py.File(path, "r") as f:
        data = f[f"episodes/{episode}/{key}"]
        idx = np.minimum(start + frames, data.shape[0] - 1)
        x = data[()][idx].astype(np.float32)
    if "hsv" in key:
        x = hsv_to_rgb(x).astype(np.float32)
    elif x.max() > 1.0:
        x /= 255.0
    if x.ndim == 3:
        x = np.repeat(x[..., None], 3, axis=-1)
    return np.clip(x, 0.0, 1.0)


def test_calvin_tasks_keys_and_cell_names(source):
    assert source.keys() == ["val/0/0", "val/0/8", "val/0/16", "val/1/0", "val/1/8"]
    assert source.cell_names == ["static_rgb", "static_flow", "static_depth", "gripper_rgb", "gripper_flow", "gripper_depth"]
    item = source.get("val/1/8")
    assert item["video"].shape == (17, 16, 24, 3) and item["prompt"] == "push the button" == source.prompt("val/1/8")
    assert [source.prompt(k) for k in source.keys()] == [source.get(k)["prompt"] for k in source.keys()]


def test_ground_truth_matches_old_metric(source, tmp_path):
    """Clip frames [1,17) of the task source == the old metric's GT regions (start+1.., clamped at the end)."""
    frames = np.arange(1, 17)
    six, _ = _old_regions(16, 24)
    for key in source.keys():
        _, episode, start = key.split("/")
        clip = source.get(key)["video"][1:17]
        for view, (y0, y1, x0, x1) in zip(CALVIN_VIEWS, six):
            old = _old_gt_region(source.windows.h5_paths[0], episode, view, int(start), frames)
            np.testing.assert_array_equal(clip[:, y0:y1, x0:x1], old)


def test_write_merge_and_keys(tmp_path):
    out = str(tmp_path / "pred.h5")
    rank = [str(tmp_path / f"pred_rank{r}.h5") for r in (0, 1, 10)]
    manifest = run_manifest({"keys": ["val/0/0", "val/0/8", "val/1/0", "val/1/8"], "seed": 1})
    for path in [out, *rank]:
        ensure_h5_manifest(path, manifest)
    video, latents = np.zeros((17, 4, 6, 3), np.float32), np.zeros((4, 5, 1, 1), np.float32)
    generate.write_clip(rank[0], "val/0/0", latents=latents, prompt="a", seed=1)
    generate.write_clip(rank[0], "val/0/0", video=video)
    generate.write_clip(rank[1], "val/0/8", latents=latents)  # sampled, not decoded yet
    generate.write_clip(rank[1], "val/1/0", latents=latents, video=video + 1)
    generate.write_clip(rank[2], "val/1/8", latents=latents, video=video + 2)
    generate.write_clip(out, "val/1/0", latents=latents)  # unfinished single-process clip
    open(tmp_path / "pred_rankx.h5", "w").close()
    assert tasks.rank_files(out) == rank
    assert tasks.h5_keys(rank[1], "latents") == ["val/0/8", "val/1/0"] and tasks.h5_keys(rank[1]) == ["val/1/0"]

    generate.merge_rank_files(out)
    assert tasks.rank_files(out) == [rank[1]]  # kept: val/0/8 must stay resumable
    assert sorted(tasks.h5_keys(out)) == ["val/0/0", "val/1/0", "val/1/8"]
    with h5py.File(out) as f:
        assert f["episodes/val/0/0"].attrs["prompt"] == "a" and f["episodes/val/0/0"].attrs["seed"] == 1
        assert (f["episodes/val/1/0/video"][()] == 1).all()

    generate.write_clip(rank[1], "val/0/8", video=video)  # the rank resumed and finished
    generate.merge_rank_files(out)
    assert tasks.rank_files(out) == [] and len(tasks.h5_keys(out)) == 4


def test_bf16_order_of_vae_conversions():
    """Inputs normalize in float32; decoder output scaling retains its existing bf16 order."""
    x = np.random.default_rng(0).random((3, 8, 8, 3), dtype=np.float32)
    ref = (torch.from_numpy(x) * 2 - 1).to(torch.bfloat16).permute(3, 0, 1, 2)[None]
    got = generate.video_to_vae(x)
    assert got.dtype == torch.bfloat16 and torch.equal(got, ref)
    assert not torch.equal(got, torch.from_numpy(x).to(torch.bfloat16).permute(3, 0, 1, 2)[None] * 2 - 1)

    decoded = torch.rand(1, 3, 3, 8, 8).mul(2.2).sub(1.1).to(torch.bfloat16)
    video = generate.vae_to_video(decoded)
    assert video.dtype == np.float32 and video.shape == (3, 8, 8, 3)
    np.testing.assert_array_equal(video, ((decoded[0] + 1) / 2).clamp(0, 1).float().permute(1, 2, 3, 0).numpy())
    assert not np.array_equal(video, ((decoded[0].float() + 1) / 2).clamp(0, 1).permute(1, 2, 3, 0).numpy())
    assert video.min() == 0 and video.max() == 1


class FakePipe:
    """Stands in for WanTI2V: records calls; the 'decoded' clip is constant `seed/10 - 1` in [-1,1]."""

    calls = []

    @classmethod
    def from_pretrained(cls, model_root, *, dit=True, vae=True, device="cuda", **kwargs):
        pipe = cls()
        pipe.dit = object() if dit else None
        FakePipe.calls.append(("load", dit))
        return pipe

    def load_lora(self, path, alpha=1.0):
        FakePipe.calls.append(("lora", path))

    def encode_video(self, video):
        assert video.shape == (1, 3, 1, 16, 24) and video.dtype == torch.bfloat16
        return torch.zeros(1, 4, 1, 1, 1, dtype=torch.bfloat16)

    def generate(self, first, context, num_frames, num_inference_steps, seed):
        assert context.shape == (1, 512, 4096) and num_frames == 17
        FakePipe.calls.append(("generate", float(context[0, 0, 0])))
        return torch.full((1, 4, 5, 1, 1), float(seed), dtype=torch.bfloat16)

    def decode_video(self, latents):
        assert self.dit is None  # the DiT is freed before decoding
        return torch.full((1, 3, 17, 16, 24), float(latents[0, 0, 0, 0, 0]) / 10 - 1, dtype=torch.bfloat16)


def test_generate_main_two_passes_and_resume(source, tmp_path, monkeypatch):
    import mwm.pipeline
    monkeypatch.setattr(mwm.pipeline, "WanTI2V", FakePipe)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(generate, "model_identity", lambda *a, **kw: {"base_weights": "test"})
    checkpoint = tmp_path / "lora.safetensors"
    checkpoint.write_bytes(b"checkpoint A")
    cache = {p: torch.full((1, 512, 4096), i, dtype=torch.bfloat16) for i, p in enumerate(["open the drawer", "push the button"])}
    from mwm.data.text_cache import write_packed_text_cache
    write_packed_text_cache(cache, tmp_path / "text.safetensors")
    out = str(tmp_path / "out" / "pred.h5")
    argv = ["--val_h5", source.windows.h5_paths[0], "--height", "16", "--width", "24", "--text_cache", str(tmp_path / "text.safetensors"),
            "--output", out, "--lora", str(checkpoint), "--seed", "3"]
    FakePipe.calls = []
    generate.main(argv + ["--max_windows", "4"])
    assert FakePipe.calls[:2] == [("load", True), ("lora", str(checkpoint))]
    assert [c[1] for c in FakePipe.calls if c[0] == "generate"] == [0, 0, 0, 1]
    assert tasks.h5_keys(out) == ["val/0/0", "val/0/16", "val/0/8", "val/1/0"]
    with h5py.File(out) as f:
        np.testing.assert_allclose(f["episodes/val/0/8/video"][()], 0.15, atol=1e-2)  # (3 / 10 - 1 + 1) / 2 in bf16
        assert f["episodes/val/0/8/latents"].shape == (4, 5, 1, 1) and f["episodes/val/1/0"].attrs["prompt"] == "push the button"

    FakePipe.calls = []  # resume with 2 ranks: rank 0 owns val/0/0, val/0/16, val/1/8; only val/1/8 is left
    with pytest.raises(ValueError, match="provenance"):
        generate.main(argv + ["--rank", "0", "--world_size", "2", "--num_inference_steps", "4"])
    generate.main(argv + ["--rank", "0", "--world_size", "2"])
    assert [c for c in FakePipe.calls if c[0] == "generate"] == [("generate", 1.0)]
    generate.main(argv + ["--rank", "1", "--world_size", "2"])  # nothing left, returns before loading
    generate.main(argv + ["--merge"])
    assert len(tasks.h5_keys(out)) == 5 and tasks.rank_files(out) == []
    with h5py.File(out) as f:
        attrs = dict(f["episodes/val/1/8"].attrs)
    assert attrs["seed"] == 3 and attrs["num_inference_steps"] == 20 and attrs["lora"].endswith("lora.safetensors")
    FakePipe.calls = []
    checkpoint.write_bytes(b"checkpoint B")  # same pathname and length, new contents
    with pytest.raises(ValueError, match="provenance"):
        generate.main(argv)
    assert not FakePipe.calls


@pytest.mark.parametrize("world_size", [1, 2])
def test_generate_completed_resume_merges_only_in_single_process(source, tmp_path, monkeypatch, world_size):
    import mwm.pipeline
    from mwm.provenance import ensure_manifest

    monkeypatch.setattr(mwm.pipeline.WanTI2V, "from_pretrained",
                        lambda *a, **kw: pytest.fail("model loaded for completed run"))
    monkeypatch.setattr(torch.cuda, "set_device", lambda *a: pytest.fail("CUDA used for completed run"))
    manifest = run_manifest({"keys": source.keys()})
    monkeypatch.setattr(generate, "generation_manifest", lambda *a: manifest)
    out = str(tmp_path / "pred.h5")
    part = tasks.rank_path(out, 0)
    ensure_manifest(out + ".run.json", manifest)
    video = np.zeros((17, 4, 6, 3), dtype=np.float32)
    for path, keys in ((out, source.keys()), (part, source.keys()[:1])):
        ensure_h5_manifest(path, manifest)
        for key in keys:
            generate.write_clip(path, key, video=video)

    generate.main(["--val_h5", source.windows.h5_paths[0], "--height", "16", "--width", "24",
                   "--text_cache", "unused.safetensors", "--output", out,
                   "--rank", "0", "--world_size", str(world_size)])

    assert tasks.rank_files(out) == ([] if world_size == 1 else [part])
    assert set(tasks.h5_keys(out)) == set(source.keys())
    with h5py.File(out, "r") as f:
        for key in source.keys():
            np.testing.assert_array_equal(f[f"episodes/{key}/video"][()], video)


def test_generate_checks_contexts_before_loading(source, tmp_path, monkeypatch):
    import mwm.pipeline
    monkeypatch.setattr(mwm.pipeline, "WanTI2V", FakePipe)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(generate, "model_identity", lambda *a, **kw: {"base_weights": "test"})
    monkeypatch.setattr(tasks.CalvinTasks, "get", lambda self, key: pytest.fail("clip read before the check"))
    from mwm.data.text_cache import write_packed_text_cache
    write_packed_text_cache({"open the drawer": torch.zeros(1, 512, 4096, dtype=torch.bfloat16)},
                            tmp_path / "text.safetensors")
    FakePipe.calls = []
    with pytest.raises(KeyError, match="push the button"):
        generate.main(["--val_h5", source.windows.h5_paths[0], "--height", "16", "--width", "24",
                       "--text_cache", str(tmp_path / "text.safetensors"), "--output", str(tmp_path / "pred.h5")])
    assert FakePipe.calls == []


@pytest.mark.parametrize("existing_output", [False, True])
@pytest.mark.parametrize("conflict", ["checkpoint", "seed", "legacy", "duplicate"])
def test_merge_rejects_conflicts_before_mutating_files(tmp_path, conflict, existing_output):
    out = str(tmp_path / "pred.h5")
    parts = [tasks.rank_path(out, i) for i in range(2)]
    settings = {"keys": ["a", "b"], "checkpoint": "A", "seed": 1}
    first = run_manifest(settings)
    second = run_manifest({**settings, **({conflict: "B"} if conflict in {"checkpoint", "seed"} else {})})
    ensure_h5_manifest(parts[0], first)
    if conflict != "legacy":
        ensure_h5_manifest(parts[1], second)
    generate.write_clip(parts[0], "a", video=np.zeros((2, 2, 2, 3), np.float32))
    generate.write_clip(parts[1], "a" if conflict == "duplicate" else "b", video=np.ones((2, 2, 2, 3), np.float32))
    from pathlib import Path
    if existing_output:
        ensure_h5_manifest(out, first)
    output_before = Path(out).read_bytes() if existing_output else None
    before = [Path(p).read_bytes() for p in parts]
    with pytest.raises(ValueError, match="provenance|conflicting"):
        generate.merge_rank_files(out)
    assert (Path(out).read_bytes() if Path(out).exists() else None) == output_before
    assert before == [Path(p).read_bytes() for p in parts]


def test_interrupted_dataset_write_is_not_a_finished_clip(tmp_path):
    path = str(tmp_path / "pred.h5")
    with h5py.File(path, "w") as f:
        f["episodes/a/_pending_video"] = np.ones((2, 2, 2, 3), np.float32)
    assert tasks.h5_keys(path) == []
    generate.write_clip(path, "a", video=np.zeros((2, 2, 2, 3), np.float32))
    assert tasks.h5_keys(path) == ["a"]
    with h5py.File(path, "r") as f:
        assert "_pending_video" not in f["episodes/a"] and not f["episodes/a/video"][()].any()
