import importlib.util
import pickle
from pathlib import Path

import cv2
import h5py
import numpy as np
import pytest
import torch

from mwm.data.calvin import CALVIN_VIEWS, CalvinWindows
from mwm.data.modalities import flow_to_hsv, hsv_to_rgb, normalize_depth_minmax

REPO = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), REPO / "scripts" / "calvin" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_windows_h5(path, lengths, prompts, size=8):
    rng = np.random.default_rng(len(lengths))
    with h5py.File(path, "w") as f:
        root = f.create_group("episodes")
        for i, (n, prompt) in enumerate(zip(lengths, prompts)):
            ep = root.create_group(str(i))
            ep.attrs.update(start=0, end=n, length=n + 1, language=prompt)
            for cam in ("static", "gripper"):
                ep[f"rgb_{cam}_rgb"] = rng.integers(0, 256, (n, size, size, 3), dtype=np.uint8)
                ep[f"rgb_{cam}_hsv"] = rng.random((n, size, size, 3), dtype=np.float32)
                ep[f"depth_{cam}_norm"] = rng.random((n, size, size), dtype=np.float32)


def _reference_clip(path, episode, start, num_frames, height, width):
    """Per-frame reference with independent cell resizing and flow/depth blanking in frame 0."""
    frames = []
    with h5py.File(path, "r") as f:
        ep = f["episodes"][episode]
        total = min(ep[k].shape[0] for k in CALVIN_VIEWS)
        for i in range(num_frames):
            idx = min(start + i, total - 1)
            parts = []
            for key in CALVIN_VIEWS:
                if i == 0 and ("hsv" in key or key.startswith("depth_")):
                    parts.append(np.zeros((height // 2, width // 3, 3), np.float32))
                    continue
                x = np.array(ep[key][idx], dtype=np.float32)
                if "hsv" in key:
                    x = hsv_to_rgb(x).astype(np.float32)
                elif x.max() > 1.0:
                    x = x / 255.0
                if x.ndim == 2:
                    x = np.stack([x, x, x], axis=-1)
                x = np.clip(x, 0.0, 1.0)
                parts.append(cv2.resize(x, (width // 3, height // 2), interpolation=cv2.INTER_LINEAR))
            grid = np.concatenate([np.concatenate(parts[:3], axis=1), np.concatenate(parts[3:], axis=1)], axis=0)
            frames.append(grid)
    return np.stack(frames)


@pytest.fixture
def windows_h5(tmp_path):
    a, b = tmp_path / "nolang.h5", tmp_path / "lang.h5"
    _write_windows_h5(a, [20, 5], ["", ""])
    _write_windows_h5(b, [12], ["  open the drawer "])
    return [str(a), str(b)]


def test_windows_and_prompts(windows_h5):
    ds = CalvinWindows(windows_h5, num_frames=9, stride=1, height=16, width=24)
    assert len(ds) == 20 + 5 + 12
    assert CalvinWindows(windows_h5, num_frames=9, stride=4).windows[:, 1].tolist() == [0, 4, 8, 12, 16, 0, 4, 0, 4, 8]
    item = ds[36]
    assert item["key"] == "lang/0/11" and item["prompt"] == "open the drawer"
    assert ds[0]["key"] == "nolang/0/0" and ds[0]["prompt"] == ""


@pytest.mark.parametrize("height,width", [(16, 24), (12, 18), (20, 30)])
@pytest.mark.parametrize("index", [0, 7, 19, 22, 24, 30, 36])
def test_clip_matches_reference(windows_h5, height, width, index):
    ds = CalvinWindows(windows_h5, num_frames=9, height=height, width=width)
    item = ds[index]
    stem, episode, start = item["key"].split("/")
    path = next(p for p in windows_h5 if Path(p).stem == stem)
    ref = _reference_clip(path, episode, int(start), 9, height, width)
    assert item["video"].dtype == np.float32 and item["video"].shape == (9, height, width, 3)
    np.testing.assert_array_equal(item["video"], ref)


def test_empty_episode_raises(tmp_path, windows_h5):
    _write_windows_h5(tmp_path / "empty.h5", [3, 0], ["", ""])
    with pytest.raises(ValueError, match="no frames"):
        CalvinWindows([*windows_h5, str(tmp_path / "empty.h5")])


def test_first_frame_and_padding(windows_h5):
    video = CalvinWindows(windows_h5, num_frames=9, height=16, width=24)[18]["video"]  # 2 real frames, 7 padded
    assert (video[0, :, 8:] == 0).all() and video[0, :, :8].max() > 0
    assert (video[2:] == video[1]).all() and video[1, :, 8:].max() > 0


@pytest.mark.parametrize("height,width", [(0, 24), (16, 0), (15, 24), (16, 23)])
def test_invalid_grid_size_raises(height, width):
    with pytest.raises(ValueError, match="divisible by grid 2x3"):
        CalvinWindows([], height=height, width=width)


@pytest.mark.parametrize("cell_size", [6, 10])
def test_resize_preserves_cell_boundaries_and_fractional_flow(tmp_path, cell_size):
    path = tmp_path / "fractional.h5"
    _write_windows_h5(path, [2], [""], size=8)
    # Values below one 8-bit quantization step would disappear if flow were cast to integers.
    hsv = np.array([0.137, 0.731, 0.00123], dtype=np.float32)
    flow_rgb = hsv_to_rgb(hsv)
    with h5py.File(path, "r+") as f:
        ep = f["episodes/0"]
        for cam, intensity in (("static", 255), ("gripper", 128)):
            ep[f"rgb_{cam}_rgb"][:] = intensity
            ep[f"rgb_{cam}_hsv"][:] = hsv
            ep[f"depth_{cam}_norm"][:] = 1.0

    video = CalvinWindows(str(path), num_frames=3, height=2 * cell_size, width=3 * cell_size)[0]["video"]
    assert video.dtype == np.float32
    for row, intensity in enumerate((255, 128)):
        cells = video[:, row * cell_size:(row + 1) * cell_size]
        np.testing.assert_allclose(cells[:, :, :cell_size], intensity / 255.0, rtol=1e-6)
        assert (cells[0, :, cell_size:] == 0).all()
        expected = np.broadcast_to(flow_rgb, cells[1:, :, cell_size:2 * cell_size].shape)
        np.testing.assert_allclose(cells[1:, :, cell_size:2 * cell_size], expected, rtol=1e-6)
        np.testing.assert_allclose(cells[1:, :, 2 * cell_size:], 1.0, rtol=1e-6)
    np.testing.assert_array_equal(video[2], video[1])


def test_lazy_open_pickle_and_workers(windows_h5):
    ds = CalvinWindows(windows_h5, num_frames=5, height=16, width=24)
    first = ds[3]["video"]
    ds2 = pickle.loads(pickle.dumps(ds))  # after indexing: open handles must not be pickled
    np.testing.assert_array_equal(ds2[3]["video"], first)
    loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=2)
    keys = [item["key"] for item in loader]
    assert len(keys) == len(ds) == len(set(keys))


def test_hsv_to_rgb_matches_matplotlib():
    colors = pytest.importorskip("matplotlib.colors")
    rng = np.random.default_rng(0)
    x = rng.random((50000, 3), dtype=np.float32)
    x[:500, 0], x[500:1000, 1], x[1000:1500, 0] = 1.0, 0.0, 0.0
    x[1500:2000, 0] = np.round(x[1500:2000, 0] * 6) / 6
    for arr in (x, x.astype(np.float64), x.reshape(50, 100, 10, 3)):
        out, ref = hsv_to_rgb(arr), colors.hsv_to_rgb(arr)
        assert out.dtype == ref.dtype == arr.dtype
        np.testing.assert_array_equal(out, ref)


def test_flow_to_hsv_matches_per_frame_formula():
    rng = np.random.default_rng(1)
    flow = (rng.standard_normal((4, 2, 8, 8)) * np.array([0.5, 1, 5, 20])[:, None, None, None]).astype(np.float32)
    for mag_min in (8.0, 1.0, 0.1):
        _check_flow_to_hsv(flow, mag_min)


def _check_flow_to_hsv(flow, mag_min):
    hsv = flow_to_hsv(flow, mag_min)
    assert hsv.dtype == np.float32
    for f, h in zip(flow, hsv):
        mag = np.sqrt(f[0] * f[0] + f[1] * f[1])
        ang = np.arctan2(f[1], f[0])
        ang[ang < 0] += 2 * np.pi
        norm = np.clip(mag / max(float(mag.max()), mag_min), 0.0, 1.0)
        np.testing.assert_array_equal(h, np.stack([(ang / np.pi) / 2.0, norm, norm], axis=-1).astype(np.float32))


def test_normalize_depth_minmax():
    d = np.array([[1.0, 3.0], [np.inf, 2.0]], np.float32)
    np.testing.assert_allclose(normalize_depth_minmax(d), [[1 / 3, 1.0], [0.0, 2 / 3]], rtol=1e-6)
    assert (normalize_depth_minmax(np.full((3, 3), 5.0)) == 0).all()
    stack = normalize_depth_minmax(np.stack([d, d * 2]))
    assert stack.shape == (2, 2, 2) and stack.dtype == np.float32 and np.array_equal(stack[0], stack[1])


@pytest.fixture
def raw_split(tmp_path):
    """Frames 0..59 and 70..99 exist; annotations cover 5..20, 15..30 and 75..80."""
    rng = np.random.default_rng(2)
    split = tmp_path / "validation"
    (split / "lang_annotations").mkdir(parents=True)
    for i in [*range(60), *range(70, 100)]:
        np.savez(split / f"episode_{i:07d}.npz", rgb_static=rng.integers(0, 256, (6, 6, 3), dtype=np.uint8),
                 rgb_gripper=rng.integers(0, 256, (4, 4, 3), dtype=np.uint8),
                 depth_static=rng.random((6, 6), dtype=np.float32), depth_gripper=rng.random((4, 4), dtype=np.float32),
                 actions=np.zeros(7), rel_actions=np.full(7, float(i)), robot_obs=np.full(15, -float(i)),
                 rgb_tactile=np.zeros((2, 2, 6), np.uint8))
    ann = {"info": {"indx": [(5, 20), (15, 30), (75, 80)]}, "language": {"ann": ["a", "b", "c"]}}
    np.save(split / "lang_annotations" / "auto_lang_ann.npy", ann, allow_pickle=True)
    np.save(split / "ep_start_end_ids.npy", np.array([[0, 99]]))
    return split


def test_prepare_episodes_and_raw_frames(raw_split):
    c00 = _script("00_prepare_data.py")
    assert c00.unannotated_ranges(str(raw_split), 10) == ([(31, 59), (81, 99)], 2)  # (0,4), (70,74) too short
    assert c00.load_annotations(str(raw_split)) == ([(5, 20), (15, 30), (75, 80)], ["a", "b", "c"])
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as pool:
        frames = c00.RawFrames(str(raw_split), 15, 30, "rgb_static", pool)
        assert len(frames) == 16
        np.testing.assert_array_equal(frames[3:5][0], np.load(raw_split / "episode_0000018.npz")["rgb_static"])
        assert frames[14:99].shape == (2, 6, 6, 3)  # clipped at the episode end like an array


def test_unannotated_ranges_stop_at_trajectory_resets(raw_split):
    c00 = _script("00_prepare_data.py")
    np.save(raw_split / "ep_start_end_ids.npy", np.array([[0, 39], [40, 99]]))
    assert c00.unannotated_ranges(str(raw_split), 10) == ([(40, 59), (81, 99)], 3)
    # Filter each fragment after splitting: neither side of 39/40 may borrow frames from the other.
    np.save(raw_split / "ep_start_end_ids.npy", np.array([[0, 39], [40, 49], [50, 99]]))
    assert c00.unannotated_ranges(str(raw_split), 11) == ([(81, 99)], 5)
    np.save(raw_split / "ep_start_end_ids.npy", np.array([[0, 40], [40, 99]]))
    with pytest.raises(ValueError, match="overlapping"):
        c00.unannotated_ranges(str(raw_split), 10)
    (raw_split / "ep_start_end_ids.npy").unlink()
    with pytest.raises(FileNotFoundError):
        c00.unannotated_ranges(str(raw_split), 10)


class _FakeRaft:
    """Encodes (source frame, target frame) ids into the HSV output instead of running RAFT."""
    batch_size = 2

    def hsv(self, src, dst, mag_min):
        assert mag_min == 3.0
        return np.stack([src[:, :, :, 0], dst[:, :, :, 0], np.zeros_like(src[:, :, :, 0])], axis=-1).astype(np.float32)


def test_prepare_flow_preserves_fractional_values(tmp_path):
    c00 = _script("00_prepare_data.py")
    hsv = np.array([0.137, 0.731, 0.00123], dtype=np.float32)

    class FractionalRaft:
        batch_size = 2

        def hsv(self, src, dst, mag_min):
            return np.broadcast_to(hsv, src.shape)

    rgb = np.zeros((3, 8, 8, 3), dtype=np.uint8)
    depth = np.ones((3, 8, 8), dtype=np.float32)
    with h5py.File(tmp_path / "flow.h5", "w") as f:
        c00.add_camera(rgb, depth, f, "static", FractionalRaft(), size=8, horizon=1)
        stored = f["rgb_static_hsv"][:]
        assert stored.dtype == np.float32
        np.testing.assert_array_equal(stored, np.broadcast_to(hsv, stored.shape))


def test_prepare_pairs_chunks_and_state(raw_split, tmp_path):
    import argparse
    from concurrent.futures import ThreadPoolExecutor

    c00 = _script("00_prepare_data.py")
    n = 20
    rgb = np.broadcast_to(np.arange(n, dtype=np.uint8)[:, None, None, None], (n, 16, 16, 3))
    depth = np.random.default_rng(3).random((n, 8, 8), dtype=np.float32)
    with h5py.File(tmp_path / "out.h5", "w") as f:
        dst = f.create_group("out")
        c00.add_camera(rgb, depth, dst, "static", _FakeRaft(), size=8, horizon=3)
        hsv = dst["rgb_static_hsv"][:]
        assert hsv.dtype == np.float32
        assert hsv.shape == (n - 1, 8, 8, 3) and dst["rgb_static_rgb"].shape == (n - 1, 8, 8, 3)
        assert hsv[:, 0, 0, 0].tolist() == list(range(n - 1))
        assert hsv[:, 0, 0, 1].tolist() == [min(t + 3, n - 1) for t in range(n - 1)]
        np.testing.assert_array_equal(dst["depth_static_norm"][:], normalize_depth_minmax(depth[: n - 1]))

        args = argparse.Namespace(size=8, horizon=3)
        ep = f.create_group("episodes/0")
        with ThreadPoolExecutor(2) as pool:
            c00.write_episode(ep, str(raw_split), 15, 30, "b", _FakeRaft(), args, pool)
        assert (ep.attrs["start"], ep.attrs["end"], ep.attrs["length"], ep.attrs["language"]) == (15, 30, 16, "b")
        assert set(ep) == {f"{k}_{c}_{v}" for c in ("static", "gripper") for k, v in
                           (("rgb", "rgb"), ("rgb", "hsv"), ("depth", "norm"))} | {"rel_actions", "robot_obs"}
        assert ep["rgb_gripper_rgb"].shape == (15, 8, 8, 3) and ep["depth_static_norm"].shape == (15, 8, 8)
        assert ep["rel_actions"].shape == (16, 7) and ep["rel_actions"][:, 0].tolist() == list(range(15, 31))
        assert ep["robot_obs"].shape == (16, 15) and ep["robot_obs"][0, 0] == -15.0


def test_prepare_output_names():
    import argparse

    c00 = _script("00_prepare_data.py")
    args = argparse.Namespace(src="data/calvin/task_ABC_D/training/", out_dir="out", size=128, horizon=8)
    assert c00.output_path(args, "lang") == "out/training_s128_h8_hsv_depth.h5"
    assert c00.output_path(args, "nolang") == "out/training_nolang_s128_h8_hsv_depth.h5"


@pytest.fixture
def prepare_run(tmp_path, monkeypatch):
    import argparse
    from types import SimpleNamespace

    script = _script("00_prepare_data.py")
    out = tmp_path / "prepared.h5"
    args = argparse.Namespace(src="unused", gpus="0,1", limit=None, min_frames=30)
    ranges = [(i * 100, i * 100 + 31) for i in range(4)]
    languages = [f"task {i}" for i in range(4)]
    run = SimpleNamespace(script=script, out=out, args=args, started=[], shards={}, values={})
    monkeypatch.setattr(script, "load_annotations", lambda src: (ranges, languages))
    monkeypatch.setattr(script, "unannotated_ranges", lambda *a: (ranges, 2))
    for rank in range(2):
        path = Path(f"{out}.shard{rank}")
        with h5py.File(path, "w") as f:
            for i in range(rank, len(ranges), 2):
                group = f.create_group(f"episodes/{i}")
                group.attrs["start"] = ranges[i][0]
                run.values[str(i)] = np.array([i + 0.00123, i + 0.731], dtype=np.float32)
                group["sample"] = run.values[str(i)]
        run.shards[path] = path.read_bytes()

    def process(target, args):
        return SimpleNamespace(start=lambda: run.started.append(args[0]), exitcode=0, sentinel=args[0])

    monkeypatch.setattr(script.mp, "get_context", lambda method: SimpleNamespace(Process=process))
    monkeypatch.setattr(script.mp.connection, "wait", lambda handles: handles)
    run.prepare = lambda mode="lang": script.prepare(args, mode, str(out))
    return run


@pytest.mark.parametrize("existing_output", [False, True])
@pytest.mark.parametrize("failure", ["copy", "replace"])
def test_prepare_failed_merge_preserves_output_and_all_shards(prepare_run, monkeypatch, existing_output, failure):
    run = prepare_run
    if existing_output:
        with h5py.File(run.out, "w") as f:
            f["previous_output"] = [42]
    before = run.out.read_bytes() if existing_output else None
    original_copy = h5py.Group.copy

    def copy(group, *args, **kwargs):
        if group.file.filename.endswith(".shard1"):
            raise OSError("injected copy failure")
        return original_copy(group, *args, **kwargs)

    def replace(src, dst):
        raise OSError("injected replace failure")

    if failure == "copy":
        monkeypatch.setattr(h5py.Group, "copy", copy)
    else:
        monkeypatch.setattr(run.script.os, "replace", replace)
    with pytest.raises(OSError, match=f"injected {failure} failure"):
        run.prepare()
    assert (run.out.read_bytes() if run.out.exists() else None) == before
    assert all(path.read_bytes() == original for path, original in run.shards.items())
    assert not list(run.out.parent.glob(f"{run.out.name}.*.tmp"))


@pytest.mark.parametrize("mode", ["lang", "nolang"])
def test_prepare_commits_complete_output_before_removing_shards(prepare_run, monkeypatch, mode):
    run = prepare_run
    with h5py.File(run.out, "w") as f:
        f["previous_output"] = [42]
    original_remove = run.script.os.remove
    removed = []

    def remove(path):
        if Path(path) in run.shards:
            with h5py.File(run.out, "r") as f:
                assert set(f["episodes"]) == set(run.values)
            removed.append(Path(path))
        original_remove(path)

    monkeypatch.setattr(run.script.os, "remove", remove)
    run.prepare(mode)
    assert run.started == [0, 1]
    assert set(removed) == set(run.shards)
    assert all(not path.exists() for path in run.shards)
    assert not list(run.out.parent.glob(f"{run.out.name}.*.tmp"))
    with h5py.File(run.out, "r") as f:
        root = f["episodes"]
        assert set(f) == {"episodes"} and root.attrs["num_episodes"] == 4
        if mode == "nolang":
            assert root.attrs["min_frames"] == 30
            assert root.attrs["num_filtered_lt_min_frames"] == 2
            assert root.attrs["trajectory_bounded"]
        for name, value in run.values.items():
            np.testing.assert_array_equal(root[f"{name}/sample"][:], value)
            assert root[f"{name}/sample"].dtype == np.float32
            assert root[name].attrs["start"] == int(name) * 100


@pytest.mark.parametrize("gpus", [None, "", " , ", [], ["", " "]])
def test_prepare_rejects_empty_gpu_list_before_reading_inputs(prepare_run, monkeypatch, gpus):
    run = prepare_run
    run.args.gpus = gpus
    monkeypatch.setattr(run.script, "load_annotations", lambda *a: pytest.fail("annotations read before validation"))
    with pytest.raises(ValueError, match="--gpus must contain at least one GPU"):
        run.prepare()
    assert not run.started and not run.out.exists()
    assert all(path.read_bytes() == original for path, original in run.shards.items())


def test_prepare_cli_rejects_empty_gpu_list(tmp_path):
    script = _script("00_prepare_data.py")
    with pytest.raises(ValueError, match="--gpus must contain at least one GPU"):
        script.main(["--src", "unused", "--out_dir", str(tmp_path), "--gpus", "", "--mode", "lang"])


def test_prepared_lengths_used_by_world_model_and_policy(raw_split, tmp_path):
    import argparse
    from concurrent.futures import ThreadPoolExecutor
    from mwm.policy.data import PolicyWindows

    script = _script("00_prepare_data.py")
    path = tmp_path / "prepared.h5"
    with h5py.File(path, "w") as f, ThreadPoolExecutor(2) as pool:
        script.write_episode(f.create_group("episodes/0"), str(raw_split), 15, 34, "task", _FakeRaft(),
                             argparse.Namespace(size=8, horizon=3), pool)
    world = CalvinWindows(str(path), num_frames=17, height=16, width=24)
    policy = PolicyWindows(str(path), chunk=17)
    assert world.episodes[0][2] == 19 and len(world) == 19  # T=20 raw frames, T-1 stored visual frames
    assert policy.windows == [(0, i) for i in range(4)]  # starts 0..T-17, including the final action
    assert policy[-1]["action"][:, 0].tolist() == list(range(18, 35))
    assert policy[-1]["state"][0] == -18
    with h5py.File(path, "r") as f:
        ep = f["episodes/0"]
        assert ep["rgb_static_rgb"].shape[0] == 19 and ep["rel_actions"].shape[0] == 20
        np.testing.assert_array_equal(policy[-1]["rgb_static"].numpy(), ep["rgb_static_rgb"][3])
        last_rgb = ep["rgb_static_rgb"][-1].astype(np.float32) / 255.0
    np.testing.assert_array_equal(world[-1]["video"][:, :8, :8], np.repeat(last_rgb[None], 17, axis=0))
