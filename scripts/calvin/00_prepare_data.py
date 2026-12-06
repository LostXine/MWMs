"""Raw CALVIN split (episode_XXXXXXX.npz frames) -> the episodic H5 that training, generation and the policy read.

Two episode sets, written to two files in --out_dir (both by default, or one with --mode lang / nolang):
  lang:   <split>_s<size>_h<horizon>_hsv_depth.h5, one episode per language annotation range
          (lang_annotations/auto_lang_ann.npy); ranges may overlap each other, as in CALVIN.
  nolang: <split>_nolang_s<size>_h<horizon>_hsv_depth.h5, one episode per maximal run of frames that no annotation
          covers, if >= --min_frames long. By construction it shares no frame with the lang episodes.
<split> is the name of --src (training, validation).

For an episode of T raw frames and each camera c in {static, gripper} (all at --size x --size):
  rgb_{c}_rgb     uint8   [T-1,S,S,3]  RGB (cv2 INTER_AREA)
  rgb_{c}_hsv     float32 [T-1,S,S,3]  RAFT flow t -> min(t+horizon, T-1) as HSV, magnitude floor = horizon
  depth_{c}_norm  float32 [T-1,S,S]    per-frame min-max depth (cv2 INTER_NEAREST)
plus rel_actions float64 [T,7] and robot_obs float64 [T,15] (the policy's targets and state), and attrs start,
end (inclusive raw frame indices), length (T) and language ("" for nolang).

One worker per GPU processes every world-th episode; the shards are merged into the output file.

Example (training: both files; validation: the language file only, as training and evaluation use):
  python scripts/calvin/00_prepare_data.py --config configs/calvin/data.yaml \
      --src data/calvin/task_ABC_D/training --out_dir data/calvin/task_ABC_D_h5
  python scripts/calvin/00_prepare_data.py --config configs/calvin/data.yaml \
      --src data/calvin/task_ABC_D/validation --out_dir data/calvin/task_ABC_D_h5 --mode lang
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import multiprocessing.connection
import os
import re
from concurrent.futures import ThreadPoolExecutor

import cv2
import h5py
import numpy as np
from tqdm import tqdm

from mwm.config import as_list, parse_args
from mwm.data.modalities import RaftFlow, normalize_depth_minmax

CAMERAS = ("static", "gripper")
STATE_KEYS = ("rel_actions", "robot_obs")


# ---------------------------------------------------------------- episodes
def load_annotations(split_dir: str) -> tuple[list[tuple[int, int]], list[str]]:
    meta = np.load(os.path.join(split_dir, "lang_annotations", "auto_lang_ann.npy"), allow_pickle=True).item()
    ranges = [(int(s), int(e)) for s, e in meta["info"]["indx"]]
    return ranges, [str(a) for a in meta["language"]["ann"]]


def unannotated_ranges(split_dir: str, min_frames: int) -> tuple[list[tuple[int, int]], int]:
    """Unannotated runs within each trajectory -> (runs with >= min_frames, #shorter runs)."""
    if min_frames < 2:
        raise ValueError("min_frames must be at least 2")
    bounds = np.load(os.path.join(split_dir, "ep_start_end_ids.npy"), allow_pickle=False)
    if (bounds.ndim != 2 or bounds.shape[1] != 2 or not np.issubdtype(bounds.dtype, np.integer)
            or np.any(bounds < 0) or np.any(bounds[:, 1] < bounds[:, 0])):
        raise ValueError("invalid trajectory bounds in ep_start_end_ids.npy")
    bounds = bounds[np.argsort(bounds[:, 0])]
    if len(bounds) > 1 and np.any(bounds[1:, 0] <= bounds[:-1, 1]):
        raise ValueError("overlapping trajectory bounds in ep_start_end_ids.npy")
    frames = sorted(int(m.group(1)) for m in map(re.compile(r"episode_(\d{7})\.npz").fullmatch, os.listdir(split_dir)) if m)
    if not frames:
        raise FileNotFoundError(f"no episode_*.npz frames in {split_dir}")
    ann_ranges, _ = load_annotations(split_dir)
    size = max([frames[-1]] + [int(e) for _, e in bounds] + [e for _, e in ann_ranges]) + 2
    free = np.zeros(size, dtype=np.int8)
    free[frames] = 1
    for s, e in ann_ranges:
        free[s:e + 1] = 0
    covered = np.zeros(size, dtype=bool)
    runs = []
    for start, end in bounds:
        covered[start:end + 1] = True
        edges = np.flatnonzero(np.diff(np.r_[0, free[start:end + 1], 0]))
        runs.extend((int(start + s), int(start + e - 1)) for s, e in zip(edges[::2], edges[1::2]))
    if not covered[frames].all():
        raise ValueError("raw frames outside ep_start_end_ids.npy trajectory bounds")
    kept = [(s, e) for s, e in runs if e - s + 1 >= min_frames]
    return kept, len(runs) - len(kept)


class RawFrames:
    """One key of raw frames `start..end` (inclusive), read from the .npz files on slicing."""

    def __init__(self, split_dir: str, start: int, end: int, key: str, pool: ThreadPoolExecutor):
        self.split_dir, self.start, self.end, self.key, self.pool = split_dir, start, end, key, pool

    def __len__(self) -> int:
        return self.end - self.start + 1

    def _load(self, i: int) -> np.ndarray:
        with np.load(os.path.join(self.split_dir, f"episode_{self.start + i:07d}.npz")) as z:
            return z[self.key]

    def __getitem__(self, s: slice) -> np.ndarray:
        return np.stack(list(self.pool.map(self._load, range(*s.indices(len(self))))))


# ---------------------------------------------------------------- modalities
def add_camera(rgb_src, depth_src, dst: h5py.Group, cam: str, raft: RaftFlow, size: int, horizon: int) -> None:
    """Write rgb/hsv/depth of one camera; `rgb_src`/`depth_src` are [T,...] arrays (or anything sliceable)."""
    n = len(rgb_src) - 1
    if n < 1:
        raise ValueError(f"{dst.name}: {n + 1} frames, need >= 2")
    rgb_out = dst.create_dataset(f"rgb_{cam}_rgb", (n, size, size, 3), np.uint8)
    hsv_out = dst.create_dataset(f"rgb_{cam}_hsv", (n, size, size, 3), np.float32)
    depth_out = dst.create_dataset(f"depth_{cam}_norm", (n, size, size), np.float32)
    chunk = raft.batch_size * 4
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        rgb = rgb_src[a:min(b + horizon, n + 1)]  # frames t and their flow targets min(t + horizon, T-1)
        if rgb.dtype != np.uint8:
            raise TypeError(f"{dst.name}: expected uint8 RGB, got {rgb.dtype}")
        if rgb.shape[1:3] != (size, size):
            rgb = np.stack([cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA) for x in rgb])
        targets = np.minimum(np.arange(a, b) + horizon, n) - a
        depth = depth_src[a:b].astype(np.float32)
        if depth.shape[1:3] != (size, size):
            depth = np.stack([cv2.resize(x, (size, size), interpolation=cv2.INTER_NEAREST) for x in depth])
        rgb_out[a:b] = rgb[:b - a]
        hsv_out[a:b] = raft.hsv(rgb[:b - a], rgb[targets], mag_min=float(horizon))
        depth_out[a:b] = normalize_depth_minmax(depth)


def write_episode(dst: h5py.Group, split_dir: str, start: int, end: int, language: str, raft: RaftFlow,
                  args: argparse.Namespace, pool: ThreadPoolExecutor) -> None:
    dst.attrs.update(start=start, end=end, length=end - start + 1, language=language)
    for cam in CAMERAS:
        add_camera(RawFrames(split_dir, start, end, f"rgb_{cam}", pool),
                   RawFrames(split_dir, start, end, f"depth_{cam}", pool), dst, cam, raft, args.size, args.horizon)
    for key in STATE_KEYS:
        dst[key] = RawFrames(split_dir, start, end, key, pool)[:]


def run_shard(rank: int, world: int, gpu: str, episodes: list, out: str, args: argparse.Namespace) -> None:
    raft = RaftFlow(f"cuda:{gpu}", args.batch_size)
    with h5py.File(f"{out}.shard{rank}", "w") as dst, ThreadPoolExecutor(args.io_threads) as pool:
        root = dst.create_group("episodes")
        for i in tqdm(range(rank, len(episodes), world), desc=f"gpu {gpu}", position=rank):
            (start, end), language = episodes[i]
            write_episode(root.create_group(str(i)), args.src, start, end, language, raft, args, pool)


def prepare(args: argparse.Namespace, mode: str, out: str) -> None:
    """Write one episode set (`lang` or `nolang`) of --src to `out`."""
    gpus = as_list(args.gpus)
    if not gpus:
        raise ValueError("--gpus must contain at least one GPU")
    if mode == "lang":
        ranges, languages = load_annotations(args.src)
        attrs = {}
    else:
        ranges, n_short = unannotated_ranges(args.src, args.min_frames)
        languages = [""] * len(ranges)
        attrs = {"min_frames": args.min_frames, "num_filtered_lt_min_frames": n_short,
                 "trajectory_bounded": True}
    episodes = list(zip(ranges, languages))[:args.limit]

    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=run_shard, args=(r, len(gpus), g, episodes, out, args)) for r, g in enumerate(gpus)]
    for p in procs:
        p.start()
    running = list(procs)
    while running:
        mp.connection.wait([p.sentinel for p in running])
        for p in [p for p in running if p.exitcode is not None]:
            running.remove(p)
            if p.exitcode != 0:
                for other in running:
                    other.terminate()
                raise SystemExit(f"worker {procs.index(p)} failed (exit code {p.exitcode}); nothing merged")

    tmp = f"{out}.{os.getpid()}.tmp"
    try:
        with h5py.File(tmp, "w") as dst:
            root = dst.create_group("episodes")
            root.attrs.update(num_episodes=len(episodes), **attrs)
            for rank in range(len(gpus)):
                with h5py.File(f"{out}.shard{rank}", "r") as shard:
                    for name in shard["episodes"]:
                        shard.copy(shard["episodes"][name], root, name=name)
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    for rank in range(len(gpus)):
        os.remove(f"{out}.shard{rank}")
    print(f"wrote {len(episodes)} {mode} episodes to {out}")


def output_path(args: argparse.Namespace, mode: str) -> str:
    split = os.path.basename(os.path.normpath(args.src))
    tag = "_nolang" if mode == "nolang" else ""
    return os.path.join(args.out_dir, f"{split}{tag}_s{args.size}_h{args.horizon}_hsv_depth.h5")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True, help="Raw CALVIN split directory, e.g. task_ABC_D/training")
    parser.add_argument("--out_dir", required=True, help="Directory for the output H5 file(s)")
    parser.add_argument("--mode", default="both", choices=["both", "lang", "nolang"],
                        help="Episode sets to write (default: both, one file each)")
    parser.add_argument("--min_frames", type=int, default=30, help="nolang: drop shorter unannotated runs")
    parser.add_argument("--limit", type=int, default=None, help="Only write the first N episodes (for testing)")
    parser.add_argument("--size", type=int, default=128, help="Output resolution (square, divisible by 8)")
    parser.add_argument("--horizon", type=int, default=8, help="Flow frame offset; also the flow magnitude floor")
    parser.add_argument("--batch_size", type=int, default=256, help="RAFT frame pairs per forward pass")
    parser.add_argument("--gpus", default="0", help="GPUs, list or comma-separated, one worker each: indices into "
                                                    "CUDA_VISIBLE_DEVICES when it is set, else physical GPU ids")
    parser.add_argument("--io_threads", type=int, default=8, help="Threads per worker reading .npz frames")
    args = parse_args(parser, argv)
    os.makedirs(args.out_dir, exist_ok=True)
    for mode in (("lang", "nolang") if args.mode == "both" else (args.mode,)):
        prepare(args, mode, output_path(args, mode))


if __name__ == "__main__":
    main()
