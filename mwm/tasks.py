"""CALVIN evaluation windows and H5 helpers for video generation."""

from __future__ import annotations

import argparse
import glob
import os
import re

import h5py

from mwm.config import as_list
from mwm.data.calvin import CALVIN_GRID, CalvinWindows
from mwm.provenance import digest, file_identity


# ------------------------------------------------------------------ task sources
class CalvinTasks:
    """CALVIN windows every `frame_step` frames; the clip is exactly what training saw (flow/depth zero in frame 0)."""

    grid = CALVIN_GRID  # rows static / gripper, columns follow CALVIN_VIEWS
    cell_names = ["static_rgb", "static_flow", "static_depth", "gripper_rgb", "gripper_flow", "gripper_depth"]

    def __init__(self, h5_paths, frame_step=8, num_frames=17, height=256, width=384):
        self.windows = CalvinWindows(h5_paths, num_frames=num_frames, stride=frame_step, height=height, width=width)
        stems = [os.path.splitext(os.path.basename(p))[0] for p in self.windows.h5_paths]
        if len(set(stems)) != len(stems):
            raise ValueError("CALVIN H5 basenames must be unique to avoid window-key collisions")
        self.index = {}
        for i, (e, start) in enumerate(self.windows.windows):
            p, name = self.windows.episodes[e][:2]
            self.index[f"{stems[p]}/{name}/{start}"] = i
        self.provenance = {
            "source": "calvin", "version": 1,
            "data_stat": [file_identity(p, content=False) for p in self.windows.h5_paths],
            "frame_step": frame_step, "num_frames": num_frames, "height": height, "width": width,
            "windows_sha256": digest([(k, self.prompt(k)) for k in self.keys()]),
        }

    def keys(self) -> list[str]:
        return list(self.index)

    def get(self, key: str) -> dict:
        return self.windows[self.index[key]]

    def prompt(self, key: str) -> str:
        return self.windows.episodes[self.windows.windows[self.index[key]][0]][3]


def calvin_source(args) -> CalvinTasks:
    return CalvinTasks(as_list(args.val_h5), args.frame_step, args.num_frames, args.height, args.width)


def add_source_args(parser: argparse.ArgumentParser):
    """Shared source flags for video generation and reference clips."""
    shared = parser.add_argument_group("CALVIN evaluation windows")
    shared.add_argument("--source", default="calvin", choices=["calvin"])
    shared.add_argument("--val_h5", help="[calvin] Validation H5 file(s): list or comma-separated.")
    shared.add_argument("--frame_step", type=int, default=8,
                        help="[calvin] Evaluation window stride: a window starts every N frames of each episode.")
    shared.add_argument("--num_frames", type=int, default=17)
    shared.add_argument("--height", type=int, default=256, help="[calvin] Clip height.")
    shared.add_argument("--width", type=int, default=384, help="[calvin] Clip width.")
    shared.add_argument("--max_windows", type=int, default=0, help="Only the first N windows (0 = all).")
    gen = parser.add_argument_group("(generate)")
    gen.add_argument("--model_root", default="models", help="Directory that contains Wan-AI/Wan2.2-TI2V-5B/.")
    gen.add_argument("--text_cache", help="T5 context cache(s): packed .safetensors; list or comma-separated.")
    gen.add_argument("--num_inference_steps", type=int, default=20)
    gen.add_argument("--seed", type=int, default=1)


def add_rank_args(parser: argparse.ArgumentParser):
    """`--rank r --world_size N`: process r handles `keys[r::N]` and writes `<output stem>_rank<r><ext>`."""
    parser.add_argument("--rank", type=int, default=int(os.environ.get("RANK", 0)))
    parser.add_argument("--world_size", type=int, default=int(os.environ.get("WORLD_SIZE", 1)))


# ------------------------------------------------------------------ per-rank H5 files
def h5_keys(path: str, dataset: str = "video", group: str = "episodes") -> list[str]:
    """Keys of all clips that have `<group>/<key>/<dataset>` in an H5 file ([] if the file does not exist)."""
    if not os.path.isfile(path):
        return []
    keys, suffix = [], "/" + dataset

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and name.endswith(suffix):
            keys.append(name[:-len(suffix)])

    with h5py.File(path, "r") as f:
        if group in f:
            f[group].visititems(visit)
    return keys


def rank_path(path: str, rank: int) -> str:
    """`<stem>_rank<r><ext>`: the part of `path` written by process `rank`."""
    stem, ext = os.path.splitext(path)
    return f"{stem}_rank{rank}{ext}"


def rank_files(path: str) -> list[str]:
    """Existing `<stem>_rank<r><ext>` parts of `path`, ordered by rank."""
    base, ext = os.path.splitext(path)
    pattern = re.compile(re.escape(base) + r"_rank(\d+)" + re.escape(ext))
    matches = [(pattern.fullmatch(p), p) for p in glob.glob(f"{glob.escape(base)}_rank*{ext}")]
    return [p for m, p in sorted((int(m.group(1)), p) for m, p in matches if m)]
