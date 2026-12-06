"""CALVIN policy windows from `*_s128_h8_hsv_depth.h5` (language episodes).

A window is `(episode, start)` with `start` in `0 .. length - chunk`, where `length` is the episode's number of
actions. It yields the two 128x128 RGB frames at `start`, the relative actions `start .. start + chunk - 1`, the
robot state at `start`, and the episode's instruction.
Episodes shorter than `chunk` yield one window at `start=0`, repeating the final action to fill the chunk.

With `shift > 0` (training only) the frames are instead read at their native resolution from the raw CALVIN split
(`episode_XXXXXXX.npz`, static 200x200, gripper 84x84; H5 frame `start` is raw frame `attrs["start"] + start`) and
randomly shifted before the 128x128 resize (`random_shift`). `views=2` adds a second, independently shifted copy of
the same frames as `rgb_static2` / `rgb_gripper2`.
"""

from __future__ import annotations

import os

import h5py
import numpy as np
import torch

RGB_KEYS = ("rgb_static_rgb", "rgb_gripper_rgb")
NATIVE_KEYS = ("rgb_static", "rgb_gripper")  # in the raw CALVIN .npz files
CELL = 128


def random_shift(image: np.ndarray, pad: int, size: int = CELL) -> np.ndarray:
    """DrQ-style random shift of a uint8 [H,W,3] frame: replicate-pad by `pad` pixels, crop back to H x W at a
    uniformly random offset, then resize to size x size with cv2.INTER_AREA (the resize applied to H5 and env
    frames). The offset comes from torch's RNG, which DataLoader seeds per worker (numpy's it does not)."""
    import cv2

    h, w = image.shape[:2]
    if pad > 0:
        dy, dx = (int(v) for v in torch.randint(0, 2 * pad + 1, (2,)))
        image = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), mode="edge")[dy:dy + h, dx:dx + w]
    image = np.ascontiguousarray(image, dtype=np.uint8)
    if image.shape[:2] == (size, size):
        return image
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


class PolicyWindows(torch.utils.data.Dataset):
    def __init__(self, h5_path: str, chunk: int = 17, stride: int = 1, limit: int | None = None,
                 native_dir: str | None = None, shift: int = 0, views: int = 1):
        """`shift`: pad in native pixels of the static camera; the gripper camera shifts by the same fraction of
        its width (2 px of 84 at shift 4). `native_dir`: the raw CALVIN split the H5 was built from."""
        if chunk <= 0:
            raise ValueError("chunk must be positive")
        if stride <= 0:
            raise ValueError("stride must be positive")
        if shift < 0:
            raise ValueError("shift must be nonnegative")
        if shift and not native_dir:
            raise ValueError("shift augmentation reads native frames: pass native_dir (the raw CALVIN split)")
        if views not in (1, 2) or (views == 2 and not shift):
            raise ValueError("views must be 1, or 2 together with shift > 0")
        self.h5_path, self.chunk = h5_path, chunk
        self.native_dir, self.shift, self.views = native_dir, shift, views
        self.episodes: dict[int, tuple[str, np.ndarray, np.ndarray]] = {}  # name -> (prompt, actions, states)
        self.raw_start: dict[int, int] = {}  # name -> raw frame index of H5 frame 0
        windows = []
        with h5py.File(h5_path, "r") as f:
            for name in sorted(f["episodes"], key=int):
                ep = f["episodes"][name]
                if "rel_actions" not in ep or "robot_obs" not in ep:
                    raise KeyError(f"{h5_path}: episode {name} has no rel_actions/robot_obs; rebuild it with "
                                   "scripts/calvin/00_prepare_data.py")
                prompt = ep.attrs.get("language", "")
                prompt = (prompt.decode() if isinstance(prompt, bytes) else str(prompt)).strip()
                actions = np.asarray(ep["rel_actions"], dtype=np.float32)
                self.episodes[int(name)] = (prompt, actions, np.asarray(ep["robot_obs"], dtype=np.float32))
                if shift and "start" not in ep.attrs:
                    raise KeyError(f"{h5_path}: episode {name} has no `start` attr to locate its raw frames")
                self.raw_start[int(name)] = int(ep.attrs.get("start", 0))
                windows += [(int(name), s) for s in range(0, max(len(actions) - chunk, 0) + 1, stride)]
        if limit:  # an evenly spaced subset, e.g. for validation
            windows = windows[::max(1, len(windows) // limit)][:limit]
        self.windows = windows
        self._file, self._pid = None, None

    def __len__(self) -> int:
        return len(self.windows)

    def __getstate__(self) -> dict:
        return {**self.__dict__, "_file": None, "_pid": None}  # h5py handles cannot be pickled

    def _h5(self) -> h5py.File:
        if self._pid != os.getpid():  # (re)open lazily inside each DataLoader worker
            self._file, self._pid = h5py.File(self.h5_path, "r"), os.getpid()
        return self._file

    def _shifted(self, episode: int, start: int) -> dict:
        frame = min(start, len(self.episodes[episode][1]) - 2)  # the H5 holds one frame fewer than actions
        path = os.path.join(self.native_dir, f"episode_{self.raw_start[episode] + frame:07d}.npz")
        with np.load(path) as z:
            static, gripper = (np.asarray(z[key]) for key in NATIVE_KEYS)
        pad_gripper = max(1, round(self.shift * gripper.shape[1] / static.shape[1]))
        out = {}
        for view in range(1, self.views + 1):
            suffix = "" if view == 1 else str(view)
            out["rgb_static" + suffix] = torch.from_numpy(random_shift(static, self.shift))
            out["rgb_gripper" + suffix] = torch.from_numpy(random_shift(gripper, pad_gripper))
        return out

    def __getitem__(self, i: int) -> dict:
        episode, start = self.windows[i]
        prompt, actions, states = self.episodes[episode]
        if self.shift:
            sample = self._shifted(episode, start)
        else:
            ep = self._h5()["episodes"][str(episode)]
            frames = [ep[key][min(start, ep[key].shape[0] - 1)] for key in RGB_KEYS]
            sample = {"rgb_static": torch.from_numpy(np.ascontiguousarray(frames[0])),
                      "rgb_gripper": torch.from_numpy(np.ascontiguousarray(frames[1]))}
        rows = np.minimum(np.arange(start, start + self.chunk), len(actions) - 1)
        return {**sample,
                "action": torch.from_numpy(actions[rows]),
                "state": torch.from_numpy(states[min(start, len(states) - 1)]),
                "prompt": prompt}


def collate(items: list[dict]) -> dict:
    return {k: [x[k] for x in items] if isinstance(items[0][k], str) else torch.stack([x[k] for x in items])
            for k in items[0]}
