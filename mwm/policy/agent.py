"""Closed-loop CALVIN agent: plan a 17-step chunk, execute the first `execute_steps`, replan."""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np
import torch

from mwm.policy.backbone import build_panel
from mwm.policy.checkpoint import load_policy

CELL = (128, 128)  # (height, width) of one grid cell


def to_cell(image) -> torch.Tensor:
    """Env camera frame (200x200 static / 84x84 gripper, any integer dtype) -> uint8 [128,128,3].

    cv2 INTER_AREA, the resize that produced the 128x128 training frames.
    """
    image = np.asarray(image)
    if image.dtype != np.uint8:  # pybullet without numpy support returns int64 frames
        image = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    image = np.ascontiguousarray(image)
    if image.shape[:2] != CELL:
        image = cv2.resize(image, (CELL[1], CELL[0]), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(image)


class PolicyAgent:
    """`reset()` at every subtask, `step(obs, instruction)` -> 7-dim relative action with a +-1 gripper."""

    def __init__(self, checkpoint: str, model_root: str, contexts: dict[str, torch.Tensor], execute_steps: int = 12,
                 device="cuda", *, legacy_calvin_normalization: bool = False):
        self.device = torch.device(device)
        self.backbone, self.head, self.config = load_policy(
            checkpoint, model_root, self.device, legacy_calvin_normalization=legacy_calvin_normalization)
        self.contexts = {k: v.to(self.device) for k, v in contexts.items()}
        self.execute_steps = execute_steps
        self.queue: deque[np.ndarray] = deque()

    def reset(self) -> None:
        self.queue.clear()

    def _context(self, instruction: str) -> torch.Tensor:
        return self.contexts[instruction].unsqueeze(0)

    @torch.no_grad()
    def plan(self, obs: dict, instruction: str) -> np.ndarray:
        """Predicted chunk [chunk, 7] for the current observation (depth is never read)."""
        rgb = obs["rgb_obs"]
        panel = build_panel(to_cell(rgb["rgb_static"]), to_cell(rgb["rgb_gripper"])).unsqueeze(0)
        context = self._context(instruction)
        state = torch.as_tensor(np.asarray(obs["robot_obs"], dtype=np.float32), device=self.device).unsqueeze(0)
        return self._predict(panel, context, state).cpu().numpy()

    def _predict(self, panel, context, state):
        features = self.backbone(self.backbone.encode(panel), context)
        return self.head.predict(features, context, state)[0].float()

    def step(self, obs: dict, instruction: str) -> np.ndarray:
        if not self.queue:
            self.queue.extend(self.plan(obs, instruction)[:self.execute_steps])
        action = np.asarray(self.queue.popleft(), dtype=np.float32).copy()
        action[6] = 1.0 if action[6] > 0 else -1.0
        return action
