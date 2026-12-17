"""Single-GPU CALVIN policy latency with eager execution or CUDA graphs and live text encoding."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from mwm.config import parse_args
from mwm.pipeline import WanTI2V
from mwm.provenance import digest, file_identity
from mwm.policy.agent import PolicyAgent

STEPS = 12
PROMPT = "Take the blue block from the drawer"


class PlanGraph:
    """Replay a fixed-shape GPU plan. The output buffer is reused on every call."""

    @torch.no_grad()
    def __init__(self, predict, inputs):
        self.device = inputs[1].device  # live T5 context
        with torch.cuda.device(self.device):
            self.inputs = tuple(x.to(self.device, copy=True) for x in inputs)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    predict(*self.inputs)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = predict(*self.inputs)

    @torch.no_grad()
    def __call__(self, panel, context, state):
        for dst, src in zip(self.inputs, (panel, context, state)):
            if dst.shape != src.shape or dst.dtype != src.dtype:
                raise ValueError("CUDA graph input shape or dtype changed")
            dst.copy_(src)
        with torch.cuda.device(self.device):
            self.graph.replay()
        return self.output


class LiveAgent(PolicyAgent):
    def __init__(self, checkpoint, model_root, legacy):
        super().__init__(checkpoint, model_root, {}, execute_steps=STEPS,
                         legacy_calvin_normalization=legacy)
        if self.head.chunk != 17:
            raise ValueError("This benchmark expects a 17-action CALVIN checkpoint")
        self.text = WanTI2V.from_pretrained(model_root, dit=False, vae=False, text_encoder=True).eval()
        self.encodes = 0
        self.graph = None

    def _predict(self, panel, context, state):
        if self.graph is None:
            return super()._predict(panel, context, state)
        return self.graph(panel, context, state)

    @torch.no_grad()
    def prepare(self, seed, cuda_graph):
        if self.graph is not None:
            raise RuntimeError("Graph already prepared")
        rng = np.random.default_rng(seed)
        cases = [(observation(rng), text) for text in (PROMPT, "Open the drawer")]
        refs = [self.plan(obs, text) for obs, text in cases]
        if cuda_graph and np.array_equal(*refs):
            raise RuntimeError("Identical reference plans cannot validate replay. Try a different seed.")

        # Keep constant placement identical in both timed paths.
        vae, dit = self.backbone.vae, self.backbone.dit
        vae.mean = vae.mean.to(self.device)
        vae.inv_std = vae.inv_std.to(self.device)
        dit.freqs = tuple(f.to(self.device) for f in dit.freqs)
        if cuda_graph:
            panel = torch.zeros(1, 3, 256, 384, device=self.device)
            state = torch.zeros(1, 15, device=self.device)
            self.graph = PlanGraph(super()._predict, (panel, self._context(PROMPT), state))
        for (obs, text), ref in zip(cases, refs):
            actions = self.plan(obs, text)
            # Tolerance is much smaller than one action bin (2/256).
            if not np.isfinite(actions).all() or not np.allclose(actions, ref, atol=1e-6, rtol=0):
                self.graph = None
                diff = np.abs(actions - ref).max()
                raise RuntimeError(f"Plan differs from eager reference (max absolute difference {diff})")

    def _context(self, instruction):
        self.encodes += 1
        return self.text.encode_prompt([instruction])


def observation(rng):
    return {
        "rgb_obs": {
            "rgb_static": rng.integers(0, 256, (200, 200, 3), dtype=np.uint8),
            "rgb_gripper": rng.integers(0, 256, (84, 84, 3), dtype=np.uint8),
        },
        "robot_obs": rng.standard_normal(15).astype(np.float32),
    }


def trial(agent, warmup, cycles, seed):
    rng = np.random.default_rng(seed)
    agent.reset()
    samples = []
    for i in range(warmup + cycles):
        row = []
        before = agent.encodes
        for k in range(STEPS):
            obs = observation(rng)
            torch.cuda.synchronize()
            start = time.perf_counter()
            action = agent.step(obs, PROMPT)
            torch.cuda.synchronize()
            row.append((time.perf_counter() - start) * 1000)
            if len(agent.queue) != STEPS - k - 1 or agent.encodes != before + 1:
                raise RuntimeError("Expected one live encoding and one plan per cycle")
            if action.shape != (7,) or not np.isfinite(action).all():
                raise RuntimeError("Invalid policy action")
        if i >= warmup:
            samples.append(row)
    return samples


def summarize(samples):
    steps = np.asarray(samples, dtype=float).reshape(-1, STEPS)
    plans = steps[:, 0]
    return dict(plans=len(plans), mean_plan_ms=float(plans.mean()),
                median_plan_ms=float(np.median(plans)),
                p95_plan_ms=float(np.sort(plans)[(95 * len(plans) - 1) // 100]),
                max_plan_ms=float(plans.max()), mean_action_ms=float(steps.mean()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model_root", default="models")
    parser.add_argument("--legacy_calvin_normalization", action="store_true",
                        help="Use the original VAE scaling order for released checkpoints")
    parser.add_argument("--cuda_graph", action="store_true",
                        help="Capture the GPU policy once and check replay against eager before timing")
    parser.add_argument("--warmup", type=int, default=20, help="Warm-up cycles per trial")
    parser.add_argument("--cycles", type=int, default=100, help="Measured cycles per trial")
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, help="Save summary and raw step times to a new JSON file")
    args = parse_args(parser, argv)
    if min(args.cycles, args.trials) < 1 or min(args.warmup, args.seed) < 0:
        parser.error("cycles and trials must be positive, warmup and seed nonnegative")
    if args.output and args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    weights = file_identity(args.checkpoint)
    root = Path(__file__).resolve().parents[1]
    source = digest({str(p.relative_to(root)): file_identity(p) for p in root.rglob("*.py")})
    agent = LiveAgent(args.checkpoint, args.model_root, args.legacy_calvin_normalization)
    torch.cuda.reset_peak_memory_stats()
    agent.prepare(args.seed, args.cuda_graph)
    samples = [trial(agent, args.warmup, args.cycles, args.seed) for _ in range(args.trials)]
    result = dict(mode="graph_live" if args.cuda_graph else "eager_live", checkpoint=Path(args.checkpoint).name, prompt=PROMPT,
                  legacy_calvin_normalization=args.legacy_calvin_normalization,
                  peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                  peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                  checkpoint_sha256=weights["sha256"], source_sha256=source,
                  gpu=torch.cuda.get_device_name(), torch_version=torch.__version__, cuda=torch.version.cuda,
                  threads=torch.get_num_threads(), cublas_workspace=os.getenv("CUBLAS_WORKSPACE_CONFIG"),
                  seed=args.seed, warmup=args.warmup, trials=args.trials, cycles=args.cycles,
                  execute_steps=STEPS, summary=summarize(samples))
    print(json.dumps(result, indent=2))
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(dict(result, step_ms=samples), f, indent=2)


if __name__ == "__main__":
    main()
