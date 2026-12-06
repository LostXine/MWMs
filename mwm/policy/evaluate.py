"""Closed-loop CALVIN ABC->D evaluation (the official long-horizon protocol).

1000 chains of 5 subtasks, at most 360 env steps per subtask, instruction = the first validation annotation of
the task; the score is the average number of subtasks completed in a row (`avg_seq_len`).

    python -m mwm.policy.evaluate --config configs/calvin/policy_eval.yaml \
        --checkpoint outputs/calvin_policy_best/step-16000.safetensors --output_dir outputs/calvin_policy/eval \
        [--shard_id 0 --num_shards 4]
    python -m mwm.policy.evaluate --output_dir outputs/calvin_policy/eval --aggregate

Needs a CALVIN checkout (`--calvin_root`, with its calvin_env submodule) and the `[calvin]` extra. Each chain is
written to `<output_dir>/seq_NNNNN.json`, so shards can run in parallel and a re-run resumes.

Reproducibility: every chain is a function of its own id. A fresh simulator is built per chain (pybullet keeps
state across resets), torch/numpy/random are seeded per chain, GPU kernels run deterministically, and CALVIN's
initial-condition hash is replaced by a bit-exact pure-Python FNV-1 (the C `pyhash` does not build on new
Pythons, and shims that differ change block placements). On the same GPU model and software, a re-run
reproduces every action; other GPUs give slightly different rollouts.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before CUDA initialises

import argparse
import hashlib
import json
import random
import re
import sys
import types
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from mwm.config import parse_args
from mwm.provenance import (ensure_manifest, file_identity, model_identity, run_manifest,
                            text_identity, tree_identity, validate_manifest)

EP_LEN = 360
NUM_SUBTASKS = 5


# ---------------------------------------------------------------- CALVIN imports
class fnv1_32:  # noqa: N801 - pyhash's spelling
    """pyhash 0.9.3's FNV-1 (32 bit, seed 0); a str is hashed through its UTF-16-LE code units."""

    KNOWN = {"abc": 2203671488, b"abc": 2230358368, "dict_values([1])": 4039734153, "": 0}

    def __call__(self, data, seed: int = 0) -> int:
        if isinstance(data, str):
            data = data.encode("utf-16-le")
        h = seed & 0xFFFFFFFF
        for byte in bytes(data):
            h = ((h * 0x01000193) & 0xFFFFFFFF) ^ byte
        return h


def import_calvin(calvin_root: str):
    """Put calvin_env and calvin_models on the path and return the evaluation helpers.

    `calvin_agent.evaluation.utils` imports the MCIL model and rendering utilities (pytorch-lightning) at module
    scope without using them for evaluation; both are stubbed, as is `pyhash` (see `fnv1_32`).
    """
    root = Path(calvin_root).resolve()
    for sub in ("calvin_models", "calvin_env"):
        if not (root / sub).is_dir():
            raise FileNotFoundError(f"{root / sub} not found; clone CALVIN with --recurse-submodules")
        sys.path.insert(0, str(root / sub))
    stubs = {"calvin_agent.models.mcil": {"MCIL": object},
             "calvin_agent.utils.utils": {"add_text": None, "format_sftp_path": None},
             "pyhash": {"fnv1_32": fnv1_32}}
    for name, attrs in stubs.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        sys.modules[name] = module
    hasher = fnv1_32()
    assert all(hasher(k) == v for k, v in fnv1_32.KNOWN.items())

    import hydra
    from calvin_agent.evaluation.multistep_sequences import get_sequences
    from calvin_agent.evaluation.utils import get_env_state_for_initial_condition
    from calvin_env.envs.play_table_env import get_env
    from omegaconf import OmegaConf

    conf = root / "calvin_models" / "conf"
    oracle = hydra.utils.instantiate(OmegaConf.load(conf / "callbacks/rollout/tasks/new_playtable_tasks.yaml"))
    annotations = OmegaConf.load(conf / "annotations/new_playtable_validation.yaml")
    instructions = {task: str(annotations[task][0]) for task in annotations}
    return get_sequences, get_env_state_for_initial_condition, get_env, oracle, instructions


# ---------------------------------------------------------------- results
def policy_manifest(args, sequences, instructions) -> dict:
    root = Path(args.calvin_root)
    return run_manifest({
        "kind": "calvin_policy", "version": 2,
        "vae_normalization": ("bfloat16_before_scaling" if args.legacy_calvin_normalization
                              else "float32_before_bfloat16"),
        "checkpoint": file_identity(args.checkpoint), "model": model_identity(args.model_root),
        "text": text_identity(args.text_cache), "env_config": tree_identity(args.env_config),
        "calvin": {p: tree_identity(root / p) for p in (
            "calvin_models/calvin_agent/evaluation", "calvin_models/conf", "calvin_env/calvin_env",
            "calvin_env/conf", "calvin_env/data")},
        "execute_steps": args.execute_steps, "seed": args.seed, "ep_len": EP_LEN,
        "instructions": instructions, "episodes": len(sequences),
        "sequences": [{"seq_id": i, "initial_state": initial, "sequence": list(tasks),
                       "seed": (args.seed * 1_000_003 + i) % 2**31}
                      for i, (initial, tasks) in enumerate(sequences)],
    })


def read_results(output_dir: str, manifest: dict) -> dict:
    """Validate all existing results before resuming or aggregating any subset."""
    settings = manifest["settings"]
    plans = settings["sequences"]
    if (settings.get("kind") != "calvin_policy" or len(plans) != settings["episodes"]
            or settings["episodes"] < 1):
        raise ValueError("invalid policy run manifest")
    results = {}
    for path in sorted(Path(output_dir).glob("seq_*.json")):
        record = json.loads(path.read_text())
        seq_id = record.get("seq_id")
        if (type(seq_id) is not int or not 0 <= seq_id < len(plans)
                or path.name != f"seq_{seq_id:05d}.json" or seq_id in results):
            raise ValueError(f"{path}: invalid or duplicate sequence id")
        plan = plans[seq_id]
        completed, steps = record.get("completed"), record.get("subtask_steps")
        if (record.get("run_id") != manifest["run_id"] or record.get("sequence") != plan["sequence"]
                or record.get("seed") != plan["seed"] or type(completed) is not int
                or not 0 <= completed <= NUM_SUBTASKS or not isinstance(steps, list)
                or len(steps) != min(completed + 1, NUM_SUBTASKS)
                or any(type(s) is not int or not 1 <= s <= EP_LEN for s in steps)
                or (completed < NUM_SUBTASKS and steps[-1] != EP_LEN)
                or not re.fullmatch(r"[0-9a-f]{64}", str(record.get("action_sha256", "")))):
            raise ValueError(f"{path}: invalid result or run provenance mismatch")
        results[seq_id] = record
    return results


def aggregate(output_dir: str, episodes: int | None = None, *, allow_partial: bool = False,
              checkpoint: str | None = None) -> dict:
    """Score one verified run; require every expected sequence unless partial reporting is explicit."""
    manifest_path = Path(output_dir, "run.json")
    if not manifest_path.exists():
        raise ValueError("missing policy run provenance; use a new output directory and rerun")
    manifest = validate_manifest(json.loads(manifest_path.read_text()))
    if checkpoint is not None and file_identity(checkpoint) != manifest["settings"].get("checkpoint"):
        raise ValueError("requested checkpoint differs from the policy run provenance")
    expected = manifest["settings"]["episodes"]
    if episodes is not None and episodes != expected:
        raise ValueError(f"episodes={episodes} differs from the recorded run ({expected})")
    results = read_results(output_dir, manifest)
    missing = sorted(set(range(expected)) - results.keys())
    if missing and not allow_partial:
        raise ValueError(f"incomplete policy evaluation: {len(missing)}/{expected} chains missing; "
                         "use --allow_partial only for an explicitly partial report")
    completed = Counter(r["completed"] for r in results.values())
    total = sum(completed.values())
    if not total:
        raise SystemExit(f"no seq_*.json in {output_dir}")
    summary = {
        "episodes": total,
        "expected_episodes": expected, "missing_sequence_ids": missing, "run_id": manifest["run_id"],
        "avg_seq_len": sum(c * n for c, n in completed.items()) / total,
        "success_rates": {str(k): sum(n for c, n in completed.items() if c >= k) / total
                          for k in range(1, NUM_SUBTASKS + 1)},
        "histogram": {str(k): completed.get(k, 0) for k in range(NUM_SUBTASKS + 1)},
        "complete": not missing,
    }
    out = Path(output_dir, "summary.json")
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False))
    tmp.replace(out)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Closed-loop CALVIN evaluation of a policy checkpoint.")
    a = p.add_argument
    a("--checkpoint", help="Policy checkpoint (.safetensors).")
    a("--output_dir", required=True, help="Directory for seq_NNNNN.json and summary.json.")
    a("--model_root", default="models", help="Directory that contains Wan-AI/Wan2.2-TI2V-5B/.")
    a("--text_cache", help="T5 context cache containing the 34 CALVIN validation instructions.")
    a("--calvin_root", default="third_party/calvin", help="CALVIN checkout (with the calvin_env submodule).")
    a("--env_config", default="assets/calvin/env",
      help="Directory whose .hydra/merged_config.yaml defines the simulator (copied from CALVIN's validation split).")
    a("--episodes", type=int, default=None, help="Number of evaluation chains (default 1000, or recorded count for aggregation). CALVIN draws a different set for "
      "each count; for a subset of the benchmark keep 1000 and run a single shard.")
    a("--execute_steps", type=int, default=12, help="Actions executed per plan before replanning.")
    a("--legacy_calvin_normalization", action=argparse.BooleanOptionalAction, default=False,
      help="Cast VAE inputs to bf16 before scaling, matching the original CALVIN implementation.")
    a("--seed", type=int, default=242)
    a("--shard_id", type=int, default=0)
    a("--num_shards", type=int, default=1)
    a("--aggregate", action="store_true", help="Only write summary.json from existing results.")
    a("--allow_partial", action="store_true", help="Allow an incomplete, explicitly labelled aggregation.")
    return p


def main(argv=None) -> None:
    args = parse_args(build_parser(), argv)
    os.makedirs(args.output_dir, exist_ok=True)
    if args.aggregate:
        print(json.dumps(aggregate(args.output_dir, args.episodes, allow_partial=args.allow_partial,
                                   checkpoint=args.checkpoint), indent=2))
        return
    if not (args.checkpoint and args.text_cache):
        raise SystemExit("--checkpoint and --text_cache are required unless --aggregate")
    args.episodes = 1000 if args.episodes is None else args.episodes
    if args.episodes < 1 or args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards or args.execute_steps < 1:
        raise ValueError("invalid episodes/shard/execute_steps settings")

    get_sequences, initial_state_of, get_env, oracle, instructions = import_calvin(args.calvin_root)
    all_sequences = list(get_sequences(args.episodes))
    if len(all_sequences) != args.episodes:
        raise ValueError("CALVIN returned an unexpected number of sequences")
    manifest = policy_manifest(args, all_sequences, instructions)
    ensure_manifest(Path(args.output_dir, "run.json"), manifest,
                    artifacts=Path(args.output_dir).glob("seq_*.json"))
    done = read_results(args.output_dir, manifest)
    sequences = [(i, seq) for i, seq in enumerate(all_sequences)
                 if i % args.num_shards == args.shard_id and i not in done]
    if not sequences:
        return
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False

    from mwm.data.text_cache import load_text_cache
    from mwm.policy.agent import PolicyAgent

    cache = load_text_cache(args.text_cache)
    missing = [text for text in instructions.values() if text not in cache]
    if missing:
        raise KeyError(f"{len(missing)} CALVIN instructions missing from {args.text_cache}, e.g. {missing[:2]}; "
                       "rebuild it with scripts/calvin/01_text_cache.sh")
    agent = PolicyAgent(args.checkpoint, args.model_root, {t: cache.get(t) for t in instructions.values()},
                        execute_steps=args.execute_steps,
                        legacy_calvin_normalization=args.legacy_calvin_normalization)
    obs_space = {"rgb_obs": ["rgb_static", "rgb_gripper"], "depth_obs": ["depth_static", "depth_gripper"],
                 "state_obs": ["robot_obs"], "actions": ["rel_actions"], "language": ["language"]}

    print(f"[shard {args.shard_id}/{args.num_shards}] {len(sequences)} chains -> {args.output_dir}", flush=True)
    env = None
    try:
        for seq_id, (initial_state, subtasks) in sequences:
            out = Path(args.output_dir, f"seq_{seq_id:05d}.json")
            seed = (args.seed * 1_000_003 + seq_id) % 2**31
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)
            if env is not None:
                previous, env = env, None
                try:
                    previous.close()
                finally:
                    previous.cid = -1  # close() is not idempotent and pybullet reuses client ids
            env = get_env(Path(args.env_config), obs_space=obs_space, show_gui=False)
            robot_obs, scene_obs = initial_state_of(initial_state)
            env.reset(robot_obs=robot_obs, scene_obs=scene_obs)
            action_hash, completed, steps = hashlib.sha256(), 0, []
            for subtask in subtasks:
                obs = env.get_obs()
                agent.reset()
                start_info = env.get_info()
                success = False
                for step in range(EP_LEN):
                    action = agent.step(obs, instructions[subtask])
                    action_hash.update(action.tobytes())
                    obs, _, _, info = env.step(action)
                    if oracle.get_task_info_for_set(start_info, info, {subtask}):
                        success = True
                        break
                steps.append(step + 1)
                if not success:
                    break
                completed += 1
            tmp = out.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps({"run_id": manifest["run_id"], "seq_id": seq_id,
                                       "completed": completed, "sequence": list(subtasks), "subtask_steps": steps,
                                       "seed": seed, "action_sha256": action_hash.hexdigest()}))
            tmp.replace(out)
            print(f"[shard {args.shard_id}] chain {seq_id}: {completed}/{NUM_SUBTASKS}", flush=True)
    finally:
        if env is not None:
            try:
                env.close()
            finally:
                env.cid = -1


if __name__ == "__main__":
    main()
