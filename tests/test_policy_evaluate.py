"""CPU rollout tests with a fake CALVIN simulator and policy."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mwm.policy import evaluate
from mwm.provenance import run_manifest


@pytest.fixture
def rollout(tmp_path, monkeypatch):
    import mwm.data.text_cache
    import mwm.policy.agent

    run = SimpleNamespace(failure=None, error=RuntimeError, envs=[], output=tmp_path / "results")
    sequences = [({"id": i}, list("abcde")) for i in range(2)]
    instructions = {task: task for task in "abcde"}
    plans = [{"seq_id": i, "sequence": tasks, "seed": (242 * 1_000_003 + i) % 2**31}
             for i, (_, tasks) in enumerate(sequences)]
    run.manifest = run_manifest({"kind": "calvin_policy", "episodes": 2, "sequences": plans})

    def fail(stage, seq_id):
        if run.failure == stage and seq_id == 1:
            raise run.error(f"injected {stage} failure")

    class Env:
        def __init__(self):
            self.seq_id = len(run.envs)
            self.cid = self.seq_id + 10
            self.steps, self.close_calls = 0, 0
            self.creation_draw = np.random.randint(2**31)
            run.envs.append(self)

        def reset(self, **kwargs):
            fail("reset", self.seq_id)

        def get_obs(self):
            return {"seq_id": self.seq_id}

        def get_info(self):
            return self.get_obs()

        def step(self, action):
            fail("step", self.seq_id)
            self.steps += 1
            return self.get_obs(), 0, False, self.get_info()

        def close(self):
            self.close_calls += 1
            assert self.close_calls == 1, "simulator closed twice"
            self.close_draw = np.random.randint(2**31)
            fail("close_previous" if self.seq_id == 0 else "close", 1)

    def get_env(*args, **kwargs):
        fail("create", len(run.envs))
        return Env()

    def initial_state_of(initial):
        fail("initial_state", initial["id"])
        return None, None

    class Oracle:
        def get_task_info_for_set(self, start, info, tasks):
            fail("oracle", info["seq_id"])
            return tasks

    class Agent:
        def __init__(self, *args, **kwargs):
            run.agent_options = kwargs

        def reset(self):
            pass

        def step(self, obs, instruction):
            fail("policy", obs["seq_id"])
            return np.arange(7, dtype=np.float32)

    original_write, original_replace = Path.write_text, Path.replace

    def write(path, *args, **kwargs):
        if path.name.startswith("seq_00001.") and path.suffix == ".tmp":
            fail("write", 1)
        return original_write(path, *args, **kwargs)

    def replace(path, target):
        if Path(target).name == "seq_00001.json":
            fail("replace", 1)
        return original_replace(path, target)

    monkeypatch.setattr(evaluate, "import_calvin", lambda root: (
        lambda n: sequences[:n], initial_state_of, get_env, Oracle(), instructions))
    monkeypatch.setattr(evaluate, "policy_manifest", lambda *args: run.manifest)
    monkeypatch.setattr(mwm.policy.agent, "PolicyAgent", Agent)
    monkeypatch.setattr(mwm.data.text_cache, "load_text_cache",
                        lambda path: {task: torch.zeros(1) for task in instructions})
    monkeypatch.setattr(Path, "write_text", write)
    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda *a, **kw: None)
    # Register the original flags for restoration after main changes them.
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", torch.backends.cudnn.deterministic)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", torch.backends.cudnn.benchmark)
    run.main = lambda *extra: evaluate.main(["--checkpoint", "unused", "--text_cache", "unused",
                                           "--episodes", "2", "--output_dir", str(run.output), *extra])
    return run


@pytest.mark.parametrize("extra,legacy", [([], False), (["--legacy_calvin_normalization"], True)])
def test_rollout_passes_normalization_switch_to_agent(rollout, extra, legacy):
    rollout.main(*extra)
    assert rollout.agent_options["legacy_calvin_normalization"] == legacy


def test_rollout_cleanup_preserves_normal_results_and_seed_order(rollout):
    rollout.main()
    assert len(rollout.envs) == 2
    assert all(env.close_calls == 1 and env.cid == -1 for env in rollout.envs)
    first, second = rollout.envs
    rng = np.random.RandomState((242 * 1_000_003) % 2**31)
    assert first.creation_draw == rng.randint(2**31)
    rng = np.random.RandomState((242 * 1_000_003 + 1) % 2**31)
    assert first.close_draw == rng.randint(2**31)
    assert second.creation_draw == rng.randint(2**31)
    assert second.close_draw == rng.randint(2**31)
    digest = hashlib.sha256(np.tile(np.arange(7, dtype=np.float32), (5, 1)).tobytes()).hexdigest()
    for i, plan in enumerate(rollout.manifest["settings"]["sequences"]):
        record = json.loads((rollout.output / f"seq_{i:05d}.json").read_text())
        assert record == {"run_id": rollout.manifest["run_id"], "seq_id": i, "completed": 5,
                          "sequence": plan["sequence"], "subtask_steps": [1] * 5,
                          "seed": plan["seed"], "action_sha256": digest}


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
@pytest.mark.parametrize("failure", ["create", "initial_state", "reset", "policy", "step", "oracle",
                                     "write", "replace", "close_previous", "close"])
def test_rollout_closes_once_and_invalidates_client_on_failure(rollout, failure, error):
    rollout.failure, rollout.error = failure, error
    with pytest.raises(error, match=f"injected {failure} failure"):
        rollout.main()
    assert len(rollout.envs) == (1 if failure in ("create", "close_previous") else 2)
    assert all(env.close_calls == 1 and env.cid == -1 for env in rollout.envs)
    assert (rollout.output / "seq_00000.json").exists()
    assert (rollout.output / "seq_00001.json").exists() == (failure == "close")
