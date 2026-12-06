"""Worker failures must not publish a merged prediction or an evaluation summary."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("script", ["scripts/calvin/03_generate.sh",
                                    "scripts/calvin/05_evaluate_policy.sh"])
def test_failed_worker_stops_publication(tmp_path, script):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_python = fake_bin / "python"
    fake_python.write_text('#!/usr/bin/env bash\n'
                           'printf "%s\\n" "$*" >> "$WORKFLOW_CALLS"\n'
                           'exit 7\n')
    fake_python.chmod(0o755)
    calls = tmp_path / "calls.txt"
    env = {**os.environ, "PATH": str(fake_bin) + os.pathsep + os.environ["PATH"], "GPUS": "0,1",
           "SHARDS_PER_GPU": "1", "WORKFLOW_CALLS": str(calls)}
    env.pop("CUDA_VISIBLE_DEVICES", None)
    result = subprocess.run(["bash", script, "checkpoint.safetensors", str(tmp_path / "out")],
                            cwd=Path(__file__).resolve().parents[1], env=env, capture_output=True, text=True)
    assert result.returncode != 0 and "failed" in result.stderr
    assert "--merge" not in calls.read_text() and "--aggregate" not in calls.read_text()


@pytest.fixture
def workflow(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    calls = tmp_path / "calls.jsonl"
    fake_python = fake_bin / "python"
    fake_python.write_text(f"#!{sys.executable}\n" + '''
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
root = Path(os.environ['WORKFLOW_ROOT'])
def log(**extra):
    record = dict(args=args, mask=os.environ.get('CUDA_VISIBLE_DEVICES'), pid=os.getpid(), **extra)
    with (root / 'calls.jsonl').open('a') as f:
        f.write(json.dumps(record) + '\\n')
log()
''')
    fake_python.chmod(0o755)
    for name, body in (("nvidia-smi", 'printf "%s\\n" "${FAKE_GPUS:-0}" | tr , "\\n"\n'),
                       ("sleep", "exit 0\n")):
        path = fake_bin / name
        path.write_text("#!/usr/bin/env bash\n" + body)
        path.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in (
        "GPUS", "CUDA_VISIBLE_DEVICES", "SHARDS_PER_GPU", "CONFIG")}
    env.update(PATH=str(fake_bin) + os.pathsep + env["PATH"], WORKFLOW_ROOT=str(tmp_path), SHARDS_PER_GPU="1")

    def records():
        return [json.loads(line) for line in calls.read_text().splitlines()] if calls.exists() else []

    def command(script, args=(), extra=None):
        return subprocess.run(["bash", str(repo / script), *map(str, args)], cwd=tmp_path,
                              env={**env, **(extra or {})}, capture_output=True, text=True, timeout=10)

    return SimpleNamespace(root=tmp_path, repo=repo, env=env, records=records, command=command)


@pytest.mark.parametrize("script", ["scripts/calvin/03_generate.sh",
                                    "scripts/calvin/05_evaluate_policy.sh"])
@pytest.mark.parametrize("selection,expected", [(None, {"2", "3"}), ("1", {"3"})])
def test_gpu_wrappers_respect_visibility(workflow, script, selection, expected):
    env = {"CUDA_VISIBLE_DEVICES": "2,3", "FAKE_GPUS": "0,1,2,3"}
    if selection is not None:
        env["GPUS"] = selection
    result = workflow.command(script, ["checkpoint", workflow.root / "output"], env)
    assert result.returncode == 0, result.stderr
    calls = [r for r in workflow.records() if "--rank" in r["args"] or "--shard_id" in r["args"]]
    assert calls and {r["mask"] for r in calls} == expected


@pytest.mark.parametrize("mask,selection", [("", None), ("-1", None), ("2,3", "2")])
def test_invalid_gpu_visibility_stops_before_launch(workflow, mask, selection):
    env = {"CUDA_VISIBLE_DEVICES": mask}
    if selection is not None:
        env["GPUS"] = selection
    result = workflow.command("scripts/calvin/03_generate.sh", ["checkpoint", "output"], env)
    assert result.returncode != 0 and not workflow.records()


def test_unmasked_gpu_discovery_preserves_physical_ids(workflow):
    result = workflow.command("scripts/calvin/03_generate.sh", ["checkpoint", "output"], {"FAKE_GPUS": "0,1,2,3"})
    assert result.returncode == 0, result.stderr
    calls = [r for r in workflow.records() if "--rank" in r["args"]]
    assert {r["mask"] for r in calls} == {"0", "1", "2", "3"}


def test_gpu_uuid_mask_is_preserved(workflow):
    result = workflow.command("scripts/calvin/03_generate.sh", ["checkpoint", "output"],
                              {"CUDA_VISIBLE_DEVICES": "GPU-a,GPU-b", "GPUS": "1"})
    assert result.returncode == 0, result.stderr
    calls = [r for r in workflow.records() if "--rank" in r["args"]]
    assert len(calls) == 1 and calls[0]["mask"] == "GPU-b"
