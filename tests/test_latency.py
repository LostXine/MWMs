"""Exercise the timing protocol on CPU without model files."""

import json
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mwm.policy import latency


@pytest.mark.parametrize("graph", [False, True])
def test_live_trial(monkeypatch, tmp_path, capsys, graph):
    prompts, states = [], []

    def predict(features, context, state):
        states.append(state.clone())
        return state[:, None, :7].expand(1, 17, 7)

    class Backbone:
        def encode(self, panel):
            return panel

        def __call__(self, panel, context):
            return panel

    def setup(self, checkpoint, model_root, contexts, execute_steps, *, legacy_calvin_normalization):
        assert legacy_calvin_normalization
        self.device = "cpu"
        self.queue = deque()
        self.execute_steps = execute_steps
        self.backbone = Backbone()
        self.backbone.vae = SimpleNamespace(mean=torch.zeros(1), inv_std=torch.ones(1))
        self.backbone.dit = SimpleNamespace(freqs=(torch.ones(1),))
        self.head = SimpleNamespace(chunk=17, predict=predict)

    def encode(text):
        prompts.append(text)
        return torch.zeros(1, 2, 3)

    text = SimpleNamespace(encode_prompt=encode)
    monkeypatch.setattr(latency.PolicyAgent, "__init__", setup)
    monkeypatch.setattr(latency.WanTI2V, "from_pretrained", lambda *a, **kw: SimpleNamespace(eval=lambda: text))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "mock")
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 2**30)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 2**31)
    events = []
    step = latency.PolicyAgent.step

    def timed_step(*args):
        events.append("step")
        return step(*args)

    def clock():
        events.append("clock")
        return len(events)

    monkeypatch.setattr(latency.PolicyAgent, "step", timed_step)
    monkeypatch.setattr(latency, "time", SimpleNamespace(perf_counter=clock))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("sync"))
    path = tmp_path / "raw.json"
    checkpoint = tmp_path / "test"
    checkpoint.touch()
    config = tmp_path / "latency.yaml"
    config.write_text("warmup: 1\ncycles: 100\n")
    args = ["--checkpoint", str(checkpoint), "--legacy_calvin_normalization", "--config", str(config),
            "--cycles", "2", "--output", str(path)]
    if graph:
        args.append("--cuda_graph")
        monkeypatch.setattr(latency, "PlanGraph", lambda predict, inputs: predict)
    latency.main(args)
    data = json.loads(path.read_text())
    assert data["peak_allocated_gib"] == 1
    assert np.shape(data.pop("step_ms")) == (2, 2, 12)
    assert data == json.loads(capsys.readouterr().out)
    assert data["mode"] == ("graph_live" if graph else "eager_live")
    assert len(prompts) == 10 + int(graph)
    assert prompts[-6:] == [[latency.PROMPT]] * 6
    assert torch.equal(states[-6], states[-3])
    assert events == ["sync", "clock", "step", "sync", "clock"] * (6 * 12)
    with pytest.raises(SystemExit):
        latency.main(args)


def test_statistics():
    samples = np.zeros((2, 10, 12))
    samples[:, :, 0] = np.arange(1, 21).reshape(2, 10)
    assert latency.summarize(samples) == dict(plans=20, mean_plan_ms=10.5, median_plan_ms=10.5,
                                              p95_plan_ms=19, max_plan_ms=20, mean_action_ms=10.5 / 12)


def test_queue_cost_and_nearest_rank():
    samples = np.ones((1, 3, 12))
    samples[0, :, 0] = [2, 3, 4]
    result = latency.summarize(samples)
    assert result["p95_plan_ms"] == 4
    assert result["mean_action_ms"] == pytest.approx(14 / 12)


def test_cached_context():
    agent = object.__new__(latency.PolicyAgent)
    agent.contexts = {"goal": torch.ones(4, 8)}
    assert agent._context("goal").shape == (1, 4, 8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
def test_graph_replay_updates_all_inputs():
    def predict(panel, context, state):
        return panel + 2 * context + 3 * state

    inputs = (torch.zeros(4), torch.zeros(4, device="cuda"), torch.zeros(4, device="cuda"))
    graph = latency.PlanGraph(predict, inputs)
    for i in range(3):
        args = tuple(torch.full_like(x, float(i == j)) for j, x in enumerate(inputs))
        torch.testing.assert_close(graph(*args).cpu(), predict(*(x.cpu() for x in args)))
    with pytest.raises(ValueError, match="shape or dtype"):
        graph(torch.zeros(1), *inputs[1:])
