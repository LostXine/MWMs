"""Policy training boundaries with tiny models and real CPU Accelerate accumulation."""

from types import SimpleNamespace

import pytest
import torch
from accelerate import Accelerator
from accelerate.state import AcceleratorState, GradientState

from mwm.policy import train


@pytest.fixture
def training_run(tmp_path, monkeypatch):
    import accelerate
    import mwm.data.text_cache
    import mwm.policy.backbone
    import mwm.policy.checkpoint
    import mwm.policy.data
    import mwm.policy.head

    AcceleratorState._reset_state(True)
    GradientState._reset_state()
    run = SimpleNamespace(train_size=10, val_size=2, prepared_empty=False,
                          batches=[], gradients=[], saves=[], models=[])

    class Windows:
        episodes = {0: ("task", None, None)}

        def __init__(self, size):
            self.size = size

        def __len__(self):
            return self.size

        def __getitem__(self, i):
            return {"rgb_static": torch.zeros(1, 1, 3, dtype=torch.uint8),
                    "rgb_gripper": torch.zeros(1, 1, 3, dtype=torch.uint8),
                    "state": torch.full((15,), float(i + 1)),
                    "action": torch.zeros(2, 7), "prompt": "task"}

    class Backbone:
        def __init__(self, *args, **kwargs):
            self.dit = torch.nn.Module()
            self.dit.adapter = torch.nn.Module()
            self.dit.adapter.lora_weight = torch.nn.Parameter(torch.tensor(0.125))
            self.noise_generator = None
            run.models.append(self)

        def __call__(self, x, context):
            return x * self.dit.adapter.lora_weight

        def lora_parameters(self):
            return list(self.dit.parameters())

        def lora_state_dict(self):
            # Independent copies, as the real CUDA backbone's CPU snapshots are.
            return {k: v.detach().clone() for k, v in self.dit.state_dict().items()}

        def load_lora(self, state):
            self.dit.load_state_dict(state)

    class Head(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.25))

        def forward(self, features, context, state, actions, **kwargs):
            run.batches.append(state[:, 0].clone())
            return (features + self.weight * state[:, :1]).mean()

        def predict(self, features, context, state):
            return (features + self.weight * state[:, :1]).unsqueeze(-1).expand(-1, 2, 7)

    def make_accelerator(**kwargs):
        kwargs.update(cpu=True, mixed_precision="no")
        accelerator = Accelerator(**kwargs)
        original_clip = accelerator.clip_grad_norm_
        original_prepare = accelerator.prepare

        def clip(parameters, max_norm):
            parameters = list(parameters)
            run.gradients.append([p.grad.detach().clone() for p in parameters])
            return original_clip(parameters, max_norm)

        def prepare(*objects):
            prepared = original_prepare(*objects)
            return (*prepared[:-1], []) if run.prepared_empty else prepared

        accelerator.clip_grad_norm_ = clip
        accelerator.prepare = prepare
        return accelerator

    monkeypatch.setattr(accelerate, "Accelerator", make_accelerator)
    monkeypatch.setattr(mwm.policy.data, "PolicyWindows",
                        lambda path, *a, **kw: Windows(run.train_size if path == "train" else run.val_size))
    monkeypatch.setattr(mwm.data.text_cache, "load_text_cache", lambda path: {"task": torch.zeros(3, 4)})
    monkeypatch.setattr(mwm.policy.backbone, "WanFeatures", Backbone)
    monkeypatch.setattr(mwm.policy.head, "ActionHead", Head)
    monkeypatch.setattr(train, "encode_batch", lambda backbone, batch: batch["state"][:, :1])
    monkeypatch.setattr(mwm.policy.checkpoint, "save_policy",
                        lambda path, head, lora, config, **meta: run.saves.append(meta))

    argv = ["--lora", "unused", "--text_cache", "unused", "--train_h5", "train", "--val_h5", "val",
            "--output_dir", str(tmp_path / "output"), "--batch_size", "2", "--num_workers", "0",
            "--gradient_accumulation_steps", "4", "--max_steps", "4", "--warmup_steps", "2",
            "--val_every", "4", "--val_windows", "2", "--val_batch_size", "2", "--log_every", "100",
            "--aug_shift", "0", "--aug_views", "1", "--pair_consistency", "0"]
    run.main = lambda *extra: train.main([*argv, *extra])
    yield run
    AcceleratorState._reset_state(True)
    GradientState._reset_state()


@pytest.mark.parametrize("microbatches", [1, 3, 4, 5, 6])
def test_accumulation_matches_actual_group_mean_across_epochs(training_run, microbatches):
    run = training_run
    run.train_size = microbatches * 2
    run.main()

    group_sizes = [4] * (microbatches // 4)
    if microbatches % 4:
        group_sizes.append(microbatches % 4)
    assert len(run.gradients) == 4
    offset = 0
    for step, gradients in enumerate(run.gradients):
        size = group_sizes[step % len(group_sizes)]
        expected = torch.cat(run.batches[offset:offset + size]).mean()
        assert len(gradients) == 2  # head and LoRA, captured before joint clipping
        for gradient in gradients:
            if size in (1, 2, 4):
                assert torch.equal(gradient, expected)
            else:
                torch.testing.assert_close(gradient, expected)
        offset += size
    assert offset == len(run.batches)
    assert run.saves and all(meta["step"] == 4 for meta in run.saves)


@pytest.mark.parametrize("size", [0, 1])
def test_empty_training_batches_fail_before_model_loading(training_run, size):
    training_run.train_size = size
    with pytest.raises(ValueError, match="training dataset has no full batches"):
        training_run.main()
    assert not training_run.models


def test_empty_prepared_training_loader_fails(training_run):
    training_run.prepared_empty = True
    with pytest.raises(ValueError, match="prepared training loader has no batches"):
        training_run.main()
    assert not training_run.batches


@pytest.mark.parametrize("empty_dataset", [False, True])
def test_empty_validation_selection_fails_before_model_loading(training_run, empty_dataset):
    if empty_dataset:
        training_run.val_size = 0
    with pytest.raises(ValueError, match="validation requires at least one window"):
        training_run.main(*([] if empty_dataset else ["--val_windows", "0"]))
    assert not training_run.models


@pytest.mark.parametrize("processes", [1, 2])
def test_empty_validation_rejects_zero_global_count_and_restores_state(processes):
    generator = torch.Generator().manual_seed(5)
    backbone = SimpleNamespace(noise_generator=generator)
    head = torch.nn.Module()
    reductions = []

    def reduce(value, reduction):
        reductions.append(value.item())
        return value

    accelerator = SimpleNamespace(num_processes=processes, reduce=reduce)
    with pytest.raises(ValueError, match="validation has no action elements"):
        train.validate(backbone, head, [], [], torch.empty(0), {}, "cpu", accelerator)
    assert backbone.noise_generator is generator and head.training
    assert reductions == ([] if processes == 1 else [0.0, 0.0])


def test_validation_allows_empty_local_rank_with_nonempty_global_count():
    totals = iter([torch.tensor(6.0), torch.tensor(3.0)])
    accelerator = SimpleNamespace(num_processes=2, reduce=lambda *a, **kw: next(totals))
    backbone = SimpleNamespace(noise_generator=None)
    score = train.validate(backbone, torch.nn.Module(), [], [], torch.empty(0), {}, "cpu", accelerator)
    assert score == 2.0
