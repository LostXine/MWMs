"""CPU tests of the CALVIN policy: head loss/decoding, checkpoint round trip, windows, CALVIN hash and aggregation."""

import json

import h5py
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mwm.policy.checkpoint import read_policy, save_policy
from mwm.policy.data import PolicyWindows, collate, random_shift
from mwm.policy.evaluate import aggregate, fnv1_32
from mwm.policy.head import ActionHead
from mwm.provenance import ensure_manifest, run_manifest

SMALL = dict(chunk=5, hidden=32, depth=2, heads=4, lang_tokens=4, state_fourier=2, bins=16)


@pytest.mark.parametrize("legacy", [False, True])
def test_backbone_encoding_matches_shared_vae_normalization(legacy):
    from types import SimpleNamespace
    from mwm.data.vae_input import video_to_vae
    from mwm.policy.backbone import WanFeatures

    class VAE:
        def encode(self, image):
            return image

    backbone = SimpleNamespace(device=torch.device("cpu"), dtype=torch.bfloat16, vae=VAE(),
                               legacy_calvin_normalization=legacy)
    panels = (torch.arange(256).float() / 255).reshape(1, 1, 16, 16).expand(2, 3, 16, 16)
    encoded = WanFeatures.encode(backbone, panels)
    video = panels[0].permute(1, 2, 0).unsqueeze(0).numpy()
    expected = video_to_vae(video, legacy_calvin_normalization=legacy).repeat(2, 1, 1, 1, 1)
    assert torch.equal(encoded, expected)
    old = (panels.to(torch.bfloat16) * 2 - 1).unsqueeze(2)
    assert torch.equal(encoded, old) == legacy


def _inputs(batch=3, feature_dim=24):
    torch.manual_seed(0)
    return (torch.randn(batch, 2, 6, feature_dim), torch.randn(batch, 20, 40), torch.randn(batch, 15),
            torch.rand(batch, SMALL["chunk"], 7) * 2 - 1)


def test_head_loss_is_binned_cross_entropy():
    head = ActionHead(feature_dim=24, lang_dim=40, **SMALL)
    features, context, state, actions = _inputs()
    logits = head.logits(features, context, state)
    assert logits.shape == (3, 5, 7, 16)
    target = ((actions + 1) / 2 * 16).long().clamp(0, 15)
    expected = F.cross_entropy(logits.reshape(-1, 16), target.reshape(-1))
    torch.testing.assert_close(head(features, context, state, actions), expected)


def test_head_predicts_bin_centres():
    head = ActionHead(feature_dim=24, lang_dim=40, **SMALL)
    features, context, state, _ = _inputs()
    actions = head.predict(features, context, state)
    centres = (torch.arange(16) + 0.5) / 8 - 1
    assert actions.shape == (3, 5, 7)
    assert torch.isin(actions, centres).all()


def test_checkpoint_round_trip(tmp_path):
    head = ActionHead(feature_dim=24, lang_dim=40, **SMALL)
    lora = {"blocks.0.self_attn.q.lora_A.default.weight": torch.randn(4, 8)}
    config = {**SMALL, "feature_mlp": 0, "layer": 29, "lora_rank": 4, "lora_targets": ["q"], "unrelated": 1}
    save_policy(str(tmp_path / "p.safetensors"), head.state_dict(), lora, config, step=7)
    cfg, head_state, lora_state, meta = read_policy(str(tmp_path / "p.safetensors"))
    assert cfg == {k: v for k, v in config.items() if k != "unrelated"} and meta["step"] == "7"
    assert torch.equal(lora_state["blocks.0.self_attn.q.lora_A.default.weight"], lora["blocks.0.self_attn.q.lora_A.default.weight"])
    rebuilt = ActionHead(feature_dim=24, lang_dim=40, **{k: cfg[k] for k in SMALL})
    rebuilt.load_state_dict(head_state)
    features, context, state, _ = _inputs()
    assert torch.equal(rebuilt.predict(features, context, state), head.predict(features, context, state))


@pytest.mark.parametrize("key", [
    "mystery.blocks.0.self_attn.q.lora_A.default.weight",
    "optimizer.state", "weight", "head", "lora", "head.", "lora.",
])
def test_checkpoint_rejects_invalid_tensor_keys(tmp_path, key):
    from safetensors.torch import save_file

    path = str(tmp_path / "invalid.safetensors")
    save_file({"head.weight": torch.zeros(1),
               "lora.blocks.0.self_attn.q.lora_A.default.weight": torch.zeros(1),
               key: torch.ones(1)}, path, metadata={"config": "{}"})
    with pytest.raises(ValueError, match="unexpected policy tensor key") as exc:
        read_policy(path)
    assert key in str(exc.value)


@pytest.mark.parametrize("kwargs,message", [
    ({"chunk": 0}, "chunk must be positive"),
    ({"chunk": -1}, "chunk must be positive"),
    ({"stride": 0}, "stride must be positive"),
    ({"stride": -1}, "stride must be positive"),
    ({"shift": -1}, "shift must be nonnegative"),
    ({"shift": -1, "native_dir": "unused", "views": 2}, "shift must be nonnegative"),
])
def test_windows_reject_invalid_parameters(tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        PolicyWindows(str(tmp_path / "missing.h5"), **kwargs)


def test_windows(tmp_path):
    path = tmp_path / "val.h5"
    with h5py.File(path, "w") as f:
        for name, length in (("0", 20), ("1", 3)):
            ep = f.create_group(f"episodes/{name}")
            ep.attrs["language"] = f"task {name} "
            ep["rel_actions"] = np.arange(length * 7, dtype=np.float64).reshape(length, 7)
            ep["robot_obs"] = np.arange(length * 15, dtype=np.float64).reshape(length, 15)
            for cam in ("static", "gripper"):  # one frame fewer than actions, as written by 00_prepare_data
                ep[f"rgb_{cam}_rgb"] = np.full((length - 1, 4, 4, 3), np.arange(length - 1)[:, None, None, None], np.uint8)
    ds = PolicyWindows(str(path), chunk=5, stride=4)
    assert ds.windows == [(0, 0), (0, 4), (0, 8), (0, 12), (1, 0)]  # starts 0..length-chunk; short episodes keep 0
    item = ds[2]
    assert item["prompt"] == "task 0" and item["rgb_static"][0, 0, 0] == 8
    assert item["action"][:, 0].tolist() == [56.0, 63.0, 70.0, 77.0, 84.0] and item["state"][0] == 120.0
    short = ds[4]
    assert short["action"][:, 0].tolist() == [0.0, 7.0, 14.0, 14.0, 14.0]  # padded with the last action
    assert collate([ds[0], ds[1]])["action"].shape == (2, 5, 7)
    assert PolicyWindows(str(path), chunk=5, stride=1, limit=4).windows == [(0, 0), (0, 4), (0, 8), (0, 12)]
    single = PolicyWindows(str(path), chunk=1, stride=1, shift=0)
    assert len(single) == 23
    assert torch.equal(single[0]["action"], ds[0]["action"][:1])


def test_head_pair_consistency_is_symmetric_kl():
    head = ActionHead(feature_dim=24, lang_dim=40, **{**SMALL, "state_fourier": 0})
    features, context, state, actions = _inputs(batch=4)
    paired = [torch.cat([x[:2], x[:2]]) for x in (features, context, state, actions)]
    same = head(*paired, pair_consistency=1.0)
    torch.testing.assert_close(same, head(*paired))  # identical views: no disagreement
    both = [torch.cat([x[:2], x[2:]]) for x in (features, context, state, actions)]
    logp = head.logits(*both[:3]).float().log_softmax(-1)
    p, q = logp[:2], logp[2:]
    kl = 0.5 * (F.kl_div(q, p, log_target=True, reduction="none") + F.kl_div(p, q, log_target=True, reduction="none"))
    expected = head(*both) + 0.5 * kl.sum(-1).mean()
    torch.testing.assert_close(head(*both, pair_consistency=0.5), expected)


def test_random_shift():
    image = np.random.default_rng(0).integers(0, 255, (20, 20, 3), dtype=np.uint8)
    assert np.array_equal(random_shift(image, 0, size=20), image)
    torch.manual_seed(0)
    shifted = [random_shift(image, 2, size=20) for _ in range(20)]
    padded = np.pad(image, ((2, 2), (2, 2), (0, 0)), mode="edge")
    crops = [padded[dy:dy + 20, dx:dx + 20] for dy in range(5) for dx in range(5)]
    assert all(any(np.array_equal(s, c) for c in crops) for s in shifted)  # a crop of the replicate-padded frame
    assert len({s.tobytes() for s in shifted}) > 1
    assert random_shift(image, 2, size=8).shape == (8, 8, 3)


def test_shifted_windows_read_native_frames(tmp_path):
    raw = tmp_path / "training"
    raw.mkdir()
    for frame in range(100, 120):  # raw frame f: static pixels = f - 100, gripper pixels = f - 50
        np.savez(raw / f"episode_{frame:07d}.npz", rgb_static=np.full((10, 10, 3), frame - 100, np.uint8),
                 rgb_gripper=np.full((6, 6, 3), frame - 50, np.uint8))
    path = tmp_path / "train.h5"
    with h5py.File(path, "w") as f:
        ep = f.create_group("episodes/0")
        ep.attrs.update(start=105, end=114, length=10, language="task")
        ep["rel_actions"] = np.zeros((10, 7))
        ep["robot_obs"] = np.zeros((10, 15))
        for cam in ("static", "gripper"):
            ep[f"rgb_{cam}_rgb"] = np.zeros((9, 4, 4, 3), np.uint8)
    with pytest.raises(ValueError, match="native_dir"):
        PolicyWindows(str(path), chunk=5, shift=4)
    ds = PolicyWindows(str(path), chunk=5, stride=1, native_dir=str(raw), shift=4, views=2)
    item = ds[3]  # H5 frame 3 = raw frame 108
    assert item["rgb_static"].shape == item["rgb_static2"].shape == (128, 128, 3)
    assert (item["rgb_static"] == 8).all() and (item["rgb_gripper2"] == 58).all()
    from mwm.policy.train import pair_views
    batch = pair_views(collate([ds[0], ds[1]]))
    assert batch["rgb_static"].shape[0] == batch["action"].shape[0] == 4 and "rgb_static2" not in batch
    assert batch["prompt"] == ["task"] * 4 and batch["rgb_static"][2, 0, 0, 0] == 5


def test_fnv1_matches_pyhash():
    hasher = fnv1_32()
    assert all(hasher(k) == v for k, v in fnv1_32.KNOWN.items())


def _write_results(tmp_path, scores, manifest=None):
    if manifest is None:
        manifest = run_manifest({"kind": "calvin_policy", "episodes": len(scores),
                                 "sequences": [{"seq_id": i, "seed": 42 + i, "sequence": list("abcde")}
                                               for i in range(len(scores))]})
    ensure_manifest(tmp_path / "run.json", manifest)
    for i, completed in enumerate(scores):
        plan = manifest["settings"]["sequences"][i]
        record = {"seq_id": i, "run_id": manifest["run_id"], "completed": completed,
                  "sequence": plan["sequence"], "seed": plan["seed"],
                  "subtask_steps": [1] * completed + ([360] if completed < 5 else []), "action_sha256": "0" * 64}
        (tmp_path / f"seq_{i:05d}.json").write_text(json.dumps(record))
    return manifest


def test_aggregate(tmp_path):
    _write_results(tmp_path, [5, 5, 3, 0])
    summary = aggregate(str(tmp_path), episodes=4)
    assert summary["avg_seq_len"] == 13 / 4 and summary["success_rates"]["4"] == 0.5
    assert summary["histogram"] == {"0": 1, "1": 0, "2": 0, "3": 1, "4": 0, "5": 2} and summary["complete"]


@pytest.mark.parametrize("field,value", [("seq_id", 99), ("completed", 6), ("completed", -1),
                                        ("completed", 1.5), ("run_id", "other"), ("seed", 0),
                                        ("sequence", list("edcba")), ("subtask_steps", []),
                                        ("action_sha256", "missing")])
def test_aggregate_rejects_invalid_records(tmp_path, field, value):
    _write_results(tmp_path, [5, 0])
    path = tmp_path / "seq_00001.json"
    record = json.loads(path.read_text())
    record[field] = value
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="invalid|provenance"):
        aggregate(str(tmp_path), episodes=2)
    assert not (tmp_path / "summary.json").exists()


def test_aggregate_requires_exact_ids_and_explicit_partial_mode(tmp_path):
    _write_results(tmp_path, [5, 0])
    (tmp_path / "seq_00001.json").rename(tmp_path / "seq_00099.json")
    with pytest.raises(ValueError, match="sequence id"):
        aggregate(str(tmp_path), episodes=2)
    (tmp_path / "seq_00099.json").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        aggregate(str(tmp_path))
    summary = aggregate(str(tmp_path), allow_partial=True)
    assert summary["missing_sequence_ids"] == [1] and not summary["complete"]
    assert summary["expected_episodes"] == 2 and summary["episodes"] == 1
    with pytest.raises(ValueError, match="episodes="):
        aggregate(str(tmp_path), episodes=1, allow_partial=True)


def test_aggregate_rejects_legacy_results(tmp_path):
    (tmp_path / "seq_00000.json").write_text('{"completed": 5}')
    with pytest.raises(ValueError, match="provenance"):
        aggregate(str(tmp_path))


@pytest.mark.parametrize("change", ["checkpoint", "text", "seed", "execute_steps", "env", "sequence", "episodes",
                                     "legacy_calvin_normalization"])
def test_policy_resume_checks_run_before_loading_agent(tmp_path, monkeypatch, change):
    from mwm.policy import evaluate as ev
    sequences = [({"block": 1}, list("abcde")), ({"block": 2}, list("edcba"))]
    monkeypatch.setattr(ev, "import_calvin", lambda root: (lambda n: sequences[:n], None, None, None, {}))
    monkeypatch.setattr(ev, "model_identity", lambda *a, **kw: {"base": "test"})
    checkpoint, text, env = tmp_path / "p.safetensors", tmp_path / "text.safetensors", tmp_path / "env"
    checkpoint.write_bytes(b"checkpoint A")
    text.write_bytes(b"contexts A")
    env.mkdir()
    (env / "config.yaml").write_text("version: 1")
    calvin = tmp_path / "calvin"
    for sub in ["calvin_models/calvin_agent/evaluation", "calvin_models/conf", "calvin_env/calvin_env",
                "calvin_env/conf", "calvin_env/data"]:
        (calvin / sub).mkdir(parents=True)
    out = tmp_path / "results"
    argv = ["--checkpoint", str(checkpoint), "--text_cache", str(text), "--env_config", str(env),
            "--calvin_root", str(calvin), "--output_dir", str(out), "--episodes", "2"]
    args = ev.build_parser().parse_args(argv)
    manifest = ev.policy_manifest(args, sequences, {})
    out.mkdir()
    _write_results(out, [5, 0], manifest)
    ev.main(argv)  # every result is verified; returns before loading cache, model, or simulator
    if change == "checkpoint":
        checkpoint.write_bytes(b"checkpoint B")
    elif change == "text":
        text.write_bytes(b"contexts B")
    elif change == "env":
        (env / "config.yaml").write_text("version: 2")
    elif change == "sequence":
        sequences[0] = ({"block": 3}, list("abcde"))
    elif change == "legacy_calvin_normalization":
        argv += ["--legacy_calvin_normalization"]
    else:
        argv += ["--" + change, "1"]
    with pytest.raises(ValueError, match="provenance"):
        ev.main(argv)


def test_feature_mlp_checkpoint_and_gradients(tmp_path):
    from mwm.policy.checkpoint import HEAD_KEYS
    config = {**SMALL, "feature_mlp": 1, "layer": 29, "lora_rank": 4, "lora_targets": ["q"]}
    head = ActionHead(feature_dim=24, lang_dim=40, **{k: config[k] for k in HEAD_KEYS})
    inputs = _inputs()
    head(*inputs).backward()
    assert head.feature_proj[0].weight.grad.abs().sum() > 0
    assert head.feature_proj[2].weight.grad.abs().sum() > 0
    path = str(tmp_path / "mlp.safetensors")
    save_policy(path, head.state_dict(), {}, config)
    cfg, state, _, _ = read_policy(path)
    rebuilt = ActionHead(feature_dim=24, lang_dim=40, **{k: cfg[k] for k in HEAD_KEYS})
    rebuilt.load_state_dict(state)
    torch.testing.assert_close(rebuilt.predict(*inputs[:3]), head.predict(*inputs[:3]), rtol=0, atol=0)


def test_rank_expansion_preserves_pretrained_update():
    from mwm.policy.backbone import WanFeatures
    from peft import LoraConfig, inject_adapter_in_model
    model = torch.nn.Module()
    model.q = torch.nn.Linear(8, 6, bias=False)
    model = inject_adapter_in_model(LoraConfig(r=4, lora_alpha=4, target_modules=["q"]), model)
    backbone = WanFeatures.__new__(WanFeatures)
    torch.nn.Module.__init__(backbone)
    backbone.dit = model
    a, b = torch.randn(2, 8), torch.randn(6, 2)
    state = {"q.lora_A.default.weight": a, "q.lora_B.default.weight": b}
    extra_a = model.q.lora_A.default.weight[2:].detach().clone()
    with pytest.raises(ValueError, match="does not fit"):
        backbone.load_lora(state)
    backbone.load_lora(state, allow_rank_expansion=True)
    torch.testing.assert_close(model.q.lora_B.default.weight @ model.q.lora_A.default.weight, b @ a)
    torch.testing.assert_close(model.q.lora_A.default.weight[2:], extra_a)
    assert not model.q.lora_B.default.weight[:, 2:].count_nonzero()


@pytest.mark.parametrize("invalid", ["shape", "type", "integer", "sparse", "zero_rank", "unequal_ranks"])
def test_adapter_load_validates_every_tensor_before_copying(invalid):
    from mwm.policy.backbone import WanFeatures
    from peft import LoraConfig, inject_adapter_in_model

    model = torch.nn.Module()
    model.q = torch.nn.Linear(8, 6, bias=False)
    model.v = torch.nn.Linear(8, 6, bias=False)
    model = inject_adapter_in_model(LoraConfig(r=4, lora_alpha=4, target_modules=["q", "v"]), model)
    backbone = WanFeatures.__new__(WanFeatures)
    torch.nn.Module.__init__(backbone)
    backbone.dit = model
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    state = {n: torch.ones_like(p) for n, p in model.named_parameters() if ".lora_" in n}
    key = "v.lora_B.default.weight"
    if invalid == "shape":
        state[key] = torch.ones(1, 1)
    elif invalid == "type":
        state[key] = [1]
    elif invalid == "integer":
        state[key] = state[key].long()
    elif invalid == "sparse":
        state[key] = state[key].to_sparse()
    else:
        state["v.lora_A.default.weight"] = torch.ones(0 if invalid == "zero_rank" else 2, 8)
        state[key] = torch.ones(6, 0 if invalid == "zero_rank" else 3)
    with pytest.raises(ValueError):
        backbone.load_lora(state, allow_rank_expansion=True)
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())


@pytest.mark.parametrize("rank", [2, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_adapter_load_preserves_exact_copy_and_expansion(rank, dtype):
    from mwm.policy.backbone import WanFeatures
    from peft import LoraConfig, inject_adapter_in_model

    model = torch.nn.Module()
    model.q = torch.nn.Linear(8, 6, bias=False)
    model = inject_adapter_in_model(LoraConfig(r=4, lora_alpha=4, target_modules=["q"]), model)
    backbone = WanFeatures.__new__(WanFeatures)
    torch.nn.Module.__init__(backbone)
    backbone.dit = model
    a, b = torch.randn(rank, 8).to(dtype), torch.randn(6, rank).to(dtype)
    expected_a = model.q.lora_A.default.weight.detach().clone()
    expected_b = model.q.lora_B.default.weight.detach().clone()
    expected_a[:rank].copy_(a)
    expected_b[:, :rank].copy_(b)
    expected_b[:, rank:].zero_()
    backbone.load_lora({"q.lora_A.default.weight": a, "q.lora_B.default.weight": b}, allow_rank_expansion=True)
    assert torch.equal(model.q.lora_A.default.weight, expected_a)
    assert torch.equal(model.q.lora_B.default.weight, expected_b)


@pytest.mark.parametrize("batch,weight,value,message", [
    (1, 1.0, 0.0, "even, nonempty"), (3, 1.0, 0.0, "even, nonempty"),
    (0, 1.0, 0.0, "even, nonempty"), (4, -1.0, 0.0, "finite and nonnegative"),
    (4, float("nan"), 0.0, "finite and nonnegative"),
    (4, float("inf"), 0.0, "finite and nonnegative"),
    (4, 0.0, float("nan"), "targets must be finite"),
    (4, 0.0, float("inf"), "targets must be finite"),
    (4, 0.0, -float("inf"), "targets must be finite"),
])
def test_head_rejects_invalid_targets_and_pairs_before_forward(monkeypatch, batch, weight, value, message):
    head = ActionHead(feature_dim=24, lang_dim=40, **SMALL)
    features, context, state, actions = _inputs(batch)
    actions.fill_(value)
    monkeypatch.setattr(head, "logits", lambda *a: pytest.fail("head ran before input validation"))
    with pytest.raises(ValueError, match=message):
        head(features, context, state, actions, pair_consistency=weight)


@pytest.mark.parametrize("weight", [0.0, 0.5])
@pytest.mark.parametrize("autocast", [False, True])
def test_head_validation_preserves_exact_loss_and_gradients(weight, autocast):
    head = ActionHead(feature_dim=24, lang_dim=40, **SMALL)
    features, context, state, actions = _inputs(batch=4)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        logits = head.logits(features, context, state).float()
        target = ((actions.float().clamp(-1, 1) + 1) / 2 * head.bins).long().clamp(0, head.bins - 1)
        per = F.cross_entropy(logits.reshape(-1, head.bins), target.reshape(-1), reduction="none").view_as(target)
        expected = (per.mean(-1) * torch.full((head.chunk,), 1 / head.chunk)).sum(-1).mean()
        if weight:
            p, q = logits.log_softmax(-1).chunk(2)
            expected = expected + weight * (0.5 * ((p.exp() * (p - q)).sum(-1)
                                                  + (q.exp() * (q - p)).sum(-1))).mean()
        actual = head(features, context, state, actions, pair_consistency=weight)
    assert torch.equal(actual, expected)
    expected_grads = torch.autograd.grad(expected, tuple(head.parameters()))
    actual_grads = torch.autograd.grad(actual, tuple(head.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(actual_grads, expected_grads))


def test_best_recipe_matches_source_and_cli_override():
    from mwm.config import parse_args
    from mwm.policy.train import build_parser
    args = parse_args(build_parser(), ["--config", "configs/calvin/policy_train.yaml"])
    assert (args.lora_rank, args.feature_mlp, args.state_fourier, args.seed) == (64, 1, 4, 31337)
    assert (args.max_steps, args.keep_every, args.wan_noise) == (40000, 2000, "random")
    assert args.batch_size * 4 * args.gradient_accumulation_steps == args.expect_effective_batch == 64
    args = parse_args(build_parser(), ["--config", "configs/calvin/policy_train.yaml", "--seed", "777"])
    assert args.seed == 777


def test_validation_uses_fixed_noise_and_restores_training_generator(monkeypatch):
    from mwm.policy.train import validate
    generator = torch.Generator().manual_seed(5)
    class Backbone:
        noise_generator = generator
        def __call__(self, *args):
            assert self.noise_generator is None
    class Head:
        def eval(self): pass
        def train(self): pass
        def predict(self, *args): return torch.zeros(1, 5, 7)
    class Accelerator:
        num_processes = 1
    backbone = Backbone()
    monkeypatch.setattr("mwm.policy.train.encode_batch", lambda *args: None)
    sample = dict(rgb_static=torch.zeros(2, 2, 3), rgb_gripper=torch.zeros(2, 2, 3),
                  action=torch.zeros(5, 7), state=torch.zeros(15), prompt="task")
    score = validate(backbone, Head(), [sample], [[0]], torch.zeros(1, 1, 1), {"task": 0}, "cpu", Accelerator())
    assert score == pytest.approx(1 / 7)  # predicted gripper zero is executed as -1
    assert backbone.noise_generator is generator


def test_legacy_checkpoint_without_feature_mlp_loads(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from mwm.policy import checkpoint
    config = {**SMALL, "layer": 29, "lora_rank": 4, "lora_targets": ["q"]}
    head = ActionHead(feature_dim=24, lang_dim=40, **SMALL)
    path = str(tmp_path / "legacy.safetensors")
    save_file({f"head.{k}": v for k, v in head.state_dict().items()}, path,
              metadata={"config": json.dumps(config)})
    class Backbone:
        def __init__(self, *args, **kwargs): pass
        def load_lora(self, state): assert state == {}
    monkeypatch.setattr(checkpoint, "WanFeatures", Backbone)
    monkeypatch.setattr(checkpoint, "ActionHead", lambda **kw: ActionHead(feature_dim=24, lang_dim=40, **kw))
    _, restored, _ = checkpoint.load_policy(path, "unused", device="cpu")
    inputs = _inputs()
    torch.testing.assert_close(restored.predict(*inputs[:3]), head.predict(*inputs[:3]), rtol=0, atol=0)
