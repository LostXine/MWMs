import copy

import pytest
import torch

from mwm.models.lora import add_lora, lora_state_dict, merge_lora


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q = torch.nn.Linear(5, 4, bias=False)
        self.k = torch.nn.Linear(5, 4, bias=False)


def adapter_state():
    return {f"{name}.lora_{letter}.default.weight": torch.randn(shape)
            for name in ("q", "k") for letter, shape in (("A", (2, 5)), ("B", (4, 2)))}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("alpha", [0.0, 1.0, 0.5])
def test_valid_merge_preserves_original_arithmetic(dtype, alpha):
    torch.manual_seed(7)
    model = TinyModel().to(dtype)
    expected = copy.deepcopy(model)
    state = adapter_state()
    for name in ("q", "k"):
        weight = getattr(expected, name).weight
        up = state[f"{name}.lora_B.default.weight"].to(dtype)
        down = state[f"{name}.lora_A.default.weight"].to(dtype)
        with torch.no_grad():
            weight.copy_(weight.to(dtype) + alpha * torch.mm(up, down))
    assert merge_lora(model, state, alpha=alpha, dtype=dtype) == 2
    for key, weight in model.state_dict().items():
        assert torch.equal(weight, expected.state_dict()[key])


@pytest.mark.parametrize("case", ["empty", "a_only", "b_only", "late_missing_a", "late_missing_b",
                                  "unexpected_key", "unknown_target", "target_without_weight", "wrong_output",
                                  "wrong_input", "wrong_rank", "zero_rank", "not_matrix", "not_tensor", "integer"])
def test_invalid_checkpoint_does_not_modify_any_weights(case):
    model = TinyModel()
    state = adapter_state()
    key_a, key_b = "k.lora_A.default.weight", "k.lora_B.default.weight"
    if case == "empty":
        state = {}
    elif case == "a_only":
        state = {k: v for k, v in state.items() if ".lora_A." in k}
    elif case == "b_only":
        state = {k: v for k, v in state.items() if ".lora_B." in k}
    elif case == "late_missing_a":
        del state[key_a]
    elif case == "late_missing_b":
        del state[key_b]
    elif case == "unexpected_key":
        state["k.weight"] = model.k.weight.detach().clone()
    elif case == "unknown_target":
        state = {k.replace("k.lora_", "absent.lora_"): v for k, v in state.items()}
    elif case == "target_without_weight":
        model.k = torch.nn.Identity()
    elif case == "wrong_output":
        state[key_b] = torch.randn(3, 2)
    elif case == "wrong_input":
        state[key_a] = torch.randn(2, 6)
    elif case == "wrong_rank":
        state[key_b] = torch.randn(4, 3)
    elif case == "zero_rank":
        state[key_a], state[key_b] = torch.empty(0, 5), torch.empty(4, 0)
    elif case == "not_matrix":
        state[key_a] = torch.randn(2, 5, 1)
    elif case == "not_tensor":
        state[key_b] = None
    elif case == "integer":
        state[key_b] = state[key_b].to(torch.int64)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises(ValueError):
        merge_lora(model, state)
    for key, weight in model.state_dict().items():
        assert torch.equal(weight, before[key])


def test_peft_model_is_rejected_without_modification():
    model = add_lora(TinyModel(), rank=2, target_modules=["q"])
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises(ValueError, match="plain DiT"):
        merge_lora(model, lora_state_dict(model))
    for key, weight in model.state_dict().items():
        assert torch.equal(weight, before[key])
