import numpy as np
import pytest
import torch

from mwm.data.vae_input import video_to_vae


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("layout", ["contiguous", "fortran", "crop", "transpose", "broadcast", "reversed"])
@pytest.mark.parametrize("legacy", [False, True])
def test_conversion_matches_normalization_order(dtype, layout, legacy):
    video = np.random.default_rng(42).random((3, 8, 12, 3), dtype=np.float32).astype(dtype)
    if layout == "fortran":
        video = np.asfortranarray(video)
    elif layout == "crop":
        video = video[:, ::2, ::2]
    elif layout == "transpose":
        video = video.transpose(0, 2, 1, 3)
    elif layout == "broadcast":
        video = np.broadcast_to(video[:1], video.shape)
    elif layout == "reversed":
        video = video[:, :, ::-1]
    before = video.copy()
    x = torch.from_numpy(np.ascontiguousarray(video, dtype=np.float32)).permute(3, 0, 1, 2)[None]
    expected = ((x.to(torch.bfloat16) if legacy else x) * 2 - 1).to(torch.bfloat16)
    actual = video_to_vae(video, legacy_calvin_normalization=legacy)
    assert actual.dtype == torch.bfloat16 and actual.shape == expected.shape
    assert torch.equal(actual, expected)
    np.testing.assert_array_equal(video, before)


def test_normalization_intentionally_differs_from_legacy_calvin():
    video = np.full((1, 1, 1, 3), 0.501, dtype=np.float32)
    actual = video_to_vae(video)
    legacy = (torch.from_numpy(video).to(torch.bfloat16) * 2 - 1).permute(3, 0, 1, 2)[None]
    assert (legacy == 0).all()
    assert (actual > 0).all()


@pytest.mark.parametrize("legacy", [False, True])
def test_calvin_training_encodes_all_pixel_values_in_selected_order(legacy):
    from types import SimpleNamespace
    from mwm.train import encode_clips

    video = (torch.arange(256).float() / 255).reshape(1, 1, 16, 16, 1).expand(3, 2, 16, 16, 3)
    pipe = SimpleNamespace(device="cpu", dtype=torch.bfloat16, encode_video=lambda x: x)
    actual = encode_clips(pipe, video, 2, legacy_calvin_normalization=legacy)
    x = video.to(torch.bfloat16) if legacy else video
    expected = (x * 2 - 1).to(torch.bfloat16).permute(0, 4, 1, 2, 3)
    assert torch.equal(actual, expected)
