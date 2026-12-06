import hashlib

import pytest
import torch

from mwm.data.text_cache import build_text_cache, load_text_cache


def fake_encode(prompts):
    out = []
    for p in prompts:
        g = torch.Generator().manual_seed(int(hashlib.md5(p.encode()).hexdigest()[:8], 16))
        out.append(torch.randn(512, 4096, generator=g))
    return torch.stack(out).to(torch.bfloat16)


class CountingEncoder:
    def __init__(self):
        self.seen = []

    def __call__(self, prompts):
        self.seen += prompts
        return fake_encode(prompts)


def test_packed_build_round_trip_and_resume(tmp_path):
    path = tmp_path / "nested" / "text_cache.safetensors"
    build_text_cache(["", "stack the blocks"], fake_encode, path)
    cache = load_text_cache(str(path))
    for p in ["", "stack the blocks"]:
        assert cache.get(p).shape == (512, 4096) and torch.equal(cache.get(p), fake_encode([p])[0])
    enc = CountingEncoder()
    build_text_cache(["stack the blocks", "open the drawer"], enc, path, batch_size=1)
    assert enc.seen == ["open the drawer"]
    cache = load_text_cache(path)
    assert sorted(cache.keys()) == ["", "open the drawer", "stack the blocks"]
    for p in cache.keys():
        assert torch.equal(cache.get(p), fake_encode([p])[0])


def test_packed_build_preserves_context_ids_and_replaces_when_requested(tmp_path):
    path = tmp_path / "cache.safetensors"
    build_text_cache({"custom:id": "open the drawer"}, fake_encode, path)
    assert torch.equal(load_text_cache(path).get("custom:id"), fake_encode(["open the drawer"])[0])
    build_text_cache(["close the drawer"], fake_encode, path, skip_existing=False)
    assert list(load_text_cache(path).keys()) == ["close the drawer"]


def test_empty_packed_cache(tmp_path):
    path = tmp_path / "empty.safetensors"
    build_text_cache([], fake_encode, path)
    assert list(load_text_cache(path).keys()) == []


def test_failed_packed_rebuild_preserves_existing_cache(tmp_path):
    path = tmp_path / "cache.safetensors"
    build_text_cache(["keep"], fake_encode, path)
    before = path.read_bytes()

    def bad_encode(prompts):
        out = torch.zeros(len(prompts), 512, 4096, dtype=torch.bfloat16)
        out[:, 3] = 1  # invalid non-zero row after zero rows
        return out

    with pytest.raises(ValueError, match="non-zero prefix"):
        build_text_cache(["new"], bad_encode, path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("suffix", [".pth", ".pt"])
def test_legacy_formats_are_rejected(tmp_path, suffix):
    path = tmp_path / f"legacy{suffix}"
    with pytest.raises(ValueError, match="Only packed"):
        load_text_cache(path)
    with pytest.raises(ValueError, match="Only packed"):
        build_text_cache(["q"], fake_encode, path)
    assert not path.exists()


def test_packed_round_trip(tmp_path):
    from mwm.data.text_cache import write_packed_text_cache

    contexts = {}
    for i, prompt in enumerate(["", "open the drawer", "push the red block left"]):
        c = torch.zeros(1, 512, 4096, dtype=torch.bfloat16)
        c[0, :i + 1] = torch.randn(i + 1, 4096).to(torch.bfloat16)
        contexts[prompt] = c
    cache = load_text_cache(write_packed_text_cache(contexts, tmp_path / "cache.safetensors"))
    assert sorted(cache.keys()) == sorted(contexts) and "open the drawer" in cache
    for prompt, c in contexts.items():
        assert torch.equal(cache.get(prompt), c[0])
    bad = torch.zeros(512, 4096, dtype=torch.bfloat16)
    bad[3] = 1  # a non-zero row after a zero row is not zero padding
    import pytest
    with pytest.raises(ValueError):
        write_packed_text_cache({"x": bad}, tmp_path / "bad.safetensors")
