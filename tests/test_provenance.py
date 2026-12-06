import json
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from mwm.provenance import ensure_manifest, file_identity, model_identity, run_manifest, text_identity


def test_atomic_manifest_rejects_competing_runs(tmp_path):
    path = tmp_path / "run.json"
    manifests = [run_manifest({"seed": seed}) for seed in range(8)]
    def publish(manifest):
        try:
            ensure_manifest(path, manifest)
            return manifest
        except ValueError:
            return None
    with ThreadPoolExecutor(8) as pool:
        accepted = [x for x in pool.map(publish, manifests) if x is not None]
    assert len(accepted) == 1 and json.loads(path.read_text()) == accepted[0]
    ensure_manifest(path, accepted[0])  # matching resumption is idempotent


def test_model_and_context_hashes_detect_in_place_replacement(tmp_path):
    root = tmp_path / "Wan-AI/Wan2.2-TI2V-5B"
    root.mkdir(parents=True)
    dit = root / "diffusion_pytorch_model-00001.safetensors"
    dit.write_bytes(b"model A")
    (root / "Wan2.2_VAE.pth").write_bytes(b"vae")
    before = model_identity(tmp_path)
    stat = dit.stat()
    dit.write_bytes(b"model B")
    os.utime(dit, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert model_identity(tmp_path) != before  # same size, pathname, and timestamp
    tensor = tmp_path / "cache.safetensors"
    tensor.write_bytes(b"tensor A")
    before = text_identity(str(tensor))
    tensor.write_bytes(b"tensor B")
    assert text_identity(str(tensor)) != before
    assert "sha256" in file_identity(tensor)


def test_manifest_wont_adopt_legacy_artifacts(tmp_path):
    old = tmp_path / "old.h5"
    old.write_bytes(b"old prediction")
    with pytest.raises(ValueError, match="lack run provenance"):
        ensure_manifest(tmp_path / "run.json", run_manifest({"seed": 1}), artifacts=[old])
    assert old.read_bytes() == b"old prediction"
