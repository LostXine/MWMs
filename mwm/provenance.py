"""Content identities and atomic run manifests shared by resumable evaluation jobs."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import h5py


def canonical_json(value) -> str:
    def convert(obj):
        if isinstance(obj, Path):
            return str(obj)
        if hasattr(obj, "tolist"):
            return obj.tolist()
        raise TypeError(f"cannot serialize {type(obj).__name__}")
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=convert)


def digest(value) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def file_identity(path, *, content=True) -> dict:
    """Hash immutable inputs; large datasets use an explicitly labelled size/mtime snapshot."""
    path = Path(path).resolve()
    stat = path.stat()
    if not content:
        return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    if path.stat().st_mtime_ns != stat.st_mtime_ns or path.stat().st_size != stat.st_size:
        raise ValueError(f"input changed while hashing: {path}")
    return {"size": stat.st_size, "sha256": h.hexdigest()}


def tree_identity(path, *, content=True) -> dict:
    path = Path(path)
    if path.is_file():
        return file_identity(path, content=content)
    if not path.is_dir():
        raise FileNotFoundError(path)
    return {str(p.relative_to(path)): file_identity(p, content=content)
            for p in sorted(path.rglob("*")) if p.is_file()
            and not any(part in {".git", "__pycache__", ".pytest_cache"} for part in p.relative_to(path).parts)}


def model_identity(model_root, *, text_encoder=False) -> dict:
    from mwm.models.loading import DIT_FILES, MODEL_DIR, T5_FILE, VAE_FILE
    root = Path(model_root) / MODEL_DIR
    dit = sorted(root.glob(DIT_FILES))
    if not dit:
        raise FileNotFoundError(f"no {DIT_FILES} in {root}")
    paths = [*dit, root / VAE_FILE]
    if text_encoder:
        paths.append(root / T5_FILE)
    result = {p.name: file_identity(p) for p in paths}
    if text_encoder:
        result["tokenizer"] = tree_identity(root / "google/umt5-xxl")
    return result


def text_identity(paths) -> list:
    from mwm.config import as_list
    return [file_identity(path) for path in as_list(paths)]


def run_manifest(settings: dict) -> dict:
    settings = json.loads(canonical_json(settings))
    return {"run_id": digest(settings), "settings": settings}


def validate_manifest(manifest: dict) -> dict:
    if (not isinstance(manifest, dict) or not isinstance(manifest.get("settings"), dict)
            or manifest.get("run_id") != digest(manifest["settings"])):
        raise ValueError("invalid run provenance")
    return manifest


def ensure_manifest(path, expected: dict, *, artifacts=()) -> dict:
    """Publish a complete JSON with link(2); simultaneous ranks cannot overwrite each other's identity."""
    path = Path(path)
    validate_manifest(expected)
    if not path.exists():
        if any(Path(p).exists() for p in artifacts):
            # A competing rank may just have published the manifest and created its part.
            if not path.exists():
                raise ValueError(f"existing artifacts lack run provenance: use a new output/cache for {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
            try:
                with os.fdopen(fd, "w") as f:
                    f.write(canonical_json(expected))
                try:
                    os.link(tmp, path)
                except FileExistsError:
                    pass
            finally:
                os.unlink(tmp)
    found = validate_manifest(json.loads(path.read_text()))
    if found != expected:
        raise ValueError(f"{path}: run provenance differs; use a new output/cache directory")
    return found


def read_h5_manifest(path) -> dict:
    with h5py.File(path, "r") as f:
        if "_mwm/provenance" not in f:
            raise ValueError(f"{path}: missing run provenance; rebuild this artifact")
        return validate_manifest(json.loads(f["_mwm/provenance"].asstr()[()]))


def ensure_h5_manifest(path, expected: dict):
    if Path(path).exists():
        if read_h5_manifest(path) != expected:
            raise ValueError(f"{path}: run provenance differs; use another output/cache")
    else:
        with h5py.File(path, "w") as f:
            f.create_dataset("_mwm/provenance", data=canonical_json(expected))
