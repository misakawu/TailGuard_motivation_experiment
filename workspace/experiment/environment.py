from __future__ import annotations

import hashlib
import json
import importlib.metadata
import os
import subprocess
import datetime
import time
import sys
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ("torch", "transformers", "kvpress", "vllm", "lmcache", "numpy", "opencv-python")


def hash_path(path: Path | None, *, patterns: tuple[str, ...] = ("*",)) -> str | None:
    if path is None or not path.exists():
        return None
    digest = hashlib.sha256()
    if path.is_file():
        files = [path]
    else:
        asset_manifest = path / "asset_manifest.json"
        if asset_manifest.is_file():
            try:
                record = json.loads(asset_manifest.read_text(encoding="utf-8"))
                selected = [item for item in record.get("files", []) if any(Path(item["path"]).match(pattern) for pattern in patterns)]
                # A manifest is evidence only when every selected file still matches it.
                if selected and all((path / item["path"]).is_file() and _file_sha256(path / item["path"]) == item.get("sha256") for item in selected):
                    payload = [{"path": item["path"], "sha256": item["sha256"]} for item in sorted(selected, key=lambda item: item["path"])]
                    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            except (OSError, ValueError, KeyError, TypeError):
                pass
        files = sorted(
            item for item in path.rglob("*")
            if item.is_file() and any(item.match(pattern) for pattern in patterns)
        )
    if not files:
        return None
    for item in files:
        relative = item.name if path.is_file() else item.relative_to(path).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with item.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _jetpack_version(path: Path = Path("/etc/nv_tegra_release")) -> str | None:
    try:
        return path.read_text(encoding="utf-8").splitlines()[0].strip()
    except (OSError, IndexError):
        return None


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def process_start_id(pid: int | None = None, proc_root: Path = Path("/proc")) -> str | None:
    target = proc_root / str(pid if pid is not None else os.getpid()) / "stat"
    value = _read_text(target)
    if not value:
        return None
    fields = value.rsplit(")", 1)[-1].split()
    return fields[19] if len(fields) > 19 else None


def _image_digest() -> str | None:
    if value := os.environ.get("EXPERIMENT_IMAGE_DIGEST"):
        return value
    image = os.environ.get("EXPERIMENT_IMAGE", "tailguard-experiment:track-a")
    try:
        return subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{if .RepoDigests}}{{index .RepoDigests 0}}{{else}}{{.Id}}{{end}}", image],
            text=True, stderr=subprocess.DEVNULL,
        ).strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def capture_environment(
    *, model_path: Path | None = None, tokenizer_path: Path | None = None,
    startup_args: list[str] | None = None, run_id: str | None = None, batch_id: str | None = None,
) -> dict[str, Any]:
    packages = {}
    for package in PACKAGES:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    pid = os.getpid()
    return {
        "schema_version": 2,
        "record_kind": "environment",
        "run_id": run_id or os.environ.get("EXPERIMENT_RUN_ID", "run-unknown"),
        "batch_id": batch_id or os.environ.get("EXPERIMENT_BATCH_ID"),
        "captured_at_utc": now,
        "monotonic_ns": time.monotonic_ns(),
        "pid": pid,
        "process_start_id": process_start_id(pid),
        "image_digest": _image_digest(),
        "git_revision": os.environ.get("GIT_REVISION") or _git_revision(),
        "packages": packages,
        "jetpack": os.environ.get("JETPACK_VERSION") or _jetpack_version(),
        "jetson_linux_release": _read_text(Path("/etc/os-release")),
        "model_sha256": hash_path(model_path, patterns=("*.safetensors", "pytorch_model*.bin")),
        "tokenizer_sha256": hash_path(
            tokenizer_path,
            patterns=("tokenizer*", "vocab*", "merges.txt", "special_tokens_map.json", "added_tokens.json"),
        ),
        "startup_args": list(startup_args or []),
        "argv": list(sys.argv),
        "source_root": str(REPOSITORY_ROOT),
        "source_status": _read_text(REPOSITORY_ROOT / ".git"),
        "cuda_home": os.environ.get("CUDA_HOME"),
        "torch_extensions_dir": os.environ.get("TORCH_EXTENSIONS_DIR"),
        "quanto_config": os.environ.get("QUANTO_CONFIG"),
        "unavailable": {},
    }
