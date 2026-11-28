from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def archive_batch(batch_dir: Path) -> Path:
    if not (batch_dir / "environment").is_dir():
        raise ValueError("environment evidence is required")
    source_files = [path for path in batch_dir.rglob("*") if path.is_file() and "source" in path.name.lower()]
    if not source_files:
        raise ValueError("source evidence is required")
    manifest = {}
    for path in sorted(batch_dir.rglob("*")):
        if not path.is_file() or path.name in {"archive_manifest.json", ".env"}:
            continue
        if any(part.startswith(".") and part not in {".well-known"} for part in path.relative_to(batch_dir).parts):
            continue
        if path.suffix.lower() in {".pem", ".key", ".env"} or "credential" in path.name.lower():
            continue
        manifest[path.relative_to(batch_dir).as_posix()] = _sha(path)
    output = batch_dir / "archive_manifest.json"
    output.write_text(json.dumps({"files": manifest}, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return output


def verify_archive(batch_dir: Path) -> dict[str, object]:
    path = batch_dir / "archive_manifest.json"
    if not path.exists():
        return {"valid": False, "missing": ["archive_manifest.json"], "tampered": []}
    record = json.loads(path.read_text(encoding="utf-8"))
    missing, tampered = [], []
    for relative, digest in record.get("files", {}).items():
        target = batch_dir / relative
        if not target.exists():
            missing.append(relative)
        elif _sha(target) != digest:
            tampered.append(relative)
    return {"valid": not missing and not tampered, "missing": missing, "tampered": tampered}
