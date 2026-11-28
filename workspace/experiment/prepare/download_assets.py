from __future__ import annotations

import argparse
import hashlib
import json
import fnmatch
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
from urllib.error import HTTPError, URLError
from urllib.request import Request as URLRequest, urlopen


MIRROR = "https://hf-mirror.com"
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_existing_file(
    path: Path,
    *,
    expected_sha256: str | None,
    expected_size: int | None,
) -> str | None:
    """Return the digest for a matching file, or None when it must be fetched."""
    if not path.is_file():
        return None
    if expected_size is not None and path.stat().st_size != expected_size:
        return None
    actual = sha256_file(path)
    if expected_sha256 is not None and actual.lower() != expected_sha256.lower():
        return None
    return actual


def download_file(
    url: str,
    destination: Path,
    *,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
    timeout: int = 60,
) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    existing = validate_existing_file(
        destination, expected_sha256=expected_sha256, expected_size=expected_size
    )
    if existing is not None:
        return existing
    partial = destination.with_name(destination.name + ".part")
    metadata_path = partial.with_name(partial.name + ".meta.json")
    identity = {
        "url": url,
        "expected_sha256": expected_sha256,
        "expected_size": expected_size,
    }
    if partial.exists():
        try:
            previous_identity = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous_identity = None
        if previous_identity != identity or (expected_size is not None and partial.stat().st_size > expected_size):
            partial.unlink()
            metadata_path.unlink(missing_ok=True)
    if partial.exists() and expected_size is not None and partial.stat().st_size == expected_size:
        actual = sha256_file(partial)
        if expected_sha256 and actual.lower() != expected_sha256.lower():
            partial.unlink()
            metadata_path.unlink(missing_ok=True)
            raise ValueError(f"SHA256 mismatch for {destination.name}: expected {expected_sha256}, got {actual}")
        partial.replace(destination)
        metadata_path.unlink(missing_ok=True)
        return actual
    metadata_path.write_text(json.dumps(identity, sort_keys=True), encoding="utf-8")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"User-Agent": "TailGuardKV-motivation-experiment/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = URLRequest(url, headers=headers)
    try:
        response = urlopen(request, timeout=timeout)
    except HTTPError as exc:
        raise RuntimeError(f"asset request failed ({exc.code}): {url}") from exc
    except URLError as exc:
        raise RuntimeError(f"asset request failed (network unavailable): {url}: {exc.reason}") from exc
    with response:
        status = getattr(response, "status", None)
        if status is None:
            status = response.getcode()
        append = offset > 0 and status == 206
        headers = getattr(response, "headers", None)
        content_range = headers.get("Content-Range") if headers is not None else None
        if status == 206:
            if headers is not None:
                if not content_range:
                    partial.unlink(missing_ok=True)
                    metadata_path.unlink(missing_ok=True)
                    raise ValueError(f"missing Content-Range while downloading {destination.name}")
                try:
                    range_start = int(content_range.removeprefix("bytes ").split("-", 1)[0])
                except (ValueError, IndexError) as exc:
                    partial.unlink(missing_ok=True)
                    metadata_path.unlink(missing_ok=True)
                    raise ValueError(f"invalid Content-Range while resuming {destination.name}") from exc
                if range_start != offset:
                    partial.unlink(missing_ok=True)
                    metadata_path.unlink(missing_ok=True)
                    raise ValueError(f"resumed range starts at {range_start}, expected {offset}")
        mode = "ab" if append else "wb"
        with partial.open(mode) as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
    actual = sha256_file(partial)
    if expected_size is not None and partial.stat().st_size != expected_size:
        partial.unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)
        raise ValueError(
            f"size mismatch for {destination.name}: expected {expected_size}, got {partial.stat().st_size}"
        )
    if expected_sha256 and actual.lower() != expected_sha256.lower():
        partial.unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)
        raise ValueError(
            f"SHA256 mismatch for {destination.name}: expected {expected_sha256}, got {actual}"
        )
    partial.replace(destination)
    metadata_path.unlink(missing_ok=True)
    return actual


def _api_path(repo_type: str) -> str:
    return "models" if repo_type == "model" else "datasets"


def _resolve_url(repo_type: str, repo_id: str, revision: str, filename: str) -> str:
    prefix = "" if repo_type == "model" else "datasets/"
    encoded_filename = quote(filename, safe="/")
    return f"{MIRROR}/{prefix}{repo_id}/resolve/{revision}/{encoded_filename}"


def _open_metadata(url: str):
    """Open mirror metadata, retrying forbidden anonymous requests with a UA."""
    try:
        return urlopen(url, timeout=60)
    except HTTPError as exc:
        if exc.code != 403:
            raise
        request = URLRequest(url, headers={"User-Agent": "TailGuardKV-motivation-experiment/1.0"})
        return urlopen(request, timeout=60)


def download_asset(asset: str, data_root: Path, sources_path: Path | None = None) -> dict:
    sources_file = sources_path or REPOSITORY_ROOT / "workspace/experiment/prepare/sources.yaml"
    sources = json.loads(sources_file.read_text(encoding="utf-8"))
    if asset not in sources["assets"]:
        raise ValueError(f"unknown asset: {asset}")
    spec = sources["assets"][asset]
    repo_id = spec["repo_id"]
    repo_type = spec["repo_type"]
    requested_revision = spec["revision"]
    api_url = f"{MIRROR}/api/{_api_path(repo_type)}/{repo_id}/revision/{requested_revision}?blobs=true"
    try:
        with _open_metadata(api_url) as response:
            metadata = json.load(response)
    except (HTTPError, URLError) as exc:
        raise RuntimeError(f"Hugging Face mirror metadata request failed: {api_url}: {exc}") from exc
    resolved_revision = metadata.get("sha") or requested_revision
    allow = spec.get("include", ["*"])
    files = []
    asset_dir = (
        data_root / "models" / "qwen2.5-7b-instruct"
        if repo_type == "model"
        else data_root / "datasets" / asset
    )
    for sibling in metadata.get("siblings", []):
        filename = sibling["rfilename"]
        if not any(fnmatch.fnmatch(filename, pattern) for pattern in allow):
            continue
        lfs = sibling.get("lfs") or {}
        lfs_oid = lfs.get("oid", "")
        expected_hash = lfs.get("sha256")
        if expected_hash is None and lfs_oid:
            candidate_hash = lfs_oid.removeprefix("sha256:")
            if len(candidate_hash) == 64 and all(char in "0123456789abcdefABCDEF" for char in candidate_hash):
                expected_hash = candidate_hash
        target = asset_dir / filename
        url = _resolve_url(repo_type, repo_id, resolved_revision, filename)
        size = sibling.get("size")
        expected_size = int(size) if size is not None else None
        digest = validate_existing_file(
            target, expected_sha256=expected_hash, expected_size=expected_size
        )
        if digest is None:
            digest = download_file(
                url, target, expected_sha256=expected_hash, expected_size=expected_size
            )
        files.append({"path": filename, "sha256": digest, "size_bytes": target.stat().st_size})
    if not files:
        raise ValueError(f"no downloadable files matched asset {asset}")
    record = {
        "asset": asset,
        "repo_id": repo_id,
        "repo_type": repo_type,
        "requested_revision": requested_revision,
        "resolved_revision": resolved_revision,
        "source": MIRROR,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "files": files,
    }
    manifest_path = asset_dir / "asset_manifest.json"
    manifest_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset", required=True, choices=("model", "topiocqa", "qrecc", "longbench"))
    parser.add_argument("--data-root", type=Path, default=REPOSITORY_ROOT / "data")
    args = parser.parse_args()
    asset = "qwen2.5-7b-instruct" if args.asset == "model" else args.asset
    record = download_asset(asset, args.data_root)
    print(json.dumps({"asset": args.asset, "files": len(record["files"]), "revision": record["resolved_revision"]}))


if __name__ == "__main__":
    main()
