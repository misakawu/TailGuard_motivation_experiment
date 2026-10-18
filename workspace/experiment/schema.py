from __future__ import annotations

import json
from pathlib import Path
from typing import Any


REQUIRED_FIELDS = {
    "inference_result": (
        "schema_version", "run_id", "request_id", "backend", "profile", "ok",
        "latency_ms", "peak_memory_mib", "failure_type",
    ),
    "system_sample": (
        "schema_version", "timestamp_monotonic_ns", "ram_used_mib", "ram_total_mib",
        "tegrastats", "mem_available_kib", "swap_total_kib", "swap_free_kib",
        "process_rss_kib", "event_counts", "failure_type",
    ),
    "environment": (
        "schema_version", "image_digest", "git_revision", "packages", "jetpack",
        "model_sha256", "tokenizer_sha256", "startup_args",
    ),
}


def validate_record(kind: str, record: dict[str, Any]) -> dict[str, Any]:
    if kind not in REQUIRED_FIELDS:
        raise ValueError(f"unknown record kind: {kind}")
    missing = [field for field in REQUIRED_FIELDS[kind] if field not in record]
    if missing:
        raise ValueError(f"{kind} record missing required fields: {', '.join(missing)}")
    if kind == "environment":
        unavailable = [
            field for field in ("image_digest", "git_revision", "jetpack", "model_sha256", "tokenizer_sha256")
            if not record[field]
        ]
        if unavailable:
            raise ValueError(f"environment values unavailable: {', '.join(unavailable)}")
    return record


def append_ndjson(path: Path, kind: str, record: dict[str, Any]) -> None:
    validate_record(kind, record)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
        output.write("\n")
