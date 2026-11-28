from __future__ import annotations

import json
import math
import os
import threading
import uuid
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

V2_REQUIRED_FIELDS = {
    "environment": ("schema_version", "record_kind", "run_id", "batch_id", "captured_at_utc", "monotonic_ns", "pid", "process_start_id"),
    "system_sample": ("schema_version", "record_kind", "run_id", "sample_id", "timestamp_monotonic_ns", "observed_at_utc"),
    "request_start": ("schema_version", "record_kind", "run_id", "execution_id", "sample_id", "backend", "profile", "repeat", "started_monotonic_ns"),
    "request_end": ("schema_version", "record_kind", "run_id", "execution_id", "sample_id", "ended_monotonic_ns", "ok", "failure_type"),
    "request_failure": ("schema_version", "record_kind", "run_id", "execution_id", "sample_id", "failure_type"),
    "inference_result": ("schema_version", "record_kind", "run_id", "execution_id", "sample_id", "backend", "profile", "ok", "failure_type"),
    "engine_event": ("schema_version", "record_kind", "run_id", "event_name", "event_scope", "event_semantics"),
    "batch_start": ("schema_version", "record_kind", "run_id", "batch_id", "started_monotonic_ns"),
    "batch_end": ("schema_version", "record_kind", "run_id", "batch_id", "ended_monotonic_ns"),
    "ppl_result": ("schema_version", "record_kind", "run_id", "execution_id", "sample_id", "profile", "eval_mode", "context_token_ids_sha256", "target_token_ids_sha256", "nll_sum", "token_count", "ppl", "failure_type", "unavailable_reason"),
}

V3_REQUIRED_FIELDS = {
    "track_a_result": (
        "schema_version", "record_kind", "batch_id", "phase", "dataset", "input_id",
        "profile", "repeat", "execution_id", "attempt", "role", "measurement_kind",
        "status", "config_fingerprint", "input_fingerprint", "source_fingerprint",
        "environment_fingerprint", "started_at_ns", "ended_at_ns", "input_hash",
        "output_hash", "device_valid", "supersedes_execution_ids", "log_paths",
    ),
}

_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()
_DURATIONS = {"latency_ms", "duration_ms", "ttft_ms"}


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex}"


def new_run_id() -> str:
    return new_id("run")


def new_execution_id() -> str:
    return new_id("exec")


def _validate_values(value: Any, key: str = "") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite numeric value: {key}")
    if key in _DURATIONS and isinstance(value, (int, float)) and value < 0:
        raise ValueError(f"negative duration: {key}")
    if isinstance(value, dict):
        for child, item in value.items():
            _validate_values(item, str(child))
    elif isinstance(value, list):
        for item in value:
            _validate_values(item, key)


def validate_record(kind: str, record: dict[str, Any]) -> dict[str, Any]:
    if kind not in REQUIRED_FIELDS and kind not in V2_REQUIRED_FIELDS and kind not in V3_REQUIRED_FIELDS:
        raise ValueError(f"unknown record kind: {kind}")
    if not isinstance(record, dict):
        raise ValueError("record must be an object")
    version = record.get("schema_version", 1)
    if version >= 3:
        required = V3_REQUIRED_FIELDS.get(kind, V2_REQUIRED_FIELDS.get(kind, REQUIRED_FIELDS.get(kind, ())))
    elif version >= 2:
        required = V2_REQUIRED_FIELDS.get(kind, REQUIRED_FIELDS.get(kind, ()))
    else:
        required = REQUIRED_FIELDS[kind]
    missing = [field for field in required if field not in record]
    if missing:
        raise ValueError(f"{kind} record missing required fields: {', '.join(missing)}")
    if version >= 2 and record.get("record_kind") != kind:
        raise ValueError(f"record_kind does not match {kind}")
    if version < 2 and kind == "environment":
        unavailable = [field for field in ("image_digest", "git_revision", "jetpack", "model_sha256", "tokenizer_sha256") if not record[field]]
        if unavailable:
            raise ValueError(f"environment values unavailable: {', '.join(unavailable)}")
    for identifier in ("run_id", "execution_id", "sample_id"):
        if identifier in record and (not isinstance(record[identifier], str) or not record[identifier].strip()):
            raise ValueError(f"invalid {identifier}")
    if "batch_id" in record and record["batch_id"] is not None and (not isinstance(record["batch_id"], str) or not record["batch_id"].strip()):
        raise ValueError("invalid batch_id")
    _validate_values(record)
    return record


def append_ndjson(path: Path, kind: str, record: dict[str, Any]) -> None:
    validate_record(kind, record)
    path.parent.mkdir(parents=True, exist_ok=True)
    key = str(path.resolve())
    with _LOCKS_GUARD:
        lock = _LOCKS.setdefault(key, threading.Lock())
    line = (json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    with lock, path.open("ab") as output:
        output.write(line)
        output.flush()
        if kind in {"environment", "request_start", "request_end", "request_failure", "inference_result", "batch_start", "batch_end"}:
            os.fsync(output.fileno())


def require_fresh_run_directory(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"run directory already exists and is non-empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def read_ndjson(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON on line {number}: {path}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"record on line {number} is not an object: {path}")
        rows.append(record)
    return rows


def check_run_records(directory: Path) -> dict[str, Any]:
    """Perform referential checks only; this intentionally does not score quality."""
    records = []
    for path in sorted(directory.glob("*.jsonl")):
        records.extend(read_ndjson(path))
    starts = {row.get("execution_id"): row for row in records if row.get("record_kind") == "request_start"}
    # inference_result is the payload; request_end is the lifecycle boundary.
    # They intentionally share an execution_id and must not be treated as duplicate ends.
    ends = [row for row in records if row.get("record_kind") == "request_end"]
    end_ids = [row.get("execution_id") for row in ends]
    duplicates = sorted({item for item in end_ids if item and end_ids.count(item) > 1})
    incomplete = sorted(execution for execution in starts if execution not in set(end_ids))
    orphaned = sorted(execution for execution in end_ids if execution not in starts)
    return {
        "record_count": len(records),
        "missing_environment": not any(row.get("record_kind") == "environment" for row in records),
        "orphaned_execution_ids": orphaned,
        "duplicate_end_execution_ids": duplicates,
        "incomplete_execution_ids": incomplete,
        "sample_gap_count": sum(1 for row in records if row.get("record_kind") == "system_sample" and row.get("unavailable_reason")),
    }
