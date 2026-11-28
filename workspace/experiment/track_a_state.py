from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any


def _task_id(phase: str, dataset: str, input_id: str, profile: str, repeat: int) -> str:
    return ":".join((phase, dataset, input_id, profile, str(repeat)))


def build_task_plan(config: Any, manifests: dict[str, Any]) -> list[dict[str, Any]]:
    profiles = list(config.profiles)
    tasks: list[dict[str, Any]] = []
    qa = manifests.get("qa", [])
    for index, item in enumerate(qa):
        input_id = str(item.get("input_id", item.get("sample_id", index)))
        dataset = str(item.get("dataset", "qa"))
        for profile in profiles:
            tasks.append({"task_id": _task_id("generation", dataset, input_id, profile, 0), "phase": "generation", "dataset": dataset, "input_id": input_id, "profile": profile, "repeat": 0, "role": "primary"})
    for length in (2048, 8192):
        for repeat in range(5):
            for profile in profiles:
                tasks.append({"task_id": _task_id("performance", str(length), str(length), profile, repeat), "phase": "performance", "dataset": str(length), "input_id": str(length), "profile": profile, "repeat": repeat, "role": "primary"})
    return tasks


def _rows(path: Path) -> tuple[list[dict[str, Any]], int]:
    if not path.exists():
        return [], 0
    rows, partial = [], 0
    for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
        if not line.endswith("\n"):
            partial += 1
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            partial += 1
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows, partial


def reconcile_batch(batch_dir: Path, expected_fingerprint: str | None = None) -> dict[str, Any]:
    batch_path = batch_dir / "batch.json"
    batch = json.loads(batch_path.read_text(encoding="utf-8")) if batch_path.exists() else {}
    if expected_fingerprint is not None and batch.get("config_fingerprint") not in {None, expected_fingerprint}:
        raise ValueError("fingerprint mismatch; refusing resume")
    terminal, partial = _rows(batch_dir / "tasks" / "terminal.jsonl")
    starts, start_partial = _rows(batch_dir / "tasks" / "starts.jsonl")
    return {"terminal": terminal, "starts": starts, "terminal_ids": {row.get("task_id") for row in terminal}, "partial_lines": partial + start_partial, "unknown_inflight": {row.get("task_id") for row in starts} - {row.get("task_id") for row in terminal}}


def resume_tasks(batch_dir: Path) -> list[dict[str, Any]]:
    plan_path = batch_dir / "tasks" / "plan.json"
    if not plan_path.exists():
        return []
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    state = reconcile_batch(batch_dir)
    done = state["terminal_ids"] | state["unknown_inflight"]
    return [task for task in plan if task.get("task_id") not in done and task.get("role", "primary") == "primary"]


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    with temporary.open("rb") as handle:
        handle.flush() if hasattr(handle, "flush") else None
        os.fsync(handle.fileno())
    temporary.replace(path)
