import json
from pathlib import Path

import pytest

from experiment.track_a_config import BatchConfig
from experiment.track_a_state import build_task_plan, reconcile_batch, resume_tasks


def test_resume_never_repeats_completed_primary(tmp_path: Path):
    config = BatchConfig()
    tasks = build_task_plan(config, {"qa": [{"sample_id": "a"}]})
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks" / "plan.json").write_text(json.dumps(tasks), encoding="utf-8")
    (tmp_path / "tasks" / "terminal.jsonl").write_text(json.dumps({"task_id": tasks[0]["task_id"], "status": "success", "role": "primary"}) + "\n", encoding="utf-8")
    assert tasks[0]["task_id"] not in {item["task_id"] for item in resume_tasks(tmp_path)}


def test_fingerprint_change_refuses_resume(tmp_path: Path):
    (tmp_path / "batch.json").write_text(json.dumps({"config_fingerprint": "old"}), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        reconcile_batch(tmp_path, expected_fingerprint="new")


def test_half_json_line_preserved(tmp_path: Path):
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks" / "terminal.jsonl").write_text('{"task_id":"x"}\n{"task_id":"half"', encoding="utf-8")
    result = reconcile_batch(tmp_path)
    assert result["partial_lines"] == 1
