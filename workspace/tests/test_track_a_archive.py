import json
from pathlib import Path

import pytest

from experiment.archive_track_a import archive_batch, verify_archive


def _batch(path: Path):
    (path / "environment").mkdir(parents=True)
    (path / "analysis/v1").mkdir(parents=True)
    (path / "batch.json").write_text(json.dumps({"stage": "small"}), encoding="utf-8")
    (path / "environment/source.json").write_text("source", encoding="utf-8")
    (path / "analysis/v1/acceptance.json").write_text(json.dumps({"experiment_complete_full": False}), encoding="utf-8")


def test_archive_requires_environment_and_source(tmp_path: Path):
    with pytest.raises(ValueError, match="environment"):
        archive_batch(tmp_path)


def test_archive_detects_tampering(tmp_path: Path):
    _batch(tmp_path)
    archive_batch(tmp_path)
    (tmp_path / "environment/source.json").write_text("changed", encoding="utf-8")
    assert verify_archive(tmp_path)["valid"] is False
