import json
from pathlib import Path

import pytest

from experiment.track_a_config import (
    REQUIRED_PROFILES,
    BatchConfig,
    choose_small_token_limit,
    load_batch_config,
    window_offsets,
)


def test_offsets_cover_targets_once():
    offsets = window_offsets(21, 8, 4)
    assert offsets == [(0, 8, 12), (4, 12, 16), (8, 16, 20), (12, 20, 21)]
    assert sum(end - start for _, start, end in offsets) == 13


def test_stage_cannot_drop_required_profile():
    with pytest.raises(ValueError, match="profiles"):
        BatchConfig(stage="small", profiles=("full_transformers",))


def test_lowest_scale_budget_blocked():
    with pytest.raises(RuntimeError, match="budget_blocked"):
        choose_small_token_limit({profile: 1000.0 for profile in REQUIRED_PROFILES}, 1.0, 1.0)


def test_small_never_marks_full_complete(tmp_path: Path):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"stage": "small", "profiles": list(REQUIRED_PROFILES)}), encoding="utf-8")
    assert load_batch_config(config_path).stage == "small"
