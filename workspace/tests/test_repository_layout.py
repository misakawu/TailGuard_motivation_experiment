import unittest
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[2]


class RepositoryLayoutTests(unittest.TestCase):
    def test_repository_layout_tracks_code_and_ignores_assets(self):
        ignored = (
            "data/topiocqa/train.json",
            "data/models/qwen/model.safetensors",
            "results/smoke/output.jsonl",
            ".env",
            "secrets/token.txt",
        )
        tracked = (
            "workspace/experiment/core_types.py",
            "workspace/experiment/prepare/sources.yaml",
            "workspace/experiment/prepare/download_assets.py",
            "workspace/experiment/prepare/build_candidates.py",
            "workspace/experiment/prepare/build_manifest.py",
            "workspace/tests/",
            "workspace/tests/test_repository_layout.py",
        )

        for path in ignored:
            if path.startswith("data/") and (ROOT / "data").is_symlink():
                path = "data"
            result = subprocess.run(
                ["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT
            )
            self.assertEqual(result.returncode, 0, path)

        for path in tracked:
            result = subprocess.run(
                ["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT
            )
            self.assertEqual(result.returncode, 1, path)
