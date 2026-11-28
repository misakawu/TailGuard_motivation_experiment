import unittest
from pathlib import Path


class ResultsMountTests(unittest.TestCase):
    def test_profile_eval_results_mount_is_configurable(self):
        text = (Path(__file__).resolve().parents[2] / "compose.yaml").read_text(encoding="utf-8")
        service = text.split("  profile-eval:", 1)[1].split("  vllm:", 1)[0]
        self.assertRegex(service, r"\$\{RESULTS_ROOT:-[^}]+\}:/results:rw")
