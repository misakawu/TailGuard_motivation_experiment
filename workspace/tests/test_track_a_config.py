import unittest
import csv
from pathlib import Path

from experiment.track_a import PROFILE_CONFIGS, validate_smoke_rows


class TrackAConfigTests(unittest.TestCase):
    def test_track_a_image_has_cuda_compiler_toolchain(self):
        dockerfile = Path(__file__).resolve().parents[2] / "docker/Dockerfile.track_a"
        text = dockerfile.read_text(encoding="utf-8")
        self.assertIn("l4t-cuda:12.6.11-runtime", text)
        self.assertIn("cuda-nvtx-12-6", text)
        self.assertIn("rustc", text)
        self.assertIn("--no-binary safetensors", text)
        self.assertIn("build-essential", text)
        self.assertIn("ninja-build", text)

    def test_required_profiles_are_defined(self):
        self.assertEqual(
            set(PROFILE_CONFIGS),
            {
                "full_transformers",
                "quantized_cache_4bit",
                "snapkv_keep_50",
                "snapkv_keep_20",
                "streamingllm_keep_20",
            },
        )

    def test_profile_matrix_template_covers_required_profiles(self):
        template = Path(__file__).resolve().parents[1] / "experiment/templates/profile_matrix.csv"
        with template.open(encoding="utf-8", newline="") as source:
            profiles = {row["profile"] for row in csv.DictReader(source)}
        self.assertEqual(profiles, set(PROFILE_CONFIGS))

    def test_smoke_requires_stable_output_and_complete_measurements(self):
        rows = []
        for token_count in (2048, 8192):
            for repeat in range(2):
                rows.append({
                    "request_id": f"prompt-{token_count}",
                    "profile": "full_transformers",
                    "prompt_token_count": token_count,
                    "prompt_token_ids_sha256": f"prompt-{token_count}",
                    "output_token_ids_sha256": f"output-{token_count}",
                    "output_text": "answer",
                    "latency_ms": 100.0,
                    "peak_memory_mib": 4096.0,
                    "repeat": repeat,
                })
        validate_smoke_rows(rows, required_profiles={"full_transformers"})
        rows[-1]["output_token_ids_sha256"] = "unstable"
        with self.assertRaisesRegex(ValueError, "deterministic"):
            validate_smoke_rows(rows, required_profiles={"full_transformers"})
        rows[-1]["output_token_ids_sha256"] = "output-8192"
        rows[-1]["repeat"] = 0
        with self.assertRaisesRegex(ValueError, "two repeats"):
            validate_smoke_rows(rows, required_profiles={"full_transformers"})

    def test_smoke_requires_same_request_set_across_profiles(self):
        rows = []
        for token_count in (2048, 8192):
            for repeat in range(2):
                rows.append({
                    "request_id": f"full-{token_count}",
                    "profile": "full_transformers",
                    "prompt_token_count": token_count,
                    "prompt_token_ids_sha256": f"prompt-{token_count}",
                    "output_token_ids_sha256": f"output-{token_count}",
                    "output_text": "answer", "latency_ms": 1.0,
                    "peak_memory_mib": 1.0, "repeat": repeat,
                })
                rows.append({
                    "request_id": f"press-{token_count}",
                    "profile": "snapkv_keep_20",
                    "prompt_token_count": token_count,
                    "prompt_token_ids_sha256": f"prompt-{token_count}",
                    "output_token_ids_sha256": f"output-{token_count}",
                    "output_text": "answer", "latency_ms": 1.0,
                    "peak_memory_mib": 1.0, "repeat": repeat,
                })
        with self.assertRaisesRegex(ValueError, "same prompt requests"):
            validate_smoke_rows(
                rows,
                required_profiles={"full_transformers", "snapkv_keep_20"},
            )

