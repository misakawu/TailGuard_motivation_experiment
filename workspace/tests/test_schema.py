import unittest

from experiment.schema import validate_record


class SchemaTests(unittest.TestCase):
    def test_inference_result_requires_stable_identifiers_and_measurements(self):
        row = {
            "schema_version": 1,
            "run_id": "run-1",
            "request_id": "r1",
            "backend": "transformers",
            "profile": "full_transformers",
            "ok": True,
            "latency_ms": 12.5,
            "peak_memory_mib": 100,
            "failure_type": None,
        }
        self.assertEqual(validate_record("inference_result", row), row)
        with self.assertRaisesRegex(ValueError, "request_id"):
            validate_record("inference_result", {key: value for key, value in row.items() if key != "request_id"})

    def test_environment_manifest_rejects_missing_reproducibility_values(self):
        row = {
            "schema_version": 1,
            "image_digest": None,
            "git_revision": "revision",
            "packages": {},
            "jetpack": "R36",
            "model_sha256": "model-hash",
            "tokenizer_sha256": "tokenizer-hash",
            "startup_args": [],
        }
        with self.assertRaisesRegex(ValueError, "image_digest"):
            validate_record("environment", row)

