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

    def test_ppl_result_requires_context_target_and_unavailability_fields(self):
        row = {
            "schema_version": 2, "record_kind": "ppl_result", "run_id": "run-1",
            "execution_id": "exec-1", "sample_id": "s1", "profile": "full_transformers",
            "eval_mode": "reference_continuation", "context_token_ids_sha256": "a" * 64,
            "target_token_ids_sha256": "b" * 64, "nll_sum": 1.0, "token_count": 1,
            "ppl": 2.718, "failure_type": None, "unavailable_reason": None,
        }
        self.assertEqual(validate_record("ppl_result", row), row)
        with self.assertRaisesRegex(ValueError, "target_token_ids_sha256"):
            validate_record("ppl_result", {key: value for key, value in row.items() if key != "target_token_ids_sha256"})

    def test_result_payload_and_request_end_are_not_duplicate_lifecycle_endings(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            path.write_text("\n".join([
                '{"record_kind":"request_start","execution_id":"e1"}',
                '{"record_kind":"inference_result","execution_id":"e1"}',
                '{"record_kind":"request_end","execution_id":"e1"}',
            ]) + "\n", encoding="utf-8")
            from experiment.schema import check_run_records
            self.assertEqual(check_run_records(Path(directory))["duplicate_end_execution_ids"], [])

