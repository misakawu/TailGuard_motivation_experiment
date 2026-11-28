import unittest
import hashlib

from experiment.track_b import (
    EXACT_OFFLOAD_FIELDS,
    build_kv_transfer_config,
    validate_background_trace,
    validate_exact_output_match,
    validate_exact_offload_result,
    request_latency_ms,
    require_fresh_output,
    normalize_engine_metrics,
)


class TrackBConfigTests(unittest.TestCase):
    def test_request_latency_uses_per_request_arrival_and_finish_times(self):
        self.assertEqual(request_latency_ms({"arrival_time": 10.0, "finished_time": 10.25}), 250.0)
        self.assertIsNone(request_latency_ms({"arrival_time": 10.0}))

    def test_uses_v1_lmcache_connector(self):
        config = build_kv_transfer_config("lmcache_exact_offload")
        self.assertEqual(config["kv_connector"], "LMCacheConnectorV1")
        self.assertEqual(config["kv_role"], "kv_both")

    def test_background_trace_requires_ordered_tokenized_requests(self):
        rows = [
            {"request_id": "r1", "session_id": "s1", "arrival_index": 0,
             "prompt_token_ids": [1, 2], "prompt_token_ids_sha256": hashlib.sha256(b"[1,2]").hexdigest()},
            {"request_id": "r2", "session_id": "s1", "arrival_index": 1,
             "prompt_token_ids": [3], "prompt_token_ids_sha256": hashlib.sha256(b"[3]").hexdigest()},
        ]
        validate_background_trace(rows)
        rows[1]["arrival_index"] = 0
        with self.assertRaisesRegex(ValueError, "arrival"):
            validate_background_trace(rows)

    def test_exact_offload_requires_resource_and_failure_fields(self):
        row = {field: 0 for field in EXACT_OFFLOAD_FIELDS}
        row["failure_type"] = None
        validate_exact_offload_result(row)
        with self.assertRaisesRegex(ValueError, "offload_bytes"):
            validate_exact_offload_result({key: value for key, value in row.items() if key != "offload_bytes"})

    def test_exact_offload_output_must_match_fullkv_token_ids(self):
        full = [{
            "request_id": "r1", "ok": True, "output_text": "answer",
            "backend": "vllm", "profile": "vllm_full",
            "prompt_token_ids_sha256": "a" * 64,
            "output_token_ids_sha256": "b" * 64,
        }]
        exact_baseline = [{**full[0], "profile": "lmcache_exact_offload", "backend": "lmcache"}]
        validate_exact_output_match(full, exact_baseline)
        exact = [{**exact_baseline[0], "output_token_ids_sha256": "c" * 64}]
        with self.assertRaisesRegex(ValueError, "differs from FullKV"):
            validate_exact_output_match(full, exact)

    def test_exact_output_match_rejects_failed_or_unhashed_rows(self):
        with self.assertRaisesRegex(ValueError, "successful"):
            validate_exact_output_match(
                [{"request_id": "r1", "ok": False}],
                [{"request_id": "r1", "ok": False}],
            )
        with self.assertRaisesRegex(ValueError, "hash"):
            validate_exact_output_match(
                [{"request_id": "r1", "ok": True, "output_text": "answer"}],
                [{"request_id": "r1", "ok": True, "output_text": "answer"}],
            )

    def test_exact_output_match_rejects_duplicate_request_ids(self):
        row = {
            "request_id": "r1", "ok": True, "output_text": "answer",
            "backend": "vllm", "profile": "vllm_full",
            "prompt_token_ids_sha256": "a" * 64,
            "output_token_ids_sha256": "b" * 64,
        }
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_exact_output_match([row, row], [row])

    def test_exact_output_match_requires_expected_profiles(self):
        row = {
            "request_id": "r1", "ok": True, "output_text": "answer",
            "backend": "vllm", "profile": "other",
            "prompt_token_ids_sha256": "a" * 64, "output_token_ids_sha256": "b" * 64,
        }
        with self.assertRaisesRegex(ValueError, "profile"):
            validate_exact_output_match([row], [row])

    def test_runner_refuses_nonempty_output_before_starting(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path

        with TemporaryDirectory() as directory:
            output = Path(directory) / "run.jsonl"
            output.write_text("old run\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "already exists"):
                require_fresh_output(output)

    def test_engine_metric_snapshots_difference_counters_but_keep_gauges(self):
        first = normalize_engine_metrics({"preemptions": 3, "offload_bytes": 100, "block_usage_ratio": 0.4})
        second = normalize_engine_metrics({"preemptions": 5, "offload_bytes": 180, "block_usage_ratio": 0.7}, first)
        self.assertEqual(second["preemptions"], 2)
        self.assertEqual(second["offload_bytes"], 80)
        self.assertEqual(second["block_usage_ratio"], 0.7)

