import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiment.analyze_quality import load_run_records, pair_profile_rows, summarize_pressure, summarize_quality, validate_formal_rows


class AnalyzeQualityTests(unittest.TestCase):
    def _rows(self):
        base = {"sample_id": "s1", "prompt_token_ids_sha256": "a" * 64, "output_text": "Ada", "ok": True, "reference_answer": "Ada", "failure_type": None}
        return [
            {**base, "profile": "full_transformers", "nll_sum": 1.0, "token_count": 2, "ppl": math.exp(.5), "latency_ms": 10, "memory_peak": 100},
            {**base, "profile": "snapkv_keep_20", "nll_sum": 1.5, "token_count": 2, "ppl": math.exp(.75), "latency_ms": 20, "memory_peak": 80},
        ]

    def test_pairing_requires_one_baseline_and_profile(self):
        pairs = pair_profile_rows(self._rows())
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["profile"], "snapkv_keep_20")
        self.assertAlmostEqual(pairs[0]["delta_nll"], .5)
        with self.assertRaisesRegex(ValueError, "missing"):
            pair_profile_rows(self._rows()[:1])

    def test_quality_and_pressure_summaries_are_paired(self):
        quality = summarize_quality(self._rows())
        self.assertEqual(quality["profiles"]["snapkv_keep_20"]["failure_rate"], 0.0)
        self.assertAlmostEqual(quality["profiles"]["snapkv_keep_20"]["ppl_delta_nll"], .5)
        pressure = summarize_pressure(self._rows())
        self.assertEqual(pressure["profiles"]["snapkv_keep_20"]["memory_peak"]["max"], 80)

    def test_load_records_reads_jsonl(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            path.write_text('{"sample_id":"s1"}\n', encoding="utf-8")
            self.assertEqual(load_run_records(Path(directory))[0]["sample_id"], "s1")

    def test_pairing_keeps_repeats_separate(self):
        rows = []
        for repeat in (0, 1):
            for profile, nll in (("full_transformers", 1.0), ("snapkv_keep_20", 1.5)):
                rows.append({**self._rows()[0], "profile": profile, "repeat": repeat, "nll_sum": nll})
        pairs = pair_profile_rows(rows)
        self.assertEqual(len(pairs), 2)
        self.assertEqual({pair["baseline"]["repeat"] for pair in pairs}, {0, 1})

    def test_pressure_accepts_peak_memory_mib(self):
        row = {**self._rows()[0], "profile": "full_transformers", "peak_memory_mib": 42}
        self.assertEqual(summarize_pressure([row])["profiles"]["full_transformers"]["peak_memory_mib"]["max"], 42)

    def test_formal_validation_rejects_missing_profile(self):
        with self.assertRaisesRegex(ValueError, "missing profiles"):
            validate_formal_rows(self._rows(), {"full_transformers", "snapkv_keep_20", "snapkv_keep_50"}, sample_count=1)
