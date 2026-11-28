import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiment.monitor import aggregate_request_window, parse_tegrastats, sample_process


class MonitorTests(unittest.TestCase):
    def test_tegrastats_parses_ram_swap_and_gpu(self):
        row = parse_tegrastats(
            "RAM 3072/62532MB (lfb 92x4MB) SWAP 0/31266MB (cached 0MB) "
            "CPU [1%@729,off,off,off] GR3D_FREQ 12%@624"
        )
        self.assertEqual(row["ram_used_mib"], 3072)
        self.assertEqual(row["swap_used_mib"], 0)
        self.assertEqual(row["gpu_utilization_percent"], 12)

    def test_malformed_tegrastats_line_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "tegrastats"):
            parse_tegrastats("RAM ? SWAP ?")

    def test_target_process_missing_is_reported(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ProcessLookupError, "4242"):
                sample_process(4242, proc_root=Path(directory))

    def test_request_window_aggregates_peaks_and_events(self):
        samples = [
            {"timestamp_monotonic_ns": 10, "ram_used_mib": 5, "process_rss_kib": 20, "mem_available_kib": 100,
             "event_counts": {"preemption": 1}, "failure_type": None},
            {"timestamp_monotonic_ns": 20, "ram_used_mib": 8, "process_rss_kib": 30, "mem_available_kib": 80,
             "event_counts": {"preemption": 2, "oom": 1}, "failure_type": "oom"},
            {"timestamp_monotonic_ns": 30, "ram_used_mib": 100, "process_rss_kib": 100, "mem_available_kib": 10,
             "event_counts": {}, "failure_type": None},
        ]
        summary = aggregate_request_window(samples, 10, 20)
        self.assertEqual(summary["peak_ram_used_mib"], 8)
        self.assertEqual(summary["peak_process_rss_kib"], 30)
        self.assertEqual(summary["min_mem_available_kib"], 80)
        self.assertEqual(summary["event_counts"], {"preemption": 3, "oom": 1})
        self.assertEqual(summary["failure_types"], ["oom"])
        self.assertEqual(summary["memory_before"], 5)
        self.assertEqual(summary["memory_peak"], 8)
        self.assertEqual(summary["memory_after"], 8)
        self.assertEqual(summary["sample_count"], 2)

