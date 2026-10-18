import tempfile
import unittest
from pathlib import Path

from experiment.checkpoint import ReplayCheckpointStore
from experiment.core_types import (
    ProfileMeasurement,
    ReplayIncompleteError,
    Request,
    ResourceTransition,
)
from experiment.policies import create_policy
from experiment.replay import MeasuredReplayBackend


def _row(request: Request, after: float) -> ProfileMeasurement:
    before = 0.0 if request.turn_index == 0 else 10.0
    return ProfileMeasurement(
        request.request_id,
        "full_transformers",
        measured=True,
        session_id=request.session_id,
        turn_index=request.turn_index,
        resource_transition=ResourceTransition(
            resident_kv_mib_before=before,
            resident_kv_mib_after=after,
        ),
    )


class ReplayCheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.first = Request("r1", "first", session_id="s", turn_index=0, arrival_index=0)
        self.second = Request("r2", "second", session_id="s", turn_index=1, arrival_index=1)

    def test_missing_row_saves_committed_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReplayCheckpointStore(Path(directory) / "replay.json")
            backend = MeasuredReplayBackend([_row(self.first, 10.0)], global_budget_mib=100.0)
            with self.assertRaises(ReplayIncompleteError):
                backend.run_policy(
                    [self.first, self.second],
                    create_policy("full_only", profiles=["full_transformers"]),
                    checkpoint_store=store,
                )

            checkpoint = store.load()
            self.assertEqual(checkpoint.next_arrival_index, 1)
            self.assertEqual(checkpoint.state, checkpoint.outcomes[-1].state_after)
            self.assertEqual(checkpoint.last_failure.failure_type, "profile_measurement_missing")

    def test_repaired_measurement_resume_matches_clean_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReplayCheckpointStore(Path(directory) / "replay.json")
            trace = [self.first, self.second]
            missing = MeasuredReplayBackend([_row(self.first, 10.0)], global_budget_mib=100.0)
            with self.assertRaises(ReplayIncompleteError):
                missing.run_policy(
                    trace,
                    create_policy("full_only", profiles=["full_transformers"]),
                    checkpoint_store=store,
                )

            repaired = MeasuredReplayBackend(
                [_row(self.first, 10.0), _row(self.second, 20.0)], global_budget_mib=100.0
            )
            resumed = repaired.run_policy(
                trace,
                create_policy("full_only", profiles=["full_transformers"]),
                checkpoint_store=store,
                resume=True,
            )
            clean = repaired.run_policy(
                trace,
                create_policy("full_only", profiles=["full_transformers"]),
            )
            self.assertEqual(resumed, clean)

    def test_resume_rejects_trace_policy_and_consumed_row_changes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ReplayCheckpointStore(Path(directory) / "replay.json")
            trace = [self.first, self.second]
            backend = MeasuredReplayBackend([_row(self.first, 10.0)], global_budget_mib=100.0)
            with self.assertRaises(ReplayIncompleteError):
                backend.run_policy(
                    trace,
                    create_policy("full_only", profiles=["full_transformers"]),
                    checkpoint_store=store,
                )

            complete = MeasuredReplayBackend(
                [_row(self.first, 10.0), _row(self.second, 20.0)], global_budget_mib=100.0
            )
            with self.assertRaisesRegex(ValueError, "checkpoint mismatch: trace"):
                complete.run_policy(
                    [self.first, Request("changed", "second", session_id="s", turn_index=1, arrival_index=1)],
                    create_policy("full_only", profiles=["full_transformers"]),
                    checkpoint_store=store,
                    resume=True,
                )

            with self.assertRaisesRegex(ValueError, "checkpoint mismatch: policy"):
                complete.run_policy(
                    trace,
                    create_policy("full_only", profiles=["vllm_full"]),
                    checkpoint_store=store,
                    resume=True,
                )

            changed = _row(self.first, 11.0)
            changed_backend = MeasuredReplayBackend([changed, _row(self.second, 20.0)], global_budget_mib=100.0)
            with self.assertRaisesRegex(ValueError, "checkpoint mismatch: consumed measurement"):
                changed_backend.run_policy(
                    trace,
                    create_policy("full_only", profiles=["full_transformers"]),
                    checkpoint_store=store,
                    resume=True,
                )


if __name__ == "__main__":
    unittest.main()
