import unittest

from experiment.core_types import ProfileMeasurement, Request
from experiment.policies import create_policy
from experiment.replay import MeasuredReplayBackend


class ReplayTests(unittest.TestCase):
    def test_replay_rejects_unmeasured_rows(self):
        row = ProfileMeasurement("r1", "full_transformers", measured=False)
        with self.assertRaisesRegex(ValueError, "measured"):
            MeasuredReplayBackend([row])

    def test_replay_reports_missing_profile_measurement(self):
        backend = MeasuredReplayBackend(
            [ProfileMeasurement("r1", "full_transformers", measured=True)]
        )
        with self.assertRaisesRegex(KeyError, "missing profile measurement"):
            backend.run([Request("r1", "question")], ["snapkv_keep_20"])

    def test_replay_preserves_arrival_order_within_session(self):
        requests = [
            Request("late", "second", session_id="s1", turn_index=1, arrival_index=1),
            Request("early", "first", session_id="s1", turn_index=0, arrival_index=0),
        ]
        measurements = [
            ProfileMeasurement(request.request_id, "full_transformers", measured=True)
            for request in requests
        ]
        rows = MeasuredReplayBackend(measurements).run(requests, ["full_transformers"])
        self.assertEqual([row.request_id for row in rows], ["early", "late"])

    def test_policy_replay_uses_only_measured_rows_and_selects_per_request(self):
        request = Request("r1", "question")
        measurements = [
            ProfileMeasurement("r1", "full_transformers", measured=True, quality_loss=0.0),
            ProfileMeasurement("r1", "snapkv_keep_20", measured=True, quality_loss=0.8),
        ]
        backend = MeasuredReplayBackend(measurements)
        policy = create_policy("quality_oracle", profiles=[row.profile for row in measurements])
        result = backend.run_policy([request], policy)
        self.assertEqual([row.profile for row in result], ["full_transformers"])

