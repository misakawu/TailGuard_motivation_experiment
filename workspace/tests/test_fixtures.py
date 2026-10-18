import unittest

from experiment.core_types import ProfileMeasurement, Request
from experiment.fixtures import validate_fixture_rows, validate_measurements, validate_requests


class FixtureTests(unittest.TestCase):
    def test_fixture_rejects_duplicate_request_ids(self):
        rows = [{"request_id": "r1"}, {"request_id": "r1"}]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_fixture_rows(rows)


def measurement(session, turn, request_id, profile):
    return ProfileMeasurement(
        request_id, profile, measured=True, session_id=session, turn_index=turn
    )


def request(request_id, arrival, session_id="s", turn_index=0):
    return Request(request_id, "prompt", session_id=session_id, turn_index=turn_index, arrival_index=arrival)


def test_measurement_validator_rejects_duplicate_four_tuple_keys():
    rows = [measurement("a", 0, "same", "vllm_full"), measurement("a", 0, "same", "vllm_full")]
    with __import__("unittest").TestCase().assertRaisesRegex(ValueError, "duplicate"):
        validate_measurements(rows)


def test_request_validator_rejects_non_increasing_arrivals_and_session_turn_reversal():
    with __import__("unittest").TestCase().assertRaisesRegex(ValueError, "arrival_index"):
        validate_requests([request("a", 1), request("b", 0)])
    with __import__("unittest").TestCase().assertRaisesRegex(ValueError, "turn_index"):
        validate_requests([request("a", 0, turn_index=1), request("b", 1, turn_index=0)])


def test_measurement_validator_rejects_unmeasured_rows():
    with __import__("unittest").TestCase().assertRaisesRegex(ValueError, "measured"):
        validate_measurements([ProfileMeasurement("r", "p", measured=False)])

