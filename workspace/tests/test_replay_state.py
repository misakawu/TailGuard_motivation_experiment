import unittest

from experiment.core_types import (
    ProfileMeasurement,
    ReplayIncompleteError,
    Request,
    ResourceTransition,
)
from experiment.replay import MeasuredReplayBackend
from experiment.policies import create_policy
from experiment.policies.base import Policy, PolicyContext, PolicyDecision, ProfileForecast


def _request(request_id: str, session_id: str, turn: int, arrival: int) -> Request:
    return Request(request_id, "prompt", session_id=session_id, turn_index=turn, arrival_index=arrival)


def _measurement(request: Request, after: float, *, before: float = 0.0, **kwargs: object) -> ProfileMeasurement:
    return ProfileMeasurement(
        request.request_id,
        "vllm_full",
        measured=True,
        session_id=request.session_id,
        turn_index=request.turn_index,
        resource_transition=ResourceTransition(
            resident_kv_mib_before=before,
            resident_kv_mib_after=after,
            **kwargs,
        ),
    )


class ReplayStateTests(unittest.TestCase):
    def test_four_tuple_lookup_keeps_same_request_id_sessions_separate(self) -> None:
        first = _request("same", "a", 0, 0)
        second = _request("same", "b", 0, 1)
        backend = MeasuredReplayBackend(
            [_measurement(first, 40.0), _measurement(second, 35.0)],
            global_budget_mib=100.0,
        )

        outcomes = backend.run([first, second], ["vllm_full"])

        self.assertEqual([outcome.measurement.session_id for outcome in outcomes], ["a", "b"])
        self.assertEqual(outcomes[-1].state_after.global_resident_kv_mib, 75.0)

    def test_missing_measurement_does_not_mutate_state(self) -> None:
        request = _request("r", "a", 0, 0)
        backend = MeasuredReplayBackend([], global_budget_mib=100.0)

        with self.assertRaises(ReplayIncompleteError) as raised:
            backend.run([request], ["vllm_full"])

        self.assertEqual(raised.exception.failure_type, "profile_measurement_missing")
        self.assertEqual(dict(raised.exception.state.sessions), {})

    def test_strict_replay_rejects_missing_resource_transition(self) -> None:
        request = _request("r", "a", 0, 0)
        row = ProfileMeasurement(
            request.request_id,
            "vllm_full",
            measured=True,
            session_id=request.session_id,
            turn_index=request.turn_index,
        )

        with self.assertRaisesRegex(ReplayIncompleteError, "resource_transition_missing"):
            MeasuredReplayBackend([row], global_budget_mib=100.0).run([request], ["vllm_full"])

    def test_conflicting_current_session_transition_values_fail(self) -> None:
        request = _request("r", "a", 0, 0)
        row = ProfileMeasurement(
            request.request_id,
            "vllm_full",
            measured=True,
            session_id=request.session_id,
            turn_index=request.turn_index,
            resource_transition=ResourceTransition(
                resident_kv_mib_after=10.0,
                session_updates={"a": {"resident_kv_mib": 11.0}},
            ),
        )

        with self.assertRaisesRegex(ReplayIncompleteError, "resource_transition_ambiguous"):
            MeasuredReplayBackend([row], global_budget_mib=100.0).run([request], ["vllm_full"])

    def test_preemption_requires_affected_session_identity(self) -> None:
        first = _request("first", "a", 0, 0)
        second = _request("second", "b", 0, 1)
        third = _request("third", "a", 1, 2)
        rows = [
            _measurement(first, 40.0),
            _measurement(second, 35.0, before=0.0),
            _measurement(third, 20.0, before=40.0, preemptions=1),
        ]
        backend = MeasuredReplayBackend(rows, global_budget_mib=100.0)

        with self.assertRaisesRegex(ReplayIncompleteError, "affected_session_ids_missing"):
            backend.run([first, second, third], ["vllm_full"])

    def test_failed_policy_request_restores_policy_state_without_checkpoint(self) -> None:
        first = _request("first", "a", 0, 0)
        second = _request("second", "a", 1, 1)
        policy = create_policy("utility_dynamic", profiles=["vllm_full", "snapkv_keep_20"])
        before = policy.snapshot()
        forecasts = {
            first.request_id: {
                "vllm_full": ProfileForecast(predicted_loss=0.0, expected_ttft_ms=10.0),
                "snapkv_keep_20": ProfileForecast(predicted_loss=0.0, expected_ttft_ms=1.0),
            },
            second.request_id: {
                "vllm_full": ProfileForecast(predicted_loss=0.0, expected_ttft_ms=10.0),
                "snapkv_keep_20": ProfileForecast(predicted_loss=0.0, expected_ttft_ms=1.0),
            },
        }

        with self.assertRaises(ReplayIncompleteError):
            MeasuredReplayBackend([_measurement(first, 10.0)], global_budget_mib=100.0).run_policy(
                [first, second], policy, forecasts=forecasts
            )

        self.assertEqual(policy.snapshot(), before)

    def test_predicted_loss_override_preserves_other_request_forecasts(self) -> None:
        class CapturingPolicy(Policy):
            def __init__(self) -> None:
                super().__init__("capture", ["vllm_full"])
                self.contexts: list[PolicyContext] = []

            def _choose(self, context: PolicyContext) -> PolicyDecision:
                self.contexts.append(context)
                return PolicyDecision("vllm_full")

        first = _request("first", "a", 0, 0)
        second = _request("second", "a", 1, 1)
        rows = [_measurement(first, 10.0), _measurement(second, 20.0, before=10.0)]
        policy = CapturingPolicy()
        forecasts = {
            first.request_id: {"vllm_full": ProfileForecast(expected_ttft_ms=1.0)},
            second.request_id: {"vllm_full": ProfileForecast(expected_ttft_ms=2.0)},
        }

        MeasuredReplayBackend(rows, global_budget_mib=100.0).run_policy(
            [first, second],
            policy,
            forecasts=forecasts,
            predicted_losses={first.request_id: {"vllm_full": 0.1}},
        )

        self.assertEqual(policy.contexts[1].forecasts["vllm_full"].expected_ttft_ms, 2.0)


if __name__ == "__main__":
    unittest.main()
