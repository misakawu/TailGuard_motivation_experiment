import math

import unittest

from experiment.core_types import ProfileMeasurement, Request, ReplayState, ResourceTransition, measurement_key


def test_measurement_key_distinguishes_same_request_id_in_two_sessions():
    assert measurement_key(
        Request("same", "prompt", session_id="a", turn_index=1), "vllm_full"
    ) != measurement_key(
        Request("same", "prompt", session_id="b", turn_index=1), "vllm_full"
    )


def test_resource_transition_rejects_non_finite_or_negative_memory():
    with unittest.TestCase().assertRaisesRegex(ValueError, "resident_kv_mib_after"):
        ResourceTransition(resident_kv_mib_after=-1.0)
    with unittest.TestCase().assertRaisesRegex(ValueError, "resident_kv_mib_after"):
        ResourceTransition(resident_kv_mib_after=math.inf)


def test_request_effective_prompt_includes_history():
    assert Request("r", "new", history_turns=("old",)).effective_prompt == "old\nnew"


def test_nested_fields_are_immutable_and_numeric_types_are_strict():
    request = Request("r", "p", metadata={"nested": {"x": [1]}})
    with unittest.TestCase().assertRaises(TypeError):
        request.metadata["nested"]["x"] += (2,)
    with unittest.TestCase().assertRaisesRegex(ValueError, "resident_kv_mib_after"):
        ResourceTransition(resident_kv_mib_after="1")
    with unittest.TestCase().assertRaisesRegex(ValueError, "event_index"):
        ReplayState(global_budget_mib=1, event_index=True)


def test_empty_session_and_invalid_transition_are_rejected():
    with unittest.TestCase().assertRaisesRegex(ValueError, "session_id"):
        Request("r", "p", session_id="")
    with unittest.TestCase().assertRaisesRegex(ValueError, "resource_transition"):
        ProfileMeasurement("r", "p", measured=True, resource_transition="bad")


def test_nested_session_updates_are_frozen_and_validated():
    transition = ResourceTransition(session_updates={"s": {"resident_kv_mib": 2.0}})
    with unittest.TestCase().assertRaises(TypeError):
        transition.session_updates["s"]["resident_kv_mib"] = 3.0
    with unittest.TestCase().assertRaisesRegex(ValueError, "session_updates"):
        ResourceTransition(session_updates={"s": {"resident_kv_mib": "2"}})


def test_boolean_flags_and_integer_counters_are_strict():
    with unittest.TestCase().assertRaisesRegex(ValueError, "arrival_index"):
        Request("r", "p", arrival_index=True)
    with unittest.TestCase().assertRaisesRegex(ValueError, "preemptions"):
        ProfileMeasurement("r", "p", measured=True, preemptions=True)
    with unittest.TestCase().assertRaisesRegex(ValueError, "measured"):
        ProfileMeasurement("r", "p", measured="yes")
    with unittest.TestCase().assertRaisesRegex(ValueError, "active"):
        from experiment.core_types import SessionState
        SessionState("s", active=1)
