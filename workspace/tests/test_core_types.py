import math

import unittest

from experiment.core_types import Request, ResourceTransition, measurement_key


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
