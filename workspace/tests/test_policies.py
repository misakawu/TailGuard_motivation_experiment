import unittest

from experiment.core_types import ProfileMeasurement, ReplayState, Request
from experiment.policies import (
    PolicyContext,
    ProfileForecast,
    create_policy,
)


def context_for(
    *,
    profiles=("full_transformers", "snapkv_keep_20", "lmcache_exact_offload"),
    forecasts=None,
    current_measurements=None,
    state=None,
):
    if forecasts is None:
        forecasts = {
            "full_transformers": ProfileForecast(
                predicted_loss=0.0,
                expected_ttft_ms=100.0,
                expected_kv_increment_mib=40.0,
                expected_resident_kv_mib=40.0,
            ),
            "snapkv_keep_20": ProfileForecast(
                predicted_loss=0.1,
                expected_ttft_ms=20.0,
                expected_kv_increment_mib=10.0,
                expected_resident_kv_mib=10.0,
            ),
            "lmcache_exact_offload": ProfileForecast(
                predicted_loss=0.0,
                expected_ttft_ms=60.0,
                expected_kv_increment_mib=0.0,
                expected_resident_kv_mib=0.0,
            ),
        }
    return PolicyContext(
        request=Request("r1", "question"),
        state=state or ReplayState(global_budget_mib=100.0),
        candidates=profiles,
        forecasts=forecasts,
        current_measurements=current_measurements,
    )


class PolicyTests(unittest.TestCase):
    def test_non_oracle_context_exposes_forecasts_not_current_true_losses(self):
        rows = {
            "full_transformers": ProfileMeasurement(
                "r1", "full_transformers", measured=True, quality_loss=0.0
            )
        }
        policy = create_policy(
            "uncalibrated_dynamic",
            profiles=["full_transformers", "snapkv_keep_20"],
        )
        with self.assertRaisesRegex(PermissionError, "quality_oracle"):
            policy.choose(context_for(profiles=tuple(rows), current_measurements=rows))

    def test_quality_oracle_selects_lowest_cost_feasible_profile(self):
        rows = {
            "full_transformers": ProfileMeasurement(
                "r1", "full_transformers", measured=True, quality_loss=0.0, ttft_ms=100.0
            ),
            "snapkv_keep_20": ProfileMeasurement(
                "r1", "snapkv_keep_20", measured=True, quality_loss=0.1, ttft_ms=20.0
            ),
        }
        decision = create_policy(
            "quality_oracle", profiles=list(rows), epsilon=0.2
        ).choose(context_for(profiles=tuple(rows), current_measurements=rows))
        self.assertEqual(decision.profile, "snapkv_keep_20")

    def test_policy_names_are_frozen_and_unknown_names_rejected(self):
        for name in (
            "full_only",
            "exact_offload",
            "static_lossy",
            "uncalibrated_dynamic",
            "utility_dynamic",
            "quality_oracle",
        ):
            self.assertIsNotNone(create_policy(name, profiles=["vllm_full"]))
        with self.assertRaisesRegex(ValueError, "unknown policy"):
            create_policy("tailguard", profiles=["vllm_full"])

    def test_utility_lambda_and_count_survive_snapshot_restore(self):
        policy = create_policy(
            "utility_dynamic", profiles=["vllm_full", "snapkv_keep_20"]
        )
        context = context_for(profiles=("vllm_full", "snapkv_keep_20"))
        policy.choose(context)
        snapshot = policy.snapshot()
        restored = create_policy(
            "utility_dynamic", profiles=["vllm_full", "snapkv_keep_20"]
        )
        restored.restore(snapshot)
        self.assertEqual(restored.snapshot(), snapshot)

    def test_utility_budget_uses_absolute_predicted_resident_amount(self):
        forecasts = {
            "vllm_full": ProfileForecast(
                predicted_loss=0.0,
                expected_ttft_ms=100.0,
                expected_kv_increment_mib=50.0,
                expected_resident_kv_mib=100.0,
            ),
            "snapkv_keep_20": ProfileForecast(
                predicted_loss=0.1,
                expected_ttft_ms=20.0,
                expected_kv_increment_mib=10.0,
                expected_resident_kv_mib=10.0,
            ),
        }
        context = context_for(
            profiles=("vllm_full", "snapkv_keep_20"),
            forecasts=forecasts,
            state=ReplayState(global_budget_mib=100.0, global_resident_kv_mib=95.0),
        )
        decision = create_policy(
            "utility_dynamic", profiles=["vllm_full", "snapkv_keep_20"]
        ).choose(context)
        self.assertEqual(decision.profile, "snapkv_keep_20")

    def test_only_quality_oracle_receives_current_measurements(self):
        request = Request("r1", "question")
        rows = {
            "full_transformers": ProfileMeasurement(
                "r1", "full_transformers", measured=True, quality_loss=0.0
            ),
            "snapkv_keep_20": ProfileMeasurement(
                "r1", "snapkv_keep_20", measured=True, quality_loss=0.9
            ),
        }
        for name in ("full_only", "static_lossy", "utility_dynamic", "uncalibrated_dynamic"):
            policy = create_policy(name, profiles=list(rows))
            with self.subTest(policy=name):
                with self.assertRaisesRegex(ValueError, "oracle"):
                    policy.choose(request, list(rows), current_measurements=rows)
        oracle = create_policy("quality_oracle", profiles=list(rows))
        self.assertEqual(
            oracle.choose(request, list(rows), current_measurements=rows),
            "full_transformers",
        )

    def test_exact_offload_selects_lmcache_exact_profile(self):
        policy = create_policy(
            "exact_offload", profiles=["vllm_full", "lmcache_exact_offload"]
        )
        self.assertEqual(
            policy.choose(Request("r1", "question"), ["vllm_full", "lmcache_exact_offload"]),
            "lmcache_exact_offload",
        )

    def test_full_only_selects_fullkv_not_exact_offload(self):
        policy = create_policy("full_only", profiles=["lmcache_exact_offload", "vllm_full"])
        self.assertEqual(
            policy.choose(Request("r1", "question"), ["lmcache_exact_offload", "vllm_full"]),
            "vllm_full",
        )
        no_fullkv = create_policy("full_only", profiles=["snapkv_keep_20"])
        with self.assertRaisesRegex(ValueError, "FullKV"):
            no_fullkv.choose(Request("r1", "question"), ["snapkv_keep_20"])

