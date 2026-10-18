"""The six strict Track C baseline policy implementations."""

from __future__ import annotations

from collections.abc import Sequence
from math import inf

from .base import Policy, PolicyContext, PolicyDecision, ProfileForecast


SUPPORTED_POLICIES = (
    "full_only",
    "exact_offload",
    "static_lossy",
    "uncalibrated_dynamic",
    "utility_dynamic",
    "quality_oracle",
)

_FULL_PROFILES = frozenset({"full_transformers", "vllm_full"})
_EXACT_PROFILES = frozenset({"full_transformers", "vllm_full", "lmcache_exact_offload"})


def _is_exact(profile: str) -> bool:
    return profile in _EXACT_PROFILES or "exact" in profile.lower()


def _forecast(context: PolicyContext, profile: str) -> ProfileForecast:
    return context.forecasts.get(profile, ProfileForecast())


def _cost(context: PolicyContext, profile: str) -> tuple[float, float, float, str]:
    forecast = _forecast(context, profile)
    return (
        forecast.expected_ttft_ms if forecast.expected_ttft_ms is not None else inf,
        forecast.expected_kv_increment_mib if forecast.expected_kv_increment_mib is not None else inf,
        forecast.expected_resident_kv_mib if forecast.expected_resident_kv_mib is not None else inf,
        profile,
    )


def _exact_fallback(context: PolicyContext, configured: Sequence[str] | None = None) -> str:
    allowed = set(configured) if configured is not None else None
    candidates = [
        profile
        for profile in context.candidates
        if _is_exact(profile) and (allowed is None or profile in allowed)
    ]
    if not candidates:
        raise ValueError("no exact profile is available for fallback")
    return min(candidates, key=lambda profile: _cost(context, profile))


class BaselinePolicy(Policy):
    def _choose(self, context: PolicyContext) -> PolicyDecision:
        candidates = sorted(set(context.candidates).intersection(self.profiles))
        if not candidates:
            raise ValueError("no configured candidate profiles")
        if self.name == "full_only":
            full = [profile for profile in candidates if profile in _FULL_PROFILES]
            if not full:
                raise ValueError("full_only requires an available FullKV profile")
            return PolicyDecision(min(full), reason="full_only")
        if self.name == "exact_offload":
            if "lmcache_exact_offload" in candidates:
                return PolicyDecision("lmcache_exact_offload", reason="exact_offload")
            return PolicyDecision(_exact_fallback(context, candidates), reason="exact_offload_fallback")
        if self.name == "static_lossy":
            selected = self.static_profile
            if selected not in candidates or _is_exact(selected):
                raise ValueError("static lossy profile must be an available non-exact candidate")
            return PolicyDecision(selected, reason="static_lossy")
        if self.name == "quality_oracle":
            return self._quality_oracle(context, candidates)
        if self.name == "uncalibrated_dynamic":
            return self._uncalibrated(context, candidates)
        if self.name == "utility_dynamic":
            return self._utility(context, candidates)
        raise ValueError(f"unknown policy: {self.name}")

    def _quality_oracle(self, context: PolicyContext, candidates: list[str]) -> PolicyDecision:
        measurements = context.current_measurements
        if measurements is None:
            raise PermissionError("quality_oracle requires current measurements")
        eligible: list[str] = []
        for profile in candidates:
            row = measurements.get(profile)
            if row is not None and row.measured and row.quality_loss is not None and row.quality_loss <= self.epsilon:
                eligible.append(profile)
        if eligible:
            def measured_ttft(profile: str) -> tuple[float, str]:
                row = measurements[profile]
                value = row.ttft_ms if row.ttft_ms is not None else row.latency_ms
                return (value if value is not None else inf, profile)

            selected = min(eligible, key=measured_ttft)
            return PolicyDecision(selected, reason="quality_oracle")
        selected = _exact_fallback(context, candidates)
        return PolicyDecision(selected, reason="quality_oracle_exact_fallback")

    def _uncalibrated(self, context: PolicyContext, candidates: list[str]) -> PolicyDecision:
        safe = [
            profile
            for profile in candidates
            if not _is_exact(profile)
            and _forecast(context, profile).predicted_loss is not None
            and _forecast(context, profile).predicted_loss <= self.epsilon
        ]
        if not safe:
            return PolicyDecision(_exact_fallback(context, candidates), reason="uncalibrated_exact_fallback")
        return PolicyDecision(min(safe, key=lambda profile: _cost(context, profile)), reason="uncalibrated_dynamic")

    def _utility(self, context: PolicyContext, candidates: list[str]) -> PolicyDecision:
        lossy = [profile for profile in candidates if not _is_exact(profile)]
        budget = context.state.global_budget_mib
        available = context.state.global_resident_kv_mib
        feasible = [
            profile
            for profile in lossy
            if (
                _forecast(context, profile).expected_resident_kv_mib is None
                or available + _forecast(context, profile).expected_resident_kv_mib <= budget
            )
        ]
        if not feasible:
            selected = _exact_fallback(context, candidates)
            self.decision_count += 1
            return PolicyDecision(selected, reason="utility_exact_fallback")
        ttft_values = [
            _forecast(context, profile).expected_ttft_ms
            for profile in feasible
            if _forecast(context, profile).expected_ttft_ms is not None
        ]
        kv_values = [
            _forecast(context, profile).expected_kv_increment_mib
            for profile in feasible
            if _forecast(context, profile).expected_kv_increment_mib is not None
        ]
        ttft_max = max(ttft_values, default=1.0) or 1.0
        kv_max = max(kv_values, default=1.0) or 1.0

        def score(profile: str) -> tuple[float, str]:
            forecast = _forecast(context, profile)
            ttft = (forecast.expected_ttft_ms or 0.0) / ttft_max
            kv = (forecast.expected_kv_increment_mib or 0.0) / kv_max
            loss = forecast.predicted_loss if forecast.predicted_loss is not None else 1.0
            return (ttft + 0.25 * kv + self.utility_lambda * (loss - self.epsilon), profile)

        selected = min(feasible, key=score)
        loss = _forecast(context, selected).predicted_loss
        self.utility_lambda = max(0.0, self.utility_lambda + 0.1 * ((loss or 0.0) - self.epsilon))
        self.decision_count += 1
        return PolicyDecision(selected, reason="utility_dynamic")


def create_policy(
    name: str,
    *,
    profiles: Sequence[str],
    static_profile: str | None = None,
    epsilon: float = 0.2,
) -> Policy:
    if name not in SUPPORTED_POLICIES:
        raise ValueError(f"unknown policy: {name}")
    return BaselinePolicy(
        name,
        profiles,
        static_profile=static_profile,
        epsilon=epsilon,
    )


__all__ = ["BaselinePolicy", "SUPPORTED_POLICIES", "create_policy"]
