"""Policy protocol and immutable decision context for strict replay."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from ..core_types import ProfileMeasurement, ReplayState, Request


def _number(value: float | int | None, name: str) -> float | int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be finite and non-negative")
    if not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return value


@dataclass(frozen=True)
class ProfileForecast:
    """Information available to a policy before the current request runs."""

    predicted_loss: float | None = None
    expected_ttft_ms: float | None = None
    expected_kv_increment_mib: float | None = None
    expected_resident_kv_mib: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "predicted_loss",
            "expected_ttft_ms",
            "expected_kv_increment_mib",
            "expected_resident_kv_mib",
        ):
            _number(getattr(self, name), name)


@dataclass(frozen=True)
class PolicyDecision:
    profile: str
    reason: str = ""
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.profile, str) or not self.profile:
            raise ValueError("decision profile must be a non-empty string")
        object.__setattr__(self, "details", MappingProxyType(dict(self.details)))


@dataclass(frozen=True)
class PolicyContext:
    """Read-only information supplied to one policy decision."""

    request: Request
    state: ReplayState
    candidates: tuple[str, ...] | Sequence[str]
    forecasts: Mapping[str, ProfileForecast]
    current_measurements: Mapping[str, ProfileMeasurement] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.request, Request):
            raise TypeError("request must be a Request")
        if not isinstance(self.state, ReplayState):
            raise TypeError("state must be a ReplayState")
        candidates = tuple(self.candidates)
        if not candidates or any(not isinstance(item, str) or not item for item in candidates):
            raise ValueError("candidates must contain non-empty profile names")
        if len(set(candidates)) != len(candidates):
            raise ValueError("candidates must not contain duplicates")
        object.__setattr__(self, "candidates", candidates)
        if not isinstance(self.forecasts, Mapping):
            raise TypeError("forecasts must be a mapping")
        normalized: dict[str, ProfileForecast] = {}
        for profile, forecast in self.forecasts.items():
            if not isinstance(profile, str) or not profile:
                raise ValueError("forecast profile names must be non-empty strings")
            if not isinstance(forecast, ProfileForecast):
                raise TypeError("forecasts must contain ProfileForecast values")
            normalized[profile] = forecast
        object.__setattr__(self, "forecasts", MappingProxyType(normalized))
        if self.current_measurements is not None:
            if not isinstance(self.current_measurements, Mapping):
                raise TypeError("current_measurements must be a mapping")
            measurements: dict[str, ProfileMeasurement] = {}
            for profile, measurement in self.current_measurements.items():
                if not isinstance(profile, str) or not profile:
                    raise ValueError("measurement profile names must be non-empty strings")
                if not isinstance(measurement, ProfileMeasurement):
                    raise TypeError("current_measurements must contain ProfileMeasurement values")
                measurements[profile] = measurement
            object.__setattr__(self, "current_measurements", MappingProxyType(measurements))

    @classmethod
    def for_oracle(
        cls,
        *,
        request: Request,
        state: ReplayState,
        candidates: Sequence[str],
        forecasts: Mapping[str, ProfileForecast],
        current_measurements: Mapping[str, ProfileMeasurement],
    ) -> "PolicyContext":
        return cls(
            request=request,
            state=state,
            candidates=candidates,
            forecasts=forecasts,
            current_measurements=current_measurements,
        )


class Policy:
    """Base protocol implemented by the Track C baseline policies."""

    def __init__(
        self,
        name: str,
        profiles: Sequence[str],
        *,
        static_profile: str | None = None,
        epsilon: float = 0.2,
    ) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("policy name must be non-empty")
        configured = tuple(profiles)
        if not configured or any(not isinstance(profile, str) or not profile for profile in configured):
            raise ValueError("profiles must contain non-empty names")
        if len(set(configured)) != len(configured):
            raise ValueError("profiles must not contain duplicates")
        _number(epsilon, "epsilon")
        if epsilon is None:
            raise ValueError("epsilon must be finite and non-negative")
        self.name = name
        self.profiles = configured
        self.static_profile = static_profile
        self.epsilon = float(epsilon)
        self.utility_lambda = 0.0
        self.decision_count = 0

    def choose(
        self,
        context: PolicyContext | Request,
        profiles: Sequence[str] | None = None,
        *,
        predicted_losses: Mapping[str, float] | None = None,
        current_measurements: Mapping[str, ProfileMeasurement] | None = None,
    ) -> PolicyDecision | str:
        """Choose a profile from a new context or the legacy call shape."""
        legacy = isinstance(context, Request)
        if legacy:
            if profiles is None:
                raise TypeError("profiles are required with a Request")
            if current_measurements is not None and self.name != "quality_oracle":
                raise ValueError("only quality_oracle may read current measurements")
            forecast_map: dict[str, ProfileForecast] = {}
            for profile in profiles:
                loss = (predicted_losses or {}).get(profile)
                row = (current_measurements or {}).get(profile)
                forecast_map[profile] = ProfileForecast(
                    predicted_loss=loss,
                    expected_ttft_ms=(row.ttft_ms if row and row.ttft_ms is not None else row.latency_ms if row else None),
                    expected_kv_increment_mib=(row.kv_incremental_mib if row else None),
                    expected_resident_kv_mib=(row.kv_cache_memory_mib if row else None),
                )
            context = PolicyContext(
                request=context,
                state=ReplayState(global_budget_mib=1e30),
                candidates=tuple(profiles),
                forecasts=forecast_map,
                current_measurements=current_measurements,
            )
        elif not isinstance(context, PolicyContext):
            raise TypeError("choose expects a PolicyContext")
        if context.current_measurements is not None and self.name != "quality_oracle":
            raise PermissionError("only quality_oracle may read current measurements")
        decision = self._choose(context)
        if decision.profile not in context.candidates:
            raise ValueError("policy selected a profile outside the candidates")
        return decision.profile if legacy else decision

    def _choose(self, context: PolicyContext) -> PolicyDecision:
        raise NotImplementedError

    def snapshot(self) -> dict[str, object]:
        return {
            "name": self.name,
            "profiles": list(self.profiles),
            "static_profile": self.static_profile,
            "epsilon": self.epsilon,
            "lambda": self.utility_lambda,
            "utility_lambda": self.utility_lambda,
            "decision_count": self.decision_count,
        }

    def restore(self, snapshot: Mapping[str, object]) -> None:
        if not isinstance(snapshot, Mapping):
            raise TypeError("policy snapshot must be a mapping")
        for key, expected in (
            ("name", self.name),
            ("profiles", list(self.profiles)),
            ("static_profile", self.static_profile),
        ):
            if snapshot.get(key) != expected:
                raise ValueError(f"policy snapshot mismatch: {key}")
        if "epsilon" in snapshot and float(snapshot["epsilon"]) != self.epsilon:
            raise ValueError("policy snapshot mismatch: epsilon")
        value = snapshot.get("utility_lambda", snapshot.get("lambda", 0.0))
        count = snapshot.get("decision_count", 0)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
            raise ValueError("invalid utility lambda in policy snapshot")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("invalid decision count in policy snapshot")
        self.utility_lambda = float(value)
        self.decision_count = count


def create_policy(*args: Any, **kwargs: Any) -> Policy:
    from .baselines import create_policy as _create_policy

    return _create_policy(*args, **kwargs)


__all__ = ["PolicyContext", "ProfileForecast", "PolicyDecision", "Policy", "create_policy"]
