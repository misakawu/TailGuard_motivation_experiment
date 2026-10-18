from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType
from typing import Any, Mapping

MeasurementKey = tuple[str, int, str, str]


def _nonnegative(value: float | int | None, name: str) -> None:
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
        raise ValueError(f"{name} must be a finite non-negative number")
    if value is not None and (not isfinite(value) or value < 0):
        raise ValueError(f"{name} must be finite and non-negative")


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze(item) for item in value)
    return value


def _freeze_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("mapping field must be a mapping")
    return _freeze(value)


@dataclass(frozen=True)
class Request:
    request_id: str
    prompt: str
    reference: str | None = None
    session_id: str | None = None
    turn_index: int = 0
    arrival_index: int = 0
    history_turns: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    task: str = ""

    def __post_init__(self) -> None:
        if self.session_id == "":
            raise ValueError("session_id must be non-empty when provided")
        if isinstance(self.turn_index, bool) or not isinstance(self.turn_index, int) or self.turn_index < 0:
            raise ValueError("turn_index must be a non-negative integer")
        if isinstance(self.arrival_index, bool) or not isinstance(self.arrival_index, int) or self.arrival_index < 0:
            raise ValueError("arrival_index must be a non-negative integer")
        object.__setattr__(self, "history_turns", tuple(self.history_turns))
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))

    @property
    def effective_prompt(self) -> str:
        return "\n".join((*self.history_turns, self.prompt))


@dataclass(frozen=True)
class ResourceTransition:
    resident_kv_mib_before: float | None = None
    resident_kv_mib_after: float | None = None
    kv_cumulative_mib: float | None = None
    restore_ms: float | None = None
    recompute_ms: float | None = None
    offload_bytes: float | None = None
    preemptions: int = 0
    rejections: int = 0
    failure_type: str | None = None
    affected_session_ids: tuple[str, ...] | None = None
    session_updates: Mapping[str, Mapping[str, float | None]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("resident_kv_mib_before", "resident_kv_mib_after", "kv_cumulative_mib", "restore_ms", "recompute_ms", "offload_bytes"):
            _nonnegative(getattr(self, name), name)
        for name in ("preemptions", "rejections"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.affected_session_ids is not None:
            object.__setattr__(self, "affected_session_ids", tuple(self.affected_session_ids))
        if not isinstance(self.session_updates, Mapping):
            raise ValueError("session_updates must be a mapping")
        for session_id, update in self.session_updates.items():
            if not isinstance(session_id, str) or not session_id:
                raise ValueError("session_updates keys must be non-empty strings")
            if not isinstance(update, Mapping):
                raise ValueError("session update must be a mapping")
            for name, value in update.items():
                if name in {"resident_kv_mib", "cumulative_kv_mib"}:
                    _nonnegative(value, f"session_updates[{session_id}].{name}")
        object.__setattr__(self, "session_updates", _freeze_mapping(self.session_updates))


@dataclass(frozen=True)
class ProfileMeasurement:
    request_id: str
    profile: str
    measured: bool
    session_id: str | None = None
    turn_index: int = 0
    ok: bool = True
    output_text: str = ""
    quality_loss: float | None = None
    latency_ms: float | None = None
    ttft_ms: float | None = None
    peak_memory_mib: float | None = None
    kv_cache_memory_mib: float | None = None
    kv_incremental_mib: float | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)
    adapter: str | None = None
    backend: str | None = None
    error: str | None = None
    resident_kv_mib_before: float | None = None
    resident_kv_mib_after: float | None = None
    kv_cumulative_mib: float | None = None
    restore_ms: float | None = None
    recompute_ms: float | None = None
    offload_bytes: float | None = None
    preemptions: int = 0
    rejections: int = 0
    failure_type: str | None = None
    affected_session_ids: tuple[str, ...] | None = None
    resource_transition: ResourceTransition | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.measured, bool) or not isinstance(self.ok, bool):
            raise ValueError("measured and ok must be boolean")
        if self.session_id == "":
            raise ValueError("session_id must be non-empty when provided")
        if not isinstance(self.resource_transition, (ResourceTransition, type(None))):
            raise ValueError("resource_transition must be a ResourceTransition or None")
        if isinstance(self.turn_index, bool) or not isinstance(self.turn_index, int) or self.turn_index < 0:
            raise ValueError("turn_index must be a non-negative integer")
        for name in ("quality_loss", "latency_ms", "ttft_ms", "peak_memory_mib", "kv_cache_memory_mib", "kv_incremental_mib", "resident_kv_mib_before", "resident_kv_mib_after", "kv_cumulative_mib", "restore_ms", "recompute_ms", "offload_bytes"):
            _nonnegative(getattr(self, name), name)
        for name in ("preemptions", "rejections"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        object.__setattr__(self, "extra", _freeze_mapping(self.extra))
        if self.affected_session_ids is not None:
            object.__setattr__(self, "affected_session_ids", tuple(self.affected_session_ids))

    @property
    def measurement_key(self) -> MeasurementKey:
        return (self.session_id or "", self.turn_index, self.request_id, self.profile)


@dataclass(frozen=True)
class SessionState:
    session_id: str
    resident_kv_mib: float = 0.0
    cumulative_kv_mib: float = 0.0
    active: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.active, bool):
            raise ValueError("active must be boolean")
        _nonnegative(self.resident_kv_mib, "resident_kv_mib")
        _nonnegative(self.cumulative_kv_mib, "cumulative_kv_mib")


@dataclass(frozen=True)
class ReplayState:
    global_budget_mib: float
    global_resident_kv_mib: float = 0.0
    sessions: Mapping[str, SessionState] = field(default_factory=dict)
    event_index: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.event_index, bool) or not isinstance(self.event_index, int):
            raise ValueError("event_index must be a non-negative integer")
        _nonnegative(self.global_budget_mib, "global_budget_mib")
        _nonnegative(self.global_resident_kv_mib, "global_resident_kv_mib")
        if self.event_index < 0:
            raise ValueError("event_index must be non-negative")
        object.__setattr__(self, "sessions", _freeze_mapping(self.sessions))


@dataclass(frozen=True)
class ReplayEvent:
    event_type: str
    request_id: str | None = None
    session_id: str | None = None
    profile: str | None = None
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "details", _freeze_mapping(self.details))


@dataclass(frozen=True)
class ReplayOutcome:
    request: Request
    profile: str
    measurement: ProfileMeasurement
    state_before: ReplayState
    state_after: ReplayState
    events: tuple[ReplayEvent, ...] = ()


class ReplayIncompleteError(RuntimeError):
    def __init__(self, failure_type: str, state: ReplayState, request: Request | None = None, profile: str | None = None):
        self.failure_type = failure_type
        self.state = state
        self.request = request
        self.profile = profile
        super().__init__(failure_type)


def measurement_key(request: Request, profile: str) -> MeasurementKey:
    return (request.session_id or "", request.turn_index, request.request_id, profile)
