"""Atomic, JSON backed checkpoints for strict measured replay.

The checkpoint format deliberately contains the committed outcomes.  A resume
can therefore return the same result as a clean replay without invoking the
policy again for requests that have already been committed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

from .core_types import (
    MeasurementKey,
    ProfileMeasurement,
    ReplayEvent,
    ReplayOutcome,
    ReplayState,
    Request,
    ResourceTransition,
    SessionState,
)


SCHEMA_VERSION = 1


def _jsonable(value: Any) -> Any:
    """Convert domain objects and immutable mappings to JSON values."""
    if isinstance(value, Request):
        return {
            "request_id": value.request_id,
            "prompt": value.prompt,
            "reference": value.reference,
            "session_id": value.session_id,
            "turn_index": value.turn_index,
            "arrival_index": value.arrival_index,
            "history_turns": list(value.history_turns),
            "metadata": _jsonable(value.metadata),
            "task": value.task,
        }
    if isinstance(value, ResourceTransition):
        return {
            "resident_kv_mib_before": value.resident_kv_mib_before,
            "resident_kv_mib_after": value.resident_kv_mib_after,
            "kv_cumulative_mib": value.kv_cumulative_mib,
            "restore_ms": value.restore_ms,
            "recompute_ms": value.recompute_ms,
            "offload_bytes": value.offload_bytes,
            "preemptions": value.preemptions,
            "rejections": value.rejections,
            "failure_type": value.failure_type,
            "affected_session_ids": (
                list(value.affected_session_ids)
                if value.affected_session_ids is not None
                else None
            ),
            "session_updates": _jsonable(value.session_updates),
        }
    if isinstance(value, ProfileMeasurement):
        return {
            "request_id": value.request_id,
            "profile": value.profile,
            "measured": value.measured,
            "session_id": value.session_id,
            "turn_index": value.turn_index,
            "ok": value.ok,
            "output_text": value.output_text,
            "quality_loss": value.quality_loss,
            "latency_ms": value.latency_ms,
            "ttft_ms": value.ttft_ms,
            "peak_memory_mib": value.peak_memory_mib,
            "kv_cache_memory_mib": value.kv_cache_memory_mib,
            "kv_incremental_mib": value.kv_incremental_mib,
            "extra": _jsonable(value.extra),
            "adapter": value.adapter,
            "backend": value.backend,
            "error": value.error,
            "resident_kv_mib_before": value.resident_kv_mib_before,
            "resident_kv_mib_after": value.resident_kv_mib_after,
            "kv_cumulative_mib": value.kv_cumulative_mib,
            "restore_ms": value.restore_ms,
            "recompute_ms": value.recompute_ms,
            "offload_bytes": value.offload_bytes,
            "preemptions": value.preemptions,
            "rejections": value.rejections,
            "failure_type": value.failure_type,
            "affected_session_ids": (
                list(value.affected_session_ids)
                if value.affected_session_ids is not None
                else None
            ),
            "resource_transition": _jsonable(value.resource_transition),
        }
    if isinstance(value, SessionState):
        return {
            "session_id": value.session_id,
            "resident_kv_mib": value.resident_kv_mib,
            "cumulative_kv_mib": value.cumulative_kv_mib,
            "active": value.active,
        }
    if isinstance(value, ReplayState):
        return {
            "global_budget_mib": value.global_budget_mib,
            "global_resident_kv_mib": value.global_resident_kv_mib,
            "sessions": {
                key: _jsonable(item) for key, item in sorted(value.sessions.items())
            },
            "event_index": value.event_index,
        }
    if isinstance(value, ReplayEvent):
        return {
            "event_type": value.event_type,
            "request_id": value.request_id,
            "session_id": value.session_id,
            "profile": value.profile,
            "details": _jsonable(value.details),
        }
    if isinstance(value, ReplayOutcome):
        return {
            "request": _jsonable(value.request),
            "profile": value.profile,
            "measurement": _jsonable(value.measurement),
            "state_before": _jsonable(value.state_before),
            "state_after": _jsonable(value.state_after),
            "events": [_jsonable(event) for event in value.events],
        }
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_jsonable(item) for item in value), key=lambda item: repr(item))
    return value


def _canonical(value: Any) -> str:
    return json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def content_hash(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _request(value: Mapping[str, Any]) -> Request:
    return Request(
        request_id=value["request_id"],
        prompt=value["prompt"],
        reference=value.get("reference"),
        session_id=value.get("session_id"),
        turn_index=value.get("turn_index", 0),
        arrival_index=value.get("arrival_index", 0),
        history_turns=tuple(value.get("history_turns", ())),
        metadata=value.get("metadata", {}),
        task=value.get("task", ""),
    )


def _transition(value: Mapping[str, Any] | None) -> ResourceTransition | None:
    if value is None:
        return None
    return ResourceTransition(
        resident_kv_mib_before=value.get("resident_kv_mib_before"),
        resident_kv_mib_after=value.get("resident_kv_mib_after"),
        kv_cumulative_mib=value.get("kv_cumulative_mib"),
        restore_ms=value.get("restore_ms"),
        recompute_ms=value.get("recompute_ms"),
        offload_bytes=value.get("offload_bytes"),
        preemptions=value.get("preemptions", 0),
        rejections=value.get("rejections", 0),
        failure_type=value.get("failure_type"),
        affected_session_ids=(
            tuple(value["affected_session_ids"])
            if value.get("affected_session_ids") is not None
            else None
        ),
        session_updates=value.get("session_updates", {}),
    )


def _measurement(value: Mapping[str, Any]) -> ProfileMeasurement:
    fields = {
        "request_id", "profile", "measured", "session_id", "turn_index", "ok",
        "output_text", "quality_loss", "latency_ms", "ttft_ms", "peak_memory_mib",
        "kv_cache_memory_mib", "kv_incremental_mib", "extra", "adapter", "backend",
        "error", "resident_kv_mib_before", "resident_kv_mib_after", "kv_cumulative_mib",
        "restore_ms", "recompute_ms", "offload_bytes", "preemptions", "rejections",
        "failure_type", "affected_session_ids", "resource_transition",
    }
    kwargs = {key: value.get(key) for key in fields if key in value}
    kwargs.setdefault("measured", True)
    if kwargs.get("affected_session_ids") is not None:
        kwargs["affected_session_ids"] = tuple(kwargs["affected_session_ids"])
    kwargs["resource_transition"] = _transition(value.get("resource_transition"))
    return ProfileMeasurement(**kwargs)


def _state(value: Mapping[str, Any]) -> ReplayState:
    sessions = {
        key: SessionState(
            session_id=item["session_id"],
            resident_kv_mib=item.get("resident_kv_mib", 0.0),
            cumulative_kv_mib=item.get("cumulative_kv_mib", 0.0),
            active=item.get("active", True),
        )
        for key, item in value.get("sessions", {}).items()
    }
    return ReplayState(
        global_budget_mib=value["global_budget_mib"],
        global_resident_kv_mib=value.get("global_resident_kv_mib", 0.0),
        sessions=sessions,
        event_index=value.get("event_index", 0),
    )


def _event(value: Mapping[str, Any]) -> ReplayEvent:
    return ReplayEvent(
        event_type=value["event_type"],
        request_id=value.get("request_id"),
        session_id=value.get("session_id"),
        profile=value.get("profile"),
        details=value.get("details", {}),
    )


def _outcome(value: Mapping[str, Any]) -> ReplayOutcome:
    return ReplayOutcome(
        request=_request(value["request"]),
        profile=value["profile"],
        measurement=_measurement(value["measurement"]),
        state_before=_state(value["state_before"]),
        state_after=_state(value["state_after"]),
        events=tuple(_event(item) for item in value.get("events", ())),
    )


@dataclass(frozen=True)
class ReplayFailure:
    failure_type: str
    request_id: str | None = None
    profile: str | None = None
    arrival_index: int | None = None


@dataclass
class ReplayCheckpoint:
    schema_version: int
    trace_hash: str
    policy_hash: str
    consumed_measurements: dict[str, str]
    next_arrival_index: int
    state: ReplayState
    policy_snapshot: dict[str, object]
    outcome_hash: str
    last_failure: ReplayFailure | None = None
    outcomes: list[ReplayOutcome] = field(default_factory=list)

    @property
    def consumed_measurement_hashes(self) -> dict[str, str]:
        """Alias used by callers that name the field after its contents."""
        return self.consumed_measurements

    @property
    def committed_outcome_hash(self) -> str:
        return self.outcome_hash

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "trace_hash": self.trace_hash,
            "policy_hash": self.policy_hash,
            "consumed_measurements": dict(sorted(self.consumed_measurements.items())),
            "next_arrival_index": self.next_arrival_index,
            "state": _jsonable(self.state),
            "policy_snapshot": _jsonable(self.policy_snapshot),
            "outcome_hash": self.outcome_hash,
            "committed_outcome_hash": self.outcome_hash,
            "last_failure": (
                {
                    "failure_type": self.last_failure.failure_type,
                    "request_id": self.last_failure.request_id,
                    "profile": self.last_failure.profile,
                    "arrival_index": self.last_failure.arrival_index,
                }
                if self.last_failure is not None
                else None
            ),
            "outcomes": [_jsonable(outcome) for outcome in self.outcomes],
        }

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> "ReplayCheckpoint":
        if value.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported checkpoint schema_version")
        failure = value.get("last_failure")
        return cls(
            schema_version=SCHEMA_VERSION,
            trace_hash=value["trace_hash"],
            policy_hash=value["policy_hash"],
            consumed_measurements=dict(value.get("consumed_measurements", {})),
            next_arrival_index=value["next_arrival_index"],
            state=_state(value["state"]),
            policy_snapshot=dict(value.get("policy_snapshot", {})),
            outcome_hash=value.get("outcome_hash", value.get("committed_outcome_hash", content_hash([]))),
            last_failure=(
                ReplayFailure(
                    failure_type=failure["failure_type"],
                    request_id=failure.get("request_id"),
                    profile=failure.get("profile"),
                    arrival_index=failure.get("arrival_index"),
                )
                if failure is not None
                else None
            ),
            outcomes=[_outcome(item) for item in value.get("outcomes", ())],
        )


def _key_string(key: MeasurementKey) -> str:
    return json.dumps(list(key), separators=(",", ":"), ensure_ascii=False)


def _key_from_string(value: str) -> MeasurementKey:
    parsed = json.loads(value)
    if not isinstance(parsed, list) or len(parsed) != 4:
        raise ValueError("invalid checkpoint measurement key")
    return (str(parsed[0]), int(parsed[1]), str(parsed[2]), str(parsed[3]))


class ReplayCheckpointStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def start(
        self,
        trace: Sequence[Request],
        policy: Any,
        measurements: Sequence[ProfileMeasurement],
    ) -> ReplayCheckpoint:
        del measurements  # only consumed rows belong in the checkpoint
        snapshot = dict(policy.snapshot())
        config = {key: snapshot.get(key) for key in ("name", "profiles", "static_profile", "epsilon")}
        return ReplayCheckpoint(
            schema_version=SCHEMA_VERSION,
            trace_hash=content_hash(list(trace)),
            policy_hash=content_hash(config),
            consumed_measurements={},
            next_arrival_index=0,
            state=ReplayState(global_budget_mib=0.0),
            policy_snapshot=snapshot,
            outcome_hash=content_hash([]),
        )

    def save(self, checkpoint: ReplayCheckpoint) -> None:
        payload = checkpoint.to_json()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent)
        temporary_path = Path(temporary)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                stream.flush()
                os.fsync(stream.fileno())
            temporary_path.replace(self.path)
            try:
                directory_fd = os.open(self.path.parent, os.O_DIRECTORY)
            except OSError:
                directory_fd = None
            if directory_fd is not None:
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    def load(self) -> ReplayCheckpoint:
        with self.path.open("r", encoding="utf-8") as stream:
            value = json.load(stream)
        if not isinstance(value, Mapping):
            raise ValueError("checkpoint payload must be a JSON object")
        return ReplayCheckpoint.from_json(value)

    def validate_resume(
        self,
        checkpoint: ReplayCheckpoint,
        trace: Sequence[Request],
        policy: Any,
        measurements: Mapping[MeasurementKey, ProfileMeasurement],
    ) -> None:
        snapshot = dict(policy.snapshot())
        config = {key: snapshot.get(key) for key in ("name", "profiles", "static_profile", "epsilon")}
        if checkpoint.trace_hash != content_hash(list(trace)):
            raise ValueError("checkpoint mismatch: trace")
        if checkpoint.policy_hash != content_hash(config):
            raise ValueError("checkpoint mismatch: policy")
        for key_string, expected_hash in checkpoint.consumed_measurements.items():
            key = _key_from_string(key_string)
            row = measurements.get(key)
            if row is None or content_hash(row) != expected_hash:
                raise ValueError(f"checkpoint mismatch: consumed measurement {key}")
        if checkpoint.outcome_hash != content_hash(checkpoint.outcomes):
            raise ValueError("checkpoint mismatch: committed outcomes")
        if checkpoint.outcomes:
            if checkpoint.state != checkpoint.outcomes[-1].state_after:
                raise ValueError("checkpoint mismatch: state")
            if checkpoint.next_arrival_index != checkpoint.outcomes[-1].request.arrival_index + 1:
                raise ValueError("checkpoint mismatch: next_arrival_index")
        elif checkpoint.next_arrival_index != 0:
            raise ValueError("checkpoint mismatch: next_arrival_index")


__all__ = [
    "SCHEMA_VERSION",
    "ReplayFailure",
    "ReplayCheckpoint",
    "ReplayCheckpointStore",
    "content_hash",
]
