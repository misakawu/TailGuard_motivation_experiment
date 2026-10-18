"""Strict replay of measured profile and resource transitions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import json
from math import isfinite
from typing import Any

from .core_types import (
    ProfileMeasurement,
    ReplayEvent,
    ReplayIncompleteError,
    ReplayOutcome,
    ReplayState,
    ResourceTransition,
    SessionState,
    Request,
    measurement_key,
)
from .fixtures import validate_measurements, validate_requests
from .policies import Policy, PolicyContext, PolicyDecision, ProfileForecast


_TRANSITION_FIELDS = (
    "resident_kv_mib_before",
    "resident_kv_mib_after",
    "kv_cumulative_mib",
    "restore_ms",
    "recompute_ms",
    "offload_bytes",
    "preemptions",
    "rejections",
    "failure_type",
    "affected_session_ids",
)


def _row_transition(row: ProfileMeasurement) -> ResourceTransition | None:
    """Normalize explicit row fields and the nested transition representation."""
    explicit = row.resource_transition
    direct_values: dict[str, Any] = {}
    for name in _TRANSITION_FIELDS:
        value = getattr(row, name)
        if value is not None and (name not in {"preemptions", "rejections"} or value != 0):
            direct_values[name] = value
    if row.affected_session_ids is not None:
        direct_values["affected_session_ids"] = row.affected_session_ids
    if explicit is None:
        return ResourceTransition(**direct_values) if direct_values else None
    if direct_values:
        for name, value in direct_values.items():
            if getattr(explicit, name) != value:
                raise ValueError("resource transition has conflicting fields")
    return explicit


def _as_forecast(value: ProfileForecast | Mapping[str, Any] | None) -> ProfileForecast:
    if value is None:
        return ProfileForecast()
    if isinstance(value, ProfileForecast):
        return value
    if isinstance(value, Mapping):
        return ProfileForecast(
            predicted_loss=value.get("predicted_loss"),
            expected_ttft_ms=value.get("expected_ttft_ms"),
            expected_kv_increment_mib=value.get("expected_kv_increment_mib"),
            expected_resident_kv_mib=value.get("expected_resident_kv_mib"),
        )
    raise TypeError("forecasts must contain ProfileForecast values or mappings")


def _copy_state(state: ReplayState) -> ReplayState:
    return ReplayState(
        global_budget_mib=state.global_budget_mib,
        global_resident_kv_mib=state.global_resident_kv_mib,
        sessions=dict(state.sessions),
        event_index=state.event_index,
    )


class MeasuredReplayBackend:
    """Replay only rows collected from an actual backend execution.

    Supplying ``global_budget_mib`` selects the strict API.  Omitting it keeps
    compatibility with the original scaffold and treats absent transitions as
    no-op rows.
    """

    def __init__(
        self,
        measurements: Iterable[ProfileMeasurement],
        *,
        global_budget_mib: float | None = None,
    ) -> None:
        rows = list(measurements)
        validate_measurements(rows)
        self._strict = global_budget_mib is not None
        if global_budget_mib is None:
            global_budget_mib = 1e30
        if isinstance(global_budget_mib, bool) or not isinstance(global_budget_mib, (int, float)):
            raise ValueError("global_budget_mib must be finite and non-negative")
        if not isfinite(global_budget_mib) or global_budget_mib < 0:
            raise ValueError("global_budget_mib must be finite and non-negative")
        self.global_budget_mib = float(global_budget_mib)
        self.measurements: dict[tuple[str, int, str, str], ProfileMeasurement] = {}
        for row in rows:
            key = row.measurement_key
            if key in self.measurements:
                raise ValueError(f"duplicate profile measurement: {key}")
            self.measurements[key] = row

    def _ordered_requests(self, requests: Sequence[Request]) -> list[Request]:
        request_list = list(requests)
        if self._strict:
            validate_requests(request_list)
            return request_list
        indexed = list(enumerate(request_list))
        indexed.sort(key=lambda item: (item[1].arrival_index, item[0]))
        return [request for _, request in indexed]

    def _profiles_for_run(self, requests: Sequence[Request], profiles: Sequence[str]) -> list[str]:
        configured = list(profiles)
        if len(configured) not in {1, len(requests)}:
            raise ValueError("profiles must have length 1 or match requests")
        if any(not isinstance(profile, str) or not profile for profile in configured):
            raise ValueError("profiles must contain non-empty names")
        return configured * len(requests) if len(configured) == 1 else configured

    def _lookup(self, request: Request, profile: str, state: ReplayState) -> ProfileMeasurement:
        row = self.measurements.get(measurement_key(request, profile))
        if row is None and not self._strict:
            # Legacy fixtures omitted session_id while the request carried
            # one.  The strict path never falls back across session identity.
            row = self.measurements.get(("", request.turn_index, request.request_id, profile))
            if row is None:
                row = next(
                    (
                        candidate
                        for candidate in self.measurements.values()
                        if candidate.session_id is None
                        and candidate.request_id == request.request_id
                        and candidate.profile == profile
                    ),
                    None,
                )
        if row is None:
            if not self._strict:
                raise KeyError(
                    f"missing profile measurement: request={request.request_id} profile={profile}"
                )
            raise ReplayIncompleteError("profile_measurement_missing", state, request, profile)
        if not row.measured:
            raise ReplayIncompleteError("profile_measurement_unmeasured", state, request, profile)
        return row

    def _transition_for(
        self, row: ProfileMeasurement, state: ReplayState, request: Request, profile: str
    ) -> ResourceTransition:
        try:
            transition = _row_transition(row)
        except ValueError as error:
            raise ReplayIncompleteError("resource_transition_ambiguous", state, request, profile) from error
        if transition is None:
            if self._strict:
                raise ReplayIncompleteError("resource_transition_missing", state, request, profile)
            return ResourceTransition()
        return transition

    def _apply_transition(
        self,
        state: ReplayState,
        request: Request,
        profile: str,
        transition: ResourceTransition,
    ) -> tuple[ReplayState, tuple[ReplayEvent, ...]]:
        session_id = request.session_id or ""
        sessions = dict(state.sessions)
        current = sessions.get(session_id, SessionState(session_id=session_id))
        if (
            transition.resident_kv_mib_before is not None
            and transition.resident_kv_mib_before != current.resident_kv_mib
        ):
            raise ReplayIncompleteError("resident_kv_mib_before_mismatch", state, request, profile)

        update_map = dict(transition.session_updates)
        changed_other_sessions = set(update_map).difference({session_id})
        affected = set(transition.affected_session_ids) if transition.affected_session_ids is not None else None
        if changed_other_sessions and affected is None:
            raise ReplayIncompleteError("affected_session_ids_missing", state, request, profile)
        if affected is not None and not changed_other_sessions.issubset(affected):
            raise ReplayIncompleteError("affected_session_ids_missing", state, request, profile)
        other_sessions = set(sessions).difference({session_id})
        if transition.preemptions and self._strict and not affected:
            raise ReplayIncompleteError("affected_session_ids_missing", state, request, profile)
        if transition.preemptions and other_sessions and affected is None:
            raise ReplayIncompleteError("affected_session_ids_missing", state, request, profile)
        if affected is not None and not affected.issubset(set(sessions) | {session_id}):
            raise ReplayIncompleteError("affected_session_ids_unknown", state, request, profile)

        resident = transition.resident_kv_mib_after if transition.resident_kv_mib_after is not None else current.resident_kv_mib
        cumulative = transition.kv_cumulative_mib if transition.kv_cumulative_mib is not None else current.cumulative_kv_mib
        current_update = update_map.get(session_id, {})
        if (
            transition.resident_kv_mib_after is not None
            and current_update.get("resident_kv_mib") is not None
            and current_update["resident_kv_mib"] != transition.resident_kv_mib_after
        ):
            raise ReplayIncompleteError("resource_transition_ambiguous", state, request, profile)
        if (
            transition.kv_cumulative_mib is not None
            and current_update.get("cumulative_kv_mib") is not None
            and current_update["cumulative_kv_mib"] != transition.kv_cumulative_mib
        ):
            raise ReplayIncompleteError("resource_transition_ambiguous", state, request, profile)
        if current_update.get("resident_kv_mib") is not None:
            resident = current_update["resident_kv_mib"]
        if current_update.get("cumulative_kv_mib") is not None:
            cumulative = current_update["cumulative_kv_mib"]
        active = current_update.get("active", current.active)
        sessions[session_id] = SessionState(session_id, resident, cumulative, active)

        for affected_id in sorted(changed_other_sessions):
            previous = sessions.get(affected_id)
            if previous is None:
                raise ReplayIncompleteError("affected_session_ids_unknown", state, request, profile)
            update = update_map[affected_id]
            affected_resident = update.get("resident_kv_mib", previous.resident_kv_mib)
            affected_cumulative = update.get("cumulative_kv_mib", previous.cumulative_kv_mib)
            if affected_resident is None:
                affected_resident = previous.resident_kv_mib
            if affected_cumulative is None:
                affected_cumulative = previous.cumulative_kv_mib
            sessions[affected_id] = SessionState(
                affected_id,
                affected_resident,
                affected_cumulative,
                update.get("active", previous.active),
            )

        global_resident = sum(item.resident_kv_mib for item in sessions.values())
        if global_resident > state.global_budget_mib and not (
            transition.rejections
            or transition.preemptions
            or (transition.offload_bytes is not None and transition.offload_bytes > 0)
        ):
            raise ReplayIncompleteError("global_budget_exceeded", state, request, profile)

        events: list[ReplayEvent] = [ReplayEvent("request", request.request_id, session_id, profile)]
        if transition.restore_ms is not None:
            events.append(ReplayEvent("restore", request.request_id, session_id, profile, {"ms": transition.restore_ms}))
        if transition.recompute_ms is not None:
            events.append(ReplayEvent("recompute", request.request_id, session_id, profile, {"ms": transition.recompute_ms}))
        if transition.offload_bytes is not None:
            events.append(ReplayEvent("offload", request.request_id, session_id, profile, {"bytes": transition.offload_bytes}))
        if transition.preemptions:
            events.append(ReplayEvent("preempt", request.request_id, session_id, profile, {"count": transition.preemptions, "affected_session_ids": tuple(sorted(affected or {session_id}))}))
        if transition.rejections:
            events.append(ReplayEvent("reject", request.request_id, session_id, profile, {"count": transition.rejections}))
        if transition.failure_type:
            events.append(ReplayEvent("failure", request.request_id, session_id, profile, {"failure_type": transition.failure_type}))

        return ReplayState(state.global_budget_mib, global_resident, sessions, state.event_index + len(events)), tuple(events)

    def _run_selected(self, requests: Sequence[Request], selected: Sequence[str]) -> list[ReplayOutcome]:
        ordered = self._ordered_requests(requests)
        if len(selected) != len(ordered):
            raise ValueError("selected profiles must match requests")
        state = ReplayState(global_budget_mib=self.global_budget_mib)
        outcomes: list[ReplayOutcome] = []
        for request, profile in zip(ordered, selected):
            row = self._lookup(request, profile, state)
            transition = self._transition_for(row, state, request, profile)
            state_after, events = self._apply_transition(state, request, profile, transition)
            outcomes.append(ReplayOutcome(request, profile, row, state, state_after, events))
            state = state_after
        return outcomes

    def run(self, requests: Sequence[Request], profiles: Sequence[str]) -> list[ReplayOutcome]:
        request_list = list(requests)
        if self._strict:
            return self._run_selected(request_list, self._profiles_for_run(request_list, profiles))
        ordered = self._ordered_requests(request_list)
        outcomes = self._run_selected(ordered, self._profiles_for_run(ordered, profiles))
        return [outcome.measurement for outcome in outcomes]  # type: ignore[return-value]

    def run_policy(
        self,
        requests: Sequence[Request],
        policy: Policy,
        *,
        forecasts: Mapping[str, Mapping[str, ProfileForecast | Mapping[str, Any]]] | None = None,
        predicted_losses: Mapping[str, Mapping[str, float]] | None = None,
        checkpoint_store: Any | None = None,
        resume: bool = False,
    ) -> list[ReplayOutcome]:
        if not isinstance(policy, Policy):
            raise TypeError("policy must be a Policy")
        if resume and checkpoint_store is None:
            raise ValueError("resume requires checkpoint_store")
        ordered = self._ordered_requests(requests)
        forecast_map: dict[str, Mapping[str, Any]] = dict(forecasts or {})
        if predicted_losses:
            merged_forecasts = {
                request_id: dict(values) for request_id, values in forecast_map.items()
            }
            for request_id, losses in predicted_losses.items():
                merged_forecasts.setdefault(request_id, {}).update(
                    {profile: {"predicted_loss": loss} for profile, loss in losses.items()}
                )
            forecast_map = merged_forecasts

        # Checkpoint imports are local to keep the basic replay module usable
        # by callers that do not need persistence and avoid an import cycle.
        checkpoint = None
        committed: list[ReplayOutcome] = []
        start_index = 0
        if checkpoint_store is not None:
            from .checkpoint import ReplayCheckpointStore, ReplayFailure, content_hash

            if not isinstance(checkpoint_store, ReplayCheckpointStore):
                raise TypeError("checkpoint_store must be a ReplayCheckpointStore")
            if resume:
                checkpoint = checkpoint_store.load()
                checkpoint_store.validate_resume(
                    checkpoint,
                    ordered,
                    policy,
                    self.measurements,
                )
                if checkpoint.state.global_budget_mib != self.global_budget_mib:
                    raise ValueError("checkpoint mismatch: global_budget_mib")
                policy.restore(checkpoint.policy_snapshot)
                start_index = checkpoint.next_arrival_index
                if start_index < 0 or start_index > len(ordered):
                    raise ValueError("checkpoint mismatch: next_arrival_index")
                committed = list(checkpoint.outcomes)
                state = checkpoint.state
            else:
                checkpoint = checkpoint_store.start(ordered, policy, list(self.measurements.values()))
                checkpoint.state = ReplayState(global_budget_mib=self.global_budget_mib)
                checkpoint_store.save(checkpoint)
                state = checkpoint.state
        else:
            state = ReplayState(global_budget_mib=self.global_budget_mib)

        for index in range(start_index, len(ordered)):
            request = ordered[index]
            policy_before = policy.snapshot()
            candidates = tuple(policy.profiles)
            row_forecasts = {
                profile: _as_forecast(forecast_map.get(request.request_id, {}).get(profile))
                for profile in candidates
            }
            current_measurements = None
            if policy.name == "quality_oracle":
                current_measurements = {
                    profile: row
                    for profile in candidates
                    if (row := self.measurements.get(measurement_key(request, profile))) is not None
                }
            observed_measurements = tuple((current_measurements or {}).values())
            context = PolicyContext(
                request=request,
                state=_copy_state(state),
                candidates=candidates,
                forecasts=row_forecasts,
                current_measurements=current_measurements,
            )
            try:
                decision = policy.choose(context)
                profile = decision.profile if isinstance(decision, PolicyDecision) else str(decision)
                row = self._lookup(request, profile, state)
                transition = self._transition_for(row, state, request, profile)
                state_after, events = self._apply_transition(state, request, profile, transition)
            except ReplayIncompleteError as error:
                if checkpoint_store is not None and checkpoint is not None:
                    # A failed request has not committed a state transition or
                    # policy update.  Restore the pre-decision snapshot so a
                    # repaired row is replayed exactly like a clean run.
                    checkpoint.state = state
                    checkpoint.next_arrival_index = index
                    checkpoint.policy_snapshot = dict(policy_before)
                    checkpoint.last_failure = ReplayFailure(
                        failure_type=error.failure_type,
                        request_id=request.request_id,
                        profile=error.profile,
                        arrival_index=request.arrival_index,
                    )
                    for observed in observed_measurements:
                        checkpoint.consumed_measurements[
                            json.dumps(list(observed.measurement_key), separators=(",", ":"), ensure_ascii=False)
                        ] = content_hash(observed)
                    checkpoint_store.save(checkpoint)
                policy.restore(policy_before)
                raise

            outcome = ReplayOutcome(request, profile, row, state, state_after, events)
            committed.append(outcome)
            state = state_after
            if checkpoint_store is not None and checkpoint is not None:
                checkpoint.state = state
                checkpoint.next_arrival_index = index + 1
                checkpoint.policy_snapshot = dict(policy.snapshot())
                checkpoint.consumed_measurements[
                    json.dumps(list(row.measurement_key), separators=(",", ":"), ensure_ascii=False)
                ] = content_hash(row)
                for observed in observed_measurements:
                    checkpoint.consumed_measurements[
                        json.dumps(list(observed.measurement_key), separators=(",", ":"), ensure_ascii=False)
                    ] = content_hash(observed)
                checkpoint.outcomes = list(committed)
                checkpoint.outcome_hash = content_hash(checkpoint.outcomes)
                checkpoint.last_failure = None
                checkpoint_store.save(checkpoint)

        if checkpoint_store is not None and checkpoint is not None:
            checkpoint.state = state
            checkpoint.next_arrival_index = len(ordered)
            checkpoint.policy_snapshot = dict(policy.snapshot())
            checkpoint.outcomes = list(committed)
            checkpoint.outcome_hash = content_hash(checkpoint.outcomes)
            checkpoint.last_failure = None
            checkpoint_store.save(checkpoint)

        outcomes = committed
        if not self._strict:
            return [outcome.measurement for outcome in outcomes]  # type: ignore[return-value]
        return outcomes


__all__ = ["MeasuredReplayBackend"]
