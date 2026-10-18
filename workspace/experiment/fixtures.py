from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from .core_types import ProfileMeasurement, Request, ResourceTransition, measurement_key


def validate_fixture_rows(rows: Iterable[Mapping[str, Any]]) -> None:
    seen: set[str] = set()
    for index, row in enumerate(rows):
        request_id = str(row.get("request_id", "")).strip()
        if not request_id:
            raise ValueError(f"fixture row {index} has empty request_id")
        if request_id in seen:
            raise ValueError(f"duplicate request_id: {request_id}")
        seen.add(request_id)


def validate_requests(requests: Iterable[Request]) -> None:
    """Validate the ordering contract used by strict replay."""
    last_arrival: int | None = None
    last_turn: dict[str, int] = {}
    for request in requests:
        if not isinstance(request, Request):
            raise TypeError("requests must contain Request objects")
        if last_arrival is not None and request.arrival_index <= last_arrival:
            raise ValueError("arrival_index must be strictly increasing")
        last_arrival = request.arrival_index
        session = request.session_id or ""
        previous = last_turn.get(session)
        if previous is not None and request.turn_index <= previous:
            raise ValueError("turn_index must be strictly increasing within a session")
        last_turn[session] = request.turn_index


def validate_measurements(rows: Iterable[ProfileMeasurement]) -> None:
    """Validate measured rows and reject ambiguous four-part keys."""
    seen = set()
    for index, row in enumerate(rows):
        if not isinstance(row, ProfileMeasurement):
            raise TypeError(f"measurement row {index} is not a ProfileMeasurement")
        if not row.measured:
            raise ValueError(f"measurement row {index} must have measured=True")
        key = measurement_key(
            Request(row.request_id, "", session_id=row.session_id, turn_index=row.turn_index),
            row.profile,
        )
        if key in seen:
            raise ValueError(f"duplicate measurement key: {key}")
        seen.add(key)
        if row.resource_transition is not None and not isinstance(row.resource_transition, ResourceTransition):
            raise TypeError(f"measurement row {index} has invalid resource transition")
