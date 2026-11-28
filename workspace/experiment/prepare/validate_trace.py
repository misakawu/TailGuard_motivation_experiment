from __future__ import annotations

import hashlib
import json
from typing import Any


def _token_hash(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("ascii")).hexdigest()


def validate_trace_rows(rows: list[dict[str, Any]], *, expected_sessions: int | None = None) -> None:
    if not rows:
        raise ValueError("trace is empty")
    seen_request: set[str] = set()
    seen_sample: set[str] = set()
    seen_session: set[str] = set()
    previous = -1
    for index, row in enumerate(rows):
        request_id = str(row.get("request_id", "")).strip()
        sample_id = str(row.get("sample_id", "")).strip()
        session_id = str(row.get("session_id", "")).strip()
        if not request_id or not sample_id or not session_id:
            raise ValueError(f"trace row {index} needs sample_id, request_id, and session_id")
        if request_id in seen_request or sample_id in seen_sample or session_id in seen_session:
            raise ValueError(f"duplicate trace identity at row {index}")
        seen_request.add(request_id)
        seen_sample.add(sample_id)
        seen_session.add(session_id)
        arrival = row.get("arrival_index")
        if not isinstance(arrival, int) or arrival <= previous:
            raise ValueError("trace arrival_index must be strictly increasing")
        previous = arrival
        prompt = str(row.get("prompt_text", "")).strip()
        ids = row.get("prompt_token_ids")
        if not prompt or not isinstance(ids, list) or not ids:
            raise ValueError(f"trace row {request_id} has empty prompt or token IDs")
        if _token_hash([int(item) for item in ids]) != row.get("prompt_token_ids_sha256"):
            raise ValueError(f"trace prompt token hash mismatch: {request_id}")
    if expected_sessions is not None and len(seen_session) != expected_sessions:
        raise ValueError(f"expected {expected_sessions} sessions, found {len(seen_session)}")
