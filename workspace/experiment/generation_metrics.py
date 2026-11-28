from __future__ import annotations

import contextlib
import os
import time
from typing import Any, Iterator


def compute_generation_metrics(started_ns: int, first_token_ns: int | None, last_token_ns: int | None, ended_ns: int, output_tokens: int) -> dict[str, float | int | None]:
    if output_tokens < 0 or ended_ns < started_ns:
        raise ValueError("invalid generation timing")
    ttft = (first_token_ns - started_ns) / 1e6 if first_token_ns is not None else None
    end_to_end = (ended_ns - started_ns) / 1e6
    tpot = ((last_token_ns - first_token_ns) / (output_tokens - 1) / 1e6 if output_tokens >= 2 and first_token_ns is not None and last_token_ns is not None else None)
    decode_s = ((last_token_ns - first_token_ns) / 1e9 if output_tokens >= 2 and first_token_ns is not None and last_token_ns is not None else None)
    throughput = ((output_tokens - 1) / decode_s if decode_s and decode_s > 0 else None)
    service_s = (ended_ns - started_ns) / 1e9
    return {"output_tokens": output_tokens, "ttft_ms": ttft, "tpot_ms": tpot, "end_to_end_ms": end_to_end, "service_seconds": service_s, "generation_tokens_per_s": throughput}


def _read_proc_memory(pid: int) -> dict[str, int | None]:
    try:
        values = {}
        for line in open(f"/proc/{pid}/status", encoding="utf-8"):
            if line.startswith("VmRSS:"):
                values["rss_kib"] = int(line.split()[1])
        return values
    except (OSError, ValueError):
        return {"rss_kib": None}


@contextlib.contextmanager
def capture_request_memory(pid: int, execution_id: str, config: Any) -> Iterator[dict[str, Any]]:
    before = _read_proc_memory(pid)
    payload = {"pid": pid, "execution_id": execution_id, "before": before, "boundary_samples": []}
    try:
        yield payload
    finally:
        payload["after"] = _read_proc_memory(pid)
        payload["captured_at_ns"] = time.monotonic_ns()
