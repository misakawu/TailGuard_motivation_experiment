from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .ppl import aggregate_ppl


def load_run_records(directory: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                value = json.loads(line)
                if isinstance(value, dict) and value.get("record_kind") in {None, "inference_result", "ppl_result"}:
                    rows.append(value)
    return rows


def pair_profile_rows(rows: list[dict[str, Any]], baseline_profile: str = "full_transformers") -> list[dict[str, Any]]:
    results = [row for row in rows if row.get("record_kind") in {None, "inference_result"} and row.get("profile")]
    by_key: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for row in results:
        key = (str(row.get("sample_id")), str(row.get("prompt_token_ids_sha256")), int(row.get("repeat", 0)))
        by_key.setdefault(key, []).append(row)
    paired = []
    for key, group in by_key.items():
        baselines = [row for row in group if row.get("profile") == baseline_profile]
        if len(baselines) != 1:
            raise ValueError(f"missing or duplicate baseline pairing for {key}")
        if len(group) < 2:
            raise ValueError(f"missing paired profile for {key}")
        baseline = baselines[0]
        for row in group:
            if row is baseline:
                continue
            if row.get("profile") is None:
                continue
            if row.get("failure_type") is not None or baseline.get("failure_type") is not None:
                delta = None
            elif row.get("nll_sum") is not None and baseline.get("nll_sum") is not None:
                delta = float(row["nll_sum"]) - float(baseline["nll_sum"])
            else:
                delta = None
            paired.append({**row, "baseline_profile": baseline_profile, "baseline": baseline, "delta_nll": delta})
    return paired


def validate_formal_rows(
    rows: list[dict[str, Any]], profiles: set[str], sample_count: int = 250, repeats: int = 2
) -> None:
    """Validate the inference portion of a formal profile matrix."""
    inference = [row for row in rows if row.get("record_kind") in {None, "inference_result"} and row.get("profile")]
    present = {str(row["profile"]) for row in inference}
    missing = set(profiles) - present
    if missing:
        raise ValueError(f"formal matrix missing profiles: {sorted(missing)}")
    by_profile: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    for profile in profiles:
        current = [row for row in inference if row.get("profile") == profile]
        keys = [(str(row.get("sample_id")), int(row.get("repeat", 0))) for row in current]
        if len(current) != sample_count * repeats or len(set(keys)) != len(keys):
            raise ValueError(f"profile {profile} must have {sample_count} samples x {repeats} repeats")
        samples = {sample for sample, _ in keys}
        if len(samples) != sample_count:
            raise ValueError(f"profile {profile} has {len(samples)} unique samples")
        if {repeat for _, repeat in keys} != set(range(repeats)):
            raise ValueError(f"profile {profile} must contain repeats 0..{repeats - 1}")
        by_profile[str(profile)] = {key: row for key, row in zip(keys, current)}
    all_keys = set(next(iter(by_profile.values())))
    if any(set(mapping) != all_keys for mapping in by_profile.values()):
        raise ValueError("profiles do not contain the same sample/repeat keys")
    for key in all_keys:
        hashes = {str(by_profile[profile][key].get("prompt_token_ids_sha256", "")) for profile in profiles}
        if len(hashes) != 1 or "" in hashes:
            raise ValueError(f"input token hash differs for {key}")
    for profile, mapping in by_profile.items():
        for key, row in mapping.items():
            failed = row.get("failure_type") or row.get("ok") is False
            if not failed and (not str(row.get("output_text", "")).strip() or not row.get("output_token_ids_sha256")):
                raise ValueError(f"successful row has missing output for profile={profile} key={key}")


def _f1(pred: str, ref: str) -> float:
    p, r = pred.lower().split(), ref.lower().split()
    if not p or not r:
        return 1.0 if p == r else 0.0
    overlap = sum(min(p.count(token), r.count(token)) for token in set(p))
    if not overlap:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(r)
    return 2 * precision * recall / (precision + recall)


def summarize_quality(rows: list[dict[str, Any]]) -> dict[str, Any]:
    inference_rows = [row for row in rows if row.get("record_kind") in {None, "inference_result"}]
    profiles = sorted({str(row.get("profile")) for row in inference_rows if row.get("profile")})
    summary: dict[str, Any] = {"profiles": {}}
    for profile in profiles:
        current = [row for row in inference_rows if row.get("profile") == profile]
        failures = [row for row in current if row.get("failure_type") or row.get("ok") is False]
        usable = [row for row in current if row not in failures]
        ppl = aggregate_ppl([row for row in rows if row.get("profile") == profile and (row.get("record_kind") == "ppl_result" or "nll_sum" in row)])
        deltas = [item["delta_nll"] for item in pair_profile_rows(rows) if item.get("profile") == profile and item.get("delta_nll") is not None] if profile != "full_transformers" else []
        correct = [str(row.get("output_text", "")).strip().lower() == str(row.get("reference_answer", "")).strip().lower() for row in usable if row.get("reference_answer")]
        summary["profiles"][profile] = {
            "sample_count": len(current), "failure_rate": len(failures) / len(current) if current else None,
            "exact_match": sum(correct) / len(correct) if correct else None,
            "token_f1": sum(_f1(str(row.get("output_text", "")), str(row.get("reference_answer", ""))) for row in usable if row.get("reference_answer")) / len(correct) if correct else None,
            "ppl": ppl["ppl"], "ppl_delta_nll": sum(deltas) / len(deltas) if deltas else None,
        }
    return summary


def _stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "q95": None, "q99": None, "cvar95": None, "max": None}
    ordered = sorted(values)
    def quantile(q: float) -> float:
        return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))]
    cutoff = quantile(.95)
    tail = [value for value in ordered if value >= cutoff]
    return {"mean": sum(values) / len(values), "q95": quantile(.95), "q99": quantile(.99), "cvar95": sum(tail) / len(tail), "max": max(values)}


def summarize_pressure(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [row for row in rows if row.get("record_kind") in {None, "inference_result"}]
    result: dict[str, Any] = {"profiles": {}}
    for profile in sorted({str(row.get("profile")) for row in rows if row.get("profile")}):
        current = [row for row in rows if row.get("profile") == profile]
        memory = [float(row.get("peak_memory_mib", row.get("memory_peak"))) for row in current
                  if isinstance(row.get("peak_memory_mib", row.get("memory_peak")), (int, float))]
        latency = [float(row["latency_ms"]) for row in current if isinstance(row.get("latency_ms"), (int, float))]
        violations = [row for row in current if row.get("failure_type") or row.get("ok") is False]
        result["profiles"][profile] = {
            "memory_peak": _stats(memory), "peak_memory_mib": _stats(memory),
            "latency_ms": _stats(latency), "violation_rate": len(violations) / len(current) if current else None,
            "telemetry_unavailable": sum(1 for row in current if not isinstance(row.get("peak_memory_mib", row.get("memory_peak")), (int, float))
                                          or not isinstance(row.get("latency_ms"), (int, float))),
        }
    return result
