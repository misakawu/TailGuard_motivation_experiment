from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .environment import capture_environment
from .schema import append_ndjson


PROFILE_CONFIGS = {
    "vllm_full": {"backend": "vllm", "exact": True},
    "lmcache_exact_offload": {"backend": "lmcache", "exact": True},
}
EXACT_OFFLOAD_FIELDS = (
    "active_kv_tokens",
    "block_usage_ratio",
    "offload_bytes",
    "preemptions",
    "recomputations",
    "rejections",
    "failure_type",
)


def build_kv_transfer_config(profile: str) -> dict[str, str] | None:
    if profile == "vllm_full":
        return None
    if profile != "lmcache_exact_offload":
        raise ValueError(f"unknown Track B profile: {profile}")
    return {"kv_connector": "LMCacheConnectorV1", "kv_role": "kv_both"}


def validate_background_trace(rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("background trace is empty")
    seen_ids: set[str] = set()
    previous_arrival = -1
    for index, row in enumerate(rows):
        request_id = str(row.get("request_id", "")).strip()
        session_id = str(row.get("session_id", "")).strip()
        arrival_index = row.get("arrival_index")
        token_ids = row.get("prompt_token_ids")
        token_hash = row.get("prompt_token_ids_sha256")
        if not request_id or not session_id:
            raise ValueError(f"trace row {index} needs request_id and session_id")
        if request_id in seen_ids:
            raise ValueError(f"duplicate trace request_id: {request_id}")
        seen_ids.add(request_id)
        if not isinstance(arrival_index, int) or arrival_index <= previous_arrival:
            raise ValueError("trace arrival_index must be strictly increasing")
        previous_arrival = arrival_index
        if not isinstance(token_ids, list) or not token_ids:
            raise ValueError(f"trace row {request_id} has no prompt token IDs")
        digest = hashlib.sha256(json.dumps(token_ids, separators=(",", ":")).encode("ascii")).hexdigest()
        if digest != token_hash:
            raise ValueError(f"trace prompt token hash mismatch: {request_id}")


def validate_exact_offload_result(row: dict[str, Any]) -> None:
    missing = [field for field in EXACT_OFFLOAD_FIELDS if field not in row]
    if missing:
        raise ValueError(f"exact-offload result missing fields: {', '.join(missing)}")
    for field in EXACT_OFFLOAD_FIELDS[:-1]:
        value = row[field]
        if value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0):
            raise ValueError(f"exact-offload field {field} must be non-negative or null")
    ratio = row["block_usage_ratio"]
    if ratio is not None and ratio > 1:
        raise ValueError("block_usage_ratio must be between 0 and 1")
    unavailable = [
        field for field in ("active_kv_tokens", "offload_bytes", "preemptions", "recomputations", "rejections")
        if row[field] is None
    ]
    if unavailable:
        raise ValueError(f"exact-offload telemetry unavailable: {', '.join(unavailable)}")


def request_latency_ms(metrics: Any) -> float | None:
    if isinstance(metrics, dict):
        arrival = metrics.get("arrival_time")
        finished = metrics.get("finished_time")
    else:
        arrival = getattr(metrics, "arrival_time", None)
        finished = getattr(metrics, "finished_time", None)
    if not isinstance(arrival, (int, float)) or not isinstance(finished, (int, float)):
        return None
    if not math.isfinite(arrival) or not math.isfinite(finished) or finished < arrival:
        return None
    return (finished - arrival) * 1000


def require_fresh_output(path: Path) -> None:
    if path.exists() and path.stat().st_size:
        raise ValueError(f"output already exists and is non-empty: {path}")


def validate_exact_output_match(full_rows: list[dict[str, Any]], exact_rows: list[dict[str, Any]]) -> None:
    def index(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
        indexed = {}
        for row in rows:
            request_id = str(row.get("request_id", "")).strip()
            if not request_id:
                raise ValueError(f"{label} result has no request_id")
            if request_id in indexed:
                raise ValueError(f"duplicate request_id in {label}: {request_id}")
            if row.get("ok") is not True:
                raise ValueError(f"{label} result is not successful: {request_id}")
            if not str(row.get("output_text", "")).strip():
                raise ValueError(f"{label} result has empty output: {request_id}")
            for field in ("prompt_token_ids_sha256", "output_token_ids_sha256"):
                value = row.get(field)
                if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value.lower()):
                    raise ValueError(f"{label} result has invalid or missing {field} hash: {request_id}")
            indexed[request_id] = row
        return indexed

    full = index(full_rows, "FullKV")
    exact = index(exact_rows, "exact-offload")
    if not full or full.keys() != exact.keys():
        raise ValueError("FullKV and exact-offload outputs cover different request IDs")
    for request_id, row in exact.items():
        baseline = full[request_id]
        if baseline.get("backend") != "vllm" or baseline.get("profile") != "vllm_full":
            raise ValueError(f"FullKV reference has incorrect backend or profile: {request_id}")
        if row.get("backend") != "lmcache" or row.get("profile") != "lmcache_exact_offload":
            raise ValueError(f"exact-offload result has incorrect backend or profile: {request_id}")
        if row.get("prompt_token_ids_sha256") != baseline.get("prompt_token_ids_sha256"):
            raise ValueError(f"prompt token IDs differ from FullKV: {request_id}")
        if row.get("output_token_ids_sha256") != baseline.get("output_token_ids_sha256"):
            raise ValueError(f"exact-offload output differs from FullKV: {request_id}")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _vllm_metrics(engine: Any) -> dict[str, Any]:
    metrics = {field: None for field in EXACT_OFFLOAD_FIELDS[:-1]}
    getter = getattr(engine, "get_metrics", None)
    if callable(getter):
        for metric in getter() or []:
            name = getattr(metric, "name", None)
            value = getattr(metric, "value", None)
            if name in metrics:
                metrics[name] = value
    return metrics


def run_trace(
    backend: str, profile: str, manifest: Path, trace: Path, output: Path,
    model_path: Path,
) -> None:
    require_fresh_output(output)
    environment_output = output.with_suffix(".environment.jsonl")
    require_fresh_output(environment_output)
    if backend not in {"vllm", "lmcache"}:
        raise ValueError(f"unsupported backend: {backend}")
    if profile not in PROFILE_CONFIGS or PROFILE_CONFIGS[profile]["backend"] != backend:
        raise ValueError(f"profile {profile} does not belong to backend {backend}")
    background = _read_jsonl(trace)
    validate_background_trace(background)
    targets = _read_jsonl(manifest)
    for row in targets:
        row["request_id"] = str(row.get("sample_id") or row.get("request_id") or "")
        if not row["request_id"]:
            raise ValueError("manifest row lacks sample_id or request_id")
        if "prompt_token_ids" not in row:
            raise ValueError(f"manifest row lacks prompt_token_ids: {row['request_id']}")
    prompts = [*background, *targets]
    prompt_hashes = {}
    for row in prompts:
        if row["request_id"] in prompt_hashes:
            raise ValueError(f"duplicate request_id across trace and manifest: {row['request_id']}")
        digest = hashlib.sha256(json.dumps(row["prompt_token_ids"], separators=(",", ":")).encode("ascii")).hexdigest()
        if digest != row.get("prompt_token_ids_sha256"):
            raise ValueError(f"prompt token hash mismatch: {row['request_id']}")
        prompt_hashes[row["request_id"]] = digest
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise RuntimeError("Track B requires a V1-enabled vLLM installation") from exc
    engine_kwargs: dict[str, Any] = {
        "model": str(model_path),
        "dtype": "half",
        "max_model_len": 32768,
        "trust_remote_code": False,
    }
    transfer = build_kv_transfer_config(profile)
    if transfer is not None:
        engine_kwargs["kv_transfer_config"] = transfer
    llm = LLM(**engine_kwargs)
    append_ndjson(
        output.with_suffix(".environment.jsonl"),
        "environment",
        capture_environment(
            model_path=model_path,
            tokenizer_path=model_path,
            startup_args=["--backend", backend, "--profile", profile],
        ),
    )
    sampling = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=128, seed=42)
    vllm_prompts = [{"prompt_token_ids": row["prompt_token_ids"]} for row in prompts]
    generated = llm.generate(vllm_prompts, sampling, use_tqdm=False)
    engine_metrics = _vllm_metrics(getattr(llm, "llm_engine", llm))
    for source, result in zip(prompts, generated):
        completion = result.outputs[0]
        output_ids = list(completion.token_ids)
        output_hash = hashlib.sha256(json.dumps(output_ids, separators=(",", ":")).encode("ascii")).hexdigest()
        request_metrics = getattr(result, "metrics", None)
        arrival_time = getattr(request_metrics, "arrival_time", None)
        first_token_time = getattr(request_metrics, "first_token_time", None)
        ttft_ms = (first_token_time - arrival_time) * 1000 if arrival_time and first_token_time else None
        row = {
            "schema_version": 1,
            "run_id": output.parent.name,
            "request_id": str(source["request_id"]),
            "session_id": source.get("session_id"),
            "arrival_index": source.get("arrival_index"),
            "backend": backend,
            "profile": profile,
            "ok": bool(output_ids),
            "output_text": completion.text,
            "prompt_token_count": len(source["prompt_token_ids"]),
            "prompt_token_ids_sha256": prompt_hashes[source["request_id"]],
            "output_token_ids_sha256": output_hash,
            "latency_ms": request_latency_ms(request_metrics),
            "ttft_ms": ttft_ms,
            "peak_memory_mib": None,
            "active_kv_tokens": engine_metrics["active_kv_tokens"],
            "block_usage_ratio": engine_metrics["block_usage_ratio"],
            "offload_bytes": engine_metrics["offload_bytes"],
            "preemptions": engine_metrics["preemptions"],
            "recomputations": engine_metrics["recomputations"],
            "rejections": engine_metrics["rejections"],
            "failure_type": None if output_ids else "empty_output",
        }
        if profile == "lmcache_exact_offload":
            validate_exact_offload_result(row)
        append_ndjson(output, "inference_result", row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", required=True, choices=("vllm", "lmcache"))
    parser.add_argument("--profile", required=True, choices=tuple(PROFILE_CONFIGS))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("/models/qwen2.5-7b-instruct"))
    parser.add_argument("--full-reference", type=Path)
    args = parser.parse_args()
    if args.profile == "lmcache_exact_offload" and args.full_reference is None:
        parser.error("--full-reference is required before accepting LMCache exact-offload")
    run_trace(args.backend, args.profile, args.manifest, args.trace, args.output, args.model)
    if args.full_reference is not None:
        validate_exact_output_match(_read_jsonl(args.full_reference), _read_jsonl(args.output))


if __name__ == "__main__":
    main()
