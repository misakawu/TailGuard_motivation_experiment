from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

from .environment import capture_environment
from .ppl import score_reference_ppl
from .schema import append_ndjson, new_execution_id, new_run_id


PROFILE_CONFIGS = {
    "full_transformers": {"kind": "full", "retained_ratio": 1.0},
    "quantized_cache_4bit": {"kind": "quantized", "nbits": 4, "retained_ratio": 1.0},
    "snapkv_keep_50": {
        "kind": "kvpress", "press_class": "SnapKVPress",
        "compression_ratio": 0.5, "retained_ratio": 0.5,
    },
    "snapkv_keep_20": {
        "kind": "kvpress", "press_class": "SnapKVPress",
        "compression_ratio": 0.8, "retained_ratio": 0.2,
    },
    "streamingllm_keep_20": {
        "kind": "kvpress", "press_class": "StreamingLLMPress",
        "compression_ratio": 0.8, "retained_ratio": 0.2,
    },
}


def token_ids_sha256(token_ids: list[int]) -> str:
    packed = json.dumps(token_ids, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(packed).hexdigest()


def validate_smoke_rows(
    rows: list[dict[str, Any]], *, required_profiles: set[str] | None = None
) -> None:
    required_profiles = required_profiles or set(PROFILE_CONFIGS)
    expected_lengths = {2048, 8192}
    seen_profiles = {row.get("profile") for row in rows}
    missing_profiles = required_profiles - seen_profiles
    if missing_profiles:
        raise ValueError(f"smoke missing profiles: {sorted(missing_profiles)}")
    prompt_hashes: dict[str, set[str]] = {}
    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for row in rows:
        request_id = str(row.get("request_id", ""))
        profile = str(row.get("profile", ""))
        token_count = int(row.get("prompt_token_count", 0))
        if token_count not in expected_lengths:
            raise ValueError(f"smoke prompt length must be 2048 or 8192, got {token_count}")
        prompt_hashes.setdefault(request_id, set()).add(str(row.get("prompt_token_ids_sha256", "")))
        groups.setdefault((request_id, profile, token_count), []).append(row)
        if not row.get("ok", True) or not str(row.get("output_text", "")).strip():
            raise ValueError(f"smoke output is empty or failed: request={request_id} profile={profile}")
        if not isinstance(row.get("latency_ms"), (int, float)) or not math.isfinite(row["latency_ms"]):
            raise ValueError(f"smoke latency is missing: request={request_id} profile={profile}")
        if not isinstance(row.get("peak_memory_mib"), (int, float)) or not math.isfinite(row["peak_memory_mib"]):
            raise ValueError(f"smoke peak memory is missing: request={request_id} profile={profile}")
    for request_id, hashes in prompt_hashes.items():
        if len(hashes) != 1 or "" in hashes:
            raise ValueError(f"prompt token IDs differ across profiles: request={request_id}")
    for token_count in expected_lengths:
        request_sets = {
            profile: {
                request_id
                for (request_id, name, length) in groups
                if name == profile and length == token_count
            }
            for profile in required_profiles
        }
        if len({frozenset(request_ids) for request_ids in request_sets.values()}) != 1:
            raise ValueError(f"profiles do not use the same prompt requests at {token_count} tokens")
    for profile in required_profiles:
        for token_count in expected_lengths:
            matching = [group for (request_id, name, length), group in groups.items() if name == profile and length == token_count]
            if not matching or any(
                len(group) < 2
                or len({row.get("repeat") for row in group}) < 2
                or None in {row.get("repeat") for row in group}
                for group in matching
            ):
                raise ValueError(f"smoke needs two repeats for profile={profile} prompt_tokens={token_count}")
            for group in matching:
                output_hashes = {row.get("output_token_ids_sha256") for row in group}
                if len(output_hashes) != 1 or None in output_hashes:
                    raise ValueError(f"profile output is not deterministic: profile={profile} prompt_tokens={token_count}")


def _press_context(model: Any, config: dict[str, Any]):
    try:
        import kvpress
    except ImportError as exc:
        raise RuntimeError("KVPress is required for this profile") from exc
    press_class = getattr(kvpress, config["press_class"], None)
    if press_class is None:
        raise RuntimeError(f"installed KVPress has no {config['press_class']}")
    processor = press_class(compression_ratio=config["compression_ratio"])
    if hasattr(processor, "apply"):
        result = processor.apply(model)
    elif callable(processor):
        result = processor(model)
    else:
        raise RuntimeError(f"{config['press_class']} does not expose an apply hook")
    if hasattr(result, "__enter__"):
        return result
    return contextlib.nullcontext(model)


def _ppl_record(model: Any, tokenizer: Any, source: dict[str, Any], result: dict[str, Any], run_id: str, *, ppl_enabled: bool) -> dict[str, Any]:
    prompt_ids = list(map(int, source.get("prompt_token_ids", [])))
    answer = str(source.get("reference_answer", "")).strip()
    base = {
        "schema_version": 2, "record_kind": "ppl_result", "run_id": run_id,
        "execution_id": result["execution_id"], "sample_id": result["sample_id"],
        "profile": result["profile"], "eval_mode": "reference_continuation",
        "context_token_ids_sha256": token_ids_sha256(prompt_ids),
        "target_token_ids_sha256": token_ids_sha256([]), "nll_sum": None,
        "token_count": 0, "ppl": None, "failure_type": None, "unavailable_reason": None,
    }
    if not ppl_enabled:
        base["unavailable_reason"] = "disabled"
        return base
    if not answer:
        base["unavailable_reason"] = "empty_reference_answer"
        return base
    try:
        target_ids = list(map(int, tokenizer.encode(answer, add_special_tokens=False)))
        if not target_ids:
            base["unavailable_reason"] = "empty_reference_tokens"
            return base
        import torch
        full_ids = torch.tensor([prompt_ids + target_ids], dtype=torch.long, device=model.device)
        scored = score_reference_ppl(model, full_ids, len(prompt_ids))
        base.update(scored)
        return base
    except Exception as exc:
        base["failure_type"] = type(exc).__name__
        base["unavailable_reason"] = str(exc)
        return base


def run_request_with_telemetry(
    model: Any, tokenizer: Any, source: dict[str, Any], *, profile: str,
    run_id: str, repeat: int = 0, input_ids: Any | None = None,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    """Run one deterministic request and return the result/lifecycle association."""
    try:
        import torch
        if input_ids is None:
            input_ids = torch.tensor([source["prompt_token_ids"]], dtype=torch.long, device=model.device)
        started_ns = time.monotonic_ns()
        generated = model.generate(
            input_ids=input_ids, do_sample=False, max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )
        prompt_length = len(source["prompt_token_ids"])
        output_ids = generated[0, prompt_length:].tolist()
        result = {
            "schema_version": 2, "record_kind": "inference_result", "run_id": run_id,
            "execution_id": new_execution_id(), "sample_id": str(source["sample_id"]),
            "backend": "transformers", "profile": profile, "repeat": repeat,
            "ok": bool(output_ids), "output_text": tokenizer.decode(output_ids, skip_special_tokens=True),
            "prompt_token_ids_sha256": token_ids_sha256(list(map(int, source["prompt_token_ids"]))),
            "output_token_ids_sha256": token_ids_sha256(list(map(int, output_ids))),
            "failure_type": None if output_ids else "empty_output",
            "started_monotonic_ns": started_ns, "ended_monotonic_ns": time.monotonic_ns(),
            "reference_answer": source.get("reference_answer"),
        }
        return {"execution_id": result["execution_id"], "result": result, "ppl": None}
    except Exception as exc:
        return {"execution_id": None, "result": None, "ppl": None, "failure_type": type(exc).__name__, "diagnostic": str(exc)}
def run_manifest(
    profile: str, manifest: Path, output: Path, model_path: Path, *,
    ppl: bool = True, monitor_config: Any | None = None,
) -> None:
    if profile not in PROFILE_CONFIGS:
        raise ValueError(f"unknown Track A profile: {profile}")
    try:
        import torch
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise RuntimeError("Track A requires torch and transformers") from exc
    config = PROFILE_CONFIGS[profile]
    if output.exists() and output.stat().st_size:
        raise ValueError(f"output already exists and is non-empty: {output}")
    environment_output = output.with_suffix(".environment.jsonl")
    if environment_output.exists() and environment_output.stat().st_size:
        raise ValueError(f"environment output already exists and is non-empty: {environment_output}")
    run_id = new_run_id()
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16,
        device_map={"": "cuda"} if torch.cuda.is_available() else {"": "cpu"},
        local_files_only=True
    )
    model.eval()
    tokenizer = None
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    append_ndjson(
        output.with_suffix(".environment.jsonl"),
        "environment",
        capture_environment(
            model_path=model_path,
            tokenizer_path=model_path,
            startup_args=["--backend", "transformers", "--profile", profile],
            run_id=run_id,
        ),
    )
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    for source in rows:
        ids = list(map(int, source["prompt_token_ids"]))
        input_hash = token_ids_sha256(ids)
        if input_hash != source["prompt_token_ids_sha256"]:
            raise ValueError(f"prompt token hash mismatch for {source['sample_id']}")
        input_ids = torch.tensor([ids], dtype=torch.long, device=model.device)
        for repeat in range(2):
            execution_id = new_execution_id()
            started_ns = time.monotonic_ns()
            append_ndjson(output, "request_start", {
                "schema_version": 2, "record_kind": "request_start", "run_id": run_id,
                "execution_id": execution_id, "sample_id": str(source["sample_id"]),
                "backend": "transformers", "profile": profile, "repeat": repeat,
                "started_monotonic_ns": started_ns,
            })
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            start = time.perf_counter()
            call_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "do_sample": False,
                "max_new_tokens": 128,
                "pad_token_id": tokenizer.eos_token_id,
            }
            if config["kind"] == "quantized":
                call_kwargs.update(
                    cache_implementation="quantized",
                    cache_config={"backend": "quanto", "nbits": config["nbits"]},
                )
                context = contextlib.nullcontext(model)
            elif config["kind"] == "kvpress":
                context = _press_context(model, config)
            else:
                context = contextlib.nullcontext(model)
            try:
                with context:
                    generated = model.generate(**call_kwargs)
            except Exception as exc:
                failure_ns = time.monotonic_ns()
                failure_type = type(exc).__name__
                append_ndjson(output, "request_failure", {
                    "schema_version": 2, "record_kind": "request_failure", "run_id": run_id,
                    "execution_id": execution_id, "sample_id": str(source["sample_id"]),
                    "failure_type": failure_type, "diagnostic": str(exc),
                })
                append_ndjson(output, "request_end", {
                    "schema_version": 2, "record_kind": "request_end", "run_id": run_id,
                    "execution_id": execution_id, "sample_id": str(source["sample_id"]),
                    "ended_monotonic_ns": failure_ns, "ok": False,
                    "failure_type": failure_type,
                })
                raise
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                peak_memory = torch.cuda.max_memory_allocated() / (1024 * 1024)
            else:
                import resource

                peak_memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            latency_ms = (time.perf_counter() - start) * 1000
            output_ids = generated[0, len(ids):].tolist()
            result = {
                "schema_version": 2, "record_kind": "inference_result",
                "run_id": run_id, "execution_id": execution_id,
                "sample_id": source["sample_id"], "request_id": source["sample_id"],
                "backend": "transformers",
                "profile": profile,
                "ok": bool(output_ids),
                "output_text": tokenizer.decode(output_ids, skip_special_tokens=True),
                "prompt_token_count": len(ids),
                "prompt_token_ids_sha256": input_hash,
                "output_token_ids_sha256": token_ids_sha256(output_ids),
                "latency_ms": latency_ms,
                "peak_memory_mib": peak_memory,
                "failure_type": None if output_ids else "empty_output",
                "repeat": repeat,
                "compression_ratio": config.get("compression_ratio", 0.0),
                "retained_ratio": config["retained_ratio"],
                "profile_config": dict(config),
                "profile_applied": True,
                "started_monotonic_ns": started_ns,
                "ended_monotonic_ns": time.monotonic_ns(),
                "memory_source": "cuda_max_memory_allocated" if torch.cuda.is_available() else "resource_ru_maxrss",
                "reference_answer": source.get("reference_answer"),
                "source_fields": {key: source.get(key) for key in ("source", "evidence", "history") if key in source},
            }
            append_ndjson(output, "inference_result", result)
            append_ndjson(output, "ppl_result", _ppl_record(model, tokenizer, source, result, run_id, ppl_enabled=ppl))
            append_ndjson(output, "request_end", {
                "schema_version": 2, "record_kind": "request_end", "run_id": run_id,
                "execution_id": execution_id, "sample_id": str(source["sample_id"]),
                "ended_monotonic_ns": result["ended_monotonic_ns"], "ok": result["ok"],
                "failure_type": result["failure_type"], "result_record": "inference_result",
            })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("transformers",))
    parser.add_argument("--profile", choices=tuple(PROFILE_CONFIGS))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("/models/qwen2.5-7b-instruct"))
    parser.add_argument("--check-smoke", action="store_true")
    parser.add_argument("--required-profile", action="append", choices=tuple(PROFILE_CONFIGS))
    args = parser.parse_args()
    if args.check_smoke:
        rows = [
            row for line in args.output.read_text(encoding="utf-8").splitlines() if line.strip()
            for row in [json.loads(line)] if row.get("record_kind") in {None, "inference_result"}
        ]
        validate_smoke_rows(rows, required_profiles=set(args.required_profile or PROFILE_CONFIGS))
        print(json.dumps({"smoke": "pass", "rows": len(rows)}))
        return
    if args.backend != "transformers":
        parser.error("--backend transformers is required for profile runs")
    if args.profile is None:
        parser.error("--profile is required unless --check-smoke is used")
    run_manifest(args.profile, args.manifest, args.output, args.model)


if __name__ == "__main__":
    main()
