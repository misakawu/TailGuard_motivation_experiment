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
from .schema import append_ndjson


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


def run_manifest(profile: str, manifest: Path, output: Path, model_path: Path) -> None:
    if profile not in PROFILE_CONFIGS:
        raise ValueError(f"unknown Track A profile: {profile}")
    try:
        import torch
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise RuntimeError("Track A requires torch and transformers") from exc
    config = PROFILE_CONFIGS[profile]
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16, device_map="auto", local_files_only=True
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
            with context:
                generated = model.generate(**call_kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                peak_memory = torch.cuda.max_memory_allocated() / (1024 * 1024)
            else:
                import resource

                peak_memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            latency_ms = (time.perf_counter() - start) * 1000
            output_ids = generated[0, len(ids):].tolist()
            result = {
                "schema_version": 1,
                "run_id": output.parent.name,
                "request_id": source["sample_id"],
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
            }
            append_ndjson(output, "inference_result", result)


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
        rows = [json.loads(line) for line in args.output.read_text(encoding="utf-8").splitlines() if line.strip()]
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
