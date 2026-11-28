from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REQUIRED_PROFILES = (
    "full_transformers",
    "quantized_cache_4bit",
    "snapkv_keep_50",
    "snapkv_keep_20",
    "streamingllm_keep_20",
)
STAGES = {"small", "full"}
SMALL_TOKEN_LIMITS = (131072, 65536, 32768)


def window_offsets(token_count: int, context_tokens: int, target_tokens: int) -> list[tuple[int, int, int]]:
    if min(token_count, context_tokens, target_tokens) <= 0:
        raise ValueError("token and window sizes must be positive")
    if token_count <= context_tokens:
        return []
    result = []
    target_start = context_tokens
    while target_start < token_count:
        target_end = min(token_count, target_start + target_tokens)
        result.append((target_start - context_tokens, target_start, target_end))
        target_start += target_tokens
    return result


@dataclass(frozen=True)
class BatchConfig:
    stage: str = "small"
    seed: int = 42
    profiles: tuple[str, ...] = REQUIRED_PROFILES
    context_tokens: int = 8192
    target_tokens: int = 128
    corpus_token_limit: int | None = 131072
    max_new_tokens: int = 128
    prompt_max_tokens: int = 16384
    bootstrap_draws: int = 10000
    ppl_block_windows: int = 32
    qa_counts: dict[str, int] = field(default_factory=lambda: {"topiocqa": 10, "qrecc": 10, "longbench": 5})
    budgets: dict[str, Any] = field(default_factory=dict)
    timeouts: dict[str, int] = field(default_factory=lambda: {"model_load_s": 1800, "quanto_compile_s": 7200, "request_s": 600, "cooldown_s": 1800})
    device_policy: dict[str, Any] = field(default_factory=lambda: {"nvpmodel": "30W", "temperature_start_max_c": 55, "temperature_invalid_c": 80})
    monitor_mode: str = "boundary"
    attention_backend: str = "sdpa"
    deadline_utc: str = ""
    source_fingerprint: str = ""

    def __post_init__(self) -> None:
        if self.stage not in STAGES:
            raise ValueError("stage must be small or full")
        if tuple(self.profiles) != REQUIRED_PROFILES:
            missing = sorted(set(REQUIRED_PROFILES) - set(self.profiles))
            raise ValueError(f"profiles missing required entries: {missing}")
        for name in ("context_tokens", "target_tokens", "max_new_tokens", "prompt_max_tokens", "bootstrap_draws", "ppl_block_windows"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.corpus_token_limit is not None and self.corpus_token_limit <= self.context_tokens:
            raise ValueError("corpus_token_limit must exceed context_tokens")
        if self.stage == "full" and self.corpus_token_limit is not None:
            raise ValueError("full stage requires corpus_token_limit=None")

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _merge_defaults(payload: dict[str, Any]) -> dict[str, Any]:
    values = dict(payload)
    if "profiles" in values:
        values["profiles"] = tuple(values["profiles"])
    return values


def load_batch_config(path: Path) -> BatchConfig:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("batch config must be an object")
    return BatchConfig(**_merge_defaults(payload))


def choose_small_token_limit(profile_p95_s: dict[str, float], remaining_s: float, non_ppl_s: float) -> int:
    if set(profile_p95_s) != set(REQUIRED_PROFILES):
        raise ValueError("profile_p95_s must contain all required profiles")
    if not math.isfinite(remaining_s) or not math.isfinite(non_ppl_s) or remaining_s < 0 or non_ppl_s < 0:
        raise ValueError("budget values must be finite and non-negative")
    if any(not math.isfinite(value) or value < 0 for value in profile_p95_s.values()):
        raise ValueError("profile durations must be finite and non-negative")
    for token_limit in SMALL_TOKEN_LIMITS:
        windows = math.ceil((token_limit - 8192) / 128)
        ppl_s = 2 * windows * sum(profile_p95_s.values())
        estimate_s = 1.5 * (ppl_s + non_ppl_s)
        if estimate_s <= remaining_s:
            return token_limit
    raise RuntimeError("budget_blocked")
