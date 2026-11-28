from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from .track_a import PROFILE_CONFIGS


@dataclass(frozen=True)
class CacheSnapshot:
    layers: list[dict[str, Any]] = field(default_factory=list)
    cpu_storage_bytes: int | None = None
    cuda_storage_bytes: int | None = None
    complete: bool = True
    missing_components: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class GenerationObservation:
    output_ids: list[int]
    started_ns: int
    first_token_ns: int | None
    last_token_ns: int | None
    ended_ns: int
    stop_reason: str
    cache_prefill: CacheSnapshot
    cache_final: CacheSnapshot
    diagnostics: dict[str, Any] = field(default_factory=dict)


class TransformersProfileAdapter:
    def __init__(self, model: Any, tokenizer: Any, profile: str, config: Any | None = None):
        if profile not in PROFILE_CONFIGS:
            raise ValueError(f"unknown Track A profile: {profile}")
        self.model, self.tokenizer, self.profile, self.config = model, tokenizer, profile, config
        self._hooks: list[Any] = []

    def _reset_request(self) -> None:
        for hook in self._hooks:
            with contextlib.suppress(Exception):
                hook.remove()
        self._hooks.clear()

    @staticmethod
    def _tensor_bytes(value: Any) -> tuple[int, str] | None:
        if not hasattr(value, "numel") or not hasattr(value, "element_size"):
            return None
        try:
            device = str(getattr(value, "device", "cpu"))
            return int(value.numel()) * int(value.element_size()), device
        except (TypeError, ValueError):
            return None

    def snapshot_cache(self, cache: Any) -> CacheSnapshot:
        if cache is None:
            return CacheSnapshot(complete=False, missing_components=["cache"])
        layers: list[dict[str, Any]] = []
        seen: set[tuple[Any, ...]] = set()
        missing: list[str] = []

        def visit(value: Any, layer: int = 0, component: str = "kv") -> None:
            tensor_info = self._tensor_bytes(value)
            if tensor_info is not None:
                size, device = tensor_info
                try:
                    pointer = int(value.data_ptr())
                except Exception:
                    pointer = id(value)
                key = (device, pointer, size)
                if key in seen:
                    return
                seen.add(key)
                record = {"layer": layer, "component": component, "storage_bytes": size, "device": device, "dtype": str(getattr(value, "dtype", "unknown"))}
                if hasattr(value, "shape"):
                    record["shape"] = tuple(int(x) for x in value.shape)
                layers.append(record)
                return
            if isinstance(value, (list, tuple)):
                for index, child in enumerate(value):
                    visit(child, index if layer == 0 else layer, "key" if index % 2 == 0 else "value")
                return
            if isinstance(value, dict):
                for key, child in value.items():
                    visit(child, layer, str(key))
                return
            for name in ("key_cache", "value_cache", "past_key_values", "layers"):
                if hasattr(value, name):
                    visit(getattr(value, name), layer, name)
                    return
            missing.append(component)

        visit(cache)
        cpu = sum(item["storage_bytes"] for item in layers if str(item["device"]).startswith("cpu"))
        cuda = sum(item["storage_bytes"] for item in layers if "cuda" in str(item["device"]))
        return CacheSnapshot(layers, cpu or None, cuda or None, not missing, sorted(set(missing)))

    def generate(self, prompt_ids: list[int], *, max_new_tokens: int, generation_mode: str, logits_processors: Sequence[Any] = (), token_observer: Callable | None = None) -> GenerationObservation:
        if generation_mode not in {"free", "forced"}:
            raise ValueError("generation_mode must be free or forced")
        self._reset_request()
        started = time.monotonic_ns()
        output_ids: list[int] = []
        first = last = None
        stop_reason = "length"
        try:
            import torch
            device = getattr(self.model, "device", None)
            inputs = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            if generation_mode == "free":
                generated = self.model.generate(input_ids=inputs, do_sample=False, max_new_tokens=max_new_tokens, eos_token_id=None, pad_token_id=getattr(self.tokenizer, "eos_token_id", None), logits_processor=list(logits_processors))
                output_ids = [int(item) for item in generated[0].tolist()[len(prompt_ids):]]
            else:
                current = inputs
                past = None
                for _ in range(max_new_tokens):
                    output = self.model(input_ids=current, past_key_values=past, use_cache=True)
                    logits = output.logits[:, -1, :]
                    for processor in logits_processors:
                        logits = processor(current, logits)
                    token = int(torch.argmax(logits, dim=-1).item())
                    output_ids.append(token)
                    now = time.monotonic_ns()
                    first = first or now
                    last = now
                    if token_observer:
                        token_observer(token, now, logits)
                    past = getattr(output, "past_key_values", None)
                    current = torch.tensor([[token]], dtype=torch.long, device=device)
        except ImportError as exc:
            raise RuntimeError("torch is required for native adapter") from exc
        ended = time.monotonic_ns()
        if output_ids and first is None:
            first = last = ended
        return GenerationObservation(output_ids, started, first, last, ended, stop_reason, CacheSnapshot(complete=False, missing_components=["prefill"]), CacheSnapshot(complete=False, missing_components=["final"]), {"profile": self.profile, "generation_mode": generation_mode})
