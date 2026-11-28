from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Iterable


class ReferenceTokenProcessor:
    """Accumulate raw-token NLL, then mask logits to the expected next token."""

    def __init__(self, target_ids: list[int], context_tokens: int):
        if context_tokens < 0:
            raise ValueError("context_tokens must be non-negative")
        self.target_ids = [int(item) for item in target_ids]
        self.context_tokens = context_tokens
        self._nll = 0.0
        self._count = 0

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        try:
            import torch
        except ImportError:
            torch = None
        try:
            if torch is None:
                raise AttributeError
            if not torch.isfinite(scores).all().item():
                raise ValueError("non-finite logits")
            length = int(input_ids.shape[-1])
            index = length - self.context_tokens
            if index < 0 or index >= len(self.target_ids):
                raise ValueError("forced target sequence exhausted")
            log_probs = torch.log_softmax(scores.float(), dim=-1)
            target = self.target_ids[index]
            if target < 0 or target >= scores.shape[-1]:
                raise ValueError("target id outside vocabulary")
            self._nll += float((-log_probs[..., target]).sum().item())
            self._count += int(scores.shape[0])
            masked = torch.full_like(scores, float("-inf"))
            masked[..., target] = 0
            return masked
        except AttributeError:
            values = list(scores[0] if scores and isinstance(scores[0], (list, tuple)) else scores)
            if not all(math.isfinite(float(value)) for value in values):
                raise ValueError("non-finite logits")
            length = len(input_ids[0]) if isinstance(input_ids[0], (list, tuple)) else len(input_ids)
            index = length - self.context_tokens
            if index < 0 or index >= len(self.target_ids):
                raise ValueError("forced target sequence exhausted")
            target = self.target_ids[index]
            maximum = max(float(value) for value in values)
            normalizer = maximum + math.log(sum(math.exp(float(value) - maximum) for value in values))
            self._nll += normalizer - float(values[target])
            self._count += 1
            return [[0.0 if idx == target else float("-inf") for idx in range(len(values))]]

    def result(self) -> tuple[float, int]:
        if not math.isfinite(self._nll):
            raise ValueError("non-finite NLL")
        return self._nll, self._count


def score_profile_window(adapter: Any, context_ids: list[int], target_ids: list[int]) -> dict[str, Any]:
    processor = ReferenceTokenProcessor(target_ids, len(context_ids))
    observation = adapter.generate(context_ids, max_new_tokens=len(target_ids), generation_mode="forced", logits_processors=(processor,))
    nll_sum, token_count = processor.result()
    if observation.output_ids != [int(item) for item in target_ids]:
        raise ValueError("forced generation did not reproduce target ids")
    return {"nll_sum": nll_sum, "token_count": token_count, "ppl": compute_ppl(nll_sum, token_count), "output_ids": observation.output_ids}


def _shape(value: Any) -> tuple[int, ...]:
    if hasattr(value, "shape"):
        return tuple(int(item) for item in value.shape)
    result = []
    current = value
    while isinstance(current, (list, tuple)):
        result.append(len(current))
        current = current[0] if current else []
    return tuple(result)


def _at(value: Any, *indices: int) -> float:
    current = value
    for index in indices:
        current = current[index]
    if hasattr(current, "item"):
        current = current.item()
    return float(current)


def compute_token_nll(logits: Any, target_ids: Any, target_mask: Any) -> tuple[float, int]:
    shape = _shape(logits)
    if len(shape) != 3:
        raise ValueError("logits must have shape [batch, sequence, vocabulary]")
    if _shape(target_ids)[:2] != shape[:2] or _shape(target_mask)[:2] != shape[:2]:
        raise ValueError("target ids and mask must match logits batch and sequence")
    # Keep the real model path on-device. The list implementation below is only
    # for small dependency-free tests and would be far too slow for a 152K vocab.
    if hasattr(logits, "is_floating_point") and hasattr(logits, "device"):
        import torch
        if not torch.isfinite(logits).all().item():
            raise ValueError("non-finite logits")
        targets = torch.as_tensor(target_ids, dtype=torch.long, device=logits.device)
        mask = torch.as_tensor(target_mask, dtype=torch.bool, device=logits.device)
        if ((targets < 0) | (targets >= shape[2])).any().item():
            raise ValueError("target id outside vocabulary")
        log_probs = torch.log_softmax(logits, dim=-1)
        selected = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        selected = selected.masked_select(mask)
        nll_sum = float(selected.sum().item())
        count = int(selected.numel())
        if not math.isfinite(nll_sum):
            raise ValueError("non-finite NLL")
        return nll_sum, count
    nll_sum = 0.0
    count = 0
    for batch in range(shape[0]):
        for position in range(shape[1]):
            if not _at(target_mask, batch, position):
                continue
            values = [_at(logits, batch, position, vocab) for vocab in range(shape[2])]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("non-finite logits")
            target = int(_at(target_ids, batch, position))
            if target < 0 or target >= shape[2]:
                raise ValueError("target id outside vocabulary")
            maximum = max(values)
            log_norm = maximum + math.log(sum(math.exp(value - maximum) for value in values))
            nll_sum += log_norm - values[target]
            count += 1
    if not math.isfinite(nll_sum):
        raise ValueError("non-finite NLL")
    return nll_sum, count


def compute_ppl(nll_sum: float, token_count: int) -> float | None:
    if token_count == 0:
        return None
    if token_count < 0 or not math.isfinite(float(nll_sum)):
        raise ValueError("invalid NLL aggregate")
    value = math.exp(float(nll_sum) / token_count)
    if not math.isfinite(value):
        raise ValueError("non-finite PPL")
    return value


def _ids_hash(ids: Any) -> str:
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return hashlib.sha256(json.dumps([int(item) for item in ids], separators=(",", ":")).encode("ascii")).hexdigest()


def score_reference_ppl(
    model: Any,
    input_ids: Any,
    target_start: int,
    *,
    attention_mask: Any | None = None,
) -> dict[str, Any]:
    ids = input_ids.tolist() if hasattr(input_ids, "tolist") else input_ids
    if not ids or not isinstance(ids[0], (list, tuple)):
        ids = [ids]
    sequence_length = len(ids[0])
    if target_start < 0 or target_start > sequence_length:
        raise ValueError("target_start outside input")
    output = model(input_ids, attention_mask=attention_mask) if attention_mask is not None else model(input_ids)
    logits = getattr(output, "logits", output)
    # Causal logits at position i predict input token i+1. Mask only target positions.
    target_ids = [row[1:] for row in ids]
    target_mask = [[1 if position + 1 >= target_start else 0 for position in range(sequence_length - 1)] for _ in ids]
    if hasattr(logits, "shape"):
        logits_for_targets = logits[:, :-1, :]
    else:
        logits_for_targets = [[row for row in batch[:-1]] for batch in logits]
    nll_sum, token_count = compute_token_nll(logits_for_targets, target_ids, target_mask)
    target_ids_flat = [int(item) for item in ids[0][target_start:]]
    context_ids = [int(item) for item in ids[0][:target_start]]
    return {
        "nll_sum": nll_sum,
        "token_count": token_count,
        "ppl": compute_ppl(nll_sum, token_count),
        "target_start": target_start,
        "context_token_ids_sha256": _ids_hash(context_ids),
        "target_token_ids_sha256": _ids_hash(target_ids_flat),
    }


def aggregate_ppl(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    materialized = list(rows)
    valid = [row for row in materialized if row.get("failure_type") is None and row.get("nll_sum") is not None and int(row.get("token_count", 0)) > 0]
    nll_sum = sum(float(row["nll_sum"]) for row in valid)
    token_count = sum(int(row["token_count"]) for row in valid)
    result = {
        "sample_count": len(materialized),
        "usable_sample_count": len(valid),
        "unavailable_count": len(materialized) - len(valid),
        "nll_sum": nll_sum,
        "token_count": token_count,
        "ppl": compute_ppl(nll_sum, token_count),
    }
    baseline = {row.get("sample_id"): row for row in valid if row.get("profile") == "full_transformers"}
    deltas = []
    for row in valid:
        reference = baseline.get(row.get("sample_id"))
        if reference and row is not reference:
            deltas.append({"sample_id": row.get("sample_id"), "profile": row.get("profile"), "delta_nll": float(row["nll_sum"]) - float(reference["nll_sum"])})
    result["paired_differences"] = deltas
    return result
