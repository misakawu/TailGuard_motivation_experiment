from __future__ import annotations

import re
import unicodedata
from typing import Iterable


def _normalize(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text)).lower()
    value = "".join(" " if unicodedata.category(char).startswith("P") else char for char in value)
    return " ".join(value.split())


def _f1(prediction: str, reference: str) -> float:
    pred, ref = _normalize(prediction).split(), _normalize(reference).split()
    if not pred or not ref:
        return 1.0 if pred == ref and pred else 0.0
    overlap = sum(min(pred.count(token), ref.count(token)) for token in set(pred))
    if not overlap:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def score_answers(prediction: str, references: list[str]) -> dict[str, float]:
    refs = [reference for reference in references if _normalize(reference)]
    if not refs:
        return {"exact_match": 0.0, "token_f1": 0.0}
    normalized = _normalize(prediction)
    return {"exact_match": max(float(normalized == _normalize(reference)) for reference in refs), "token_f1": max(_f1(prediction, reference) for reference in refs)}


def classify_budget(ci_low: float, ci_high: float, threshold: float, direction: str) -> str:
    if direction not in {"upper", "lower"}:
        raise ValueError("direction must be upper or lower")
    if direction == "upper":
        if ci_high <= threshold:
            return "pass"
        if ci_low > threshold:
            return "fail"
    else:
        if ci_low >= threshold:
            return "pass"
        if ci_high < threshold:
            return "fail"
    return "inconclusive"


def aggregate_conversation_scores(rows: Iterable[dict]) -> dict[str, float | None]:
    values = list(rows)
    if not values:
        return {"exact_match": None, "token_f1": None}
    return {key: sum(float(row.get(key, 0.0)) for row in values) / len(values) for key in ("exact_match", "token_f1")}
