"""Offline audit and manifest preparation for single-document cross-domain QA."""
from __future__ import annotations

import hashlib
import json
import random
import argparse
import importlib.metadata
import platform
from pathlib import Path
from collections import Counter
from typing import Any, Iterable

from .render_prompt import render_prompt


QUOTAS = ((8000, 12000, 7), (12000, 16000, 7), (16000, 24000, 7), (24000, 32000, 3))


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def audit_history(history: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(history)
    turns = [int(row["turn"]) for row in rows if str(row.get("turn", "")).isdigit()]
    counts = Counter(turns)
    upper = max(turns, default=0)
    return {
        "odd_length": len(rows) % 2 == 1,
        "missing_turns": [turn for turn in range(1, upper + 1) if turn not in counts],
        "duplicate_turns": sorted(turn for turn, count in counts.items() if count > 1),
        "row_count": len(rows),
    }


def diagnose_answer_rows(rows: Iterable[dict[str, Any]]) -> dict[str, int]:
    result = {"answer_match": 0, "history_failure": 0, "unknown": 0}
    for row in rows:
        if row.get("answer_match") is True:
            result["answer_match"] += 1
        elif row.get("history_valid") is False or (row.get("answer_match") is False and row.get("history_valid") is True):
            result["history_failure"] += 1
        else:
            result["unknown"] += 1
    return result


def _band(tokens: int) -> int | None:
    for index, (lower, upper, _) in enumerate(QUOTAS):
        if lower <= tokens < upper:
            return index
    return None


def build_cross_domain_manifest(
    records: Iterable[dict[str, Any]], tokenizer: Any, *, seed: int = 42,
    min_tokens: int = 8000, max_tokens: int = 32000, generation_tokens: int = 128,
) -> list[dict[str, Any]]:
    """Audit, globally deduplicate, and deterministically select LongBench rows."""
    if min_tokens <= 0 or max_tokens <= min_tokens or generation_tokens < 0:
        raise ValueError("invalid token bounds")
    chosen: dict[str, dict[str, Any]] = {}
    for source in records:
        context = str(source.get("context", "")).strip()
        question = str(source.get("input", "")).strip()
        answer = str(source.get("reference_answer", "")).strip()
        dataset = str(source.get("dataset", "")).strip()
        source_id = str(source.get("source_id", source.get("_id", ""))).strip()
        if not context or not question or not answer or not dataset or not source_id:
            continue
        context_hash = _sha(context)
        candidate = {**source, "dataset": dataset, "source_id": source_id,
                     "context": context, "input": question, "reference_answer": answer,
                     "context_sha256": context_hash}
        prior = chosen.get(context_hash)
        identity = (dataset, source_id)
        if prior is None or identity < (str(prior["dataset"]), str(prior["source_id"])):
            chosen[context_hash] = candidate
    eligible: list[dict[str, Any]] = []
    for row in chosen.values():
        rendered = render_prompt({"prompt": row["context"] + "\n\n" + row["input"], "history": []}, tokenizer)
        count = int(rendered["prompt_token_count"])
        if min_tokens <= count < max_tokens and count + generation_tokens <= max_tokens:
            eligible.append({**row, **rendered, "prompt_token_hash": rendered["prompt_token_ids_sha256"],
                             "prompt": row["input"], "workload_role": "cross_domain",
                             "length_band": _band(count)})
    eligible.sort(key=lambda row: (row["context_sha256"], row["dataset"], row["source_id"]))
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for band_index, (_, _, quota) in enumerate(QUOTAS):
        pool = [row for row in eligible if row["length_band"] == band_index]
        rng.shuffle(pool)
        selected.extend(pool[:quota])
    return sorted(selected, key=lambda row: (row["context_sha256"], row["dataset"], row["source_id"]))


def audit_records(records: Iterable[dict[str, Any]], tokenizer: Any, *, seed: int = 42) -> dict[str, Any]:
    rows = list(records)
    accepted = build_cross_domain_manifest(rows, tokenizer, seed=seed)
    reasons = Counter()
    for row in rows:
        if not str(row.get("context", "")).strip():
            reasons["missing_context"] += 1
        elif not str(row.get("input", "")).strip():
            reasons["missing_question"] += 1
        elif not str(row.get("reference_answer", "")).strip():
            reasons["missing_reference_answer"] += 1
    versions = {"python": platform.python_version()}
    for name in ("transformers", "tokenizers"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "unavailable"
    return {"input_count": len(rows), "accepted_count": len(accepted),
            "rejection_reasons": dict(sorted(reasons.items())), "environment": versions,
            "counting_rule": "context.strip() + '\\n\\n' + input.strip(); chat_template(add_generation_prompt=True)",
            "seed": seed, "manifest": accepted}


def write_manifest(rows: Iterable[dict[str, Any]], output) -> str:
    content = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n" for row in rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding="utf-8")
    return _sha(content)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline cross-domain dataset audit")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, default=None)
    parser.add_argument("--input", type=Path, default=None)
    args = parser.parse_args()
    source = args.input or (args.data_root / "candidates.jsonl")
    if not source.exists():
        raise FileNotFoundError(source)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    report = audit_records(_read_jsonl(source), tokenizer)
    report["source"] = {"path": str(source), "sha256": _sha256(source.read_text(encoding="utf-8"))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.manifest_output:
        write_manifest(report["manifest"], args.manifest_output)
    print(json.dumps({"output": str(args.output), "accepted_count": report["accepted_count"]}))


if __name__ == "__main__":
    main()
