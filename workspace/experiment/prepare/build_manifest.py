from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from .render_prompt import render_prompt


REQUIRED_FIELDS = (
    "sample_id",
    "dataset",
    "session_id",
    "checkpoint_id",
    "prompt",
    "reference_answer",
    "evidence_turns",
    "history_dependency_labels",
)


def select_candidates(
    records: list[dict[str, Any]],
    *,
    max_sessions: dict[str, int] | None = None,
    max_checkpoints: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    max_sessions = {"topiocqa": 40, "qrecc": 30, **(max_sessions or {})}
    max_checkpoints = {"topiocqa": 4, "qrecc": 3, **(max_checkpoints or {})}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        dataset = str(row.get("dataset", "")).lower()
        normalized = next((name for name in ("topiocqa", "qrecc", "longbench") if name in dataset), dataset)
        grouped.setdefault(normalized, []).append(row)

    selected = []
    for dataset, dataset_rows in sorted(grouped.items()):
        if dataset in {"topiocqa", "qrecc"}:
            sessions: dict[str, list[dict[str, Any]]] = {}
            for row in dataset_rows:
                session_id = str(row.get("session_id", ""))
                sessions.setdefault(session_id, []).append(row)
            ranked_sessions = sorted(
                sessions.items(),
                key=lambda item: (
                    -max((int(row.get("prompt_token_count", 0)) for row in item[1]), default=0),
                    item[0],
                ),
            )[: max_sessions[dataset]]
            for _, checkpoints in ranked_sessions:
                checkpoints.sort(
                    key=lambda row: (
                        int(row.get("prompt_token_count", row.get("token_count", 0))),
                        str(row.get("checkpoint_id", "")),
                        str(row.get("sample_id", "")),
                    )
                )
                selected.extend(checkpoints[: max_checkpoints[dataset]])
        elif dataset == "longbench":
            selected.extend(sorted(dataset_rows, key=lambda row: str(row.get("sample_id", "")))[:30])
        else:
            selected.extend(sorted(dataset_rows, key=lambda row: str(row.get("sample_id", ""))))
    return selected


def build_manifest(
    records: list[dict[str, Any]],
    tokenizer: Any,
    *,
    max_sessions: dict[str, int] | None = None,
    max_checkpoints: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    seen: set[str] = set()
    result = []
    for index, source in enumerate(select_candidates(records, max_sessions=max_sessions, max_checkpoints=max_checkpoints)):
        missing = [field for field in REQUIRED_FIELDS if field not in source]
        if missing:
            raise ValueError(f"record {index} missing required fields: {', '.join(missing)}")
        sample_id = str(source["sample_id"]).strip()
        if not sample_id:
            raise ValueError(f"record {index} has empty sample_id")
        if sample_id in seen:
            raise ValueError(f"duplicate sample_id: {sample_id}")
        seen.add(sample_id)
        for field in ("dataset", "session_id", "checkpoint_id"):
            if not str(source[field]).strip():
                raise ValueError(f"record {index} has empty {field}")
        prompt = str(source["prompt"]).strip()
        if not prompt:
            raise ValueError(f"record {index} has empty prompt")
        answer = source.get("reference_answer")
        if answer is None and source.get("reference_answers"):
            answer = source["reference_answers"][0]
        if not answer or (isinstance(answer, str) and not answer.strip()):
            raise ValueError(f"record {index} has empty reference_answer")
        if not isinstance(source["evidence_turns"], (list, tuple)) or not source["evidence_turns"]:
            raise ValueError(f"record {index} has invalid evidence_turns")
        labels = source["history_dependency_labels"]
        if not isinstance(labels, (list, tuple)) or not labels:
            raise ValueError(f"record {index} has invalid history_dependency_labels")
        rendered = render_prompt(source, tokenizer)
        token_ids = rendered["prompt_token_ids"]
        if not token_ids:
            raise ValueError(f"record {index} produced no prompt tokens")
        result.append(
            {
                **source,
                "sample_id": sample_id,
                "reference_answers": [str(item) for item in (source.get("reference_answers") or [answer]) if str(item).strip()],
                **rendered,
            }
        )
    return result


def write_manifest(rows: list[dict[str, Any]], output: Path) -> str:
    if output.exists() and output.stat().st_size > 0:
        raise ValueError(f"output already exists and is non-empty: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(
        rows,
        key=lambda row: (
            str(row.get("dataset", "")),
            str(row.get("session_id", "")),
            str(row.get("checkpoint_id", "")),
            str(row.get("sample_id", "")),
        ),
    )
    content = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for row in rows
    )
    output.write_text(content, encoding="utf-8")
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("/data/manifest_source.jsonl"))
    parser.add_argument("--tokenizer", type=Path, default=Path("/models/qwen2.5-7b-instruct"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.input.exists():
        raise FileNotFoundError(args.input)
    if not args.tokenizer.exists():
        raise FileNotFoundError(args.tokenizer)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    digest = write_manifest(build_manifest(_read_jsonl(args.input), tokenizer), args.output)
    print(json.dumps({"output": str(args.output), "sha256": digest}))


if __name__ == "__main__":
    main()
