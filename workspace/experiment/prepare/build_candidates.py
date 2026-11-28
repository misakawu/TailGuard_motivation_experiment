from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from .render_prompt import render_prompt


def _number(value: Any, name: str) -> str:
    if value is None or str(value).strip() == "":
        raise ValueError(f"missing {name}")
    return str(value).strip()


def _history(context: Any) -> list[str]:
    if not context:
        return []
    if isinstance(context, (str, int, float)):
        return [str(context)]
    result: list[str] = []
    for item in context:
        if isinstance(item, dict):
            value = item.get("text") or item.get("utterance") or item.get("Question") or item.get("question")
            if value is None:
                value = json.dumps(item, ensure_ascii=False, sort_keys=True)
            result.append(str(value))
        else:
            result.append(str(item))
    return result


def _labels(history: list[str], default: str = "conversation_history") -> list[str]:
    return [default] if history else ["none"]


def normalize_topiocqa(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        conversation = _number(row.get("Conversation_no"), "Conversation_no")
        turn = _number(row.get("Turn_no"), "Turn_no")
        prompt = str(row.get("Question", "")).strip()
        answer = row.get("Answer")
        if not prompt or answer is None or not str(answer).strip():
            raise ValueError("TopiOCQA row requires Question and Answer")
        history = _history(row.get("Context", []))
        split = str(row.get("source_split", "")).strip()
        prefix = f"topiocqa-{split}" if split else "topiocqa"
        result.append({
            "sample_id": f"{prefix}-{conversation}-{turn}",
            "dataset": "topiocqa",
            "session_id": f"{prefix}-{conversation}",
            "checkpoint_id": f"turn-{turn}",
            "prompt": prompt,
            "reference_answer": str(answer),
            "evidence_turns": [int(turn)],
            "history_dependency_labels": _labels(history),
            "history": history,
            "source_record_id": str(row.get("id") or f"{conversation}-{turn}"),
        })
    return result


def normalize_qrecc(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        conversation = _number(row.get("Conversation_no"), "Conversation_no")
        turn = _number(row.get("Turn_no"), "Turn_no")
        prompt = str(row.get("Rewrite") or row.get("Question") or "").strip()
        answer = row.get("Answer")
        if not prompt or answer is None or not str(answer).strip():
            raise ValueError("QReCC row requires Question/Rewrite and Answer")
        history = _history(row.get("Context", []))
        split = str(row.get("source_split", "")).strip()
        prefix = f"qrecc-{split}" if split else "qrecc"
        result.append({
            "sample_id": f"{prefix}-{conversation}-{turn}",
            "dataset": "qrecc",
            "session_id": f"{prefix}-{conversation}",
            "checkpoint_id": f"turn-{turn}",
            "prompt": prompt,
            "reference_answer": str(answer),
            "evidence_turns": [int(turn)],
            "history_dependency_labels": _labels(history),
            "history": history,
            "source_record_id": str(row.get("id") or f"{conversation}-{turn}"),
        })
    return result


def normalize_longbench(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        dataset_name = str(row.get("dataset", "")).strip()
        source_id = row.get("_id")
        if not dataset_name:
            raise ValueError("LongBench row requires dataset")
        if source_id is None or not str(source_id).strip():
            raise ValueError("LongBench row requires _id")
        answers = row.get("answers")
        if not isinstance(answers, list) or not answers or not str(answers[0]).strip():
            raise ValueError("LongBench row requires a non-empty answers list")
        prompt = str(row.get("input", "")).strip()
        if not prompt:
            raise ValueError("LongBench row requires input")
        key = f"{dataset_name}-{source_id}"
        result.append({
            "sample_id": f"longbench-{key}",
            "dataset": f"longbench-{dataset_name}",
            "session_id": f"longbench-{key}",
            "checkpoint_id": "turn-1",
            "prompt": prompt,
            "reference_answer": str(answers[0]),
            "evidence_turns": [1],
            "history_dependency_labels": ["document_context"],
            "history": [str(row.get("context", ""))] if row.get("context") else [],
            "source_record_id": str(source_id),
        })
    return result


def write_candidate_jsonl(rows: Iterable[dict[str, Any]], output: Path) -> str:
    ordered = sorted(
        rows,
        key=lambda row: (
            str(row["dataset"]), str(row["session_id"]),
            str(row["checkpoint_id"]), str(row["sample_id"]),
        ),
    )
    content = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for row in ordered
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(output)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON in {path} at line {line_number}: {exc}") from exc
    return rows


def _read_json_files(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        value = json.loads(path.read_text(encoding="utf-8"))
        rows.extend(value if isinstance(value, list) else value.get("data", []))
    return rows


def build_candidates(data_root: Path, output: Path, datasets: set[str] | None = None) -> str:
    selected = datasets or {"topiocqa", "qrecc", "longbench"}
    unknown = selected - {"topiocqa", "qrecc", "longbench"}
    if unknown:
        raise ValueError(f"unknown datasets: {sorted(unknown)}")
    data_dir = data_root / "datasets"
    topiocqa_rows = []
    if "topiocqa" in selected:
        for path in sorted((data_dir / "topiocqa").rglob("*.jsonl")):
            topiocqa_rows.extend({**row, "source_split": path.stem} for row in _read_jsonl(path) if row.get("Question") and str(row.get("Answer", "")).strip())
    qrecc_rows = []
    if "qrecc" in selected:
        for path in sorted((data_dir / "qrecc").glob("*.json")):
            qrecc_rows.extend({**row, "source_split": path.stem} for row in json.loads(path.read_text(encoding="utf-8")) if str(row.get("Rewrite") or row.get("Question") or "").strip() and str(row.get("Answer", "")).strip())
    longbench_rows = [row for path in sorted((data_dir / "longbench").rglob("*.jsonl")) for row in _read_jsonl(path)] if "longbench" in selected else []
    rows = normalize_topiocqa(topiocqa_rows) + normalize_qrecc(qrecc_rows) + normalize_longbench(longbench_rows)
    if not rows:
        raise ValueError("no candidate rows found")
    return write_candidate_jsonl(rows, output)


def _checkpoint_number(value: Any) -> int:
    text = str(value)
    digits = "".join(char for char in text if char.isdigit())
    return int(digits) if digits else -1


def build_track_a_quality_manifest(
    data_root: Path, tokenizer: Any, config: Any, records: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build the frozen small/full quality inputs from normalized candidate rows.

    The caller may provide records for offline preparation tests. Dataset files are
    read only when records are omitted, keeping source provenance explicit.
    """
    if records is None:
        candidate_path = data_root / "candidates.jsonl"
        if not candidate_path.exists():
            raise FileNotFoundError(candidate_path)
        records = _read_jsonl(candidate_path)
    limit = int(getattr(config, "prompt_max_tokens", 16384))
    qa_counts = dict(getattr(config, "qa_counts", {}))
    eligible: list[dict[str, Any]] = []
    for row in records:
        item = dict(row)
        dataset = str(item.get("dataset", "")).lower()
        # QReCC's Rewrite is a selection feature; the frozen question is the
        # original question and any rewrite remains provenance metadata.
        if "qrecc" in dataset and item.get("Question"):
            item["prompt"] = str(item["Question"]).strip()
            if item.get("Rewrite"):
                item["rewritten_question"] = str(item["Rewrite"])
        if "longbench" in dataset:
            item["history"] = [str(item.get("context", ""))] if item.get("context") else []
        rendered = render_prompt(item, tokenizer)
        item.update(rendered)
        if not item["prompt_token_ids"] or item["prompt_token_count"] > limit:
            item["excluded_reason"] = "prompt_too_long" if item["prompt_token_count"] > limit else "empty_prompt"
            continue
        item.setdefault("reference_answers", [item.get("reference_answer", "")])
        aliases = item.get("aliases") or item.get("answer_aliases") or []
        item["reference_answers"] = [str(item.get("reference_answer", "")), *[str(alias) for alias in aliases if str(alias).strip()]]
        item["evidence_mode"] = item.get("evidence_mode", "closed_book" if "qrecc" in dataset else "document")
        item["source_ref"] = item.get("source_record_id", item.get("sample_id"))
        eligible.append(item)
    output: list[dict[str, Any]] = []
    for dataset in ("topiocqa", "qrecc"):
        rows = [row for row in eligible if dataset in str(row.get("dataset", "")).lower()]
        sessions: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            sessions.setdefault(str(row.get("session_id", "")), []).append(row)
        count = qa_counts.get(dataset, 0)
        ranked = sorted(sessions.items(), key=lambda pair: (-max(r["prompt_token_count"] for r in pair[1]), pair[0]))[:count]
        checkpoint_count = 4 if dataset == "topiocqa" else 3
        for session_id, session_rows in ranked:
            output.extend(sorted(session_rows, key=lambda row: _checkpoint_number(row.get("checkpoint_id")))[-checkpoint_count:])
    longbench = [row for row in eligible if "longbench" in str(row.get("dataset", "")).lower()]
    output.extend(sorted(longbench, key=lambda row: str(row.get("input_id", row.get("sample_id", ""))))[: qa_counts.get("longbench", 0) * 2])
    required = qa_counts.get("topiocqa", 0) * 4 + qa_counts.get("qrecc", 0) * 3 + qa_counts.get("longbench", 0) * 2
    if len(output) < required:
        raise ValueError(f"insufficient eligible sessions: expected {required}, got {len(output)}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", default="topiocqa,qrecc,longbench", help="comma-separated dataset names")
    args = parser.parse_args()
    selected = {item.strip().lower() for item in args.datasets.split(",") if item.strip()}
    print(json.dumps({"output": str(args.output), "sha256": build_candidates(args.data_root, args.output, selected)}))


if __name__ == "__main__":
    main()
