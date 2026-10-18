from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


BUCKETS = (
    ("8K-12K", 8192, 12288),
    ("12K-16K", 12288, 16384),
    ("16K-24K", 16384, 24576),
    ("24K+", 24576, 32768),
)


def _normalize_messages(conversation: dict[str, Any]) -> list[dict[str, str]] | None:
    raw = conversation.get("conversations")
    if not isinstance(raw, list):
        return None
    messages = []
    expected = "human"
    for item in raw:
        if not isinstance(item, dict) or item.get("from") != expected:
            return None
        content = str(item.get("value", "")).strip()
        if not content:
            return None
        messages.append({"role": "user" if expected == "human" else "assistant", "content": content})
        expected = "gpt" if expected == "human" else "human"
    if len(messages) < 16 or messages[-1]["role"] != "assistant":
        return None
    return messages


def _bucket(token_count: int) -> str | None:
    for name, minimum, maximum in BUCKETS:
        if minimum <= token_count < maximum:
            return name
    return None


def prepare_sharedgpt_trace(
    conversations: list[dict[str, Any]],
    tokenizer: Any,
    *,
    target_session_ids: set[str] | None = None,
    samples_per_bucket: int = 20,
    required_buckets: tuple[str, ...] = tuple(name for name, _, _ in BUCKETS),
    context_limit: int = 32768,
) -> list[dict[str, Any]]:
    target_session_ids = target_session_ids or set()
    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_ids: set[str] = set()
    for index, conversation in enumerate(conversations):
        messages = _normalize_messages(conversation)
        if messages is None:
            continue
        if any("```" in message["content"] for message in messages):
            continue
        if any(
            len(message["content"]) >= 300
            and len(set(message["content"])) / len(message["content"]) < 0.03
            for message in messages
        ):
            continue
        session_id = str(conversation.get("id") or f"row-{index}")
        if session_id in seen_ids:
            continue
        seen_ids.add(session_id)
        prompt_messages = messages[:-1]
        token_ids = list(tokenizer.apply_chat_template(
            prompt_messages, tokenize=True, add_generation_prompt=True
        ))
        token_count = len(token_ids)
        tier = _bucket(token_count)
        if tier is None or token_count + 128 > context_limit:
            continue
        message_token_counts = [
            len(tokenizer.encode(message["content"], add_special_tokens=False))
            for message in prompt_messages
        ]
        total_message_tokens = sum(message_token_counts)
        if total_message_tokens == 0 or max(message_token_counts) / total_message_tokens > 0.5:
            continue
        prompt_bytes = json.dumps(prompt_messages, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        token_bytes = json.dumps(token_ids, separators=(",", ":")).encode("ascii")
        candidates[tier].append({
            "sample_id": f"sharedgpt_{session_id}",
            "request_id": f"sharedgpt_{session_id}",
            "session_id": session_id,
            "prompt_text": "\n".join(
                f"{message['role']}: {message['content']}" for message in prompt_messages
            ),
            "prompt_token_ids": token_ids,
            "prompt_token_count": token_count,
            "prompt_token_ids_sha256": hashlib.sha256(token_bytes).hexdigest(),
            "content_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
            "length_bucket": tier,
            "user_turn_count": sum(message["role"] == "user" for message in prompt_messages),
        })

    candidate_ids = {row["session_id"] for bucket_rows in candidates.values() for row in bucket_rows}
    missing_targets = target_session_ids - candidate_ids
    if missing_targets:
        raise ValueError(f"target session not eligible: {sorted(missing_targets)}")

    selected = []
    for tier in required_buckets:
        bucket_rows = sorted(candidates.get(tier, []), key=lambda row: row["session_id"])
        targets = [row for row in bucket_rows if row["session_id"] in target_session_ids]
        if len(targets) > samples_per_bucket:
            raise ValueError(f"too many target sessions in bucket {tier}")
        chosen = targets + [
            row for row in bucket_rows if row["session_id"] not in target_session_ids
        ][: samples_per_bucket - len(targets)]
        if len(chosen) != samples_per_bucket:
            raise ValueError(
                f"bucket {tier} needs {samples_per_bucket} valid sessions, found {len(bucket_rows)}"
            )
        selected.extend(chosen)
    selected_ids = {row["session_id"] for row in selected}
    missing_targets = target_session_ids - selected_ids
    if missing_targets:
        raise ValueError(f"target session not selected or not eligible: {sorted(missing_targets)}")
    for arrival_index, row in enumerate(selected):
        row["arrival_index"] = arrival_index
        row["split"] = "quality_case" if row["session_id"] in target_session_ids else "background"
        row["source_dataset"] = "sharedgpt"
    return selected


def write_trace(rows: list[dict[str, Any]], output: Path) -> str:
    output.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for row in rows
    )
    output.write_text(content, encoding="utf-8")
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("/data/sharedgpt.json"))
    parser.add_argument("--tokenizer", type=Path, default=Path("/models/qwen2.5-7b-instruct"))
    parser.add_argument("--target-ids", type=Path)
    parser.add_argument("--samples-per-bucket", type=int, default=20)
    parser.add_argument("--trace-output", type=Path, required=True)
    parser.add_argument("--target-output", type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer

    conversations = json.loads(args.input.read_text(encoding="utf-8"))
    target_ids = (
        set(json.loads(args.target_ids.read_text(encoding="utf-8")))
        if args.target_ids else set()
    )
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    rows = prepare_sharedgpt_trace(
        conversations, tokenizer, target_session_ids=target_ids,
        samples_per_bucket=args.samples_per_bucket,
    )
    background = [row for row in rows if row["split"] == "background"]
    targets = [row for row in rows if row["split"] == "quality_case"]
    print(json.dumps({
        "trace_rows": len(background),
        "target_rows": len(targets),
        "trace_sha256": write_trace(background, args.trace_output),
        "target_sha256": write_trace(targets, args.target_output),
    }))


if __name__ == "__main__":
    main()
