from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _hash(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("ascii")).hexdigest()


def build_smoke_manifest(source: Path, output: Path, *, lengths: tuple[int, ...] = (2048, 8192)) -> str:
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("source manifest is empty")
    rows = sorted(rows, key=lambda row: (int(row.get("prompt_token_count", 0)), str(row.get("sample_id", ""))))
    selected: list[dict[str, Any]] = []
    for length in lengths:
        source_row = max(rows, key=lambda row: int(row.get("prompt_token_count", 0)))
        original = [int(item) for item in source_row["prompt_token_ids"]]
        if not original:
            raise ValueError("source row has no token IDs")
        if len(original) >= length:
            ids = original[:length]
            strategy = "left_source_truncated_to_exact_length"
        else:
            ids = (original * ((length + len(original) - 1) // len(original)))[:length]
            strategy = "cyclic_source_extension_to_exact_length"
        row = {
            **source_row,
            "sample_id": f"track-a-smoke-{length}",
            "session_id": f"track-a-smoke-{length}",
            "checkpoint_id": "smoke",
            "prompt_token_ids": ids,
            "prompt_token_count": length,
            "prompt_token_ids_sha256": _hash(ids),
            "smoke_source_sample_id": source_row.get("sample_id"),
            "smoke_target_token_count": length,
            "smoke_truncation_strategy": strategy,
        }
        selected.append(row)
    content = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n" for row in selected)
    if output.exists() and output.stat().st_size:
        raise ValueError(f"output already exists and is non-empty: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding="utf-8")
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps({"output": str(args.output), "sha256": build_smoke_manifest(args.source, args.output)}))


if __name__ == "__main__":
    main()
