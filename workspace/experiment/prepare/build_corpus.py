from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class CorpusManifest:
    dataset_id: str
    split: str
    revision: str
    token_file: Path
    token_sha256: str
    token_count: int
    selected_text_file: Path
    source_manifest: Path
    documents: list[dict[str, Any]]
    tokenizer_fingerprint: str
    fingerprint: str


@dataclass(frozen=True)
class CorpusWindow:
    dataset_id: str
    window_id: str
    context_start: int
    target_start: int
    target_end: int
    context_ids: list[int]
    target_ids: list[int]


def _tokenizer_fingerprint(tokenizer: Any) -> str:
    payload = {
        "class": type(tokenizer).__name__,
        "name": getattr(tokenizer, "name_or_path", None),
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
        "vocab_size": getattr(tokenizer, "vocab_size", None),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def freeze_corpus(source_manifest: Path, tokenizer: Any, output_dir: Path, token_limit: int | None) -> CorpusManifest:
    source = json.loads(source_manifest.read_text(encoding="utf-8"))
    revision = str(source.get("revision", "")).strip()
    source_sha = str(source.get("source_sha256", source.get("sha256", ""))).strip()
    if not revision:
        raise ValueError("source manifest revision is required")
    if len(source_sha) != 64:
        raise ValueError("source manifest SHA256 is required")
    documents = source.get("documents")
    if not isinstance(documents, list) or not documents:
        raise ValueError("source manifest documents are required")
    if token_limit is not None and token_limit <= 0:
        raise ValueError("token_limit must be positive")
    eos = getattr(tokenizer, "eos_token_id", None)
    if not isinstance(eos, int) or eos < 0:
        raise ValueError("tokenizer EOS id is required")
    output_dir.mkdir(parents=True, exist_ok=True)
    all_ids: list[int] = []
    selected_docs: list[dict[str, Any]] = []
    stopped = False
    for index, document in enumerate(documents):
        if stopped:
            break
        text = str(document.get("text", ""))
        ids = [int(value) for value in tokenizer.encode(text, add_special_tokens=False)]
        if not ids:
            continue
        prefix = all_ids
        room = None if token_limit is None else token_limit - len(prefix)
        if room is not None and room <= 0:
            break
        selected = ids if room is None else ids[:room]
        start = len(all_ids)
        all_ids.extend(selected)
        selected_docs.append({
            "id": str(document.get("id", index)), "source_index": index,
            "token_start": start, "token_end": len(all_ids), "selected_token_end": len(all_ids),
            "token_ids": selected, "truncated": len(selected) < len(ids),
        })
        if len(selected) < len(ids):
            stopped = True
            break
        if index < len(documents) - 1:
            if token_limit is not None and len(all_ids) >= token_limit:
                break
            all_ids.append(eos)
    if token_limit is not None:
        all_ids = all_ids[:token_limit]
    token_file = output_dir / "token.bin"
    token_file.write_bytes(b"".join(struct.pack("<I", value) for value in all_ids))
    selected_text_file = output_dir / "selected_text.jsonl"
    selected_text_file.write_text("".join(json.dumps({"id": item["id"], "source_index": item["source_index"], "token_start": item["token_start"], "token_end": item["token_end"]}, sort_keys=True) + "\n" for item in selected_docs), encoding="utf-8")
    token_sha = _sha256(token_file)
    tokenizer_fp = _tokenizer_fingerprint(tokenizer)
    identity = {
        "dataset_id": str(source.get("dataset_id", "")), "split": str(source.get("split", "")),
        "revision": revision, "source_sha256": source_sha, "token_sha256": token_sha,
        "token_count": len(all_ids), "tokenizer_fingerprint": tokenizer_fp, "documents": selected_docs,
    }
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    manifest_path = output_dir / "corpus_manifest.json"
    manifest_path.write_text(json.dumps({**identity, "token_file": str(token_file), "selected_text_file": str(selected_text_file), "source_manifest": str(source_manifest), "fingerprint": fingerprint}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return CorpusManifest(str(source.get("dataset_id", "")), str(source.get("split", "")), revision, token_file, token_sha, len(all_ids), selected_text_file, source_manifest, selected_docs, tokenizer_fp, fingerprint)


def _read_tokens(path: Path) -> list[int]:
    raw = path.read_bytes()
    if len(raw) % 4:
        raise ValueError("token file is not uint32 aligned")
    return [item[0] for item in struct.iter_unpack("<I", raw)]


def iter_corpus_windows(corpus: CorpusManifest, context_tokens: int, target_tokens: int) -> Iterator[CorpusWindow]:
    ids = _read_tokens(corpus.token_file)
    if len(ids) != corpus.token_count or context_tokens <= 0 or target_tokens <= 0:
        raise ValueError("invalid corpus window parameters")
    target_start = context_tokens
    number = 0
    while target_start < len(ids):
        target_end = min(len(ids), target_start + target_tokens)
        yield CorpusWindow(corpus.dataset_id, f"{corpus.dataset_id}-{number:06d}", target_start - context_tokens, target_start, target_end, ids[target_start - context_tokens:target_start], ids[target_start:target_end])
        target_start += target_tokens
        number += 1
