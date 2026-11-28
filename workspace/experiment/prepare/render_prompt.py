from __future__ import annotations

import hashlib
import json
from typing import Any


def _history_items(value: Any) -> list[dict[str, str]]:
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise ValueError("history must be a list")
    messages: list[dict[str, str]] = []
    for index, item in enumerate(value):
        if isinstance(item, dict):
            content = item.get("content", item.get("text", item.get("utterance")))
            role = item.get("role")
            if content is None:
                raise ValueError(f"history item {index} has no content")
            role = str(role or ("user" if index % 2 == 0 else "assistant"))
        else:
            content = item
            role = "user" if index % 2 == 0 else "assistant"
        content = str(content).strip()
        if not content:
            raise ValueError(f"history item {index} is empty")
        if role not in {"user", "assistant", "system"}:
            raise ValueError(f"history item {index} has invalid role")
        messages.append({"role": role, "content": content})
    return messages


def _encode(tokenizer: Any, text: str) -> list[int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    return [int(item) for item in ids]


def render_prompt(source: dict[str, Any], tokenizer: Any, *, max_tokens: int | None = None) -> dict[str, Any]:
    question = str(source.get("prompt", "")).strip()
    if not question:
        raise ValueError("prompt must be non-empty")
    history = _history_items(source.get("history", []))
    messages = [*history, {"role": "user", "content": question}]
    template = getattr(tokenizer, "chat_template", None)
    if template and hasattr(tokenizer, "apply_chat_template"):
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        ids = [int(item) for item in ids]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_text = str(rendered)
        template_name = str(template)
    else:
        # Keep the fallback deliberately plain and stable for tokenizers without a chat template.
        prompt_text = "\n".join(f"{message['role']}: {message['content']}" for message in messages)
        ids = _encode(tokenizer, prompt_text)
        template_name = "fallback:user-assistant-v1"
    if max_tokens is not None and max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    if max_tokens is not None and len(ids) > max_tokens:
        ids = ids[-max_tokens:]
        prompt_text = prompt_text[-max_tokens:]
    history_text = "\n".join(f"{message['role']}: {message['content']}" for message in history)
    history_ids = _encode(tokenizer, history_text) if history_text else []
    packed = json.dumps(ids, separators=(",", ":")).encode("ascii")
    fingerprint = hashlib.sha256(template_name.encode("utf-8")).hexdigest()
    return {
        "prompt_text": prompt_text,
        "prompt_token_ids": ids,
        "prompt_token_count": len(ids),
        "prompt_token_ids_sha256": hashlib.sha256(packed).hexdigest(),
        "chat_template_fingerprint": fingerprint,
        "history_token_count": len(history_ids),
    }
