from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .validate_trace import validate_trace_rows
from ..freeze_track_a import canonical_json, write_frozen


BUCKETS = (
    ("8K-12K", 8192, 12288),
    ("12K-16K", 12288, 16384),
    ("16K-24K", 16384, 24576),
    ("24K+", 24576, 32768),
)


def _normalize_messages(conversation: dict[str, Any]) -> list[dict[str, str]] | None:
    raw = conversation.get("conversations")
    if raw is None and isinstance(conversation.get('conversation'), list):
        raw = []
        pairs = conversation['conversation']
        for i, pair in enumerate(pairs):
            if not isinstance(pair, dict) or 'human' not in pair:
                return None
            raw.append({'from': 'human', 'value': pair['human']})
            if 'assistant' in pair:
                raw.append({'from': 'gpt', 'value': pair['assistant']})
            elif i != len(pairs) - 1:
                return None
    if not isinstance(raw, list):
        return None
    messages = []
    expected = "human"
    for item in raw:
        if not isinstance(item, dict) or item.get("from") != expected:
            return None
        value = item.get("value")
        if not isinstance(value, str) or not value.strip() or "\ufffd" in value or "\x00" in value:
            return None
        try:
            value.encode('utf-8', errors='strict')
        except UnicodeError:
            return None
        messages.append({"role": "user" if expected == "human" else "assistant", "content": value.strip()})
        expected = "gpt" if expected == "human" else "human"
    if sum(m['role'] == 'user' for m in messages) < 8:
        return None
    return messages


def _junk(messages):
    for message in messages:
        content = message['content']
        if '```' in content:
            return True
        words = content.split()
        if len(words) >= 100 and Counter(words).most_common(1)[0][1] / len(words) > .2:
            return True
        if len(content) > 300 and Counter(content).most_common(1)[0][1] / len(content) > .4:
            return True
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        if len(lines) >= 8 and Counter(lines).most_common(1)[0][1] / len(lines) > .5:
            return True
    return False


FILTERS = {'version': 'sharedgpt-pressure-v1', 'minimum_user_turns': 8,
           'prompt_range': [8192, 32768], 'generation_reserve': 128,
           'context_limit': 32768, 'maximum_message_fraction': .5,
           'code_filter': 'reject fenced code',
           'junk_filter': 'reject dominant word >20% (>=100 words), dominant character >40% (>300 chars), '
                          'or repeated line >50% (>=8 lines)',
           'replay_unit': 'one session, one request, through final user; remove final assistant',
           'rendering': 'tokenizer chat template, add_generation_prompt=True'}


def collect_sharedgpt_candidates(conversations, tokenizer, *, context_limit=32768):
    ids = [str(c.get('id') or c.get('conversation_id') or '') for c in conversations if isinstance(c, dict)]
    segment_counts = Counter(ids)
    identities = Counter(json.dumps(c, sort_keys=True, ensure_ascii=True) for c in conversations if isinstance(c, dict))
    rejected = Counter()
    rows = []
    for conversation in conversations:
        if not isinstance(conversation, dict):
            rejected['invalid_record'] += 1
            continue
        session_id = str(conversation.get('id') or conversation.get('conversation_id') or '')
        if identities[json.dumps(conversation, sort_keys=True, ensure_ascii=True)] > 1:
            rejected['duplicate_session_id'] += 1
            continue
        messages = _normalize_messages(conversation)
        if messages is None:
            rejected['roles_empty_encoding_or_user_turns'] += 1
            continue
        if _junk(messages):
            rejected['code_or_repetitive_dump'] += 1
            continue
        prompt_messages = messages[:-1] if messages[-1]['role'] == 'assistant' else messages
        content_bytes = json.dumps(prompt_messages, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        content_hash = hashlib.sha256(content_bytes).hexdigest()
        session_id = session_id or 'content-' + content_hash
        token_ids = [int(i) for i in tokenizer.apply_chat_template(prompt_messages, tokenize=True, add_generation_prompt=True)]
        tier = _bucket(len(token_ids))
        if tier is None or len(token_ids) + 128 > context_limit:
            rejected['length_or_generation_reserve'] += 1
            continue
        lengths = [len(tokenizer.encode(m['content'], add_special_tokens=False)) for m in prompt_messages]
        if not sum(lengths) or max(lengths) / sum(lengths) > .5:
            rejected['dominant_message'] += 1
            continue
        rendered = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
        if not isinstance(rendered, str):
            if getattr(tokenizer, 'chat_template', None):
                raise ValueError('tokenizer chat template must return prompt text')
            # Compatibility for preexisting lightweight tokenizer fixtures only.
            rendered = '\n'.join(f"{m['role']}: {m['content']}" for m in prompt_messages)
        rows.append({'sample_id': 'sharedgpt_' + session_id, 'request_id': 'sharedgpt_' + session_id,
                     'session_id': session_id, 'source_segment_count': segment_counts.get(session_id, 1),
                     'source_segment_policy': 'one eligible original segment per source session; minimum content SHA256; no concatenation',
                     'session_sha256': hashlib.sha256(session_id.encode()).hexdigest(),
                     'messages': prompt_messages, 'prompt_text': rendered, 'prompt_token_ids': token_ids,
                     'prompt_token_count': len(token_ids), 'message_token_counts': lengths,
                     'prompt_token_ids_sha256': hashlib.sha256(json.dumps(token_ids, separators=(',', ':')).encode('ascii')).hexdigest(),
                     'content_sha256': content_hash, 'length_bucket': tier,
                     'user_turn_count': sum(m['role'] == 'user' for m in prompt_messages),
                     'filter_parameters': {**FILTERS, 'context_limit': context_limit}, 'source_dataset': 'sharedgpt'})
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['session_id']].append(row)
    selected = []
    for sid, group in sorted(grouped.items()):
        hashes = Counter(r['content_sha256'] for r in group)
        unique = [r for r in group if hashes[r['content_sha256']] == 1]
        rejected['duplicate_content_identity'] += len(group) - len(unique)
        if unique:
            selected.append(min(unique, key=lambda r: r['content_sha256']))
            rejected['additional_eligible_source_segment'] += len(unique) - 1
    rows = selected
    for i, row in enumerate(rows):
        row['arrival_index'] = i
    return rows, {'source_count': len(conversations), 'candidate_count': len(rows),
                  'rejected_count': sum(rejected.values()), 'rejection_reasons': dict(sorted(rejected.items())),
                  'buckets': dict(sorted(Counter(r['length_bucket'] for r in rows).items()))}


def validate_strict_candidates(candidates):
    if not candidates:
        return
    validate_trace_rows(sorted(candidates, key=lambda row: row.get('arrival_index', -1)))
    for row in candidates:
        messages = row.get('messages')
        if not isinstance(messages, list) or sum(m.get('role') == 'user' for m in messages) < 8:
            raise ValueError('strict candidate requires normalized messages and eight user turns')
        count = len(row['prompt_token_ids'])
        if _bucket(count) != row.get('length_bucket') or count + 128 > 32768:
            raise ValueError('strict candidate length bucket or generation reserve mismatch')
        if _junk(messages):
            raise ValueError('strict candidate contains code or repetitive dump')
        lengths = row.get('message_token_counts')
        if (not isinstance(lengths, list) or len(lengths) != len(messages)
                or any(type(n) is not int or n <= 0 for n in lengths)
                or sum(lengths) > count or max(lengths) / sum(lengths) > .5):
            raise ValueError('strict candidate message token counts or dominant message invalid')
        for message in messages:
            content = message.get('content')
            if not isinstance(content, str) or '\ufffd' in content or '\x00' in content:
                raise ValueError('strict candidate invalid content encoding')
            try:
                content.encode('utf-8', errors='strict')
            except UnicodeError as error:
                raise ValueError('strict candidate invalid content encoding') from error


def select_frozen_trace(candidates, reviews):
    validate_strict_candidates(candidates)
    by_id = {r['session_id']: r for r in candidates}
    if len(by_id) != len(candidates):
        raise ValueError('duplicate candidate session')
    decisions = {}
    for review in reviews:
        sid = review.get('session_id')
        if sid not in by_id or review.get('content_sha256') != by_id[sid]['content_sha256']:
            raise ValueError('target review content hash mismatch')
        if sid in decisions:
            raise ValueError('duplicate target review')
        if type(review.get('depends_on_history')) is not bool or not review.get('reason') or not review.get('evidence_refs') or not review.get('reviewer'):
            raise ValueError('missing frozen target review decision or evidence')
        decisions[sid] = review
    background, targets, coverage = [], [], {}
    for bucket, _, _ in BUCKETS:
        current = sorted((r for r in candidates if r['length_bucket'] == bucket), key=lambda r: r['session_id'])
        approved = [r for r in current if decisions.get(r['session_id'], {}).get('depends_on_history') is True]
        selected_targets = approved[:5]
        target_ids = {r['session_id'] for r in selected_targets}
        selected_background = [r for r in current if r['session_id'] not in target_ids][:15]
        for row in selected_targets:
            targets.append({**row, 'split': 'quality_case', 'is_target': True,
                            'target_review': decisions[row['session_id']]})
        background.extend({**row, 'split': 'background', 'is_target': False} for row in selected_background)
        coverage[bucket] = {'candidates': len(current), 'approved': len(approved),
                            'background': len(selected_background), 'background_required': 15,
                            'target': len(selected_targets), 'target_required': 5,
                            'reason': None if len(selected_background) == 15 and len(selected_targets) == 5
                            else 'insufficient eligible candidates and/or frozen AI-approved targets'}
    # Stable session ordering within each split; schedules later shuffle the common union.
    for split in [background, targets]:
        split.sort(key=lambda r: r['session_id'])
        for i, row in enumerate(split):
            row['arrival_index'] = i
    return {'background': background, 'targets': targets,
            'coverage': {'complete': len(background) == 60 and len(targets) == 20, 'buckets': coverage}}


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
    eligible, _ = collect_sharedgpt_candidates(conversations, tokenizer, context_limit=context_limit)
    for row in eligible:
        candidates[row['length_bucket']].append(row)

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
    write_frozen(output, content)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _read_rows(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding='utf-8')
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        return value.get('rows', [value])
    raise ValueError('input must contain JSON objects')


def build_trace_candidates(source: Path, output: Path) -> str:
    rows = _read_rows(source)
    ordered = sorted(rows, key=lambda row: (int(row.get("arrival_index", 0)), str(row.get("session_id", ""))))
    validate_trace_rows(ordered)
    return write_trace(ordered, output)


def freeze_trace_targets(candidates: Path, target_ids: Path, trace_output: Path, target_output: Path) -> dict[str, str | int]:
    rows = _read_rows(candidates)
    validate_trace_rows(rows)
    raw_targets = json.loads(target_ids.read_text(encoding="utf-8"))
    target_values = raw_targets.get("session_ids", raw_targets) if isinstance(raw_targets, dict) else raw_targets
    if not isinstance(target_values, list) or len(set(map(str, target_values))) != len(target_values):
        raise ValueError("target session IDs must be a unique list")
    targets = {str(item) for item in target_values}
    available = {str(row["session_id"]) for row in rows}
    missing = targets - available
    if missing:
        raise ValueError(f"target session ID does not exist: {sorted(missing)}")
    target_rows = [row for row in rows if str(row["session_id"]) in targets]
    background_rows = [row for row in rows if str(row["session_id"]) not in targets]
    overlap = {row["request_id"] for row in target_rows} & {row["request_id"] for row in background_rows}
    if overlap:
        raise ValueError(f"request IDs cross trace boundary: {sorted(overlap)}")
    trace_digest = write_trace(background_rows, trace_output)
    target_digest = write_trace(target_rows, target_output)
    return {
        "background_sha256": trace_digest, "target_sha256": target_digest,
        "background_count": len(background_rows), "target_count": len(target_rows),
    }


def build_pressure_schedules(background, targets):
    """Build candidate arrival schedules; these do not establish measured pressure."""
    import random
    if len(background) != 60 or len(targets) != 20:
        raise ValueError('complete 60 background / 20 target trace required')
    union = [{**r, 'is_target': False} for r in background] + [{**r, 'is_target': True} for r in targets]
    for key in ['session_id', 'request_id']:
        if len({r[key] for r in union}) != 80:
            raise ValueError('duplicate schedule identity')
    union.sort(key=lambda r: r['session_id'])
    random.Random(42).shuffle(union)
    return {level: {'seed': 42, 'max_concurrency': concurrency, 'arrival_interval_ms': interval,
                    'status': 'candidate; requires Track B pressure measurement',
                    'requests': [{'request_id': r['request_id'], 'session_id': r['session_id'],
                                  'is_target': r['is_target'], 'arrival_index': i,
                                  'arrival_ms': i * interval} for i, r in enumerate(union)]}
            for level, concurrency, interval in [('Low', 1, 1000), ('Mid', 4, 250), ('High', 8, 0)]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['legacy', 'candidates', 'freeze'], default='legacy')
    parser.add_argument('--input', type=Path, default=Path('/data/datasets/sharedgpt.json'))
    parser.add_argument('--tokenizer', type=Path, default=Path('/models/qwen2.5-7b-instruct'))
    parser.add_argument('--target-ids', type=Path)
    parser.add_argument('--samples-per-bucket', type=int, default=20)
    parser.add_argument('--trace-output', type=Path)
    parser.add_argument('--target-output', type=Path)
    parser.add_argument('--candidates', type=Path)
    parser.add_argument('--review-decisions', type=Path)
    parser.add_argument('--coverage-output', type=Path)
    parser.add_argument('--metadata-output', type=Path)
    parser.add_argument('--formal-manifest', type=Path)
    args = parser.parse_args()
    if args.mode == 'freeze':
        if not all([args.candidates, args.review_decisions, args.trace_output, args.target_output, args.coverage_output]):
            parser.error('freeze requires candidates, review-decisions, trace-output, target-output, coverage-output')
        rows = _read_rows(args.candidates)
        if rows:
            validate_trace_rows(rows)
        result = select_frozen_trace(rows, _read_rows(args.review_decisions))
        write_trace(result['background'], args.trace_output)
        write_trace(result['targets'], args.target_output)
        write_frozen(args.coverage_output, canonical_json(result['coverage']))
        print(canonical_json(result['coverage']))
        return
    from transformers import AutoTokenizer

    conversations = _read_rows(args.input)
    target_ids = (
        set(json.loads(args.target_ids.read_text(encoding="utf-8")))
        if args.target_ids else set()
    )
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    if args.mode == 'candidates':
        if not args.candidates or not args.coverage_output or not args.metadata_output:
            parser.error('candidates requires candidates, coverage-output, metadata-output')
        import importlib.metadata
        from ..freeze_track_a import read_ndjson, sha256_file
        equivalence = {'checked': 0, 'mismatches': []}
        if args.formal_manifest:
            for formal in read_ndjson(args.formal_manifest):
                ids = tokenizer.encode(formal['prompt_text'], add_special_tokens=False)
                equivalence['checked'] += 1
                if ids != formal['prompt_token_ids']:
                    equivalence['mismatches'].append(formal['input_id'])
            if equivalence['mismatches']:
                raise ValueError('tokenizer does not reproduce formal manifest token IDs')
        rows, coverage = collect_sharedgpt_candidates(conversations, tokenizer)
        write_trace(rows, args.candidates)
        write_frozen(args.coverage_output, canonical_json(coverage))
        write_frozen(args.metadata_output, canonical_json({
            'source_path': str(args.input), 'source_sha256': sha256_file(args.input),
            'tokenizer_path': str(args.tokenizer),
            'chat_template_sha256': hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
            'packages': {name: importlib.metadata.version(name) for name in ['transformers', 'tokenizers']},
            'formal_token_equivalence': equivalence, 'filters': FILTERS}))
        print(canonical_json(coverage))
        return
    if not args.trace_output or not args.target_output:
        parser.error('legacy mode requires trace-output and target-output')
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
