"""Offline blind AI review and paired Track A quality analysis (no inference)."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

from .freeze_track_a import canonical_json, read_json, read_ndjson, verify_frozen, write_frozen
from .quality_metrics import score_answers

FIELDS = ('resolves_history', 'factually_correct', 'contradicts_history', 'unsupported_claim')
RULES = {
    'version': 'stage01-ai-v1', 'reviewer': 'AI (not human)',
    'fields': list(FIELDS), 'unknown': None,
    'instructions': 'Use question, references, full measured history/document evidence and response. '
                    'Resolve historical referents; check factual claims, contradictions and unsupported additions. '
                    'Provide a reason and evidence citations. Missing evidence implies null, not false.',
    'answer_correct': 'EM == 1 or Token F1 >= 0.80 (existing score_answers normalization, max references)',
    'history_correct': 'resolves_history and not contradicts_history',
    'joint_score': '0.5 * Token F1 + 0.5 * history_correct',
    'epsilon': .20, 'quantile': 'nearest-rank', 'cvar95': 'mean(loss >= q95)',
    'seed': 42, 'second_pass_fraction': .15,
    'limitations': 'AI review replaces originally requested human review; revision and decoding unknown. '
                   'No claim of identical conclusions on rerun. One formal QA generation per checkpoint/profile.'}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def active_records(rows):
    superseded = {eid for row in rows for eid in row.get('supersedes_execution_ids', [])}
    groups = {row['supersedes_group'] for row in rows if row.get('supersedes_group')}
    active = [row for row in rows if row.get('execution_id') not in superseded
              and row.get('group_id') not in groups and row.get('role', 'primary') == 'primary']
    return active, len(rows) - len(active)


def source_key(row):
    return str(row.get('input_id', row.get('sample_id', '')))


def blind_tasks(sources, rows):
    sources_by_id = defaultdict(list)
    for source in sources:
        sources_by_id[source_key(source)].append(source)
    tasks, mapping = [], {}
    for row in rows:
        matches = sources_by_id.get(source_key(row), [])
        source = matches[0] if len(matches) == 1 else {}
        body = {'record_nonce': digest([row.get('execution_id'), row.get('profile'), row.get('task_id')]), 'sample_id': row.get('sample_id', source_key(row)), 'input_id': source_key(row),
                'checkpoint_id': source.get('checkpoint_id'), 'dataset': row.get('dataset'),
                'prompt_token_ids_sha256': row.get('prompt_token_ids_sha256'),
                'input_fingerprint': row.get('input_fingerprint'), 'repeat': row.get('repeat', 0),
                'question': source.get('question'), 'reference_answers': source.get('reference_answers', []),
                'history': source.get('history', []), 'document_context': source.get('document_context'),
                'evidence_turns': source.get('evidence_turns', []), 'source_ref': source.get('source_ref', 'unknown'),
                'source_sha256': source.get('source_sha256', 'unknown'), 'response': row.get('output_text'),
                'measured_prompt_text': source.get('prompt_text'), 'rules_sha256': digest(RULES)}
        identity = digest(body)
        task = {**body, 'review_id': identity, 'input_sha256': identity}
        tasks.append(task)
        mapping[identity] = {'profile': row.get('profile'), 'execution_id': row.get('execution_id'),
                             'dataset': row.get('dataset')}
    return tasks, mapping


def sample_second_pass(tasks, mapping):
    strata = defaultdict(list)
    for task in tasks:
        meta = mapping[task['review_id']]
        strata[(meta['dataset'], meta['profile'])].append(task['review_id'])
    rng = random.Random(42)
    selected = []
    for key in sorted(strata):
        values = sorted(set(strata[key]))
        selected.extend(rng.sample(values, math.ceil(len(values) * .15)))
    return selected


def import_reviews(tasks, rows):
    expected = {t['review_id']: t['input_sha256'] for t in tasks}
    reviews = {}
    for row in rows:
        rid = row.get('review_id')
        if rid not in expected or row.get('input_sha256') != expected[rid]:
            raise ValueError('review input hash mismatch or unknown task')
        if rid in reviews:
            raise ValueError('duplicate review')
        if any(row.get(f) not in (True, False, None) for f in FIELDS):
            raise ValueError('review fields must be booleans or null')
        if not row.get('reason') or not isinstance(row.get('evidence_refs'), list) or not row.get('reviewer'):
            raise ValueError('review requires reason, evidence_refs and reviewer metadata')
        reviews[rid] = row
    return reviews


def loss_stats(values):
    ordered = sorted(values)
    n = len(ordered)
    result = {'n': n, 'mean': None, 'p50': None, 'p90': None, 'q95': None, 'q99': None,
              'cvar95': None, 'tail_n': 0, 'violation_count': 0, 'violation_rate': None}
    if not n:
        return result
    for name, fraction in [('p50', .5), ('p90', .9), ('q95', .95), ('q99', .99)]:
        result[name] = ordered[math.ceil(fraction * n) - 1]
    tail = [v for v in ordered if v >= result['q95']]
    result.update(mean=sum(ordered) / n, cvar95=sum(tail) / len(tail), tail_n=len(tail),
                  violation_count=sum(v > .2 for v in ordered), violation_rate=sum(v > .2 for v in ordered) / n)
    return result


def failed(row):
    return row.get('ok') is False or bool(row.get('failure_type')) or row.get('status') in {
        'failed', 'failure', 'oom', 'refused', 'incomplete', 'environment_failure'}


def analyze(sources, rows, reviews, *, profiles=None, expected_repeats=(0,)):
    active, superseded_count = active_records(rows)
    tasks, _ = blind_tasks(sources, active)
    source_map = defaultdict(list)
    for s in sources:
        source_map[source_key(s)].append(s)
    metrics, issues = [], []
    for row, task in zip(active, tasks):
        matches = source_map[source_key(row)]
        source = matches[0] if len(matches) == 1 else {}
        valid_input = bool(source and source.get('prompt_token_ids_sha256') == row.get('prompt_token_ids_sha256'))
        is_failed = failed(row)
        gold = source.get('reference_answers', [])
        scores = score_answers(str(row.get('output_text', '')), gold) if gold and not is_failed else {
            'exact_match': None, 'token_f1': None}
        review = reviews.get(task['review_id'], {}) if valid_input else {}
        h = None
        if type(review.get('resolves_history')) is bool and type(review.get('contradicts_history')) is bool:
            h = review['resolves_history'] and not review['contradicts_history']
        correct = None if scores['token_f1'] is None else scores['exact_match'] == 1 or scores['token_f1'] >= .8
        joint = None if h is None or correct is None else correct and h
        score = None if h is None or scores['token_f1'] is None else .5 * scores['token_f1'] + .5 * h
        metric = {k: row.get(k) for k in ['input_id', 'sample_id', 'dataset', 'profile', 'repeat',
                                          'input_fingerprint', 'prompt_token_ids_sha256', 'execution_id',
                                          'status', 'failure_type']}
        metric.update(checkpoint_id=source.get('checkpoint_id'), history_dependency_labels=source.get('history_dependency_labels', []),
                      review_id=task['review_id'], input_valid=valid_input, failed=is_failed,
                      **scores, answer_correct=correct, history_correct=h, joint_correct=joint,
                      joint_score=score, loss=None, main_eligible=False, violation=None,
                      correct_to_wrong=None, pair_status='unpaired')
        if not valid_input:
            issues.append({'kind': 'input_missing_ambiguous_or_hash_mismatch', 'review_id': task['review_id']})
        if is_failed:
            issues.append({'kind': 'service_failure', 'review_id': task['review_id']})
        if h is None:
            issues.append({'kind': 'history_review_unknown', 'review_id': task['review_id']})
        metrics.append(metric)
    profiles = sorted(set(profiles or [r.get('profile') for r in active]))
    expected_by_profile = Counter()
    missing_by_profile = Counter()
    for source in sources:
        for profile in profiles:
            for repeat in expected_repeats:
                expected_by_profile[profile] += 1
                present = any(source_key(r) == source_key(source) and r.get('dataset') == source.get('dataset')
                              and r.get('profile') == profile and r.get('repeat', 0) == repeat
                              and r.get('prompt_token_ids_sha256') == source.get('prompt_token_ids_sha256')
                              for r in active)
                if not present:
                    missing_by_profile[profile] += 1
                    issues.append({'kind': 'missing_expected_generation', 'input_id': source_key(source),
                                   'dataset': source.get('dataset'), 'checkpoint_id': source.get('checkpoint_id'),
                                   'profile': profile, 'repeat': repeat})
    # Full frozen input identity + checkpoint + token hash + repeat; never pair across fingerprint.
    def pair_key(m):
        return (m['dataset'], m['input_id'], m['checkpoint_id'], m['input_fingerprint'],
                m['prompt_token_ids_sha256'], m['repeat'])
    grouped = defaultdict(lambda: defaultdict(list))
    for m in metrics:
        grouped[pair_key(m)][m['profile']].append(m)
    for key, by_profile in grouped.items():
        for profile in profiles:
            current = by_profile[profile]
            baselines = by_profile['full_transformers']
            if len(current) != 1 or len(baselines) != 1:
                issues.append({'kind': 'missing_or_duplicate_pair', 'key': list(key), 'profile': profile,
                               'profile_count': len(current), 'baseline_count': len(baselines)})
                for m in current:
                    m['pair_status'] = 'missing_or_duplicate'
                continue
            m, base = current[0], baselines[0]
            if not m['input_valid'] or not base['input_valid'] or m['failed'] or base['failed']:
                m['pair_status'] = 'input_invalid_or_failed'
                continue
            if m['joint_score'] is None or base['joint_score'] is None:
                m['pair_status'] = 'history_or_gold_unknown'
                continue
            m['pair_status'] = 'paired'
            m['loss'] = min(1., max(0., (base['joint_score'] - m['joint_score']) / max(abs(base['joint_score']), .1)))
            m['violation'] = m['loss'] > .2
            m['main_eligible'] = base['joint_correct'] is True
            m['correct_to_wrong'] = bool(base['joint_correct'] and not m['joint_correct'])
    result = {'profiles': {}, 'issues': issues, 'superseded_count': superseded_count, 'groups': {}}
    def summary(current):
        paired = [r for r in current if r['loss'] is not None]
        main = [r for r in paired if r['main_eligible']]
        return {'record_n': len(current), 'paired_n': len(paired),
                'history_unknown_n': sum(r['history_correct'] is None for r in current),
                'main': loss_stats([r['loss'] for r in main]),
                'sensitivity': loss_stats([r['loss'] for r in paired]),
                'correct_to_wrong_count': sum(r['correct_to_wrong'] is True for r in main),
                'correct_to_wrong_denominator': len(main),
                'correct_to_wrong_rate': sum(r['correct_to_wrong'] is True for r in main) / len(main) if main else None,
                'service_failure_count': sum(r['failed'] for r in current),
                'service_failure_denominator': len(current),
                'service_failure_rate': sum(r['failed'] for r in current) / len(current) if current else None}
    for profile in profiles:
        current = [r for r in metrics if r['profile'] == profile]
        result['profiles'][profile] = {**summary(current), 'expected_record_n': expected_by_profile[profile],
                                       'missing_record_n': missing_by_profile[profile]}
        groupings = defaultdict(list)
        for r in current:
            groupings['dataset:' + str(r['dataset'])].append(r)
            for label in r['history_dependency_labels'] or ['unlabeled']:
                groupings['history_label:' + str(label)].append(r)
        result['groups'][profile] = {key: summary(group) for key, group in sorted(groupings.items())}
    return metrics, result


def write_ndjson(path, rows):
    write_frozen(path, ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n' for r in rows))


def audit_qrecc(sources, raw_rows):
    raw_map = {(str(r.get('Conversation_no')), str(r.get('Turn_no'))): r for r in raw_rows}
    results = []
    for source in sources:
        if source.get('dataset') != 'qrecc':
            continue
        identity = str(source.get('source_record_id', '')).split('-')
        raw = raw_map.get(tuple(identity), {})
        question, rewrite = raw.get('Question'), raw.get('Rewrite')
        measured = source.get('question')
        results.append({'input_id': source_key(source), 'source_record_id': source.get('source_record_id'),
                        'Question': question, 'Rewrite': rewrite, 'measured_question': measured,
                        'measured_field': 'Question' if raw and measured == question else
                        'Rewrite' if raw and measured == rewrite else 'unknown',
                        'question_differs_from_rewrite': question != rewrite if raw else None,
                        'source_sha256_matches': None,
                        'semantic_note': 'Question may omit entity/comparison; Rewrite may explicitly resolve it. '
                                         'Do not rewrite or reinterpret the already measured prompt.'})
    return results


def summarize_ppl(batch):
    result = {}
    for phase in ['corpus_ppl', 'ppl_repeat']:
        groups = defaultdict(lambda: {'records': 0, 'failed': 0, 'nll_sum': 0., 'token_count': 0})
        path = batch / 'raw' / (phase + '.ndjson')
        if not path.exists():
            result[phase] = {'missing': True}
            continue
        for row in read_ndjson(path):
            key = str(row.get('dataset', 'unknown')) + '/' + str(row.get('profile', 'unknown'))
            group = groups[key]
            group['records'] += 1
            invalid = failed(row) or row.get('nll_sum') is None or not row.get('token_count')
            group['failed'] += int(invalid)
            if not invalid:
                group['nll_sum'] += row['nll_sum']
                group['token_count'] += row['token_count']
        for group in groups.values():
            exponent = group['nll_sum'] / group['token_count'] if group['token_count'] else None
            group['ppl'] = math.exp(exponent) if exponent is not None and exponent < 709 else None
        result[phase] = dict(groups)
    return result


def review_agreement(first, second, sample_ids, adjudications):
    comparable = [rid for rid in sample_ids if rid in first and rid in second
                  and all(type(first[rid].get(f)) is bool and type(second[rid].get(f)) is bool for f in FIELDS)]
    disagreements = [rid for rid in comparable if any(first[rid][f] != second[rid][f] for f in FIELDS)]
    return {'label': 'AI 评审间一致率（非人工一致率）', 'selected_n': len(sample_ids), 'completed_n': sum(rid in second for rid in sample_ids), 'comparable_n': len(comparable),
            'agreement_rate': (len(comparable) - len(disagreements)) / len(comparable) if comparable else None,
            'disagreements': disagreements, 'unresolved': [rid for rid in disagreements if rid not in adjudications]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['export', 'report'])
    parser.add_argument('--freeze-dir', type=Path, required=True)
    parser.add_argument('--reviews', type=Path)
    parser.add_argument('--output-dir', type=Path, help='versioned report output; default freeze directory')
    parser.add_argument('--second-reviews', type=Path)
    parser.add_argument('--adjudications', type=Path)
    parser.add_argument('--qrecc-source', type=Path)
    args = parser.parse_args()
    if not verify_frozen(args.freeze_dir)['valid']:
        raise ValueError('source evidence verification failed')
    index = read_json(args.freeze_dir / 'track_a_evidence_index.json')
    batch = Path(index['roots']['batch'])
    sources = list(read_ndjson(batch / 'inputs/qa_manifest.jsonl'))
    rows = list(read_ndjson(batch / 'raw/generation.ndjson'))
    active, _ = active_records(rows)
    tasks, mapping = blind_tasks(sources, active)
    selected = sample_second_pass(tasks, mapping)
    if args.command == 'export':
        write_frozen(args.freeze_dir / 'ai_review_rules.json', canonical_json(RULES))
        write_ndjson(args.freeze_dir / 'ai_review_tasks.ndjson', tasks)
        write_frozen(args.freeze_dir / 'ai_review_private_mapping.json', canonical_json(mapping))
        write_frozen(args.freeze_dir / 'ai_review_second_sample.json', canonical_json({'seed': 42, 'fraction': .15, 'review_ids': selected}))
        # Reverse the blind task order for the second pass, no first decisions included.
        write_ndjson(args.freeze_dir / 'ai_review_second_tasks.ndjson', [t for t in reversed(tasks) if t['review_id'] in selected])
        print(f'Exported {len(tasks)} blind reviews; {len(selected)} second-pass tasks')
        return
    first = import_reviews(tasks, list(read_ndjson(args.reviews))) if args.reviews else {}
    second = import_reviews(tasks, list(read_ndjson(args.second_reviews))) if args.second_reviews else {}
    adjudications = import_reviews(tasks, list(read_ndjson(args.adjudications))) if args.adjudications else {}
    agreement = review_agreement(first, second, selected, adjudications)
    final = {**first, **adjudications}
    config = read_json(batch / 'configs/frozen_config.json')
    if not config.get('profiles'):
        raise ValueError('frozen configuration must declare expected profiles')
    metrics, summary = analyze(sources, rows, final, profiles=config['profiles'])
    output_dir = args.output_dir or args.freeze_dir
    summary['ai_agreement'] = agreement
    summary['ai_agreement']['reviewer_independence'] = False
    summary['ppl'] = summarize_ppl(batch)
    if args.qrecc_source:
        audit = audit_qrecc(sources, read_json(args.qrecc_source))
        from .freeze_track_a import sha256_file
        source_hash = sha256_file(args.qrecc_source)
        source_by_id = {source_key(s): s for s in sources}
        for item in audit:
            item['source_sha256_matches'] = source_by_id[item['input_id']].get('source_sha256') == source_hash
        write_frozen(output_dir / 'qrecc_source_audit.json', canonical_json({
            'source_path': str(args.qrecc_source.resolve()), 'source_sha256': source_hash, 'records': audit}))
        summary['qrecc_audit'] = {'records': len(audit), 'Question_n': sum(r['measured_field'] == 'Question' for r in audit),
                                'Rewrite_n': sum(r['measured_field'] == 'Rewrite' for r in audit),
                                'different_n': sum(r['question_differs_from_rewrite'] is True for r in audit),
                                'source_hash_matches_n': sum(r['source_sha256_matches'] is True for r in audit)}
    from .freeze_track_a import sha256_file
    summary['review_provenance'] = {str(p): sha256_file(p)
                                    for p in [args.reviews, args.second_reviews, args.adjudications] if p}
    write_ndjson(output_dir / 'track_a_per_request_metrics.ndjson', metrics)
    write_frozen(output_dir / 'track_a_quality_summary.json', canonical_json(summary))
    text = '# Track A 样本级质量统计\n\n'
    text += '本报告为 transformers 单请求结果，不代表 vLLM 服务压力；不做 Track A/B 绝对时延或质量排名。\n\n'
    text += '历史一致性由 AI 评审，偏离阶段文档原定人工审核。两遍由同一助手在同一会话完成，第二遍隐藏首遍判定并倒序呈现，但并非独立评审者，存在上下文记忆偏差。模型 revision 和解码参数未知，不保证重跑一致。'
    text += '正式 QA 每检查点/profile 仅一次生成；PPL 重复不替代 QA 重复。现有历史依赖标签不构成强弱对照，不能宣称验证 H4。\n\n'
    text += 'EM/Token F1 复用 score_answers 多参考最大值；EM=1 或 F1≥0.80 为正确。'
    text += 'history_correct=resolves_history and not contradicts_history；joint_score=0.5×F1+0.5×history_correct。'
    text += 'loss=clip((FullKV_score-profile_score)/max(abs(FullKV_score),0.1),0,1)，epsilon=0.20 且仅 loss>epsilon 违例。'
    text += '主分析限定 FullKV joint_correct=true；全样本敏感性另列。分位数 nearest-rank；CVaR95 为 loss≥q95 均值。未知为 null。\n\n'
    text += '各指标分母、分组结果及 AI 评审间一致率如下（n 为有效 loss 数，tail_n 为 CVaR 分母）：\n\n```json\n' + canonical_json(summary) + '```\n\n'
    text += '## PPL（独立分析）\n\n正式 PPL 及其重复来自冻结的 raw/corpus_ppl.ndjson、raw/ppl_repeat.ndjson，'
    text += '窗口级统计见原 analysis/v2/ppl.csv、ppl_stability.csv。早期 8K smoke allocator 失败属于早期环境异常，'
    text += '不等同于正式 PPL 失败；正式缺失/失败在证据索引 coverage 中保留。\n\n'
    text += '## QReCC 输入来源与语义偏差\n\n正式 prompt 保持原样；来源逐条见冻结 manifest source_ref/source_sha256。'
    text += 'Question/Rewrite 原始字段对照记录见 qrecc_source_audit.json；使用 Rewrite 会削弱历史指代依赖，不能据此推断强依赖性能。\n'
    write_frozen(output_dir / 'track_a_quality_summary.md', text)
    missing = {'issue_counts': dict(Counter(i['kind'] for i in summary['issues'])), 'issues': summary['issues'],
               'missing_first_reviews': len(tasks) - len(first), 'missing_second_reviews': len(selected) - agreement['completed_n'],
               'unresolved_adjudications': agreement['unresolved']}
    write_frozen(output_dir / 'track_a_missing_data.md', '# 缺失与配对问题\n\n```json\n' + canonical_json(missing) + '```\n')
    print(f'Reported {len(metrics)} records; issues={missing["issue_counts"]}; AI review agreement={agreement}')


if __name__ == '__main__':
    main()
