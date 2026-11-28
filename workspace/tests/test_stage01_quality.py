import copy
import pytest
from experiment.stage01_quality import analyze, blind_tasks, loss_stats, sample_second_pass, import_reviews


def fixture():
    source = {'dataset': 'qrecc', 'input_id': 's', 'sample_id': 's', 'checkpoint_id': 'turn-2',
              'prompt_token_ids_sha256': 'abc', 'question': 'Where?', 'reference_answers': ['Paris'],
              'history': [{'role': 'user', 'content': 'Paris'}], 'history_dependency_labels': ['coreference']}
    rows = [dict(input_id='s', sample_id='s', dataset='qrecc', turn_id=2,
                 prompt_token_ids_sha256='abc', repeat=0, input_fingerprint='frozen',
                 profile=p, output_text='Paris', ok=True, execution_id=p) for p in ['full_transformers', 'p']]
    tasks, _ = blind_tasks([source], rows)
    reviews = {t['review_id']: dict(resolves_history=True, factually_correct=True, contradicts_history=False,
                                     unsupported_claim=False, reason='Evidence matches', evidence_refs=['history:0']) for t in tasks}
    return source, rows, reviews


def test_pairing_thresholds_and_unknown_history():
    source, rows, reviews = fixture()
    metrics, summary = analyze([source], rows, reviews, profiles=['full_transformers', 'p'])
    assert metrics[1]['joint_correct'] is True
    assert metrics[1]['loss'] == 0
    assert summary['profiles']['p']['main']['n'] == 1
    rows[1]['output_text'] = 'Lyon'
    metrics, _ = analyze([source], rows, {}, profiles=['full_transformers', 'p'])
    assert metrics[1]['history_correct'] is None
    assert metrics[1]['loss'] is None
    assert metrics[1]['answer_correct'] is False


@pytest.mark.parametrize('kind', ['missing', 'duplicate', 'hash', 'failed'])
def test_bad_pairs_remain_counted(kind):
    s, rows, reviews = fixture()
    if kind == 'missing': rows.pop()
    if kind == 'duplicate': rows.append(copy.deepcopy(rows[1]))
    if kind == 'hash': rows[1]['prompt_token_ids_sha256'] = 'different'
    if kind == 'failed': rows[1]['ok'] = False
    metrics, summary = analyze([s], rows, reviews, profiles=['full_transformers', 'p'])
    assert summary['profiles']['p']['main']['n'] == 0
    assert summary['profiles']['p']['main']['mean'] is None
    assert summary['issues']
    if kind == 'failed': assert summary['profiles']['p']['service_failure_rate'] == 1


def test_nearest_rank_cvar_and_strict_epsilon():
    stats = loss_stats([0] * 18 + [.2, 1])
    assert stats['q95'] == .2
    assert stats['cvar95'] == pytest.approx(.6)
    assert stats['violation_rate'] == .05
    assert loss_stats([])['q99'] is None


def test_blinding_stratified_sampling_and_review_hash_validation():
    s, rows, _ = fixture()
    tasks, mapping = blind_tasks([s], rows)
    assert 'profile' not in str(tasks)
    assert len(sample_second_pass(tasks, mapping)) == 2
    review = {**tasks[0], 'input_sha256': 'wrong'}
    with pytest.raises(ValueError, match='hash'):
        import_reviews(tasks, [review])


def test_baseline_wrong_excluded_from_primary_and_supersession():
    s, rows, reviews = fixture()
    rows[0]['output_text'] = 'Lyon'
    rows.append({**rows[1], 'execution_id': 'new', 'supersedes_execution_ids': ['p']})
    tasks, _ = blind_tasks([s], rows)
    reviews = {t['review_id']: dict(resolves_history=True, contradicts_history=False) for t in tasks}
    metrics, summary = analyze([s], rows, reviews, profiles=['full_transformers', 'p'])
    assert summary['superseded_count'] == 1
    assert summary['profiles']['p']['main']['n'] == 0
    assert summary['profiles']['p']['sensitivity']['n'] == 1


def test_qrecc_audit_checks_source_identity_and_question_rewrite():
    from experiment.stage01_quality import audit_qrecc
    source = {'dataset': 'qrecc', 'source_record_id': '1-2', 'question': 'Where was he born?'}
    raw = [{'Conversation_no': 1, 'Turn_no': 2, 'Question': 'Where was he born?', 'Rewrite': 'Where was John born?'}]
    audit = audit_qrecc([source], raw)
    assert audit[0]['measured_field'] == 'Question'
    assert audit[0]['question_differs_from_rewrite']
    assert audit_qrecc([source], [])[0]['measured_field'] == 'unknown'


def test_unknown_judgments_completed_but_not_in_agreement_denominator():
    from experiment.stage01_quality import review_agreement
    r = dict(resolves_history=None, factually_correct=None, contradicts_history=None, unsupported_claim=True)
    result = review_agreement({'id': r}, {'id': r}, ['id'], {})
    assert result['completed_n'] == 1
    assert result['comparable_n'] == 0
    assert result['agreement_rate'] is None


def test_manifest_inputs_and_expected_profiles_survive_total_absence():
    source, rows, reviews = fixture()
    absent = {**source, 'input_id':'absent', 'sample_id':'absent'}
    _, summary = analyze([source, absent], rows[:1], reviews,
                         profiles=['full_transformers','p'])
    assert summary['profiles']['p']['expected_record_n'] == 2
    assert summary['profiles']['p']['missing_record_n'] == 2
    assert summary['profiles']['full_transformers']['missing_record_n'] == 1
    missing = [i for i in summary['issues'] if i['kind']=='missing_expected_generation']
    assert len(missing) == 3
