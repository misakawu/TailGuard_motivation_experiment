import copy
import hashlib
import json
import pytest
from experiment.prepare.build_sharedgpt_trace import select_frozen_trace, collect_sharedgpt_candidates, write_trace
from experiment.prepare.validate_trace import validate_trace_rows


class Tokenizer:
    chat_template = 'test'
    def encode(self, text, add_special_tokens=False):
        return list(range(len(text.split())))
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        text = '\n'.join(m['role'] + ': ' + m['content'] for m in messages) + '\nassistant:'
        return list(range(sum(len(m['content'].split()) for m in messages))) if tokenize else text


def conversation(sid='s', size=600):
    return {'id': sid, 'conversations': [{'from': 'human' if i % 2 == 0 else 'gpt',
            'value': ' '.join(f'w{i}_{j}' for j in range(size))} for i in range(16)]}


def candidates():
    from experiment.prepare.build_sharedgpt_trace import BUCKETS
    source = []
    for (bucket, _, _), size in zip(BUCKETS, [600, 900, 1300, 1800]):
        for i in range(20):
            source.append(conversation(f'{bucket}-{i:02}', size))
    return collect_sharedgpt_candidates(source, Tokenizer())[0]


def approvals(rows):
    return [{'session_id': r['session_id'], 'content_sha256': r['content_sha256'], 'depends_on_history': True,
             'reason': 'refers to previous answer', 'evidence_refs': ['messages:14', 'messages:13'],
             'reviewer': {'type': 'AI', 'model_revision': 'unknown'}} for r in rows if r['session_id'].endswith(('15','16','17','18','19'))]


def test_four_bucket_quotas_and_disjoint_split_determinism():
    rows=candidates()
    a=select_frozen_trace(rows, approvals(rows))
    assert len(a['background']) == 60
    assert len(a['targets']) == 20
    assert a['coverage']['complete']
    assert not {r['session_id'] for r in a['background']} & {r['session_id'] for r in a['targets']}
    assert a == select_frozen_trace(list(reversed(rows)), list(reversed(approvals(rows))))


def test_insufficient_and_missing_reviews_do_not_relax_quotas():
    rows=candidates()
    result=select_frozen_trace(rows, [])
    assert result['coverage']['complete'] is False
    assert not result['targets']
    result=select_frozen_trace(rows[:10], approvals(rows[:10]))
    assert result['coverage']['complete'] is False
    bad=approvals(rows)
    bad[0]['content_sha256']='stale'
    with pytest.raises(ValueError, match='hash'):
        select_frozen_trace(rows,bad)
    bad=approvals(rows)
    del bad[0]['depends_on_history']
    with pytest.raises(ValueError, match='review'):
        select_frozen_trace(rows,bad)


@pytest.mark.parametrize('defect',['duplicate','role','empty','encoding','dominant','reserve'])
def test_strict_candidate_filters(defect):
    c=conversation()
    items=[c]
    context_limit=32768
    if defect=='duplicate':items.append(copy.deepcopy(c))
    if defect=='role':c['conversations'][1]['from']='human'
    if defect=='empty':c['conversations'][1]['value']=' '
    if defect=='encoding':c['conversations'][1]['value']='\ud800'
    if defect=='dominant':c['conversations'][0]['value']=' '.join(f'x{i}' for i in range(20000))
    if defect=='reserve':context_limit=9000
    rows,coverage=collect_sharedgpt_candidates(items,Tokenizer(),context_limit=context_limit)
    assert not rows
    assert coverage['rejected_count'] >= 1


def test_template_rendering_last_user_and_immutable_publication(tmp_path):
    rows,_=collect_sharedgpt_candidates([conversation()],Tokenizer())
    assert len(rows)==1
    row=rows[0]
    assert row['messages'][-1]['role']=='user'
    assert row['prompt_text'].endswith('assistant:')
    assert 'w15_0' not in row['prompt_text']
    validate_trace_rows(rows)
    path=tmp_path/'trace.jsonl'
    write_trace(rows,path)
    assert write_trace(rows,path)
    with pytest.raises(ValueError,match='frozen'):
        write_trace([{**row,'arrival_index':3}],path)


def test_validator_rejects_noninteger_tokens_and_message_hash_changes():
    rows,_=collect_sharedgpt_candidates([conversation()],Tokenizer())
    with pytest.raises(ValueError,match='token'):
        validate_trace_rows([{**rows[0],'prompt_token_ids':[str(t) for t in rows[0]['prompt_token_ids']]}])
    changed=copy.deepcopy(rows[0])
    changed['messages'][0]['content']='edited'
    with pytest.raises(ValueError,match='content'):
        validate_trace_rows([changed])


def test_last_user_session_accepted_without_dropping_question():
    c=conversation()
    c['conversations'].pop()
    rows,_=collect_sharedgpt_candidates([c],Tokenizer())
    assert len(rows)==1
    assert 'w14_0' in rows[0]['prompt_text']


def test_json_extension_can_contain_real_sharedgpt_ndjson(tmp_path):
    from experiment.prepare.build_sharedgpt_trace import _read_rows
    source=tmp_path/'sharedgpt.json'
    source.write_text('{"id":"one"}\n{"id":"two"}\n')
    assert _read_rows(source)==[{'id':'one'},{'id':'two'}]


def test_local_paired_turn_schema_preserves_source_identity():
    c=conversation()
    paired={'conversation_id':'local-real-id','conversation':[
        {'human':c['conversations'][i]['value'],'assistant':c['conversations'][i+1]['value']}
        for i in range(0,16,2)]}
    rows,_=collect_sharedgpt_candidates([paired],Tokenizer())
    assert len(rows)==1
    assert rows[0]['session_id']=='local-real-id'
    assert len(rows[0]['messages'])==15


def test_distinct_source_segments_choose_one_without_concatenation():
    a = conversation('segmented')
    b = conversation('segmented', 650)
    rows, coverage = collect_sharedgpt_candidates([a, b], Tokenizer())
    assert len(rows) == 1
    assert rows == collect_sharedgpt_candidates([b, a], Tokenizer())[0]
    assert rows[0]['source_segment_count'] == 2
    assert len(rows[0]['messages']) == 15
    assert coverage['rejection_reasons']['additional_eligible_source_segment'] == 1


@pytest.mark.parametrize('defect', ['legacy', 'bucket', 'turns', 'reserve'])
def test_freeze_revalidates_strict_eligibility(defect):
    rows,_ = collect_sharedgpt_candidates([conversation()],Tokenizer())
    row = rows[0]
    if defect == 'legacy': del row['messages']
    if defect == 'bucket': row['length_bucket']='24K+'
    if defect == 'turns': row['messages']=row['messages'][:3]
    if defect == 'reserve':
        row['prompt_token_ids']=list(range(32700))
        row['prompt_token_count']=32700
        row['length_bucket']='24K+'
        row['prompt_token_ids_sha256']=hashlib.sha256(json.dumps(row['prompt_token_ids'],separators=(',',':')).encode()).hexdigest()
    with pytest.raises(ValueError):
        select_frozen_trace(rows, [])
