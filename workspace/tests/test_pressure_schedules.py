import pytest
from experiment.prepare.build_sharedgpt_trace import build_pressure_schedules


def test_shared_union_seed_targets_and_pressure_fields():
    bg = [{'session_id':f'b{i:02}', 'request_id':f'b{i:02}'} for i in range(60)]
    tg = [{'session_id':f't{i:02}', 'request_id':f't{i:02}'} for i in range(20)]
    schedules = build_pressure_schedules(bg, tg)
    assert schedules == build_pressure_schedules(list(reversed(bg)), list(reversed(tg)))
    order = [r['request_id'] for r in schedules['Low']['requests']]
    assert len(set(order)) == 80
    for level, concurrency, interval in [('Low',1,1000),('Mid',4,250),('High',8,0)]:
        schedule=schedules[level]
        assert schedule['seed']==42
        assert schedule['max_concurrency']==concurrency
        assert schedule['arrival_interval_ms']==interval
        assert [r['request_id'] for r in schedule['requests']]==order
        assert sum(r['is_target'] for r in schedule['requests'])==20
        assert [r['arrival_ms'] for r in schedule['requests']]==[i*interval for i in range(80)]


def test_incomplete_or_duplicate_union_refused():
    with pytest.raises(ValueError):
        build_pressure_schedules([], [])
    with pytest.raises(ValueError):
        build_pressure_schedules([{'session_id':'x','request_id':'x'}]*60,
                                 [{'session_id':'x','request_id':'x'}]*20)
