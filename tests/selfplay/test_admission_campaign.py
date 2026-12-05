"""Prospective allocation, immutable freeze and fail-closed final assessment."""
import copy
import json
from pathlib import Path
import pytest

from src.doubles.selfplay import admission_campaign as a
from src.doubles.selfplay.accepted_contract import REQUIREMENTS
from src.doubles.selfplay.provenance import write_json


def template():
    return json.loads(Path('tmp/selfplay-p3ad-preparation-01/schedule.json').read_text())


def status(complete=True, clean=True, games=1000, boundaries=100000):
    return {'all_shards_complete':complete,'clean_execution':clean,'ordered_single_attempts':True,
            'diagnostic_games':games,'diagnostic_boundaries':boundaries}


def event(kind, shard, outcome='succeeded', attempt=1):
    return {'kind':kind,'shard':shard,'attempt':attempt,'details':{'outcome':outcome}}


def test_fresh_generation_is_deterministic_unique_and_retains_all_roster_policy_fields():
    t=template();p=a.plan();p={**p,'games':128}
    first=a.new_schedule(t,p,set(),set());c={tuple(r['construction_seed']) for r in first['games']};s={r['seed'] for r in first['games']}
    assert len(c)==len(s)==128 and first==a.new_schedule(t,p,set(),set())
    fresh=a.new_schedule(t,p,c,s)
    assert not c & {tuple(r['construction_seed']) for r in fresh['games']}
    assert not s & {r['seed'] for r in fresh['games']}
    for i,r in enumerate(fresh['games']):
        assert {k:v for k,v in r.items() if k not in ('id','construction_seed','seed')}=={k:v for k,v in t['games'][i%64].items() if k not in ('id','construction_seed','seed')}


def test_historical_scan_includes_nested_review_and_selected_schedules_but_not_sources(tmp_path,monkeypatch):
    monkeypatch.setattr(a,'ROOT',tmp_path)
    for name in ('tmp/review/nested/schedule.json','tmp/selected/shard-001.json','tmp/copied/source/schedule.json'):
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);write_json(p,{'games':[{'construction_seed':[1,2,3,4],'seed':9}]})
    rows=a.historical_schedules();assert len(rows)==2
    assert a.collect_seeds(rows)==({(1,2,3,4)},{9})


def test_freeze_seal_excludes_growing_journals_but_retains_immutable_sources(tmp_path):
    from scripts.audit_selfplay_admission import verify_manifest
    folder=tmp_path/'freeze';folder.mkdir();session=folder/'lane-0-session';session.mkdir()
    (session/'events.jsonl').touch();(folder/'schedule.json').write_text('{}')
    p=a.seal_freeze(folder,{'schema':'test'});before=p.read_bytes()
    (session/'events.jsonl').write_text('new events')
    assert verify_manifest(p)['schema']=='test' and p.read_bytes()==before
    (folder/'schedule.json').write_text('changed')
    with pytest.raises(ValueError,match='Artifact changed'):verify_manifest(p)


def test_one_clean_complete_campaign_with_all_floors_and_ordinary_gates_passes():
    result=a.decision(REQUIREMENTS,[status()],{'ordinary_family_pass':True})
    assert result['campaign_pass'] and result['failure_reasons']==[]


@pytest.mark.parametrize('field,value,reason',[
    ('all_shards_complete',False,'incomplete-frozen-schedule'),
    ('clean_execution',False,'failed-recovered-or-unfinished-attempt'),
    ('diagnostic_games',999,'full-game-floor'),
    ('diagnostic_boundaries',99999,'boundary-floor'),
    ('ordered_single_attempts',False,'execution-order-or-attempt-count')])
def test_no_statistical_pass_can_override_execution_or_floor_failure(field,value,reason):
    s=status();s[field]=value
    result=a.decision(REQUIREMENTS,[s],{'ordinary_family_pass':True})
    assert not result['campaign_pass'] and reason in result['failure_reasons']


@pytest.mark.parametrize('stat',[None,{'ordinary_family_pass':False}])
def test_floors_alone_never_override_missing_failed_statistical_family(stat):
    assert a.decision(REQUIREMENTS,[status()],stat)['failure_reasons']==['ordinary-family-gates']


@pytest.mark.parametrize('events',[
    [event('started',0)],
    [event('started',0),event('finished',0,'failed')],
    [event('started',0),event('recovered',0)],
    [event('started',1),event('finished',1)],
    [event('started',0),event('finished',0),event('started',0,attempt=2)],
])
def test_uncertain_recovered_failed_repeated_or_out_of_order_shards_block_resume(events):
    with pytest.raises(ValueError):a.check_lane_events(events,[{'index':0},{'index':1}])


def test_clean_completed_prefix_resumes_at_next_shard_without_replay():
    assert a.check_lane_events([event('started',0),event('finished',0)],[{'index':0},{'index':1}])==1


def test_lane_exception_stops_new_work_in_other_lane(tmp_path,monkeypatch):
    # Exercise the real runner and threads with a synthetic execution backend.
    import contextlib
    monkeypatch.setattr(a.execution,'writer_lock',lambda p:contextlib.nullcontext())
    m={'plan':{'lanes':2,'minimum_free_bytes':0},'lanes':[{'path':str(tmp_path/'lane0')},{'path':str(tmp_path/'lane1')}]}
    monkeypatch.setattr(a,'read_freeze',lambda p:(m,{}));monkeypatch.setattr(a,'read_contract',lambda:None)
    monkeypatch.setattr(a,'SOURCES',())
    monkeypatch.setattr(a.execution,'read_header',lambda p:({'manifest_sha256':'x'},[{'index':0},{'index':1}]))
    monkeypatch.setattr(a.execution,'read_events',lambda *x:[])
    monkeypatch.setattr(a,'strict_json',lambda p:{});monkeypatch.setattr(a,'validate_document',lambda p:None)
    calls=[]
    def fail(path,i):
        calls.append((path.name,i));raise ValueError('synthetic failure')
    monkeypatch.setattr(a.execution,'run',fail)
    with pytest.raises(ValueError,match='synthetic failure'):a.run(tmp_path/'run-manifest.json')
    assert calls and all(i==0 for _,i in calls)


def test_order_check_rejects_reordering_or_second_attempts_even_if_events_are_well_formed():
    assert a.ordered_single_attempts([event('started',0),event('finished',0),event('started',1)])
    assert not a.ordered_single_attempts([event('started',1),event('finished',1),event('started',0)])
    assert not a.ordered_single_attempts([event('started',0,attempt=2)])


def test_real_runner_executes_both_full_lanes_on_success(tmp_path,monkeypatch):
    import contextlib
    monkeypatch.setattr(a.execution,'writer_lock',lambda p:contextlib.nullcontext())
    m={'plan':{'lanes':2,'minimum_free_bytes':0},'lanes':[{'path':str(tmp_path/'lane0')},{'path':str(tmp_path/'lane1')}]}
    monkeypatch.setattr(a,'read_freeze',lambda p:(m,{}));monkeypatch.setattr(a,'read_contract',lambda:None)
    monkeypatch.setattr(a.execution,'read_header',lambda p:({'manifest_sha256':'x'},[{'index':0},{'index':1}]))
    monkeypatch.setattr(a.execution,'read_events',lambda *x:[])
    monkeypatch.setattr(a,'strict_json',lambda p:{});monkeypatch.setattr(a,'validate_document',lambda p:None);monkeypatch.setattr(a,'SOURCES',())
    calls=[]
    def success(path,i):
        calls.append((path.name,i));return {'outcome':'succeeded'}
    monkeypatch.setattr(a.execution,'run',success);a.run(tmp_path/'run-manifest.json')
    assert sorted(calls)==[('lane0',0),('lane0',1),('lane1',0),('lane1',1)]


@pytest.mark.parametrize('absolute',[False,True])
def test_freeze_reader_normalizes_cli_path_before_checking_bound_absolute_lanes(absolute,monkeypatch):
    from scripts import audit_selfplay_admission as audit
    path=Path('tmp/example-campaign/run-manifest.json');expected=path.resolve()
    def inspect(actual):
        assert actual==expected and actual.is_absolute()
        raise ValueError('normalized before verification')
    monkeypatch.setattr(audit,'verify_manifest',inspect)
    with pytest.raises(ValueError,match='normalized before verification'):
        a.read_freeze(expected if absolute else path)
