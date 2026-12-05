"""Coverage, authority, common timing scopes and full synthetic orchestration."""
from pathlib import Path
from types import SimpleNamespace
import copy,json
import pytest
import scripts.review_gated_selfplay_representative_benchmark as F
from src.doubles.selfplay.diversity_sampling import schedule,block_allocation
from src.doubles.selfplay.provenance import digest,write_json


def proposal():
    return {'schema':F.PROPOSAL_SCHEMA,'execution_allowed':False,'weights':F.WEIGHTS,'schedule_seed':F.SEED,
        'unique_games':128,'maximum_executions':256,'shard_size':8,'maximum_attempts_per_shard':1,'configurations':[2,4],
        'timing_protocol':F.TIMING_PROTOCOL,'timing_protocol_digest':digest(F.TIMING_PROTOCOL),'source_digest':'source',
        'measured_basis':{'path':'basis','sha256':'MOCK'},'comparator_candidate_used_by_runtime':False,
        **{k:False for k in (*F.DENIALS,'validation_credit','admission')}}


def approval():
    p=proposal()
    return {'schema':F.ACCEPTANCE_SCHEMA,'accepted':True,'proposal':{'path':'proposal','sha256':'MOCK'},
        'source_digest':p['source_digest'],'timing_protocol_digest':p['timing_protocol_digest'],'reviewed_measured_basis':p['measured_basis'],
        'unique_games':128,'maximum_executions':256,'maximum_lanes':4,'shard_size':8,'maximum_attempts_per_shard':1,
        'configurations':[2,4],'only_bounded_benchmark':True,**{k:False for k in (*F.DENIALS,'validation_credit','admission')}}


def authority(monkeypatch,p,r):
    monkeypatch.setattr(F,'source_guard',lambda p:None)
    monkeypatch.setattr(F,'verify_manifest',lambda path:p if str(path)=='proposal' else r)
    monkeypatch.setattr(F,'binding',lambda path:{'path':'proposal','sha256':'MOCK'})


def test_full_missing_strata_and_fresh_seeds():
    first=schedule(F.WEIGHTS,F.SEED);excluded=[r['construction_seed'] for r in first['games']]
    second=schedule(F.WEIGHTS,F.SEED,excluded)
    assert F.coverage(first['games'])==F.coverage(second['games'])
    assert not set(map(tuple,excluded))&{tuple(r['construction_seed']) for r in second['games']}
    assert sum(F.WEIGHTS.values())==128
    for policy in F.WEIGHTS:
        assert {r['mode'] for r in first['games'] if r['policy']==policy}=={'cts','ots'}


@pytest.mark.parametrize('lanes',[2,4])
def test_actual_eight_game_blocks_and_exact_disjoint_lane_capacity(lanes):
    rows=schedule(F.WEIGHTS,F.SEED)['games'];costs={policy:i+1 for i,policy in enumerate(F.WEIGHTS)}
    parts,loads,ordered=block_allocation(rows,lanes,costs,8)
    assert all(len(part)==128//lanes//8 and all(len(block)==8 for block in part) for part in parts)
    assert sorted(r['id'] for r in ordered)==list(range(128))


@pytest.mark.parametrize('bad',['mode','teams','duplicate','seed'])
def test_incomplete_or_duplicate_coverage_rejected(bad):
    rows=schedule(F.WEIGHTS,F.SEED)['games'];r=next(r for r in rows if r['policy']=='uniform' and r['mode']=='ots')
    if bad=='mode':r['mode']='cts'
    elif bad=='teams':r['teams']=[5,5]
    elif bad=='duplicate':r['id']=rows[0]['id']
    else:r['construction_seed']=rows[0]['construction_seed']
    with pytest.raises(ValueError):F.coverage(rows)


def test_missing_review_has_no_output_or_host(tmp_path,monkeypatch):
    authority(monkeypatch,proposal(),approval())
    monkeypatch.setattr(F,'run_host',lambda *a:pytest.fail('No process before review'))
    with pytest.raises(ValueError,match='Separate representative'):
        F.run(tmp_path/'absent',Path('proposal'),None)
    assert not (tmp_path/'absent').exists()


@pytest.mark.parametrize('key,value',[
    ('schema','independent-timed-four-lane-benchmark-acceptance-v1'),('accepted',False),('maximum_executions',8192),
    ('maximum_lanes',8),('shard_size',4),('maximum_attempts_per_shard',True),('unique_games',32),('configurations',[4]),
    ('source_digest','old'),('timing_protocol_digest','old'),('reviewed_measured_basis',{}),
    ('long_campaign_allowed',True),('third_team_admission_allowed',True),('learner_scaling_allowed',True),
    ('validation_credit',True),('admission',True)])
def test_wrong_scope_review_rejected(monkeypatch,key,value):
    r=approval();r[key]=value;authority(monkeypatch,proposal(),r)
    with pytest.raises(ValueError,match='does not authorize'):F.require_review(Path('proposal'),Path('mock-review'))


@pytest.mark.parametrize('key,value',[('unique_games',8192),('maximum_attempts_per_shard',True),('comparator_candidate_used_by_runtime',True),('execution_allowed',True)])
def test_scope_cannot_be_expanded_in_proposal(monkeypatch,key,value):
    p=proposal();p[key]=value;authority(monkeypatch,p,approval())
    with pytest.raises(ValueError,match='Exact closed'):F.require_review(Path('proposal'),Path('mock-review'))


def test_exact_authority_check_only(monkeypatch):
    p=proposal();authority(monkeypatch,p,approval())
    assert F.require_review(Path('proposal'),Path('mock-review'))==p


def test_common_group_timer_includes_executor_skew_not_audits(monkeypatch):
    clock=SimpleNamespace(seconds=0.)
    class Executor:
        def __init__(self,**kw):assert kw=={'max_workers':4}
        def __enter__(self):clock.seconds+=2.;return self
        def submit(self,*a):return SimpleNamespace(done=lambda:True,result=lambda:{'seconds':4.,'exit_code':0})
        def __exit__(self,*a):clock.seconds+=10.
    monkeypatch.setattr(F,'time',SimpleNamespace(perf_counter=lambda:clock.seconds))
    monkeypatch.setattr(F,'ThreadPoolExecutor',Executor)
    r=F.execute_group([(Path(str(i)),Path('mock-job')) for i in range(4)])
    clock.seconds+=100
    assert r['host_group_seconds']==12. and max(c['seconds'] for c in r['commands'])==4.


def exercise(tmp_path,monkeypatch,*,audit_seconds=20.,failure=None):
    clock=SimpleNamespace(seconds=0.);rows=schedule(F.WEIGHTS,F.SEED)['games']
    write_json(tmp_path/'schedule.json',{'games':rows})
    for lanes in (2,4):
        parts,loads,ordered=block_allocation(rows,lanes,{p:1. for p in F.WEIGHTS},8)
        write_json(tmp_path/f'allocation-{lanes}.json',{'lane_ids':[[r['id'] for block in part for r in block] for part in parts],
            'interleaved_ids':[r['id'] for r in ordered]})
    bind=lambda path:{'path':str(path),'sha256':'MOCK'}
    p={'parent':bind(tmp_path/'parent'),'measured_basis':bind(tmp_path/'basis'),'build':bind(tmp_path/'build'),
        'artifacts':{n:bind(tmp_path/n) for n in ('schedule.json','allocation-2.json','allocation-4.json')}}
    def create(folder,freeze):
        folder.mkdir();(folder/'assessment').mkdir();samples=[{'id':r['id']} for r in json.loads((folder.parent/'schedule.json').read_text())['games']]
        if failure=='missing-both-samples':samples=samples[:-1]
        for name in ('historical-samples.json','extension-samples.json'):write_json(folder/'assessment'/name,samples)
        return folder/'job.json'
    def execute(jobs):
        if failure=='host':raise ValueError('mock host failure')
        seconds=100. if len(jobs)==1 else 60.;clock.seconds+=seconds
        return {'host_group_seconds':seconds,'commands':[{'exit_code':0} for _ in jobs]}
    def audit(folder,count):
        clock.seconds+=audit_seconds
        rs=json.loads((folder/'schedule.json').read_text())['games'];assert len(rs)==count
        games={r['id']:str(r['id']) for r in rs}
        if failure=='trajectory' and folder.parent.name=='lanes-4':games[next(iter(games))]='changed'
        return {'games':games,'boundaries':len(rs)*2}
    monkeypatch.setattr(F,'time',SimpleNamespace(perf_counter=lambda:clock.seconds,time_ns=lambda:0))
    for key,value in {'require_review':lambda *a:p,'binding':bind,'require_binding':lambda r:Path(r['path']),
        'fresh_output':lambda path:path.resolve(),'prepare_bounded':lambda *a:Path('mock'),
        'create':create,'execute_group':execute,'audit_case':audit,'source_guard':lambda *a:None,
        'historical_evaluate':lambda s:{'count':len(s)},'evaluate':lambda s:{'count':len(s)}}.items():
        monkeypatch.setattr(F,key,value)
    out=tmp_path/'mock-run';result=F.run(out,tmp_path/'proposal',tmp_path/'mock-NOT-ACCEPTANCE')
    return json.loads(result.read_text()),json.loads((out/'lanes-4/timing.json').read_text())


@pytest.mark.parametrize('seconds',[5.,20.])
def test_actual_orchestration_joins_all_cases_and_keeps_timing_separate(tmp_path,monkeypatch,seconds):
    m,t=exercise(tmp_path,monkeypatch,audit_seconds=seconds)
    assert m['unique_games']==128 and m['executions']==256 and m['speedup_two_over_four']==100./60.
    assert m['validation_credit'] is m['admission'] is m['long_campaign_started'] is False
    assert t['host_group_seconds']==60. and t['post_run_audit_seconds']==seconds*4


@pytest.mark.parametrize('failure',['host','missing-both-samples','trajectory'])
def test_incomplete_or_failed_execution_never_promoted(tmp_path,monkeypatch,failure):
    with pytest.raises(ValueError):exercise(tmp_path,monkeypatch,failure=failure)
    assert not (tmp_path/'mock-run/run-manifest.json').exists()
