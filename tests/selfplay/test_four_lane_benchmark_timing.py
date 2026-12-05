"""Real bridge orchestration, fake hosts/clock: no subprocesses or battles."""
from pathlib import Path
from types import SimpleNamespace
import json
import pytest

import scripts.review_gated_selfplay_four_lane_timing as F
from src.doubles.selfplay.provenance import digest, write_json


def proposal():
    return {'schema':F.PROPOSAL_SCHEMA,'execution_allowed':False,
        'games':32,'lanes':4,'shard_size':4,'maximum_attempts_per_shard':1,'source_digest':'source',
        'timing_protocol':F.TIMING_PROTOCOL,'timing_protocol_digest':digest(F.TIMING_PROTOCOL),
        'long_campaign_allowed':False,'third_team_admission_allowed':False,'learner_scaling_allowed':False}


def approval():
    return {'schema':F.ACCEPTANCE_SCHEMA,'accepted':True,'proposal':{'binding':'proposal'},
        'source_digest':'source','timing_protocol_digest':digest(F.TIMING_PROTOCOL),
        'only_bounded_benchmark':True,'maximum_games':32,'maximum_lanes':4,
        'long_campaign_allowed':False,'third_team_admission_allowed':False,'learner_scaling_allowed':False}


def authority(monkeypatch,m,r):
    monkeypatch.setattr(F,'verify_manifest',lambda p:m if str(p)=='proposal.json' else r)
    monkeypatch.setattr(F,'source_guard',lambda p:None)
    monkeypatch.setattr(F,'binding',lambda p:{'binding':'proposal'})


def test_no_review_cannot_prepare_jobs_or_create_output(tmp_path,monkeypatch):
    authority(monkeypatch,proposal(),approval())
    monkeypatch.setattr(F,'prepare_bounded',lambda *a:pytest.fail('Jobs must not be prepared'))
    monkeypatch.setattr(F,'run_host',lambda *a:pytest.fail('Host must not launch'))
    out=tmp_path/'absent'
    with pytest.raises(ValueError,match='Separate independent review'):
        F.run(out,Path('proposal.json'),None)
    assert not out.exists()


@pytest.mark.parametrize('key,value',[
    ('accepted',False),('source_digest','other'),('timing_protocol_digest','old'),
    ('maximum_games',33),('maximum_lanes',5),('only_bounded_benchmark',False),
    ('long_campaign_allowed',True),('third_team_admission_allowed',True),('learner_scaling_allowed',True),
    ('schema','independent-four-lane-benchmark-acceptance-v1'),('proposal',{'binding':'other'})])
def test_acceptance_must_bind_exact_timed_revision(monkeypatch,key,value):
    m=proposal();r=approval();r[key]=value;authority(monkeypatch,m,r)
    with pytest.raises(ValueError,match='does not authorize'):
        F.require_review(Path('proposal.json'),Path('mock-review.json'))


@pytest.mark.parametrize('key,value',[
    ('schema','review-required-four-lane-benchmark-proposal-v1'),('timing_protocol',{}),
    ('timing_protocol_digest','old'),('execution_allowed',True),('games',8192),('lanes',2),
    ('maximum_attempts_per_shard',2),('long_campaign_allowed',True)])
def test_wrong_proposal_scope_rejected(monkeypatch,key,value):
    m=proposal();m[key]=value;authority(monkeypatch,m,approval())
    with pytest.raises(ValueError,match='Exact closed'):
        F.require_review(Path('proposal.json'),Path('mock-review.json'))


def test_exact_review_authority_check_only(monkeypatch):
    m=proposal();authority(monkeypatch,m,approval())
    assert F.require_review(Path('proposal.json'),Path('mock-review.json'))==m


@pytest.mark.parametrize('name',[F.SELF,F.TEST])
def test_actual_source_guard_rejects_rebound_source_drift(tmp_path,monkeypatch,name):
    import src.doubles.selfplay.diversity_coverage_execution as execution
    from src.doubles.selfplay.provenance import file_hash
    source=tmp_path/name;source.parent.mkdir(parents=True);source.write_text('before')
    m=proposal();m['sources']={name:file_hash(source)};m['source_digest']=digest(m['sources'])
    monkeypatch.setattr(execution,'ROOT',tmp_path)
    monkeypatch.setattr(F,'verify_manifest',lambda p:m)
    source.write_text('after')
    with pytest.raises(ValueError,match='Frozen source drift'):
        F.require_review(Path('proposal.json'),None)


def exercise(tmp_path,monkeypatch,*,audit_seconds=20.,guard_seconds=7.,preparation_seconds=0.,launch_skew=0.,failure=None,baseline_seconds=80.):
    """Invoke actual run() and strict joins; only external work is substituted."""
    clock=SimpleNamespace(seconds=0.)
    parts=[list(range(i*8,(i+1)*8)) for i in range(4)]
    samples=[{'id':i} for i in range(32)]
    write_json(tmp_path/'allocation.json',{'lane_ids':parts})
    write_json(tmp_path/'schedule.json',{'games':samples})
    baseline={'games':{str(i):str(i) for i in range(32)},'historical':{'count':32},'extension':{'count':32},
        'historical_samples_sha256':digest(samples),'extension_samples_sha256':digest(samples)}
    if failure in baseline:baseline[failure]='mismatch'
    write_json(tmp_path/'baseline.json',baseline)
    bind=lambda p:{'path':str(p),'sha256':'MOCK'}
    m={'contract':bind(tmp_path/'contract.json'),'paired_benchmark':bind(tmp_path/'paired.json')}
    c={'artifacts':{'benchmark.json':{'path':str(tmp_path/'schedule.json')}},'build':{'path':'MOCK'}}
    paired={'cases':{name:{'audit':{'path':str(tmp_path/'baseline.json')},'seconds':baseline_seconds}
        for name in ('strided-two','balanced-two')}}
    def check(*a):
        clock.seconds+=preparation_seconds
        return m
    def create(out,freeze):
        out.mkdir();(out/'assessment').mkdir();i=int(out.parent.name.split('-')[1]);s=[{'id':j} for j in parts[i]]
        for name in ('historical-samples.json','extension-samples.json'):write_json(out/'assessment'/name,s)
        return out/'job.json'
    def host(folder,job):
        if failure=='host-exception':raise ValueError('host exception')
        return {'seconds':4.,'exit_code':failure if type(failure) in (int,bool) else 0,'mock':True}
    def audit(folder):
        clock.seconds+=audit_seconds/4
        if failure=='audit':raise ValueError('audit mismatch')
        i=int(folder.name.split('-')[1]);result={j:str(j) for j in parts[i]}
        if failure=='duplicate':result[0]='0'
        return {'games':result}
    def guard(m):
        clock.seconds+=guard_seconds
        if failure=='source':raise ValueError('source changed')
    class Executor:
        def __init__(self,**kwargs):assert kwargs=={'max_workers':4}
        def __enter__(self):clock.seconds+=launch_skew;return self
        def submit(self,fn,*args):
            result=fn(*args)
            return SimpleNamespace(done=lambda:True,result=lambda:result)
        def __exit__(self,*args):clock.seconds+=10.
    monkeypatch.setattr(F,'time',SimpleNamespace(perf_counter=lambda:clock.seconds,time_ns=lambda:0,
        sleep=lambda _:pytest.fail('No real wait required')))
    for name,value in {'require_review':check,'binding':bind,'read_contract':lambda p:c,'verify_manifest':lambda p:paired,
            'prepare_bounded':lambda *a:tmp_path/'mock-freeze','create':create,'run_host':host,'audit_eight':audit,
            'historical_evaluate':lambda s:{'count':len(s)},'evaluate':lambda s:{'count':len(s)},
            'source_guard':guard,'ThreadPoolExecutor':Executor,'fresh_output':lambda p:p.resolve()}.items():
        monkeypatch.setattr(F,name,value)
    out=tmp_path/'mock-run'
    result=F.run(out,tmp_path/'proposal.json',tmp_path/'mock-authorization-NOT-ACCEPTANCE.json')
    return json.loads((out/'resource-and-parity.json').read_text()),json.loads(result.read_text())


@pytest.mark.parametrize('audit_seconds',[0.,20.,80.])
@pytest.mark.parametrize('guard_seconds',[0.,7.])
def test_audit_and_source_costs_never_change_host_timing(tmp_path,monkeypatch,audit_seconds,guard_seconds):
    r,m=exercise(tmp_path,monkeypatch,audit_seconds=audit_seconds,guard_seconds=guard_seconds)
    assert r['host_group_seconds']==10.
    assert r['post_run_audit_seconds']==audit_seconds
    assert r['post_run_source_verification_seconds']==guard_seconds
    assert r['orchestration_through_verification_seconds']==10.+audit_seconds+guard_seconds
    assert r['host_execution_comparison']['speedup_two_over_four']=={'strided-two':8.,'balanced-two':8.}
    assert 'seconds' not in r  # no ambiguous combined duration
    assert m['validation_credit'] is m['admission'] is m['long_campaign_started'] is False
    if audit_seconds==20 and guard_seconds==7:
        assert r['orchestration_through_verification_seconds']==37.  # independent reproduction


def test_common_timer_includes_launch_skew_and_excludes_preparation(tmp_path,monkeypatch):
    r,_=exercise(tmp_path,monkeypatch,preparation_seconds=3.,launch_skew=2.)
    assert r['preparation_seconds']==3.
    assert r['host_group_seconds']==12.
    assert max(c['seconds'] for c in r['commands'])==4.  # max-child substitute would be wrong
    assert r['phase_offsets_seconds']=={'entered':0.,'host_started':3.,'host_finished':15.,
        'audit_finished':35.,'source_verification_finished':42.}
    assert r['orchestration_through_verification_seconds']==42.


@pytest.mark.parametrize('failure',[1,True,'host-exception','audit','duplicate','games','historical','extension',
    'historical_samples_sha256','extension_samples_sha256','source'])
def test_failed_host_audit_or_source_never_seals_success(tmp_path,monkeypatch,failure):
    with pytest.raises(ValueError):exercise(tmp_path,monkeypatch,failure=failure)
    assert (tmp_path/'mock-run/started.json').exists()  # retain partial evidence
    assert not (tmp_path/'mock-run/run-manifest.json').exists()
    assert not (tmp_path/'mock-run/resource-and-parity.json').exists()


@pytest.mark.parametrize('seconds',[0.,-1.,float('inf'),float('nan'),True])
def test_invalid_baseline_timing_rejected(tmp_path,monkeypatch,seconds):
    with pytest.raises(ValueError,match='Positive finite'):
        exercise(tmp_path,monkeypatch,baseline_seconds=seconds)
    assert not (tmp_path/'mock-run/run-manifest.json').exists()
