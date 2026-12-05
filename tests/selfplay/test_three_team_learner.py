"""Three-team learner scope, clock/recovery and launch-authority regressions."""
import copy
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
from collections import Counter
import pytest
import torch

from src.doubles.selfplay import archival_contract as archive, session_checkpoint
from src.doubles.selfplay import three_team_learner as learner
from src.doubles.selfplay import three_team_learner_diagnostic as diagnostic
from src.doubles.selfplay import three_team_learner_pilot as pilot
from src.doubles.selfplay.batched_pilot import optimizer_for
from src.doubles.selfplay.coordinate_policy import CoordinateModel, collector, resume_checkpoint, FEATURE_VERSION
from src.doubles.selfplay.provenance import digest, file_hash, write_json
from src.doubles.selfplay.restricted_capability import ROOT
from src.doubles.selfplay.smoke_model import seed_runtime, parameter_hash
from src.doubles.selfplay.three_team_adapter import ThreeTeamTrainingPool


def test_frozen_schedule_exact_balanced_unique_disjoint():
    c=learner.configuration();rows=learner.schedules(c)
    assert [len(rows[k]) for k in ('training','diagnostic','benchmark','evaluation')]==[144,18,18,36]
    for chunk in (rows['training'][:72],rows['training'][72:],rows['diagnostic'],rows['benchmark']):
        counts=Counter((r['mode'],*r['teams']) for r in chunk)
        assert len(counts)==18 and len(set(counts.values()))==1
    assert len({(r['mode'],*r['teams'],r['learner_side']) for r in rows['evaluation']})==36
    assert rows==learner.schedules(c)
    allrows=sum(rows.values(),[])
    assert len({r['id'] for r in allrows})==216
    assert len({tuple(r['seed']) for r in allrows})==216


def test_transport_key_order_does_not_change_full_trajectory_comparison():
    from src.doubles.selfplay.rollout_storage import dumps
    a={'actor':{'value':.123,'state':3},'reward':1}
    b={'reward':1,'actor':{'state':3,'value':.123}}
    assert dumps(a)!=dumps(b)
    assert diagnostic.matching_trajectories([a],[b])==[digest(a)]
    b['actor']['value']+=1e-9
    with pytest.raises(ValueError,match='full neural'):
        diagnostic.matching_trajectories([a],[b])


@pytest.fixture(scope='module')
def domain():
    m=learner.assets();seed_runtime(2026102501)
    return m,CoordinateModel(m[1]['model'],m[-1]).eval()


@pytest.fixture(scope='module')
def game(domain):
    (c,old,coords,cap,admission,_,_,_),model=domain
    rows=learner.schedules(c)['diagnostic'][-1:]
    with ThreeTeamTrainingPool(cap,1,admission=admission) as pool:
        batch=collector(pool,cap.team_ids,model,rows,maximum_batch=2,training=True)
        games=batch.finish()
    return games[0],batch.policy.version


def test_third_team_both_modes_encoding_probabilities_gae_and_coordinates(domain,game):
    data,model=domain;g,version=game
    assert learner.schedules(data[0])['diagnostic'][-1]['teams']==[2,2]
    samples,checks=diagnostic.checked_samples([g],model,version,data[1])
    assert len(samples)==g['actor_decisions'] and checks['maximum_gae_error']<1e-10
    assert diagnostic.coordinate_audit([g])['actors']==g['actor_decisions']
    assert parameter_hash(model)==version


@pytest.mark.parametrize('change', ['cutoff','count','bool-candidate','negative-boundary','same-boundary',
    'wrong-phase','nan-log','infinite-value','nonterminal-next','wrong-side','version','raw-chain'])
def test_corrupt_or_censored_learner_input_rejected(domain,game,change):
    data,model=domain;original,version=game;g=copy.deepcopy(original);t=g['trajectories'][0][0]
    if change=='cutoff':g.update(complete=False,terminated=False,truncated=True)
    elif change=='count':g['actor_decisions']+=1
    elif change=='bool-candidate':t['candidate']=True
    elif change=='negative-boundary':t['boundary']=-1
    elif change=='same-boundary':g['trajectories'][0][1]['boundary']=t['boundary']
    elif change=='wrong-phase':t['phase']='wait'
    elif change=='nan-log':t['old_log_probability']=float('nan')
    elif change=='infinite-value':t['old_value']=float('inf')
    elif change=='nonterminal-next':g['trajectories'][0][-1]['next_actor']['phase']='move'
    elif change=='wrong-side':t['side']=1
    elif change=='version':t['policy_version']='another'
    else:t['next_actor']['revision']+=1
    with pytest.raises(ValueError):diagnostic.checked_samples([g],model,version,data[1])


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_three_team_live_session_restores_nonempty_optimizer_and_player_rng(domain,tmp_path,device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    data,initial=domain;c,old,coords,cap,admission,_,_,_=data
    seed_runtime(771);model=copy.deepcopy(initial).to(device);optimizer=optimizer_for(model,old)
    # Explicit synthetic fixture gradient; never uses a battle reward/sample.
    optimizer.zero_grad();sum(p.square().sum() for p in model.parameters()).backward();optimizer.step()
    assert optimizer.state
    hashes={n:file_hash(ROOT/n) for n in ('src/doubles/selfplay/coordinate_policy.py','src/doubles/selfplay/three_team_learner.py')}
    ct={'sources':hashes,'source_digest':digest(hashes),'feature_version':FEATURE_VERSION,'device':device}
    rows=learner.schedules(c)['diagnostic'][7:11]
    with ThreeTeamTrainingPool(cap,2,admission=admission) as pool:
        batch=collector(pool,cap.team_ids,model,rows,maximum_batch=4,training=True)
        for _ in range(3):batch.tick()
        path=session_checkpoint.save(tmp_path/'live',model,optimizer,batch,ct,{'round':0})
        expected=batch.finish();target=diagnostic.state_target(model,optimizer,batch)
    other=copy.deepcopy(initial).to(device);opt=optimizer_for(other,old)
    with ThreeTeamTrainingPool(cap,2,admission=admission) as pool:
        resumed,_=resume_checkpoint(path,file_hash(path),other,opt,pool,ct)
        assert resumed.finish()==expected
        assert diagnostic.state_target(other,opt,resumed)==target


def test_runtime_acceptance_cannot_authorize_learner_pilot(tmp_path,monkeypatch):
    # Isolate authority checks: the runtime receipt lacks the learner schema.
    m={'source_digest':'x','admission':{'path':'a','sha256':'b'},'team_ids':['a','b','c']}
    monkeypatch.setattr(learner,'load_plan',lambda *a:(m,None,None,None))
    diagnostic_path=tmp_path/'diagnostic.json';review_path=ROOT/'tmp/p3bg-independent-review-01/acceptance/run-manifest.json'
    d={'schema':'three-team-learner-diagnostic-v1','passed':True,'plan':{'path':str((tmp_path/'plan').resolve()),'sha256':'x'},
        'source_digest':'x','optimizer_steps':0,'training_credit':0,**{k:True for k in ('resume_pass','reference_pass','benchmark_pass','tasks_pass')}}
    write_json(diagnostic_path,d)
    monkeypatch.setattr(learner.archive,'manifest',lambda p:d if p==diagnostic_path else archive.strict_json(p))
    monkeypatch.setattr(learner,'binding',lambda p:d['plan'] if p==tmp_path/'plan' else {'path':str(p),'sha256':file_hash(p)})
    with pytest.raises((ValueError,KeyError)):
        learner.accepted_review(tmp_path/'plan','x',diagnostic_path,file_hash(diagnostic_path),review_path,file_hash(review_path),tmp_path/'out')
    assert not (tmp_path/'out').exists()


@pytest.mark.parametrize('field,value',[('accepted',False),('bounded_pilot_allowed',False),('learner_scaling_allowed',True),
    ('source_digest','drift'),('team_ids',['a','b']),('unique_training_games',145),('unique_training_games',True),
    ('evaluation_backend_executions',143),('canonical_output','elsewhere'),('schema','runtime-only')])
def test_review_scope_or_reuse_drift_rejected(tmp_path,monkeypatch,field,value):
    plan=tmp_path/'plan';plan.write_text('plan');dp=tmp_path/'d';rp=tmp_path/'r';out=tmp_path/'out'
    from src.doubles.selfplay.campaign_preparation import binding
    m={'source_digest':'s','team_ids':['a','b','c'],'admission':{'path':'a','sha256':'b'}}
    d={'schema':'three-team-learner-diagnostic-v1','passed':True,'plan':binding(plan),'source_digest':'s',
        'optimizer_steps':0,'training_credit':0,**{k:True for k in ('resume_pass','reference_pass','benchmark_pass','tasks_pass')}}
    write_json(dp,d)
    r={'schema':'independent-three-team-learner-review-v1','accepted':True,'bounded_pilot_allowed':True,
        'learner_scaling_allowed':False,'plan':binding(plan),'diagnostic':binding(dp),'source_digest':'s',
        'admission':m['admission'],'team_ids':m['team_ids'],'unique_training_games':144,
        'evaluation_backend_executions':144,'canonical_output':str(out.resolve()),'report':binding(plan)}
    r[field]=value;write_json(rp,r)
    monkeypatch.setattr(learner,'load_plan',lambda *a:(m,None,None,None))
    monkeypatch.setattr(learner.archive,'manifest',archive.strict_json)
    with pytest.raises(ValueError):learner.accepted_review(plan,file_hash(plan),dp,file_hash(dp),rp,file_hash(rp),out)
    assert not out.exists()


def test_pilot_rejects_before_any_native_or_optimizer_execution(monkeypatch,tmp_path):
    monkeypatch.setattr(pilot,'authority',lambda *a:(_ for _ in ()).throw(ValueError('Independent acceptance missing')))
    with pytest.raises(ValueError,match='Independent'):
        pilot.run(tmp_path/'out',None,None,None,None,None,None)
    assert not (tmp_path/'out').exists()


@pytest.mark.parametrize('drift',[False,True])
def test_pilot_binds_reviewed_torch_runtime_across_selected_device(tmp_path,monkeypatch,drift):
    runtime={'device':'cpu','torch':'reviewed','threads':1,'numpy':'reviewed','deterministic':True}
    write_json(tmp_path/'contract.json',{'runtime':runtime})
    diag=tmp_path/'run-manifest.json';diag.write_text('diagnostic');review=tmp_path/'review';review.write_text('review')
    current=dict(runtime,device='cuda')
    if drift:current['torch']='changed'
    monkeypatch.setattr(pilot,'contract',lambda *a:{'runtime':current})
    d={'benchmark':{'recommended_device':'cuda','recommended_width':6}}
    if drift:
        with pytest.raises(ValueError,match='environment changed'):pilot.pilot_contract({},d,None,diag,review)
    else:assert pilot.pilot_contract({},d,None,diag,review)['runtime']['device']=='cuda'


def test_exact_review_reader_accepts_only_one_canonical_output(tmp_path,monkeypatch):
    from src.doubles.selfplay.campaign_preparation import binding
    plan=tmp_path/'plan';plan.write_text('plan');dp=tmp_path/'d';rp=tmp_path/'r';out=tmp_path/'approved'
    m={'source_digest':'s','team_ids':['a','b','c'],'admission':{'path':'a','sha256':'b'}}
    d={'schema':'three-team-learner-diagnostic-v1','passed':True,'plan':binding(plan),'source_digest':'s',
        'optimizer_steps':0,'training_credit':0,**{k:True for k in ('resume_pass','reference_pass','benchmark_pass','tasks_pass')}}
    write_json(dp,d)
    r={'schema':'independent-three-team-learner-review-v1','accepted':True,'bounded_pilot_allowed':True,
        'learner_scaling_allowed':False,'plan':binding(plan),'diagnostic':binding(dp),'source_digest':'s',
        'admission':m['admission'],'team_ids':m['team_ids'],'unique_training_games':144,
        'evaluation_backend_executions':144,'canonical_output':str(out.resolve()),'report':binding(plan)}
    write_json(rp,r);monkeypatch.setattr(learner,'load_plan',lambda *a:(m,None,None,None))
    monkeypatch.setattr(learner.archive,'manifest',archive.strict_json)
    assert learner.accepted_review(plan,file_hash(plan),dp,file_hash(dp),rp,file_hash(rp),out)==(m,d,r)
    with pytest.raises(ValueError,match='Separate'):
        learner.accepted_review(plan,file_hash(plan),dp,file_hash(dp),rp,file_hash(rp),tmp_path/'copied-job')
    assert not out.exists()


def test_plan_closure_contains_launch_audit_and_previous_runtime(domain):
    data,_=domain;cap=data[3];hashes=learner.sources(cap)
    assert all(hashes[k]==v for k,v in cap._document['sources'].items())
    assert learner.EXTRA <= set(hashes)
    assert {'src/doubles/selfplay/smoke_ppo.py','src/doubles/selfplay/coordinate_policy.py',
        'src/doubles/selfplay/session_checkpoint.py','src/doubles/selfplay/validation_sources.py'} <= set(hashes)


def test_real_plan_preparation_freezes_toy_inputs_and_reload_checks(domain,tmp_path):
    result=learner.prepare(tmp_path/'plan')
    m,rows,cap,admission=learner.load_plan(result,file_hash(result))
    assert len(m['frozen_runtime_sources'])==320
    assert rows==learner.schedules(m['design'])
    for name in learner.FIXTURES:
        assert file_hash(result.parent/'data'/Path(name).name)==m['fixture_inputs'][name]['sha256']
    altered=result.parent/'data'/Path(learner.FIXTURES[0]).name
    altered.write_text('drift')
    with pytest.raises(ValueError):learner.load_plan(result,file_hash(result))


def test_collection_timer_includes_initial_resets_but_excludes_audits(monkeypatch,tmp_path):
    from types import SimpleNamespace as NS
    from src.doubles.selfplay import smoke_model
    clock=[0.]
    def advance(seconds):clock[0]+=seconds
    monkeypatch.setattr(diagnostic.time,'perf_counter',lambda:clock[0])
    monkeypatch.setattr(diagnostic,'seed_runtime',lambda *a:None)
    monkeypatch.setattr(diagnostic.torch.cuda,'is_available',lambda:False)
    class Model:
        config={}
        def to(self,*a):return self
        def eval(self):return self
        def zero_grad(self,**k):pass
        def __call__(self,*a):
            return (torch.zeros(1,2,requires_grad=True),torch.zeros(1,requires_grad=True),torch.zeros(1,requires_grad=True))
    monkeypatch.setattr(diagnostic,'CoordinateModel',lambda *a:Model())
    class Pool:
        def __init__(self,*a,**k):pass
        def __enter__(self):return self
        def __exit__(self,*a):advance(7)
        def reset_training(self,*a,**k):advance(1);return [NS(actor='visible')]
    monkeypatch.setattr(diagnostic,'ThreeTeamTrainingPool',Pool)
    monkeypatch.setattr(diagnostic,'canonical',lambda a:NS(actor=a))
    monkeypatch.setattr(smoke_model,'encode',lambda *a:None)
    monkeypatch.setattr(diagnostic,'collate',lambda *a:None)
    def build(*a,**k):advance(4);return NS(policy=NS(version='v',metrics={}))
    monkeypatch.setattr(diagnostic,'collector',build)
    game={'boundaries':2,'actor_decisions':2,'trajectories':[[{'old_log_probability':-1,'old_value':0}]]}
    def end(*a):advance(10);return [game],10
    monkeypatch.setattr(diagnostic,'finish',end)
    def write(*a):advance(15);return [{'semantic_sha256':'same'}]
    monkeypatch.setattr(diagnostic,'write_games',write)
    def check(*a):advance(20);return [NS(encoded=None)],{}
    monkeypatch.setattr(diagnostic,'checked_samples',check)
    monkeypatch.setattr(diagnostic,'write_json',lambda *a:None)
    m={'design':{'seed':1,'pool_width':6,'maximum_inference_batch':12},
        'learner':{'model':{},'no_update_log_ratio_tolerance':.0005},'vocabulary':{}}
    rows=[{'teams':[0,0],'seed':[1,2,3,4],'mode':'cts','permutations':None}]
    result=diagnostic.benchmark(tmp_path/'bench',m,rows,NS(team_ids=['t']),None)
    assert [r['collection_seconds'] for r in result['measurements']]==[14,14]
