"""Exact two-team admission boundary and transactional learner integration."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import random

import numpy as np
import pytest

from src.doubles.selfplay import restricted_capability as cap
from src.doubles.selfplay.general_observation import GeneralActorView
from src.doubles.selfplay.provenance import digest, file_hash, write_json
from src.doubles.selfplay.restricted_collector import collect_game, UniformPolicy, PolicyDecision
from src.doubles.selfplay.training_adapter import (RestrictedTrainingPool, LearnerView,
    JointChoice, OwnedSnapshot, StepResult, decode_pair)

ROOT = cap.ROOT


@pytest.fixture(scope='module')
def capability():
    row = json.loads((ROOT/'tmp/selfplay-p3ap-start-01/capability.json').read_text())
    return cap.RestrictedCapability(row['path'],row['sha256'])


@pytest.fixture
def pool(capability):
    with RestrictedTrainingPool(capability,width=2) as p:
        yield p


def reset(pool,capability,index=0,**kwargs):
    return pool.reset_validation(index,list(capability.team_ids),[201,302,403,504],**kwargs)


def choose(views,rng=None):
    return [v.select(rng.randrange(v.action_count) if rng else 0) if v.action_count else None for v in views]


def fingerprint(pool,index=0):
    return digest({'preview':pool._backend.preview_state_trusted(index),
        'stream':pool._backend.stream_trusted(index),'raw':pool._backend.future_trusted(index,1),
        'actors':[v.actor.as_json() for v in pool.views(index)]})


def test_certificate_is_separate_and_restricted(capability):
    d=capability._document
    assert len(capability.team_ids)==2 and d['training_admitted'] is False
    assert d['adapter_validation_allowed'] is True and len(d['sources'])>175
    assert d['operations']==cap.OPERATIONS and d['information_modes']==['cts','ots']
    old=json.loads(capability.build_path.read_text())
    assert old['native_training_teams_admitted']==0 and old['transition_backend'].endswith('unadmitted')


@pytest.mark.parametrize('field',['team_ids','build_path','path','sha256'])
def test_public_capability_bindings_are_read_only(capability,field):
    with pytest.raises(AttributeError):setattr(capability,field,None)


@pytest.mark.parametrize('teams',[(0,0),(1,0),(0,1),(1,1)])
@pytest.mark.parametrize('mode',['cts','ots'])
def test_complete_native_games_both_orientations_and_modes(capability,pool,teams,mode):
    game=collect_game(pool,0,[capability.team_ids[t] for t in teams],[201,302,403,504],
        [UniformPolicy(505),UniformPolicy(606)],information_mode=mode,maximum_boundaries=512,snapshot_stride=7)
    assert game['complete'] and game['terminated'] and not game['truncated']
    assert sum(game['rewards'])==0 and game['owned_snapshots']>0
    for side,trajectory in enumerate(game['trajectories']):
        assert trajectory[0]['phase']=='preview' and trajectory[-1]['terminated']
        assert sum(t['reward'] for t in trajectory)==game['rewards'][side]
        assert all(t['reward']==0 for t in trajectory[:-1])
        assert all(t['side']==side and t['episode']==trajectory[0]['episode'] for t in trajectory)
        assert trajectory[-1]['bootstrap_allowed'] is False
        assert all(t['candidate'] < len(t['actor']['preview_orders'] if t['phase']=='preview' else t['actor']['pairs']) for t in trajectory)


@pytest.mark.parametrize('mode',['cts','ots'])
def test_information_boundary_and_immutable_arrays(capability,pool,mode):
    views=reset(pool,capability,information_mode=mode)
    for v in views:
        a=v.actor
        assert len(a.observation['sheet'])==(6 if mode=='ots' else 0)
        assert not len(a.observation['foe']) and 'allocations' in a.observation
        context=json.loads(a.observation['context'].tobytes())
        assert set(context)=={'public','own_menu','terminal','own_status_ranges'}
        assert not {'seed','rng','gen5','future','diagnostic_truth','opponent_sets'} & set(context)
        assert not hasattr(a,'episode') and not hasattr(a,'_backend')
        with pytest.raises(TypeError):a.observation['rng']=np.array([1])
        with pytest.raises(ValueError):a.observation['own'].setflags(write=True)
        with pytest.raises(ValueError):a.preview_orders[0,0]=5
    result=pool.step(0,choose(views))
    assert result.rewards==(0,0) and not result.terminated


@pytest.mark.parametrize('change',['unknown','modified-set','mode','opponents','seed-bool','seed-range','seed-length','permutation'])
def test_rejected_reset_preserves_complete_state(capability,pool,change):
    reset(pool,capability);before=fingerprint(pool)
    ids=list(capability.team_ids);seed=[1,2,3,4];kwargs={}
    if change=='unknown':ids[0]='unknown'
    elif change=='modified-set':ids[0]={'species':'pikachu'}
    elif change=='mode':kwargs['information_mode']='perfect_information_diagnostic'
    elif change=='opponents':kwargs['opponent_pool']=[ids[0]]
    elif change=='seed-bool':seed[0]=True
    elif change=='seed-range':seed[0]=65536
    elif change=='seed-length':seed.pop()
    else:kwargs['permutations']=[[0]*6,list(range(6))]
    with pytest.raises(ValueError):pool.reset_validation(0,ids,seed,**kwargs)
    assert fingerprint(pool)==before


@pytest.mark.parametrize('change',['side','ticket','revision','phase','candidate-negative','candidate-bool','candidate-large','missing'])
def test_rejected_choices_preserve_complete_state(capability,pool,change):
    views=reset(pool,capability);choices=choose(views);before=fingerprint(pool)
    if change=='side':choices[1]=replace(choices[1],side=0)
    elif change=='ticket':choices[1]=replace(choices[1],ticket='stale')
    elif change=='revision':choices[1]=replace(choices[1],revision=1)
    elif change=='phase':choices[1]=replace(choices[1],phase='move')
    elif change=='candidate-negative':choices[1]=replace(choices[1],candidate=-1)
    elif change=='candidate-bool':choices[1]=replace(choices[1],candidate=True)
    elif change=='candidate-large':choices[1]=replace(choices[1],candidate=360)
    else:choices[1]=None
    with pytest.raises(ValueError):pool.step(0,choices)
    assert fingerprint(pool)==before


def test_reset_invalidates_old_tickets(capability,pool):
    views=reset(pool,capability);old=choose(views);fresh=reset(pool,capability)
    assert fresh[0].actor.revision==views[0].actor.revision and fresh[0].episode!=views[0].episode
    with pytest.raises(ValueError,match='Stale'):pool.step(0,old)


def test_error_after_native_mutation_rolls_back(capability,pool,monkeypatch):
    views=reset(pool,capability);before=fingerprint(pool)
    def fail(_):raise ValueError('projection failed')
    with monkeypatch.context() as ctx:
        ctx.setattr(pool,'_read',fail)
        with pytest.raises(ValueError,match='projection failed'):pool.step(0,choose(views))
    assert fingerprint(pool)==before


def test_failed_reset_projection_never_mutates_target(capability,pool,monkeypatch):
    reset(pool,capability);before=fingerprint(pool)
    with monkeypatch.context() as ctx:
        ctx.setattr(pool,'_views',lambda e:(_ for _ in ()).throw(ValueError('projection failed')))
        with pytest.raises(ValueError):reset(pool,capability)
    assert fingerprint(pool)==before


def test_owned_snapshot_restores_rng_and_invalidates_tickets(capability,pool):
    views=reset(pool,capability);before=fingerprint(pool);snap=pool.snapshot_trusted(0)
    first=pool.step(0,choose(views))
    restored=pool.restore_trusted(0,snap)
    assert fingerprint(pool)==before and restored[0].episode==views[0].episode
    with pytest.raises(ValueError,match='Stale'):pool.step(0,choose(views))
    repeated=pool.step(0,choose(restored))
    assert [v.actor.as_json() for v in first.views]==[v.actor.as_json() for v in repeated.views]
    clone=pool.restore_trusted(1,snap)
    assert clone[0].episode!=views[0].episode
    clone_result=pool.step(1,choose(clone))
    assert [v.actor.as_json() for v in first.views]==[v.actor.as_json() for v in clone_result.views]
    pool.release_snapshot(snap)
    with pytest.raises(ValueError,match='owned'):pool.restore_trusted(0,snap)
    with RestrictedTrainingPool(capability,width=1) as other:
        reset(other,capability)
        foreign=other.snapshot_trusted(0)
        with pytest.raises(ValueError,match='owned'):pool.restore_trusted(0,foreign)


def test_environment_resets_and_steps_have_independent_streams(capability,pool):
    first=reset(pool,capability);before=fingerprint(pool)
    other=pool.reset_validation(1,list(capability.team_ids)[::-1],[501,602,703,804])
    pool.step(1,choose(other))
    assert fingerprint(pool)==before
    r=pool.step(0,choose(first))
    assert not r.terminated


def test_cutoffs_are_censored_and_never_bootstrap_from_reset(capability,pool):
    game=collect_game(pool,0,list(capability.team_ids),[201,302,403,504],
                      [UniformPolicy(2),UniformPolicy(3)],maximum_boundaries=1)
    assert game['truncated'] and not game['complete'] and not game['terminated'] and game['rewards']==[0,0]
    for rows in game['trajectories']:
        assert rows[-1]['truncated'] and not rows[-1]['terminated']
        assert rows[-1]['next_actor']['phase']=='move'
    with pytest.raises(ValueError,match='cutoff'):pool.step(0,choose(pool.views(0)))
    reset(pool,capability)
    assert all(t[-1]['next_actor']['phase']=='move' for t in game['trajectories'])


def test_unreviewed_integration_cannot_train(capability,pool):
    reset(pool,capability);before=fingerprint(pool)
    with pytest.raises(ValueError,match='integration review'):pool.reset_training(0,list(capability.team_ids),[1,2,3,4])
    assert fingerprint(pool)==before


def test_own_request_struggle_maps_to_native_fifth_slot(capability,pool):
    v=pool.step(0,choose(reset(pool,capability))).views[0].actor
    context=json.loads(v.observation['context'].tobytes())
    context['own_menu']=[{'moves':[{'id':'struggle'}]},None]
    observation=dict(v.observation);observation['context']=np.frombuffer(json.dumps(context).encode(),dtype=np.uint8)
    actor=replace(v,observation=observation)
    assert decode_pair(actor,[9,0])==[{'kind':1,'slot':4,'target':0,'mega':0},{'kind':0,'slot':0,'target':0,'mega':0}]


def test_certificate_byte_drift_rejects_before_mutation(capability,pool,tmp_path):
    original=capability._path;clone=tmp_path/'certificate.json';clone.write_bytes(original.read_bytes())
    reset(pool,capability);before=fingerprint(pool)
    try:
        capability._path=clone;clone.write_text('{}')
        with pytest.raises(ValueError,match='changed'):pool.step(0,choose(pool.views(0)))
        assert fingerprint(pool)==before
    finally:capability._path=original


def test_waiting_player_gets_exactly_one_terminal_reward():
    def view(side,phase):
        actor=GeneralActorView({},phase,1,np.array([[0,0]]) if phase not in ('wait','terminal') else np.array([]),np.array([]))
        return LearnerView(actor,'episode',side,'ticket')
    class Fake:
        def reset_validation(self,*args,**kwargs):self.n=0;return (view(0,'move'),view(1,'move'))
        def step(self,index,choices):
            self.n+=1
            if self.n==1:return StepResult((view(0,'pivot'),view(1,'wait')),(0,0),False,False,None)
            assert choices[1] is None
            return StepResult((view(0,'terminal'),view(1,'terminal')),(1,-1),True,False,'battle-ended')
    game=collect_game(Fake(),0,[],[],[UniformPolicy(1),UniformPolicy(2)])
    assert [len(t) for t in game['trajectories']]==[2,1]
    assert [[t['reward'] for t in rows] for rows in game['trajectories']]==[[0,1],[-1]]


@pytest.mark.parametrize('field,value',[
    ('training_admitted',True),('native_training_teams_admitted',2),
    ('complete_admission_certificate',True),('integration_review_accepted',True),
    ('information_modes',['perfect_information_diagnostic']),('operations',[]),
    ('chance_mode','legacy'),('adapter_validation_allowed',False),
    ('schema','native-training-capability-v1'),('requirements',{})])
def test_resealed_scope_changes_are_rejected(capability,tmp_path,field,value):
    data=copy.deepcopy(capability._document);data[field]=value
    data['manifest_sha256']=digest({k:v for k,v in data.items() if k!='manifest_sha256'})
    target=tmp_path/'changed.json';write_json(target,data)
    with pytest.raises(ValueError,match='scope changed'):
        cap.RestrictedCapability(target,file_hash(target))


@pytest.mark.parametrize('change',['missing','extra','source-bytes'])
def test_source_closure_drift_is_rejected(capability,tmp_path,monkeypatch,change):
    data=copy.deepcopy(capability._document)
    if change=='missing':data['sources'].pop('src/doubles/selfplay/training_adapter.py')
    elif change=='extra':data['sources']['src/fake.py']='0'*64
    else:
        old=cap.file_hash
        monkeypatch.setattr(cap,'file_hash',lambda p:'0'*64 if Path(p).resolve()==ROOT/'src/doubles/selfplay/training_adapter.py' else old(p))
    data['source_digest']=digest(data['sources'])
    data['manifest_sha256']=digest({k:v for k,v in data.items() if k!='manifest_sha256'})
    target=tmp_path/'changed.json';write_json(target,data)
    with pytest.raises(ValueError,match='source'):
        cap.RestrictedCapability(target,file_hash(target))


def test_corpus_drift_rejected_before_reset_mutation(capability,pool,monkeypatch):
    reset(pool,capability);before=fingerprint(pool)
    old=cap.binding
    with monkeypatch.context() as ctx:
        ctx.setattr(cap,'binding',lambda p:old(p)|{'sha256':'0'*64} if Path(p)==capability._corpus.path else old(p))
        with pytest.raises(ValueError,match='corpus changed'):reset(pool,capability)
    assert fingerprint(pool)==before


def test_projection_failure_after_reward_query_rolls_back(capability,pool,monkeypatch):
    views=reset(pool,capability);before=fingerprint(pool)
    with monkeypatch.context() as ctx:
        ctx.setattr(pool,'_views',lambda e:(_ for _ in ()).throw(ValueError('transfer failed')))
        with pytest.raises(ValueError,match='transfer failed'):pool.step(0,choose(views))
    assert fingerprint(pool)==before


@pytest.mark.parametrize('index',[True,-1,2,1.5,None])
def test_invalid_environment_index_never_mutates(capability,pool,index):
    reset(pool,capability);before=fingerprint(pool)
    with pytest.raises(ValueError):reset(pool,capability,index=index)
    assert fingerprint(pool)==before


def test_terminal_step_rejected_and_terminal_snapshot_preserves_reward(capability,pool):
    game=collect_game(pool,0,list(capability.team_ids),[11,22,33,44],
        [UniformPolicy(77),UniformPolicy(88)],snapshot_stride=9)
    assert game['complete']
    before=fingerprint(pool);snapshot=pool.snapshot_trusted(0)
    with pytest.raises(ValueError,match='terminal'):pool.step(0,[None,None])
    pool.restore_trusted(1,snapshot)
    assert fingerprint(pool,1)==before
    with pytest.raises(ValueError,match='terminal'):pool.step(1,[None,None])
    assert pool._backend.rewards_diagnostic(1)==[0,0]
    pool.release_snapshot(snapshot)


def test_closed_pool_invalidates_views_and_owned_handles(capability):
    pool=RestrictedTrainingPool(capability,width=1)
    reset(pool,capability);snapshot=pool.snapshot_trusted(0)
    pool.close();pool.close()
    with pytest.raises(ValueError,match='closed'):pool.views(0)
    with pytest.raises(ValueError,match='closed'):pool.restore_trusted(0,snapshot)
    with pytest.raises(ValueError,match='owned'):pool.release_snapshot(snapshot)


def test_path_only_plugin_change_preserves_resolved_runtime(monkeypatch):
    import os
    before=cap.runtime_binding()
    monkeypatch.setenv('PATH',os.environ['PATH']+';C:/unused-plugin-directory')
    assert cap.runtime_binding()==before
    monkeypatch.setenv('NODE_OPTIONS','--inspect')
    with pytest.raises(ValueError,match='Node injection'):cap.runtime_binding()


@pytest.mark.parametrize('mode',['cts','ots'])
def test_reused_actor_buffer_matches_full_original_export(capability,pool,mode):
    import ctypes as C
    views=reset(pool,capability,information_mode=mode)
    rng=random.Random(912)
    for _ in range(12):
        pool._actor_buffer=(C.c_uint8*1)()  # Exercise exact-length grow/retry.
        actual=pool._read(0)
        expected=[pool._backend.actor_view(0,side) for side in range(2)]
        assert [a.as_json() for a in actual]==[a.as_json() for a in expected]
        assert len(pool._actor_buffer)>1
        result=pool.step(0,choose(views,rng));views=result.views
        if result.terminated:break


def test_sufficient_buffer_renders_each_actor_once(capability,pool,monkeypatch):
    reset(pool,capability)
    # Warm capacity for both sides; thereafter no size-only call is needed.
    pool._read(0)
    original=pool._backend.lib.ppv_json;calls=[]
    def counted(*args):
        calls.append((args[4] is not None,args[5]))
        return original(*args)
    with monkeypatch.context() as ctx:
        ctx.setattr(pool._backend.lib,'ppv_json',counted)
        pool._read(0)
    assert len(calls)==2 and all(nonnull and capacity>0 for nonnull,capacity in calls)


def test_trajectory_normalization_matches_deep_copy_without_mutation():
    from scripts.check_selfplay_runtime import stable_rollout
    data={'rewards':[1,-1],'trajectories':[[{'episode':'abc','actor':{'nested':[[1,2],[3]]},'reward':1}],[]]}
    before=copy.deepcopy(data);expected=copy.deepcopy(data)
    del expected['trajectories'][0][0]['episode']
    actual=stable_rollout(data)
    assert actual==expected and data==before and digest(actual)==digest(expected)


def test_native_collection_never_calls_reference_backend(capability,pool,monkeypatch):
    from src.doubles.selfplay.reference_env import ReferencePool
    def fail(*args,**kwargs):raise AssertionError('reference fallback')
    monkeypatch.setattr(ReferencePool,'__init__',fail)
    game=collect_game(pool,0,list(capability.team_ids),[99,88,77,66],
        [UniformPolicy(123),UniformPolicy(456)])
    assert game['complete']


@pytest.fixture
def synthetic_review(capability,tmp_path):
    """Unit fixture, not an independent review or production admission."""
    from src.doubles.selfplay.campaign_preparation import seal,binding
    folder=tmp_path/'synthetic-validation';folder.mkdir()
    validation=seal(folder,{'schema':'restricted-adapter-validation-v1',
        'scope':'SYNTHETIC UNIT FIXTURE; no games executed',
        'capability':binding(capability.path),'differential':{'complete_games':8,'errors':0},
        'training_admitted':False,'admitted_teams':0,'benchmark':[
            {'backend':name,'complete_games':8,'boundaries':50,'seconds':1,'trajectory_sha256':'fixture'}
            for name in ('native','reference','reference','native')]})
    report=tmp_path/'synthetic-report.txt';report.write_text('SYNTHETIC UNIT FIXTURE, not approval')
    folder=tmp_path/'synthetic-review';folder.mkdir()
    review=seal(folder,{'schema':'independent-restricted-runtime-review-v1',
        'scope':'SYNTHETIC UNIT FIXTURE; not an independent review',
        'accepted':True,'training_admission_allowed':True,'capability':binding(capability.path),
        'source_digest':capability._document['source_digest'],'team_ids':list(capability.team_ids),
        'opponent_pool_sha256':capability._document['opponent_pool_sha256'],
        'information_modes':cap.MODES,'operations':cap.OPERATIONS,'chance_mode':'continuous-gen5-v1',
        'validation':binding(validation),'report':binding(report)})
    return review


def test_separate_explicit_admission_enables_only_exact_training_pool(capability,synthetic_review,tmp_path):
    from src.doubles.selfplay.restricted_admission import issue,RestrictedAdmission
    path=issue(capability,synthetic_review,file_hash(synthetic_review),tmp_path/'synthetic-admission')
    admission=RestrictedAdmission(capability,path,file_hash(path))
    with RestrictedTrainingPool(capability,1,admission=admission) as p:
        views=p.reset_training(0,list(capability.team_ids),[1,2,3,4])
        assert views[0].actor.phase=='preview'
        before=fingerprint(p)
        with pytest.raises(ValueError,match='exact certified'):p.reset_training(0,['unknown',capability.team_ids[1]],[1,2,3,4])
        assert fingerprint(p)==before
    assert capability._document['training_admitted'] is False


@pytest.mark.parametrize('field,value',[
    ('accepted',False),('training_admission_allowed',False),('team_ids',[]),
    ('source_digest','wrong'),('opponent_pool_sha256','wrong'),
    ('information_modes',['cts']),('operations',[]),('chance_mode','legacy'),
    ('schema','independent-archival-verdict-review-v1')])
def test_incomplete_or_substituted_review_cannot_issue_admission(capability,synthetic_review,tmp_path,field,value):
    from src.doubles.selfplay.restricted_admission import issue
    data=json.loads(synthetic_review.read_text());data[field]=value
    data['manifest_sha256']=digest({k:v for k,v in data.items() if k!='manifest_sha256'})
    changed=tmp_path/'changed-review.json';write_json(changed,data)
    with pytest.raises(ValueError,match='integration acceptance'):
        issue(capability,changed,file_hash(changed),tmp_path/'must-not-exist')
    assert not (tmp_path/'must-not-exist').exists()


def test_review_drift_after_admission_rejects_before_mutation(capability,synthetic_review,tmp_path):
    from src.doubles.selfplay.restricted_admission import issue,RestrictedAdmission
    path=issue(capability,synthetic_review,file_hash(synthetic_review),tmp_path/'synthetic-admission')
    admission=RestrictedAdmission(capability,path,file_hash(path))
    with RestrictedTrainingPool(capability,1,admission=admission) as p:
        views=p.reset_training(0,list(capability.team_ids),[1,2,3,4]);before=fingerprint(p)
        synthetic_review.write_text('{}')
        with pytest.raises(ValueError):p.step(0,choose(views))
        assert fingerprint(p)==before


def test_original_verdict_acceptance_is_not_runtime_admission(capability,tmp_path):
    from src.doubles.selfplay.restricted_admission import issue
    row=capability._document['verdict_acceptance']
    with pytest.raises(ValueError):issue(capability,row['path'],row['sha256'],tmp_path/'must-not-exist')
    assert not (tmp_path/'must-not-exist').exists()
