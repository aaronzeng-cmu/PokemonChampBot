"""Versioned three-team gate, native actor boundary and transactional collector."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import random

import pytest

from src.doubles.selfplay import three_team_capability as cap
from src.doubles.selfplay.campaign_preparation import binding,seal
from src.doubles.selfplay.provenance import digest,file_hash,write_json
from src.doubles.selfplay.restricted_collector import collect_game,UniformPolicy
from src.doubles.selfplay.three_team_adapter import ThreeTeamTrainingPool
from src.doubles.selfplay.three_team_admission import issue,ThreeTeamAdmission
from scripts.check_selfplay_three_team_runtime import schedule

ROOT=cap.ROOT


@pytest.fixture(scope='module')
def capability():
    row=json.loads((ROOT/'tmp/selfplay-p3bg-start-01/capability.json').read_text())
    return cap.ThreeTeamCapability(row['path'],row['sha256'])


@pytest.fixture
def pool(capability):
    with ThreeTeamTrainingPool(capability,width=2) as p:yield p


@pytest.fixture(scope='module')
def evidence_bundle(capability):
    return cap.evidence(cap.policy())


def reset(pool,capability,*,mode='cts',teams=(2,0),index=0):
    return pool.reset_validation(index,[capability.team_ids[t] for t in teams],[911,822,733,644],
        information_mode=mode,opponent_pool=list(capability.team_ids))


def choices(views):
    return [v.select(0) if v.action_count else None for v in views]


def fingerprint(pool,index=0):
    actors=[v.actor.as_json() for v in pool.views(index)]
    return digest({'native':pool._backend.preview_state_trusted(index),
        'stream':pool._backend.stream_trusted(index),'future':pool._backend.future_trusted(index,1),
        'effects':None if actors[0]['phase']=='preview' else pool._backend.effects_trusted(index),
        'actors':actors})


def test_versioned_certificate_does_not_admit_or_modify_native_build(capability):
    m=capability._document
    assert len(capability.team_ids)==3 and m['schema']==cap.SCHEMA
    assert m['training_admitted'] is False and m['native_training_teams_admitted']==0
    assert m['integration_review_accepted'] is False and m['learner_scaling_allowed'] is False
    assert m['adapter_validation_allowed'] is True and len(m['sources'])>312
    native=json.loads(capability.build_path.read_text())
    assert native['native_training_teams_admitted']==0 and native['complete_supported_domain_contract'] is False
    assert m['teams']==json.loads(Path(m['verdict_acceptance']['path']).read_text())['reviewed_pool']


@pytest.mark.parametrize('games',[18,36,54,72])
def test_schedule_covers_every_ordered_pair_and_mode(games):
    rows=schedule(games)
    assert len(rows)==games and len({tuple(r['seed']) for r in rows})==games
    assert {(r['mode'],*r['teams']) for r in rows}=={(m,a,b) for m in ('cts','ots') for a in range(3) for b in range(3)}
    assert all(sorted(p)==list(range(6)) for r in rows for p in r['permutations'])


@pytest.mark.parametrize('games',[True,0,8,17,19,73,144])
def test_schedule_rejects_unbalanced_or_unbounded_work(games):
    with pytest.raises(ValueError):schedule(games)


@pytest.mark.parametrize('mode',['cts','ots'])
@pytest.mark.parametrize('pair',[(a,b) for a in range(3) for b in range(3)])
def test_complete_games_all_pairings(capability,pool,mode,pair):
    game=collect_game(pool,0,[capability.team_ids[t] for t in pair],[911,822,733,644],
        [UniformPolicy(581),UniformPolicy(923)],information_mode=mode,
        permutations=[[5,4,3,2,1,0],[1,3,5,0,2,4]],snapshot_stride=3)
    assert game['complete'] and game['terminated'] and not game['truncated'] and game['owned_snapshots']>0
    assert sum(game['rewards'])==0
    for side,rows in enumerate(game['trajectories']):
        assert rows[0]['phase']=='preview' and rows[-1]['terminated'] and rows[-1]['bootstrap_allowed'] is False
        assert sum(r['reward'] for r in rows)==game['rewards'][side]
        assert all(r['reward']==0 for r in rows[:-1])
        assert all(r['side']==side and r['episode']==rows[0]['episode'] for r in rows)


@pytest.mark.parametrize('mode',['cts','ots'])
def test_actor_information_boundary_immutable_and_no_seed(capability,pool,mode):
    views=reset(pool,capability,mode=mode)
    for v in views:
        a=v.actor;assert len(a.observation['sheet'])==(6 if mode=='ots' else 0)
        assert not len(a.observation['foe'])
        context=json.loads(a.observation['context'].tobytes())
        assert set(context)=={'public','own_menu','terminal','own_status_ranges'}
        assert not {'seed','rng','gen5','future','diagnostic_truth','opponent_sets'}&set(context)
        with pytest.raises(ValueError):a.observation['own'].setflags(write=True)
        with pytest.raises(ValueError):a.preview_orders[0,0]=5


@pytest.mark.parametrize('change',['unknown','changed-set','two-team-opponents','duplicate-opponents','mode','seed','permutation'])
def test_rejected_reset_is_atomic(capability,pool,change):
    reset(pool,capability);before=fingerprint(pool);ids=[capability.team_ids[2],capability.team_ids[0]]
    seed=[1,2,3,4];kwargs={}
    if change=='unknown':ids[0]='foreign'
    elif change=='changed-set':ids[0]={'species':'ditto'}
    elif change=='two-team-opponents':kwargs['opponent_pool']=list(capability.team_ids[:2])
    elif change=='duplicate-opponents':kwargs['opponent_pool']=[capability.team_ids[0]]*3
    elif change=='mode':kwargs['information_mode']='perfect_information_diagnostic'
    elif change=='seed':seed[0]=True
    else:kwargs['permutations']=[[0]*6,list(range(6))]
    with pytest.raises(ValueError):pool.reset_validation(0,ids,seed,**kwargs)
    assert fingerprint(pool)==before


@pytest.mark.parametrize('field,value',[('side',1),('revision',-1),('ticket','foreign'),('candidate',True),('candidate',-1),('phase','move')])
def test_rejected_choice_is_atomic(capability,pool,field,value):
    views=reset(pool,capability);selected=choices(views);before=fingerprint(pool)
    selected[0]=replace(selected[0],**{field:value})
    with pytest.raises(ValueError):pool.step(0,selected)
    assert fingerprint(pool)==before


def test_projection_error_rolls_back_third_team(capability,pool,monkeypatch):
    views=reset(pool,capability);before=fingerprint(pool)
    with monkeypatch.context() as ctx:
        ctx.setattr(pool,'_read',lambda i:(_ for _ in ()).throw(ValueError('projection failed')))
        with pytest.raises(ValueError,match='projection'):pool.step(0,choices(views))
    assert fingerprint(pool)==before


def test_owned_restore_restores_stream_and_stales_tickets(capability,pool):
    views=reset(pool,capability);before=fingerprint(pool);snapshot=pool.snapshot_trusted(0)
    first=pool.step(0,choices(views));restored=pool.restore_trusted(0,snapshot)
    assert fingerprint(pool)==before
    with pytest.raises(ValueError,match='Stale'):pool.step(0,choices(views))
    second=pool.step(0,choices(restored))
    assert [v.actor.as_json() for v in first.views]==[v.actor.as_json() for v in second.views]
    clone=pool.restore_trusted(1,snapshot)
    assert clone[0].episode!=restored[0].episode
    assert [v.actor.as_json() for v in first.views]==[v.actor.as_json() for v in pool.step(1,choices(clone)).views]
    pool.release_snapshot(snapshot)
    with pytest.raises(ValueError,match='owned'):pool.restore_trusted(0,snapshot)


def test_cutoff_is_not_a_terminal_draw(capability,pool):
    views=reset(pool,capability);before=fingerprint(pool)
    result=pool.administrative_cutoff(0,'test-budget')
    assert result.truncated and not result.terminated and result.rewards==(0,0) and result.terminal_reason is None
    with pytest.raises(ValueError,match='cutoff'):pool.step(0,choices(views))
    assert fingerprint(pool)==before
    game=collect_game(pool,0,list(capability.team_ids[1:]),[1,2,3,4],
        [UniformPolicy(5),UniformPolicy(6)],maximum_boundaries=1)
    assert game['truncated'] and not game['complete'] and game['rewards']==[0,0]
    assert all(row[-1]['truncated'] for row in game['trajectories'])


def test_unreviewed_training_stays_closed(capability,pool):
    reset(pool,capability);before=fingerprint(pool)
    with pytest.raises(ValueError,match='explicit admission'):pool.reset_training(0,list(capability.team_ids[1:]),[1,2,3,4])
    assert fingerprint(pool)==before


def test_old_admission_cannot_open_new_pool(capability):
    old=json.loads((ROOT/'tmp/selfplay-p3aq-admission-01/run-manifest.json').read_text())
    with pytest.raises(ValueError,match='admission type'):ThreeTeamTrainingPool(capability,admission=old)
    with pytest.raises(ValueError):issue(capability,ROOT/'tmp/p3bf-independent-review-01/acceptance/run-manifest.json',cap.ACCEPTANCE_SHA,ROOT/'tmp/must-not-issue-third-team')


def test_no_reference_fallback(capability,pool,monkeypatch):
    from src.doubles.selfplay.reference_env import ReferencePool
    monkeypatch.setattr(ReferencePool,'__init__',lambda *a,**k:(_ for _ in ()).throw(AssertionError('reference fallback')))
    game=collect_game(pool,0,list(capability.team_ids[1:]),[1,2,3,4],[UniformPolicy(5),UniformPolicy(6)])
    assert game['complete']


@pytest.mark.parametrize('field,value',[('training_admitted',True),('native_training_teams_admitted',3),
    ('information_modes',['cts']),('chance_mode','legacy'),('teams',[]),('opponent_pool_sha256','foreign'),
    ('build',{}),('sources',{}),('schema','restricted-native-runtime-capability-v1')])
def test_resealed_capability_scope_mutation_rejects(capability,evidence_bundle,tmp_path,monkeypatch,field,value):
    monkeypatch.setattr(cap,'evidence',lambda p:evidence_bundle)
    m=copy.deepcopy(capability._document);m[field]=value;m['manifest_sha256']=digest({k:v for k,v in m.items() if k!='manifest_sha256'})
    path=tmp_path/'mutated.json';write_json(path,m)
    with pytest.raises(ValueError):cap.ThreeTeamCapability(path,file_hash(path))


def test_guard_rejects_certificate_drift_before_native_mutation(capability,pool,monkeypatch):
    reset(pool,capability);before=fingerprint(pool)
    import src.doubles.selfplay.restricted_capability as old
    real=old.file_hash
    with monkeypatch.context() as ctx:
        ctx.setattr(old,'file_hash',lambda p:'changed' if Path(p)==capability.path else real(p))
        with pytest.raises(ValueError,match='Capability changed'):pool.step(0,choices(pool.views(0)))
    assert fingerprint(pool)==before


@pytest.fixture
def synthetic_review(capability,tmp_path):
    """Explicitly synthetic unit input; never an operator review/admission."""
    rows=schedule(18);schedule_path=tmp_path/'synthetic-schedule.json';write_json(schedule_path,rows)
    folder=tmp_path/'synthetic-validation';folder.mkdir()
    validation=seal(folder,{'schema':'restricted-three-team-adapter-validation-v1',
        'scope':'SYNTHETIC UNIT FIXTURE; no validation games executed',
        'capability':binding(capability.path),'differential':{'complete_games':18,'errors':0},
        'source_verification':{'source_digest':capability._document['source_digest'],
            'source_count':len(capability._document['sources']),'checked_before_and_after':True},
        'schedule':binding(schedule_path),'training_admitted':False,'admitted_teams':0,
        'benchmark':[{'backend':b,'complete_games':18,'boundaries':50,'seconds':1,
                      'trajectory_sha256':'synthetic'} for b in ('native','reference','reference','native')]})
    report=tmp_path/'synthetic-report.txt';report.write_text('SYNTHETIC UNIT FIXTURE; not independent review')
    folder=tmp_path/'synthetic-review';folder.mkdir()
    m=capability._document
    review=seal(folder,{'schema':'independent-three-team-runtime-review-v1',
        'scope':'SYNTHETIC UNIT FIXTURE; not execution authority',
        'accepted':True,'training_admission_allowed':True,'learner_scaling_allowed':False,
        'capability':binding(capability.path),'team_ids':list(capability.team_ids),
        **{k:m[k] for k in ('source_digest','opponent_pool_sha256','information_modes','operations','chance_mode')},
        'validation':binding(validation),'report':binding(report)})
    return review


def test_explicit_synthetic_admission_is_separate_and_restricted(capability,synthetic_review,tmp_path):
    path=issue(capability,synthetic_review,file_hash(synthetic_review),tmp_path/'synthetic-admission')
    admission=ThreeTeamAdmission(capability,path,file_hash(path))
    with ThreeTeamTrainingPool(capability,1,admission=admission) as pool:
        views=pool.reset_training(0,list(capability.team_ids[1:]),[1,2,3,4])
        before=fingerprint(pool)
        with pytest.raises(ValueError):pool.reset_training(0,['foreign',capability.team_ids[2]],[1,2,3,4])
        assert fingerprint(pool)==before and views[0].actor.phase=='preview'
    assert capability._document['training_admitted'] is False


@pytest.mark.parametrize('field,value',[('accepted',False),('training_admission_allowed',False),
    ('learner_scaling_allowed',True),('team_ids',[]),('source_digest','wrong'),
    ('opponent_pool_sha256','wrong'),('chance_mode','legacy'),('operations',[]),
    ('information_modes',['cts']),('schema','independent-restricted-runtime-review-v1')])
def test_incomplete_integration_review_cannot_issue(capability,synthetic_review,tmp_path,field,value):
    m=json.loads(synthetic_review.read_text());m[field]=value
    m['manifest_sha256']=digest({k:v for k,v in m.items() if k!='manifest_sha256'})
    changed=tmp_path/'changed.json';write_json(changed,m)
    with pytest.raises(ValueError):issue(capability,changed,file_hash(changed),tmp_path/'must-not-issue')
    assert not (tmp_path/'must-not-issue').exists()


def test_review_drift_after_synthetic_admission_rejects_before_step(capability,synthetic_review,tmp_path):
    path=issue(capability,synthetic_review,file_hash(synthetic_review),tmp_path/'synthetic-admission')
    admission=ThreeTeamAdmission(capability,path,file_hash(path))
    with ThreeTeamTrainingPool(capability,1,admission=admission) as pool:
        views=pool.reset_training(0,list(capability.team_ids[1:]),[1,2,3,4]);before=fingerprint(pool)
        synthetic_review.write_text('{}')
        with pytest.raises(ValueError):pool.step(0,choices(views))
        assert fingerprint(pool)==before


@pytest.mark.parametrize('asset',['acceptance','build','corpus'])
def test_changed_evidence_or_assets_reject_before_loading(capability,asset,monkeypatch):
    from src.doubles.selfplay import campaign_preparation as preparation
    m=capability._document
    target=Path(m['verdict_acceptance']['path'] if asset=='acceptance' else
                json.loads(capability.build_path.read_text())['artifacts']['preview.dll']['path']
                if asset=='build' else m['corpus']['path'])
    real=preparation.file_hash
    monkeypatch.setattr(preparation,'file_hash',lambda p:'changed' if Path(p)==target else real(p))
    with pytest.raises(ValueError):cap.ThreeTeamCapability(capability.path,capability.sha256)


def test_source_drift_rejects_even_with_closed_evidence_already_loaded(capability,evidence_bundle,monkeypatch):
    from src.doubles.selfplay import diversity_coverage_execution as source
    real=source.file_hash;target=ROOT/'src/doubles/selfplay/three_team_adapter.py'
    monkeypatch.setattr(cap,'evidence',lambda p:evidence_bundle)
    monkeypatch.setattr(source,'file_hash',lambda p:'changed' if Path(p)==target else real(p))
    with pytest.raises(ValueError):cap.ThreeTeamCapability(capability.path,capability.sha256)


def test_corpus_drift_between_resets_is_atomic(capability,pool,monkeypatch):
    from src.doubles.selfplay import campaign_preparation as preparation
    reset(pool,capability);before=fingerprint(pool);real=preparation.file_hash;target=capability._corpus.path
    with monkeypatch.context() as ctx:
        ctx.setattr(preparation,'file_hash',lambda p:'changed' if Path(p)==target else real(p))
        with pytest.raises(ValueError,match='corpus changed'):reset(pool,capability)
    assert fingerprint(pool)==before


def test_standalone_validator_refuses_to_seal_after_source_drift(capability,tmp_path,monkeypatch):
    from scripts import check_selfplay_three_team_runtime as checker
    monkeypatch.setattr(checker,'RestrictedCapability',lambda *a:capability)
    monkeypatch.setattr(checker,'differential',lambda *a:{'complete_games':18,'errors':0})
    monkeypatch.setattr(checker,'benchmark',lambda *a:[])
    monkeypatch.setattr(checker,'source_guard',lambda *a:(_ for _ in ()).throw(ValueError('source drift')))
    out=tmp_path/'synthetic-validator-drift'
    with pytest.raises(ValueError,match='source drift'):checker.run(capability.path,capability.sha256,out,18)
    assert (out/'schedule.json').exists() and not (out/'run-manifest.json').exists()
