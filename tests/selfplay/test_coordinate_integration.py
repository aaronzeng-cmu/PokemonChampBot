import copy
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import pytest
import torch

from src.doubles.selfplay.actor_coordinates import canonical, relabel
from src.doubles.selfplay.coordinate_policy import CoordinateModel, CoordinatePolicy, collector, prepare, resume_checkpoint, FEATURE_VERSION
from src.doubles.selfplay.smoke_pilot import assets, stable_game
from src.doubles.selfplay.smoke_model import seed_runtime, parameter_hash
from src.doubles.selfplay.smoke_ppo import update, state_hash, rng_state
from src.doubles.selfplay.restricted_collector import collect_game
from src.doubles.selfplay.training_adapter import RestrictedTrainingPool
from src.doubles.selfplay.provenance import file_hash, digest
from src.doubles.selfplay.restricted_capability import ROOT
from src.doubles.selfplay.session_checkpoint import save


@pytest.fixture(scope='module')
def domain():
    c,cap,admission,_,_,vocab=assets();seed_runtime(8171)
    return c,cap,admission,CoordinateModel(c['model'],vocab).eval()


def schedules(n):
    return [{'id':i,'teams':[i%2,(i//2)%2],'mode':('cts','ots')[i//4%2],
             'seed':[i+31,1223,2544,65534],'permutations':[list(reversed(range(6))),[2,4,5,0,1,3]],
             'policy_seeds':[i+1001,i+2009]} for i in range(n)]


@pytest.mark.parametrize('teams',[(0,0),(1,0),(0,1),(1,1)])
@pytest.mark.parametrize('mode',['cts','ots'])
def test_complete_games_all_decision_phases_and_terminal_coordinates(domain,teams,mode):
    c,cap,admission,model=domain;version=parameter_hash(model)
    with RestrictedTrainingPool(cap,1,admission=admission) as pool:
        game=collect_game(pool,0,[cap.team_ids[t] for t in teams],[343,565,787,909],
            [CoordinatePolicy(model,71,version),CoordinatePolicy(model,72,version)],information_mode=mode,training=True)
    assert game['complete']
    samples=prepare(game,c['model'],version)
    assert len(samples)==game['actor_decisions']
    from src.doubles.selfplay.smoke_model import from_json
    for rows in game['trajectories']:
        for t in rows:
            for key in ('actor','next_actor'):
                actor=from_json(t[key]);a=canonical(actor)
                assert canonical(a.actor).actor.as_json()==a.actor.as_json()
                other=relabel(actor,roster=(4,5,1,3,0,2),opponent_preview=(3,1,5,4,2,0),
                    ally=(0,1) if actor.phase=='preview' else (1,0),foe=(0,1) if actor.phase=='preview' else (1,0))
                assert canonical(other).actor.as_json()==a.actor.as_json()


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_canonical_policy_batch_ppo_and_live_resume_use_same_coordinate_contract(domain,tmp_path,device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    c,cap,admission,initial=domain;seed_runtime(10171);model=copy.deepcopy(initial).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=c['learning_rate'])
    sources={n:file_hash(ROOT/n) for n in ('src/doubles/selfplay/coordinate_policy.py','src/doubles/selfplay/actor_coordinates.py')}
    contract={'sources':sources,'source_digest':digest(sources),'feature_version':FEATURE_VERSION}
    with RestrictedTrainingPool(cap,2,admission=admission) as pool:
        batch=collector(pool,cap.team_ids,model,schedules(4),maximum_batch=4)
        for _ in range(4):batch.tick()
        path=save(tmp_path/'live',model,optimizer,batch,contract,{'round':0})
        games=batch.finish();samples=[s for g in games for s in prepare(g,model.config,batch.policy.version)]
        metrics=update(model,optimizer,samples,c)
        target=parameter_hash(model),state_hash(optimizer.state_dict()),state_hash(rng_state())
    other=copy.deepcopy(initial).to(device);opt=torch.optim.AdamW(other.parameters(),lr=c['learning_rate'])
    with RestrictedTrainingPool(cap,2,admission=admission) as pool:
        resumed,_=resume_checkpoint(path,file_hash(path),other,opt,pool,contract)
        replay=resumed.finish();assert replay==games
        samples=[s for g in replay for s in prepare(g,other.config,resumed.policy.version)]
        assert update(other,opt,samples,c)==metrics
        assert target==(parameter_hash(other),state_hash(opt.state_dict()),state_hash(rng_state()))


def test_raw_player_chain_drift_cannot_be_hidden_by_canonicalization(domain):
    c,cap,admission,model=domain;version=parameter_hash(model)
    with RestrictedTrainingPool(cap,1,admission=admission) as pool:
        game=collect_game(pool,0,list(cap.team_ids),[37,89,143,389],
            [CoordinatePolicy(model,7,version),CoordinatePolicy(model,8,version)],training=True)
    assert game['complete']
    from src.doubles.selfplay.smoke_model import from_json
    first=game['trajectories'][0][0];original=from_json(first['next_actor'])
    changed=relabel(original,roster=(5,4,3,2,1,0))
    assert canonical(original).actor.as_json()==canonical(changed).actor.as_json()
    first['next_actor']=changed.as_json()
    with pytest.raises(ValueError,match='chain'):
        prepare(game,c['model'],version)
