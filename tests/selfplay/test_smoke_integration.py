"""Admitted native actors -> frozen policy -> same-player PPO -> safe resume."""
import copy
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import time
import pytest
import torch
from src.doubles.selfplay.smoke_pilot import assets
from src.doubles.selfplay.smoke_model import SmokeModel,NeuralPolicy,parameter_hash,seed_runtime
from src.doubles.selfplay.smoke_ppo import prepare_game,update,save_checkpoint,load_checkpoint,state_hash
from src.doubles.selfplay.restricted_collector import collect_game
from src.doubles.selfplay.training_adapter import RestrictedTrainingPool
from src.doubles.selfplay.provenance import file_hash


@pytest.fixture(scope='module')
def domain():
    c,cap,admission,row,dex,vocab=assets();seed_runtime(c['seed'])
    model=SmokeModel(c['model'],vocab).eval()
    with RestrictedTrainingPool(cap,1,admission=admission) as p:
        yield c,cap,p,model


@pytest.mark.parametrize('teams',[(0,0),(1,0),(0,1),(1,1)])
@pytest.mark.parametrize('mode',['cts','ots'])
def test_complete_admitted_neural_collection_both_player_streams(domain,teams,mode):
    c,cap,p,model=domain;version=parameter_hash(model)
    game=collect_game(p,0,[cap.team_ids[t] for t in teams],[33,44,55,66],
        [NeuralPolicy(model,101,version),NeuralPolicy(model,202,version)],information_mode=mode,
        training=True,maximum_boundaries=256)
    assert game['complete'] and not game['truncated']
    samples=prepare_game(game,model.config,version,c['gamma'],c['gae_lambda'])
    assert len(samples)==game['actor_decisions'] and sum(s.phase=='preview' for s in samples)==2
    assert {s.side for s in samples}=={0,1} and parameter_hash(model)==version


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_actual_full_batch_ppo_changes_parameters_and_checkpoint_reproduces(domain,tmp_path,device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    c,cap,p,original=domain;model=copy.deepcopy(original).to(device);version=parameter_hash(model)
    game=collect_game(p,0,list(cap.team_ids),[101,202,303,404],
        [NeuralPolicy(model,7,version),NeuralPolicy(model,8,version)],training=True)
    samples=prepare_game(game,model.config,version)
    optimizer=torch.optim.AdamW(model.parameters(),lr=c['learning_rate'],weight_decay=.01)
    before=parameter_hash(model);metrics=update(model,optimizer,samples,c)
    assert metrics['parameter_after']!=before and 1<=metrics['optimizer_steps']<=2
    assert metrics['no_update_max_abs_log_ratio']<c['no_update_log_ratio_tolerance']
    path=save_checkpoint(tmp_path/'checkpoint',model,optimizer,{'runtime':'actual-model-unit'}, {'games':1})
    other=copy.deepcopy(original).to(device);otheropt=torch.optim.AdamW(other.parameters(),lr=c['learning_rate'],weight_decay=.01)
    load_checkpoint(path,file_hash(path),other,otheropt,{'runtime':'actual-model-unit'})
    assert parameter_hash(other)==parameter_hash(model)
    assert state_hash(otheropt.state_dict())==state_hash(optimizer.state_dict())


@pytest.mark.parametrize('field',['side','policy_version','episode','next_actor','reward','bootstrap_allowed'])
def test_corrupt_player_streams_never_enter_learner(domain,field):
    c,cap,p,model=domain;version=parameter_hash(model)
    game=collect_game(p,0,list(cap.team_ids),[5,6,7,8],
        [NeuralPolicy(model,71,version),NeuralPolicy(model,82,version)],training=True)
    first=game['trajectories'][0][0]
    first[field]={'side':1,'policy_version':'stale','episode':'different','next_actor':{},'reward':1,'bootstrap_allowed':False}[field]
    with pytest.raises(ValueError):prepare_game(game,model.config,version)
