"""Safe checkpoint binding, optimizer/RNG restoration and episode boundary scope."""
import copy
import random
import numpy as np
import pytest
import torch
from src.doubles.selfplay.smoke_model import seed_runtime
from src.doubles.selfplay.smoke_ppo import save_checkpoint,load_checkpoint,state_hash,rng_state
from src.doubles.selfplay.provenance import file_hash


def objects():
    seed_runtime(55);model=torch.nn.Linear(3,1);opt=torch.optim.AdamW(model.parameters(),lr=.01)
    return model,opt


def train(model,opt):
    x=torch.rand(8,3);loss=(model(x).flatten()-torch.arange(8)).square().mean()
    opt.zero_grad();loss.backward();opt.step()


def test_checkpoint_restores_exact_optimizer_rng_and_next_update(tmp_path):
    model,opt=objects();train(model,opt)
    contract={'feature_version':'fixture','dex':'fixture','action_version':'fixture'}
    path=save_checkpoint(tmp_path/'checkpoint',model,opt,contract,{'games':8,'steps':1})
    saved=file_hash(path);train(model,opt)
    expected=(state_hash(model.state_dict()),state_hash(opt.state_dict()),state_hash(rng_state()))
    other=torch.nn.Linear(3,1);optimizer=torch.optim.AdamW(other.parameters(),lr=.01)
    assert load_checkpoint(path,saved,other,optimizer,contract)=={'games':8,'steps':1}
    train(other,optimizer)
    assert (state_hash(other.state_dict()),state_hash(optimizer.state_dict()),state_hash(rng_state()))==expected


@pytest.mark.parametrize('field',['feature_version','dex','action_version'])
def test_checkpoint_contract_drift_rejects_before_model_mutation(tmp_path,field):
    model,opt=objects();c={'feature_version':'v1','dex':'d1','action_version':'a1'}
    path=save_checkpoint(tmp_path/'checkpoint',model,opt,c,{'games':0})
    before=state_hash(model.state_dict());changed=dict(c);changed[field]='changed'
    with pytest.raises(ValueError,match='contract mismatch'):load_checkpoint(path,file_hash(path),model,opt,changed)
    assert state_hash(model.state_dict())==before


def test_checkpoint_byte_drift_is_rejected(tmp_path):
    model,opt=objects();path=save_checkpoint(tmp_path/'checkpoint',model,opt,{},{});expected=file_hash(path)
    (path.parent/'state.pt').write_bytes(b'invalid pickle')
    with pytest.raises(ValueError,match='bytes changed'):load_checkpoint(path,expected,model,opt,{})


def test_pending_games_cannot_checkpoint_or_overwrite(tmp_path):
    model,opt=objects()
    with pytest.raises(ValueError,match='boundary'):save_checkpoint(tmp_path/'checkpoint',model,opt,{}, {},pending_games=1)
    assert not (tmp_path/'checkpoint').exists()
    path=save_checkpoint(tmp_path/'checkpoint',model,opt,{}, {})
    with pytest.raises(ValueError,match='Fresh'):save_checkpoint(path.parent,model,opt,{}, {})
