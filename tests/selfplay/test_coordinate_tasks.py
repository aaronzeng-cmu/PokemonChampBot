import json
from pathlib import Path
import pytest
import torch

from src.doubles.selfplay.actions import SemanticAction
from src.doubles.selfplay.coordinate_tasks import dataset, encoded_task
from src.doubles.selfplay.coordinate_policy import CoordinateModel
from src.doubles.selfplay.smoke_model import seed_runtime,collate

ROOT=Path(__file__).resolve().parents[2]


@pytest.fixture(scope='module')
def assets():
    c=json.loads((ROOT/'config/selfplay/ppo_smoke.json').read_text())
    b=json.loads((ROOT/'tmp/selfplay-p3ai-build-01/build-manifest.json').read_text())
    dex=json.loads(Path(b['artifacts']['dex.json']['path']).read_text())
    vocab={k:max(r['numeric_id'] for r in dex[k]) for k in ('species','moves','items','abilities','natures')}
    seed_runtime(1741)
    return c,CoordinateModel(c['model'],vocab).eval(),dataset(dex)


@pytest.mark.parametrize('name',['coordinated-targeting','protect-plus-attack','switching-restrictions','target-remapping','ordered-preview'])
def test_full_model_has_finite_task_gradients_and_legal_oracle_targets(assets,name):
    c,model,tasks=assets;rows=tasks[name];encoded,targets=encoded_task(rows,c['model'])
    batch=collate(encoded,'cpu');model.zero_grad(set_to_none=True);lp,value,h=model(batch)
    assert torch.allclose(lp.exp().sum(1),torch.ones(4),atol=2e-6)
    target=torch.tensor(targets)
    loss=-lp.gather(1,target[:,None]).mean()+value.square().mean()-.01*h.mean();loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.base.encoder.layers[0].linear1.weight.grad.abs().sum()>0
    assert model.base.value.weight.grad.abs().sum()>0
    if name=='ordered-preview':
        assert model.base.preview_recurrence.weight_hh.grad.abs().sum()>0
        assert model.preview_member_score[0].weight.grad.abs().sum()>0
    else:
        assert model.base.queries.weight.grad.abs().sum()>0


def test_switch_task_masks_remove_active_unbrought_and_trapped_switches(assets):
    _,_,tasks=assets
    for row in tasks['switching-restrictions']:
        actor=row['actor'];context=json.loads(actor.observation['context'].tobytes())
        assert context['own_menu'][1]['trapped']
        for pair in actor.pairs:
            for slot,code in enumerate(pair):
                a=SemanticAction.decode(int(code),slot)
                if a.kind=='switch':
                    ordinal=int(a.roster_id[1:])
                    assert slot==0 and ordinal in (2,3) and actor.observation['own'][ordinal,8]==1
                    assert actor.observation['own'][ordinal,9]==-1
        chosen=actor.pairs[row['target']]
        assert SemanticAction.decode(int(chosen[0]),0).kind=='switch'


def test_protect_task_requires_both_coordinated_commands(assets):
    _,_,tasks=assets
    for row in tasks['protect-plus-attack']:
        actor=row['actor'];vulnerable=row['variant']%2;pair=actor.pairs[row['target']]
        actions=[SemanticAction.decode(int(code),slot) for slot,code in enumerate(pair)]
        assert actions[vulnerable].move_slot==4 and actions[vulnerable].target==-(vulnerable+1)
        assert actions[1-vulnerable].move_slot==1 and actions[1-vulnerable].target==1
