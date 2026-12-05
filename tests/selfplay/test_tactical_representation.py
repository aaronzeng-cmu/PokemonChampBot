"""Migration, actor-only facts, masks and reversible coordinates for the new arm."""
import copy,json,random
from pathlib import Path
import numpy as np
import pytest
import torch
from src.doubles.selfplay import archival_contract as a
from src.doubles.selfplay.restricted_capability import ROOT
from src.doubles.selfplay.tactical_learning import initialize
from src.doubles.selfplay.tactical_model import migrate
from src.doubles.selfplay.tactical_features import encode,for_model
from src.doubles.selfplay.smoke_model import from_json,collate
from src.doubles.selfplay.smoke_ppo import state_hash,rng_state
from src.doubles.selfplay.rollout_storage import read
from src.doubles.selfplay.diverse_coordinates import canonical,relabel
from src.doubles.selfplay.provenance import canonical_bytes


@pytest.fixture(scope='module')
def bundle():
    m=a.envelope(ROOT/'tmp/selfplay-p3bp-proposal-05/run-manifest.json');m['design']['device']='cpu'
    models,opt,_=initialize(m,2026102901);before=state_hash(rng_state());typed,newopt=migrate(models['learner'],opt,m,2026102901)
    assert before==state_hash(rng_state())
    actors=[]
    for round_,gameid in ((0,0),(0,63),(1,64),(1,127)):
        folder=Path(m['base_result']['path']).parent/'2026102801'/f'round-{round_}/games'
        row=next(r for r in a.strict_json(folder/'games.json') if r['id']==gameid)
        game=read(folder/row['file'],row['storage']['sha256'])
        for side in (0,1):
            for phase in ('preview','move'):
                actors.append(from_json(next(t['actor'] for t in game['trajectories'][side] if t['phase']==phase)))
    return m,models['learner'],opt,typed,newopt,actors


@pytest.mark.parametrize('index',range(16))
def test_zero_residual_transfers_parent_function_and_all_legal_candidates(bundle,index):
    _,parent,_,typed,_,actors=bundle;actor=canonical(actors[index]).actor;before=actor.as_json()
    with torch.no_grad():
        old=parent(collate([encode(actor,parent.config)],'cpu'));new=typed(collate([encode(actor,typed.config)],'cpu'))
    mask=torch.isfinite(old[0]);assert torch.equal(mask,torch.isfinite(new[0]))
    torch.testing.assert_close(old[0][mask],new[0][mask],atol=3e-6,rtol=0)
    assert torch.equal(old[1],new[1]) and abs(float(new[0].exp().sum())-1)<1e-6
    assert before==actor.as_json()


def test_inherited_moments_and_new_zero_moments_use_explicit_global_clock(bundle):
    _,parent,opt,typed,newopt,_=bundle;old=dict(parent.named_parameters())
    for name,p in typed.named_parameters():
        if name in old:
            row=newopt.state[p];assert float(row['step'])==256
            assert state_hash(row)==state_hash(opt.state[old[name]])
        else:assert p not in newopt.state
    assert all(torch.equal(typed.state_dict()[n],v) for n,v in parent.state_dict().items())
    assert typed.migration['inherited_parameter_clock']==256 and typed.migration['new_parameter_clock']==0 and typed.migration['new_parameter_names']


@pytest.mark.parametrize('index',range(16))
def test_trained_residual_is_coordinate_equivariant(bundle,index):
    _,_,_,original,_,actors=bundle;model=copy.deepcopy(original)
    rng=torch.Generator().manual_seed(101)
    with torch.no_grad():
        for head in (model.typed_action,model.typed_member):head[-1].weight.normal_(0,.02,generator=rng)
    actor=actors[index];order=tuple(random.Random(index).sample(range(6),6))
    other=relabel(actor,roster=order,opponent_preview=order,
        ally=(1,0) if actor.phase!='preview' else (0,1),foe=(1,0) if actor.phase!='preview' else (0,1))
    x=canonical(actor);y=canonical(other)
    ex,ey=encode(x.actor,model.config),encode(y.actor,model.config)
    assert np.array_equal(ex.numeric,ey.numeric)
    with torch.no_grad():px=model(collate([ex],'cpu'));py=model(collate([ey],'cpu'))
    torch.testing.assert_close(px[0],py[0],atol=3e-6,rtol=0)


def test_missing_internal_marker_and_mutated_static_tables_are_rejected(bundle):
    _,parent,_,typed,_,actors=bundle;actor=canonical(actors[1]).actor
    with pytest.raises(ValueError,match='marker'):typed(collate([encode(actor,parent.config)],'cpu'))
    modified=copy.deepcopy(typed)
    with torch.no_grad():modified.facts.chart[1,1]=99
    with pytest.raises(ValueError,match='tables'):modified.check_static()


def test_public_type_and_known_ability_facts_do_not_use_unrevealed_ability_payload(bundle):
    _,_,_,typed,_,actors=bundle;raw=actors[1].as_json();context=json.loads(bytes(raw['observation']['context']))
    for r in context['public']['creatures'].values():
        if r['side']=='foe':r['ability']={'known':False,'value':'Levitate'}
    for row in raw['observation']['foe']:row[8]=-1
    raw['observation']['context']=list(canonical_bytes(context));x=canonical(from_json(raw)).actor
    for r in context['public']['creatures'].values():
        if r['side']=='foe':r['ability']['value']='Water Absorb'
    raw['observation']['context']=list(canonical_bytes(context));y=canonical(from_json(raw)).actor
    b1,b2=[collate([encode(z,typed.config)],'cpu') for z in (x,y)]
    for slot in (0,1):
        f1=typed.facts.action_features(b1,typed.facts.rows(b1),slot)
        f2=typed.facts.action_features(b2,typed.facts.rows(b2),slot)
        assert torch.equal(f1,f2)


def test_bounded_derived_fact_cache_matches_cold_recomputation(bundle):
    _,_,_,original,_,actors=bundle;model=copy.deepcopy(original)
    batch=collate([encode(canonical(a).actor,model.config) for a in actors], 'cpu')
    with torch.no_grad():cold=model(batch);warm=model(batch)
    assert model.cache_hits>0 and 0<model.cache_bytes<=model.cache_limit
    assert torch.equal(cold[0],warm[0]) and torch.equal(cold[1],warm[1])
    model._fact_cache.clear();model.cache_bytes=0;model.cache_limit=0
    with torch.no_grad():uncached=model(batch)
    assert torch.equal(cold[0],uncached[0]) and model.cache_bytes==0


def test_repeated_actor_keys_and_eviction_keep_exact_cache_accounting(bundle):
    _,_,_,original,_,actors=bundle;model=copy.deepcopy(original);actor=canonical(actors[1]).actor
    model._fact_cache.clear();model.cache_bytes=0
    row=encode(actor,model.config);batch=collate([row,row,row],'cpu')
    with torch.no_grad():model(batch)
    assert len(model._fact_cache)==1 and model.cache_bytes==sum(size for _,size in model._fact_cache.values())
    model.cache_limit=1;model._fact_cache.clear();model.cache_bytes=0
    with torch.no_grad():model(batch)
    assert not model._fact_cache and model.cache_bytes==0


def test_new_parameter_clocks_start_at_zero_and_real_steps_are_verified(bundle):
    from src.doubles.selfplay.tactical_model import optimizer_boundary
    m,parent,oldopt,_,_,_=bundle;model,opt=migrate(parent,oldopt,m,2026102901)
    optimizer_boundary(opt,model,m['learner'],256)
    for p in model.parameters():p.grad=torch.ones_like(p)*.001
    opt.step();opt.zero_grad(set_to_none=True);optimizer_boundary(opt,model,m['learner'],257)
    fresh=set(model.migration['new_parameter_names'])
    assert all(float(opt.state[p]['step'])==(1 if name in fresh else 257) for name,p in model.named_parameters())
    parameter=next(p for name,p in model.named_parameters() if name in fresh)
    opt.state[parameter]['step'].fill_(257)
    with pytest.raises(ValueError,match='step count'):optimizer_boundary(opt,model,m['learner'],257)
