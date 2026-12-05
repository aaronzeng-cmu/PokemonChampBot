"""Exact legal distributions, actor-only feature boundary and differentiable heads."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.doubles.selfplay.smoke_model import (SmokeModel,NeuralPolicy,encode,from_json,
    collate,conditional_log_prob,parameter_hash,seed_runtime)

ROOT=Path(__file__).resolve().parents[2]


@pytest.fixture(scope='module')
def assets():
    seed_runtime(101)
    c=json.loads((ROOT/'config/selfplay/ppo_smoke.json').read_text())
    build=json.loads((ROOT/'tmp/selfplay-p3ai-build-01/build-manifest.json').read_text())
    dex=json.loads(Path(build['artifacts']['dex.json']['path']).read_text())
    vocab={k:max(r['numeric_id'] for r in dex[k]) for k in ('species','moves','items','abilities','natures')}
    actors=[from_json(json.loads((ROOT/f'tmp/selfplay-p3aq-start-01/actor-{phase}-{side}.json').read_text()))
        for phase in ('preview','move') for side in range(2)]
    return c,vocab,actors


def test_conditional_joint_law_and_entropy_are_exact():
    first=torch.tensor([[0.,np.log(3),20.]],requires_grad=True)
    pair=torch.tensor([[0.,np.log(2),0.]],requires_grad=True)
    pairs=torch.tensor([[[0,0],[0,1],[1,1]]]);valid=torch.ones(1,3,dtype=torch.bool)
    lp=conditional_log_prob(first,pair,pairs,valid)
    expected=torch.tensor([[1/12,1/6,3/4]],dtype=lp.dtype)
    assert torch.allclose(lp.exp(),expected,atol=1e-7)
    h=-(lp.exp()*lp).sum();expected_h=-(expected*expected.log()).sum()
    assert torch.allclose(h,expected_h)
    (-lp[0,1]+h*.01).backward()
    assert torch.isfinite(first.grad).all() and first.grad[0,2]==0 and torch.isfinite(pair.grad).all()


def test_conditional_sampling_frequencies_match_enumeration():
    first=torch.tensor([[0.,1.,2.]]);scores=torch.tensor([[0.,1.,3.,-1.]])
    pairs=torch.tensor([[[0,0],[0,2],[2,1],[2,2]]]);valid=torch.ones(1,4,dtype=torch.bool)
    p=conditional_log_prob(first,scores,pairs,valid)[0].exp()
    draws=torch.multinomial(p,30000,replacement=True,generator=torch.Generator().manual_seed(29))
    empirical=torch.bincount(draws,minlength=4)/30000
    assert torch.max((empirical-p).abs())<.012


@pytest.mark.parametrize('index',range(4))
def test_model_normalized_finite_bounded_and_fully_legal(assets,index):
    c,v,actors=assets;model=SmokeModel(c['model'],v).eval();row=encode(actors[index],c['model'])
    lp,value,h=model(collate([row],'cpu'))
    assert torch.isfinite(lp).all() and torch.isfinite(h).all() and abs(float(value[0].detach()))<=1
    assert abs(float(lp.exp().sum().detach())-1)<2e-6
    policy=NeuralPolicy(model,22,'fixture')
    decision=policy.select(actors[index])
    assert 0<=decision.candidate<len(row.candidates) and abs(decision.log_probability-float(lp[0,decision.candidate].detach()))<1e-6


def test_preview_is_360_ordered_four_picks_with_learning_credit(assets):
    c,v,actors=assets;model=SmokeModel(c['model'],v).eval();row=encode(actors[0],c['model'])
    lp,value,h=model(collate([row],'cpu'));assert row.candidates.shape==(360,4)
    (-lp[0,17]+value.square().mean()-.01*h.mean()).backward()
    assert model.preview_query.weight.grad.abs().sum()>0
    assert model.preview_recurrence.weight_hh.grad.abs().sum()>0
    assert model.value.weight.grad.abs().sum()>0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_candidate_order_and_batch_padding_do_not_change_probabilities(assets):
    c,v,actors=assets;model=SmokeModel(c['model'],v).eval()
    a,b=encode(actors[0],c['model']),encode(actors[2],c['model'])
    with torch.no_grad():
        alone,va,_=model(collate([b],'cpu'));together,vb,_=model(collate([a,b],'cpu'))
        shuffled=copy.deepcopy(b);perm=np.random.default_rng(2).permutation(len(b.candidates));shuffled.candidates=b.candidates[perm]
        other,_,_=model(collate([shuffled],'cpu'))
    assert torch.allclose(alone[0],together[1,:len(b.candidates)],atol=2e-6)
    assert torch.allclose(va[0],vb[1],atol=2e-6)
    assert torch.allclose(alone[0,perm],other[0],atol=2e-6)


def test_all_persistent_context_bytes_retained_and_only_events_windowed(assets):
    c,v,actors=assets;a=copy.deepcopy(actors[2]);row=encode(a,c['model'])
    raw=json.loads(a.observation['context'].tobytes());events=raw['public'].pop('events')
    from src.doubles.selfplay.provenance import canonical_bytes
    persistent=row.context[row.context_kind==0].reshape(-1)
    recovered=(persistent[persistent>0]-1).astype(np.uint8).tobytes()
    assert recovered==canonical_bytes(raw)
    recent=row.context[row.context_kind==1].reshape(-1)
    assert (recent[recent>0]-1).astype(np.uint8).tobytes()==canonical_bytes(events[-8:])
    limited=dict(c['model'],byte_chunk=4,max_context_chunks=1)
    with pytest.raises(ValueError,match='capacity'):encode(a,limited)


def test_feature_input_rejects_unknown_context_fields(assets):
    c,v,actors=assets;a=copy.deepcopy(actors[0]);raw=json.loads(a.observation['context'].tobytes());raw['diagnostic_truth']={}
    a.observation['context']=np.frombuffer(json.dumps(raw).encode(),dtype=np.uint8)
    with pytest.raises(ValueError,match='context schema'):encode(a,c['model'])


def test_seeded_initialization_is_from_scratch_and_reproducible(assets):
    c,v,_=assets;seed_runtime(42);a=SmokeModel(c['model'],v);seed_runtime(42);b=SmokeModel(c['model'],v)
    assert parameter_hash(a)==parameter_hash(b)
    seed_runtime(43);other=SmokeModel(c['model'],v);assert parameter_hash(a)!=parameter_hash(other)
