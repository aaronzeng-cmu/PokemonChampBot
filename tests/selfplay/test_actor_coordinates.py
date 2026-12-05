import copy
import json
from pathlib import Path
import random

import numpy as np
import pytest
import torch

from src.doubles.selfplay.actor_coordinates import canonical, relabel, inverse
from src.doubles.selfplay.coordinate_policy import CoordinateModel, CoordinatePolicy
from src.doubles.selfplay.smoke_model import from_json, encode, collate, parameter_hash, seed_runtime

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope='module')
def fixtures():
    c = json.loads((ROOT/'config/selfplay/ppo_smoke.json').read_text())
    b = json.loads((ROOT/'tmp/selfplay-p3ai-build-01/build-manifest.json').read_text())
    dex = json.loads(Path(b['artifacts']['dex.json']['path']).read_text())
    vocab = {k:max(r['numeric_id'] for r in dex[k]) for k in ('species','moves','items','abilities','natures')}
    actors = [from_json(json.loads((ROOT/f'tmp/selfplay-p3aq-start-01/actor-{phase}-{side}.json').read_text()))
              for phase in ('preview','move') for side in range(2)]
    seed_runtime(743)
    return c, CoordinateModel(c['model'], vocab).eval(), actors


@pytest.mark.parametrize('index', range(4))
@pytest.mark.parametrize('seed', range(8))
def test_coordinate_bijections_are_lossless_and_canonical_chart_is_invariant(fixtures,index,seed):
    _, _, actors = fixtures; actor = actors[index]; rng = random.Random(seed)
    roster = tuple(rng.sample(range(6),6)); preview = tuple(rng.sample(range(6),6))
    ally = (1,0) if actor.phase != 'preview' and seed%2 else (0,1)
    foe = (1,0) if actor.phase != 'preview' and seed%3 else (0,1)
    other = relabel(actor,roster=roster,ally=ally,foe=foe,opponent_preview=preview)
    restored = relabel(other,roster=inverse(roster),ally=inverse(ally),foe=inverse(foe),opponent_preview=inverse(preview))
    assert restored.as_json() == actor.as_json()
    a,b=canonical(actor),canonical(other)
    assert a.actor.as_json() == b.actor.as_json()
    assert sorted(a.to_original) == list(range(len(a.to_original)))
    assert all(a.to_original[a.to_canonical[i]] == i for i in range(len(a.to_original)))


@pytest.mark.parametrize('index',range(4))
def test_full_policy_probabilities_values_and_samples_remap_exactly(fixtures,index):
    c,model,actors=fixtures;actor=actors[index]
    other=relabel(actor,roster=(5,2,0,3,1,4),ally=(1,0) if actor.phase!='preview' else (0,1),
                  foe=(1,0) if actor.phase!='preview' else (0,1),opponent_preview=(2,4,1,5,3,0))
    a,b=canonical(actor),canonical(other)
    with torch.no_grad():
        lp,v,h=model(collate([encode(a.actor,c['model']),encode(b.actor,c['model'])],'cpu'))
    assert torch.equal(lp[0],lp[1]) and torch.equal(v[0],v[1]) and torch.equal(h[0],h[1])
    one=CoordinatePolicy(model,303,parameter_hash(model));two=CoordinatePolicy(model,303,parameter_hash(model))
    for _ in range(12):
        x,y=one.select(actor),two.select(other)
        assert x.candidate==y.candidate # relabel preserves candidate row identity
        assert x.log_probability==y.log_probability and x.value==y.value


def test_candidate_order_and_player_batch_exchange_preserve_distribution(fixtures):
    c,model,actors=fixtures;actor=actors[2];data=actor.as_json()
    permutation=np.random.default_rng(4).permutation(len(data['pairs']));data['pairs']=[data['pairs'][i] for i in permutation]
    other=from_json(data)
    a,b=canonical(actor),canonical(other)
    assert a.actor.as_json()==b.actor.as_json()
    rows=[encode(canonical(x).actor,c['model']) for x in actors]
    with torch.no_grad():
        lp,v,_=model(collate(rows,'cpu'));back,value,_=model(collate(list(reversed(rows)),'cpu'))
    assert torch.allclose(lp,back.flip(0),atol=1e-6) and torch.allclose(v,value.flip(0),atol=1e-6)


def test_coordinate_transform_rejects_ambiguous_or_unknown_contracts(fixtures):
    _,_,actors=fixtures
    with pytest.raises(ValueError,match='Preview'):relabel(actors[0],ally=(1,0))
    with pytest.raises(ValueError,match='permutation'):relabel(actors[0],roster=(0,)*6)
    data=actors[0].as_json();data['observation']['own'][1][0]=data['observation']['own'][0][0]
    with pytest.raises(ValueError,match='unique'):canonical(from_json(data))
    data=actors[0].as_json();data['observation']['truth']=[1]
    with pytest.raises(ValueError,match='schema'):canonical(from_json(data))
