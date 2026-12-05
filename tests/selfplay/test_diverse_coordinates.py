"""Exact string/reference chart equivalence, including adversarial boundaries."""
import json
import pytest
import numpy as np
from src.doubles.selfplay import actor_coordinates as old
from src.doubles.selfplay import diverse_coordinates as fast
from src.doubles.selfplay import archival_contract as archive
from src.doubles.selfplay.smoke_model import from_json
from src.doubles.selfplay.restricted_capability import ROOT


@pytest.fixture(scope='module')
def actor():
    return from_json(archive.strict_json(ROOT/'tmp/selfplay-p3aq-start-01/actor-move-0.json'))


@pytest.mark.parametrize('text',['r0','r5','r6','r0\n','ally0:r4','foe1:seen0','xally0:r4',' ally1:r5 ',
    'neutral','gallade','foe','ally','allY0:r1','éally0:r0','foe0:seen0 ally1:r3 ally:r0','r99'])
@pytest.mark.parametrize('reverse',[False,True])
def test_fast_chart_preserves_all_reference_boundaries(actor,text,reverse):
    dto=actor.as_json();ctx=json.loads(bytes(dto['observation']['context']))
    ctx['public']['events'].append({'type':'-message','fields':[text]})
    dto['observation']['context']=list(json.dumps(ctx,separators=(',',':')).encode())
    a=from_json(dto);kwargs={'roster':(1,0,2,3,4,5),'ally':(1,0) if reverse else (0,1),'foe':(1,0)}
    assert old.relabel(a,**kwargs).as_json()==fast.relabel(a,**kwargs).as_json()


def test_fast_canonical_identical_chart_and_candidate_bijection(actor):
    a,b=old.canonical(actor),fast.canonical(actor)
    assert a.actor.as_json()==b.actor.as_json()
    for key in ('to_original','to_canonical','roster','ally','foe','opponent_preview'):
        assert getattr(a,key)==getattr(b,key)
    assert sorted(b.to_original)==list(range(len(actor.pairs)))
