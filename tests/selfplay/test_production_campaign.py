"""Readiness and production integration preserve strict sources and admission floors."""
from pathlib import Path
import copy,json
import pytest
from src.doubles.selfplay import reviewed_validation as v,production_campaign as p,campaign_execution as e
from src.doubles.selfplay.provenance import digest,write_json

def test_readiness_cannot_be_green_when_current_production_preflight_rejects(monkeypatch):
    monkeypatch.setattr(v,'historical_basis',lambda:{})
    monkeypatch.setattr(v,'read_basis',lambda:({'inputs':{'build':{'path':'some-build'}}},{}))
    def reject(*args):raise ValueError('Current evidence source drift')
    monkeypatch.setattr(v,'preflight',reject)
    r=v.readiness()
    assert r['historical_accepted_basis_intact'] and not r['ready_for_diagnostic_freeze']
    assert not r['ready_to_freeze_new_campaign'] and any('source drift' in x for x in r['blockers'])

def test_missing_repaired_contract_is_not_implicit_readiness(monkeypatch):
    monkeypatch.setattr(v,'historical_basis',lambda:{})
    def missing():raise FileNotFoundError('Unbound repaired build')
    monkeypatch.setattr(v,'read_basis',missing)
    assert not v.readiness()['ready_to_freeze_new_campaign']

@pytest.mark.parametrize('lanes',[2,4])
def test_all_sixty_four_templates_are_balanced_by_policy_in_every_lane(lanes):
    rows=json.loads(Path('tmp/selfplay-p3ad-preparation-01/schedule.json').read_text())['games']
    assigned=p.allocate(rows,lanes);ids={r['id'] for r in rows}
    assert len(assigned)==lanes and {r['id'] for xs in assigned for r in xs}==ids
    for xs in assigned:
        assert len(xs)==64//lanes and len(xs)%16==0
        assert {r['mechanics_policy'] for r in xs}=={'contact','freeze','burn','terrain','moonblast'}
        assert sum(r['mechanics_policy']=='burn' for r in xs)==16//lanes
        assert [rows.index(r) for r in xs]==sorted(rows.index(r) for r in xs)

@pytest.mark.parametrize('lanes',[0,1,3,8,True])
def test_unsupported_allocation_rejects(lanes):
    with pytest.raises(ValueError):p.allocate([],lanes)

def test_execution_routes_only_frozen_reviewed_sessions_to_new_comparator():
    row={'schedule':{'path':'fixed-schedule'}};out=Path('attempt')
    base={'runtime':{'python':{'path':'pinned-python'}},'build':{'path':'fixed-build'}}
    assert e.command_for(base,row,out)[2].endswith('check_selfplay_campaign.py')
    assert e.command_for({**base,'comparator':'reviewed-production'},row,out)[2].endswith('check_selfplay_production_campaign.py')

def test_diagnostic_mode_keeps_unchanged_admission_floors():
    from src.doubles.selfplay.admission_campaign import decision
    from src.doubles.selfplay.accepted_contract import REQUIREMENTS
    s={'all_shards_complete':True,'clean_execution':True,'ordered_single_attempts':True,'diagnostic_games':64,'diagnostic_boundaries':2000}
    r=decision(REQUIREMENTS,[s],{'ordinary_family_pass':True})
    assert not r['campaign_pass'] and r['failure_reasons']==['full-game-floor','boundary-floor']

def test_unreviewed_long_campaign_rejects_before_output(tmp_path,monkeypatch):
    monkeypatch.setattr(p,'read_basis',lambda:({},{}))
    monkeypatch.setattr(p,'fresh_output',lambda q:q)
    out=tmp_path/'never-created'
    with pytest.raises(ValueError,match='independent milestone review'):p.freeze(out)
    assert not out.exists()

def test_current_reviewed_basis_covers_real_production_preflight():
    d,b=v.read_basis();s,actual=v.preflight(v.ROOT/d['inputs']['build']['path'],v.ROOT/'tmp/selfplay-p3ad-preparation-01/schedule.json')
    assert actual==b and len(s['games'])==64 and not d['integration_review_accepted']
    assert d['requirements']['full_games']==1000 and d['requirements']['boundaries']==100000
