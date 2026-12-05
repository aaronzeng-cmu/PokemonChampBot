"""Focused diagnostic expansion tests; no mutation of the admitted foundation."""
import copy
import json
import os
from pathlib import Path
import pytest
from scripts.build_selfplay_native_diversity import transforms,replace_once,append_match
from scripts.check_selfplay_diversity import prospective,projected
from src.doubles.selfplay.diversity import NativeDiversityPool
from src.doubles.selfplay.provenance import file_hash
from src.doubles.selfplay.retention import audit_contract

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/os.environ.get('SELFPLAY_DIVERSITY_BUILD','tmp/selfplay-p3at-build-08/build-manifest.json')

@pytest.fixture(scope='module')
def pool():
    with NativeDiversityPool(BUILD,2) as p:yield p

@pytest.mark.parametrize('name',list(transforms()))
def test_every_frozen_anchor_is_unique_and_fail_closed(name):
    path=ROOT/'tmp/selfplay-p3ai-build-01'/name;old=path.read_bytes();s=path.read_text(encoding='utf-8-sig')
    for before,after in transforms()[name]:
        with pytest.raises(ValueError):replace_once(s.replace(before,''),before,after)
        with pytest.raises(ValueError):replace_once(s+'\n'+before,before,after)
        s=replace_once(s,before,after)
    assert path.read_bytes()==old

@pytest.mark.parametrize('repeats',(1,2,4,8))
def test_schedule_covers_every_ordered_pair_in_both_modes(repeats):
    schedule=prospective(repeats);assert schedule==prospective(repeats)
    assert schedule['admission'] is False and len(schedule['games'])==18*repeats
    for row in schedule['games']:
        assert all(sorted(p)==list(range(6)) for p in row['permutations'])
        assert all(len(set(row['bring'][s*4:s*4+4]))==4 for s in range(2))
        assert len(row['construction_seed'])==4 and row['cap']==512
    assert len({(tuple(r['teams']),r['mode']) for r in schedule['games']})==18

@pytest.mark.parametrize('value',(-1,0,9,True,1.0))
def test_unbounded_or_implicit_schedule_rejected(value):
    with pytest.raises(ValueError):prospective(value)

@pytest.mark.parametrize('value',(-1,1<<32,True,1.0))
def test_invalid_schedule_seed_rejected(value):
    with pytest.raises(ValueError):prospective(1,value)

def test_prospective_holdback_seeds_are_separate_from_debugging():
    debug={tuple(r['construction_seed']) for r in prospective(1)['games']}
    fresh=prospective(4,320261023)
    assert not debug.intersection(tuple(r['construction_seed']) for r in fresh['games'])

@pytest.mark.parametrize('teams',([2,0],[0,2],[2,2],[0,1],[1,0]))
@pytest.mark.parametrize('mode',('cts','ots'))
def test_exact_training_candidate_constructs_detached_actors(pool,teams,mode):
    pool.reset_preview_diagnostic(0,[9,12,13,14],42,teams,mode=mode)
    view=pool.preview_view(0,0);old=copy.deepcopy(view)
    assert len(view['observation']['own'])==6
    pool.enable_gen5_diagnostic(0);pool.submit_preview_diagnostic(0,[[0,3,1,4],[0,3,1,4]],0)
    assert view==old
    assert pool.effects_trusted(0)['sides']==[{},{}]
    pool.actor_view(0,0);pool.actor_view(0,1)

@pytest.mark.parametrize('teams',([3,0],[-1,0],[True,0],[0],[0,1,2]))
def test_extra_or_boolean_team_selector_rejected(pool,teams):
    with pytest.raises(ValueError):pool.reset_preview_diagnostic(0,[9,12,13,14],42,teams)

@pytest.mark.parametrize('method',('reset_training','dependencies_trusted','logging_trusted','retention_trusted','control_trusted',
    'transport_trusted','constructor_trusted','payload_trusted','forward_trusted','queue_trusted','startup_chance_trusted','semantic_chance_trusted'))
def test_no_historical_certificate_or_training_export_reused(pool,method):
    with pytest.raises(ValueError):getattr(pool,method)(0)

def test_wrong_foundation_rejected():
    with pytest.raises(ValueError):NativeDiversityPool(ROOT/'tmp/selfplay-p3ai-build-01/build-manifest.json')

def test_exact_candidate_binding_and_original_teams_preserved(pool):
    cfg=json.loads((ROOT/'config/selfplay/native_diversity.json').read_text())
    assert file_hash(ROOT/cfg['foundation'])==cfg['foundation_sha256']
    original=json.loads((ROOT/'tmp/selfplay-p3ai-build-01/cohort.json').read_text())
    assert pool.cohort['teams'][:2]==original['teams']
    assert pool.cohort['teams'][2]['runtime_sha256']==cfg['additional_runtime_sha256']
    assert all(t['split']=='train' for t in pool.cohort['teams'])
    assert pool.build['native_training_teams_admitted']==0

def test_new_label_append_does_not_replace_existing_arms():
    text='fn f(a:u32)->u32{match a{1=>10,_=>0}}'
    result=append_match(text,'f',['2=>20,'])
    assert result=='fn f(a:u32)->u32{match a{1=>10,2=>20,_=>0}}'

def test_historical_retention_argument_rejects_new_side_state(pool):
    contract=json.loads((ROOT/'tmp/selfplay-p3ai-build-01/gen5-retention-contract.json').read_text())
    with pytest.raises(ValueError,match='Retained declaration changed'):audit_contract(pool.build,contract)

def test_existing_corpus_builder_is_preserved_and_native_builder_is_separate():
    before=json.loads((ROOT/'tmp/selfplay-p3at-start-01/before.json').read_text())
    prior=next(r for r in before['source_tree']['files'] if r['path']=='scripts/build_selfplay_diversity.py')
    assert file_hash(ROOT/prior['path'])==prior['sha256']
    assert (ROOT/'scripts/build_selfplay_native_diversity.py').is_file()
