"""Every learned control family gets both roles/sheets; bridge rejects widening."""
import copy,ast
from pathlib import Path
import pytest
from src.doubles.selfplay import archival_contract as a
from src.doubles.selfplay.provenance import file_hash
from src.doubles.selfplay.restricted_capability import ROOT
from src.doubles.selfplay.tactical_control_scope import control_rows
from src.doubles.selfplay.tactical_coverage_bridge import INPUT,RUNTIME,ADDED,compatible,normalized
from src.doubles.selfplay.tactical_protocol import source_names
from src.doubles.selfplay import tactical_coverage_bridge as bridge


@pytest.mark.parametrize('seed',[2026102901,2026102902,2026102903])
@pytest.mark.parametrize('arm',['control','mixed','teacher-mixed','typed-teacher-mixed'])
@pytest.mark.parametrize('count',[8,64,128])
def test_all_control_families_cover_both_sheets_and_learner_roles(seed,arm,count):
    rows=control_rows(seed,arm,list(range(32)),count)
    assert len(rows)==count and len({r['context_id'] for r in rows})==count
    families={r['teams'][r['learner_side']] for r in rows}
    assert len(families)==count//4
    for family in families:
        assert {(r['mode'],r['learner_side']) for r in rows if r['teams'][r['learner_side']]==family}=={('cts',0),('cts',1),('ots',0),('ots',1)}
    assert rows==control_rows(seed,arm,list(range(32)),count)
    if count==128:assert families==set(range(32))


@pytest.mark.parametrize('count',[0,4,16,32,256])
def test_unapproved_control_count_rejected(count):
    with pytest.raises(ValueError):control_rows(2026102901,'control',list(range(32)),count)


@pytest.fixture
def bridge_pair(monkeypatch):
    old=a.envelope(INPUT)
    new=a.manifest(ROOT/'tmp/selfplay-p3bp-proposal-07/run-manifest.json')
    # This is the archived parity-only bridge. Current correction semantics
    # deliberately do not qualify; test its immutable reviewed capsule.
    monkeypatch.setattr(bridge,'ROOT',ROOT/'tmp/selfplay-p3bp-proposal-07/source')
    return old,new


def test_bridge_is_only_scope_scheduling_not_training_reimplementation(bridge_pair):
    old,new=bridge_pair;r=compatible(old,new)
    assert set(r['added_sources'])==ADDED and r['unchanged_model_teacher_collector_and_ppo'] is True
    assert len(r['normalized_runtime_ast_sha256'])==3


@pytest.mark.parametrize('name',['tactical_model.py','tactical_teacher.py','tactical_supervision.py','tactical_learning.py','smoke_ppo.py','tactical_statistics.py'])
def test_bridge_rejects_other_learner_feature_teacher_ppo_statistical_edits(bridge_pair,name):
    old,new=bridge_pair;new['sources']['src/doubles/selfplay/'+name]='0'*64
    with pytest.raises(ValueError,match='Only reviewed'):compatible(old,new)


@pytest.mark.parametrize('field',['design','pool','parent_checkpoints','representation_contract','learner','dataset'])
def test_bridge_rejects_changed_contract_or_data(bridge_pair,field):
    old,new=bridge_pair;new[field]={}
    with pytest.raises(ValueError,match='Ancestry'):compatible(old,new)


def test_budget_cannot_smuggle_more_primary_games(bridge_pair):
    old,new=bridge_pair;new['budget']['primary_training_games']+=64
    with pytest.raises(ValueError,match='Only complete'):compatible(old,new)


@pytest.mark.parametrize('name',sorted(RUNTIME))
def test_ast_normalization_detects_unrelated_executable_code(bridge_pair,name):
    old,new=bridge_pair;before=a.checked(old['artifacts']['source/'+name]).read_text(encoding='utf-8-sig');after=a.checked(new['artifacts']['source/'+name]).read_text(encoding='utf-8-sig')
    assert normalized(name,before,prior=True)==normalized(name,after,prior=False)
    assert normalized(name,before,prior=True)!=normalized(name,after+'\nraise RuntimeError("unreviewed runtime change")\n',prior=False)


def test_parity_schedule_expression_is_exact_not_any_rows_replacement(bridge_pair):
    text=(ROOT/'src/doubles/selfplay/tactical_diagnostic.py').read_text(encoding='utf-8-sig')
    altered=text.replace("control_rows(seed,arm,m['pool']['selected']['train'],count)","control_rows(seed,arm,m['pool']['selected']['final'],count)")
    with pytest.raises(ValueError,match='Unexpected learned'):normalized('src/doubles/selfplay/tactical_diagnostic.py',altered,prior=False)


def test_new_request_correction_runtime_cannot_reuse_the_old_parity_only_bridge():
    old=a.envelope(INPUT);new=copy.deepcopy(old)
    base=a.envelope(a.checked(old['base_proposal']))
    new['sources']={n:file_hash(ROOT/n) for n in source_names(base)}
    with pytest.raises(ValueError,match='Foreign/missing'):compatible(old,new)
