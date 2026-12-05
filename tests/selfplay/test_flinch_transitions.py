"""Isolated application boundary evidence, with no natural-game credit."""
import json,subprocess
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import pytest
from src.doubles.selfplay.flinch_transitions import fixtures,validate,csv,FIELDS
from src.doubles.selfplay.protect_transitions import words
ROOT=Path(__file__).resolve().parents[2]
EVIDENCE=ROOT/'tmp/selfplay-p3z-flinch-02'

@lru_cache(maxsize=1)
def evidence():
    return tuple(json.loads((EVIDENCE/n).read_text(encoding='utf-8')) for n in ('fixtures.json','native.json','original.json'))

@pytest.mark.parametrize('key,value',[('target_slot',1),('user_actions',True),('user_actions',1),('target_actions',2),('protected',False),('hp',0),('target_status',1),('source_status',6),('existing',2),('ties',2),('seed',[0,0,0,65536]),('seed',[0,0,True,0]),('id',1),('extra',0)])
def test_unsupported_context_rejected(key,value):
    row=fixtures()[0];row[key]=value
    with pytest.raises(ValueError):validate(row)

def test_complete_cartesian_design_and_serialization():
    rows=fixtures();assert len(rows)==1536 and len({csv(r) for r in rows})==1536
    assert all(len(csv(r).split(','))==14 for r in rows)
    assert len({tuple(r[k] for k in FIELDS) for r in rows})==384

def test_all_application_action_residual_stages_agree():
    rows,native,original=evidence();assert rows==fixtures() and native==original
    m=json.loads((EVIDENCE/'run-manifest.json').read_text())
    assert not m['errors'] and m['compared_stages']==4608 and m['restored_native_residuals']==1536
    assert m['normal_battle_games']==m['natural_frequency_samples']==m['admission_games']==m['admission_boundaries']==m['native_training_teams_admitted']==0
    assert not m['supported_driver_reachability_proved'] and not m['complete_supported_domain_contract']

def test_seed_words_and_cursor_are_compared_at_every_stage():
    rows,native,_=evidence()
    for row,result in zip(rows,native,strict=True):
        for stage in result['stages']:assert stage['words']==words(row['seed'],len(stage['words']))

@pytest.mark.parametrize('context',['ghost','protected','knockout'])
def test_blocked_or_knocked_out_target_does_not_gain_new_flinch(context):
    rows,native,_=evidence();selected=[]
    for r,n in zip(rows,native,strict=True):
        first=n['stages'][0]
        applies={'ghost':r['target_slot']==2,'protected':r['protected']==1,'knockout':first['target_hp']==0}[context]
        if applies and not r['existing']:selected.append(first)
    assert selected and all(not s['flinch'] and not s['flinch_volatile'] for s in selected)

def test_new_flinch_visible_before_action_prevents_pp_spending():
    rows,native,_=evidence();seen=0
    for r,n in zip(rows,native,strict=True):
        a,b,c=n['stages']
        if a['flinch'] and not r['existing'] and not r['target_actions'] and r['target_status']==0:
            seen+=1;assert a['target_pp']==b['target_pp'] and b['target_actions']==1
            assert any('|cant|' in line and '|flinch' in line for line in b['lines'])
            assert not c['flinch'] and not c['flinch_volatile']
    assert seen

def test_already_acted_target_retains_transient_until_residual():
    rows,native,_=evidence();seen=0
    for r,n in zip(rows,native,strict=True):
        a,b,c=n['stages']
        if (r['target_actions'] or r['protected']) and a['flinch'] and a['target_hp']>0:
            seen+=1;assert a==b and not c['flinch'] and not c['flinch_volatile']
    assert seen

@pytest.mark.parametrize('status',[2,6])
def test_actual_status_precedence_and_consumed_words(status):
    rows,native,_=evidence();seen=0
    for r,n in zip(rows,native,strict=True):
        a,b,c=n['stages']
        if r['target_status']==status and a['flinch'] and a['target_hp']>0 and not r['protected'] and not r['target_actions']:
            seen+=1;assert a['target_pp']==b['target_pp']
            assert len(b['words'])==len(a['words'])+(status==6)
            reason='frz' if b['target_status']=='frz' else 'flinch'
            assert any('|cant|' in line and line.endswith('|'+reason) for line in b['lines'])
    assert seen

def test_native_parser_rejects_unsupported_target_before_output():
    r=subprocess.run([str(EVIDENCE/'fixture.exe')],input='bad,1,0,0,0,100,0,0,0,1,1,2,3,4\n',capture_output=True,text=True,timeout=30)
    assert r.returncode and not r.stdout

def test_current_regulation_guard_before_output(monkeypatch,tmp_path):
    from config import regulation
    from config import settings  # Finish derived settings before substituting the guard input.
    from scripts.check_selfplay_flinch_transitions import check
    monkeypatch.setattr(regulation,'REGULATION',SimpleNamespace(doubles_format='wrong-regulation'))
    out=ROOT/'tmp'/('p3z-regulation-reject-'+tmp_path.name)
    with pytest.raises(ValueError,match='regulation'):check(out,ROOT/'tmp/selfplay-p3w-build-01/build-manifest.json')
    assert not out.exists()
