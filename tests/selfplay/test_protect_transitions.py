"""LCG fixture construction and actual sealed native/original transition evidence."""
import copy,json,subprocess
from pathlib import Path
from types import SimpleNamespace
import pytest
from src.doubles.selfplay.protect_transitions import fixtures,seed_before,words,validate,N
ROOT=Path(__file__).resolve().parents[2]

def evidence():
    p=ROOT/'tmp/selfplay-p3y-protect-01'
    rows=json.loads((p/'fixtures.json').read_text());native=json.loads((p/'native.json').read_text());original=json.loads((p/'original.json').read_text())
    return rows,native,original
def test_known_original_gen5_vector():assert words([0,0,0,0],3)==[0,1904791564,183838931]
@pytest.mark.parametrize('counter',[3,9,27,81,243,729])
def test_inversion_crosses_exact_success_boundary(counter):
    mass=(N+counter-1)//counter
    for word in (0,mass-1,mass,N-1):assert words(seed_before(word,12345),1)==[word]
@pytest.mark.parametrize('key,value',[('counter',True),('counter',728),('duration',0),('will_act',1),('ties',0),('status',6),('seed',[0,0,0,65536]),('seed',[0,0,0,True]),('extra',None)])
def test_bad_fixture_inputs_reject(key,value):
    row=next(r for r in fixtures() if r['counter']==81);row[key]=value
    with pytest.raises(ValueError):validate(row)
def test_actual_complete_matrix_agrees_and_has_no_normal_credit():
    rows,native,original=evidence();assert rows==fixtures() and len(rows)==660 and native==original
    m=json.loads((ROOT/'tmp/selfplay-p3y-protect-01/run-manifest.json').read_text());assert not m['errors'] and m['normal_battle_games']==m['natural_frequency_samples']==m['admission_games']==0
@pytest.mark.parametrize('counter',[0,3,9,27,81,243,729])
def test_native_success_failure_expiry_and_conditional_contexts(counter):
    rows,native,_=evidence();pairs=[(r,n) for r,n in zip(rows,native,strict=True) if r['counter']==counter]
    successes=[(r,n) for r,n in pairs if n['stages'][0]['protect']];assert successes
    assert any(r['status']==2 for r,n in successes)
    for row,n in successes:
        first=n['stages'][0];assert first['counter']==(3 if counter==0 else min(counter*3,729)) and first['duration']==2
        assert n['stages'][1]['duration']==1 and n['stages'][2]['stall'] is False and n['stages'][2]['counter']==0
    if counter:
        failures=[n for r,n in pairs if r['status']==0 and r['will_act'] and not n['stages'][0]['protect']];assert failures
        assert all(n['stages'][0]['counter']==0 and len(n['stages'][0]['words'])==1 for n in failures)
    assert all(not n['stages'][0]['words'] for r,n in pairs if not r['will_act'] and not r['status'])
def test_native_rejects_unreviewed_counter_before_output():
    r=subprocess.run([str(ROOT/'tmp/selfplay-p3y-protect-01/fixture.exe')],input='bad,728,1,1,1,0,0,0,0,0\n',capture_output=True,text=True,timeout=30);assert r.returncode and not r.stdout
def test_current_regulation_guard_precedes_output(monkeypatch,tmp_path):
    from scripts import check_selfplay_protect_transitions as check
    monkeypatch.setattr(check,'REGULATION',SimpleNamespace(doubles_format='wrong-regulation'))
    out=tmp_path/'absent'
    # Path must be inside tmp to reach the regulation guard.
    out=ROOT/'tmp'/('p3y-regulation-reject-'+tmp_path.name)
    with pytest.raises(ValueError,match='regulation'):check.check(out,ROOT/'tmp/selfplay-p3w-build-01/build-manifest.json')
    assert not out.exists()
