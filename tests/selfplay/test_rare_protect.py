"""Selection honesty, actual original words/contexts and closed public policy."""
import copy,json,subprocess
from functools import lru_cache
from pathlib import Path
import pytest
from src.doubles.selfplay.rare_protect import candidate,passes,validate_schedule,preflight
from scripts.check_selfplay_gen5 import references
from scripts.check_selfplay_rare_protect_evidence import verify_prefix
ROOT=Path(__file__).resolve().parents[2]
@lru_cache(maxsize=1)
def cases():
    p=ROOT/'tmp/selfplay-p3ab-search-01';schedule=json.loads((p/'selected-schedule.json').read_text());indices=json.loads((p/'search-result.json').read_text())['indices'];games=list(references(ROOT/'tmp/selfplay-p3ab-witnesses-01/reference.jsonl'));return schedule,indices,games

@pytest.mark.parametrize('i',range(8))
def test_selected_prefix_is_actual_complete_unpatched_game(i):
    s,indices,gs=cases();events=verify_prefix(s['games'][i],gs[i],indices[i]);assert [e['counter'] for e in events]==[3,9,27,81,243,729]
    assert all(e['success'] for e in events[:5]) and not events[-1]['success']

@pytest.mark.parametrize('index',[-1,268435456,True,1.5])
def test_search_bound_and_type(index):
    with pytest.raises(ValueError):candidate(index)

def test_initial_seeds_satisfy_constraints_without_reseed():
    assert not passes(candidate(0))
    assert all(passes(candidate(i)) for i in cases()[1])

@pytest.mark.parametrize('change',['seed','incomplete','constructor','entry','cursor_word','counter','pp','slots','switch','ordinal','draw_word'])
def test_false_reachability_evidence_rejects(change):
    s,indices,gs=cases();row=copy.deepcopy(s['games'][0]);g=copy.deepcopy(gs[0])
    if change=='seed':row['construction_seed'][0]^=1
    elif change=='incomplete':g['complete']=False
    elif change=='constructor':g['initial']['gen5']['position']=9
    elif change=='entry':g['initial']['gen5']['post_entry_words']=[0]
    elif change=='cursor_word':g['boundaries'][-1]['gen5']['post_entry_words'][0]^=1
    elif change=='counter':g['boundaries'][5]['state']['mons'][0]['stall_counter']=243
    elif change=='pp':g['boundaries'][5]['state']['mons'][0]['pp'][3]+=1
    elif change=='slots':g['boundaries'][0]['choices'][0]['slot']=2
    elif change=='switch':g['boundaries'][0]['choices'][0]['kind']=2
    else:
        event=next(e for e in g['boundaries'][1]['mechanics'] if e['role']=='protect');event['ordinal' if change=='ordinal' else 'word']+=1
    with pytest.raises(ValueError):verify_prefix(row,g,indices[0])

@pytest.mark.parametrize('change',['extra','patch','unknown_policy','legacy','bool_seed','teams','permutations','bring','mode','cap','policy_seed'])
def test_closed_schedule_rejects_before_engine_load(change):
    s=copy.deepcopy(cases()[0]);r=s['games'][0]
    if change=='extra':s['extra']=0
    elif change=='patch':r['patches']=[]
    elif change=='unknown_policy':r['mechanics_policy']='uniform'
    elif change=='legacy':r['chance_mode']='legacy'
    elif change=='bool_seed':r['construction_seed'][0]=True
    elif change=='teams':r['teams'].reverse()
    elif change=='permutations':r['permutations'][0].reverse()
    elif change=='bring':r['bring'][0],r['bring'][1]=r['bring'][1],r['bring'][0]
    elif change=='mode':r['mode']='ots'
    elif change=='cap':r['cap']=201
    elif change=='policy_seed':r['seed']+=1
    with pytest.raises(ValueError):validate_schedule(s)

def test_direct_node_rejects_layout_drift():
    s=copy.deepcopy(cases()[0]);s['games'][0]['teams'].reverse()
    js="const fs=require('node:fs'),c=JSON.parse(fs.readFileSync('config/selfplay/rare_protect_driver.json'));const hash=require('node:crypto').createHash('sha256').update(fs.readFileSync('config/selfplay/rare_protect.json')).digest('hex');try{require('./scripts/selfplay_rare_protect_driver').validate(JSON.parse(process.argv[1]),c,hash);process.exit(3);}catch(e){if(!String(e).includes('rare Protect cohort/policy'))throw e;}"
    r=subprocess.run(['node','-e',js,json.dumps(s)],cwd=ROOT,capture_output=True,text=True);assert r.returncode==0,r.stderr

def test_public_only_policy_and_legal_fallback():
    js="""const assert=require('node:assert/strict'),P=require('./scripts/selfplay_rare_protect_policy');
const view={observation:{turn:1,own:[{active_slot:0,set:{species:'Raichu'}},{active_slot:1,set:{species:'Gholdengo'}}]},request:{phase:'move',slots:[[{kind:'move',mechanic:'none',move_id:'protect',code:9},{kind:'move',mechanic:'none',move_id:'zapcannon',target:1,code:10}],[{kind:'move',mechanic:'none',move_id:'nastyplot',code:19},{kind:'move',mechanic:'none',move_id:'shadowball',target:1,code:20}]],legal_pairs:[[9,19],[9,20],[10,19],[10,20]]}};
const strict=new Proxy(view,{get(o,k){assert.ok(['observation','request'].includes(k));return o[k];}});
assert.deepEqual(P.pairs(strict,'rareprotect'),[[9,19]]);view.observation.turn=9;assert.deepEqual(P.pairs(strict,'rareprotect'),[[10,20]]);
view.request.phase='replacement';view.request.legal_pairs=[[1,0]];assert.deepEqual(P.pairs(strict,'rareprotect'),[[1,0]]);
assert.throws(()=>P.pairs(view,'unknown'));"""
    r=subprocess.run(['node','-e',js],cwd=ROOT,capture_output=True,text=True);assert r.returncode==0,r.stderr

def test_wrong_regulation_rejects(monkeypatch):
    from types import SimpleNamespace
    import src.doubles.selfplay.rare_protect as m
    monkeypatch.setattr(m,'REGULATION',SimpleNamespace(doubles_format='wrong'))
    with pytest.raises(ValueError,match='regulation'):preflight(ROOT/'tmp/selfplay-p3aa-build-02/build-manifest.json',ROOT/'tmp/selfplay-p3ab-search-01/selected-schedule.json')
