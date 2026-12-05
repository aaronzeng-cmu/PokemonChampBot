"""Trusted state and consumed-word contract; admission deliberately remains closed."""
import json
import os
from pathlib import Path
import re
import subprocess
import pytest
from scripts.check_selfplay_preview import prospective,reset
from scripts.check_selfplay_callbacks import references
from src.doubles.selfplay.callbacks import NativeCallbackPool

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/os.environ.get('SELFPLAY_CALLBACK_BUILD','tmp/selfplay-p3j-build-final-03/build-manifest.json')

@pytest.fixture(scope='module')
def pool():
    with NativeCallbackPool(BUILD,2) as p:yield p

@pytest.fixture(scope='module')
def cases(tmp_path_factory,pool):
    rows=prospective(8)['games'];out=tmp_path_factory.mktemp('future-reference')
    (out/'schedule.json').write_text(json.dumps({'games':rows}))
    p=subprocess.run(['node',str(ROOT/'scripts/selfplay_callback_oracle.js'),pool.build['engine_root'],pool.build['artifacts']['cohort.json']['path'],pool.build['artifacts']['dex.json']['path'],str(out/'schedule.json'),str(out/'reference.jsonl')],capture_output=True,text=True,timeout=90)
    assert p.returncode==0,p.stderr
    return list(zip(rows,references(out/'reference.jsonl'),strict=True))

@pytest.mark.parametrize('case',range(8))
def test_canonical_extension_chance_and_complete_snapshot(pool,cases,case):
    row,ref=cases[case];reset(pool,row);state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
    assert pool.future_trusted(0)==ref['initial']['future']
    assert pool.callbacks_trusted(0)==ref['initial']['callbacks']
    for step in ref['boundaries']:
        before=pool.future_trusted(0,1)
        with pytest.raises(ValueError):pool.step_diagnostic(0,step['choices'],state['core']['roster']['revision']+1)
        assert pool.future_trusted(0,1)==before
        snap=pool.snapshot_trusted(0);pool.restore_trusted(1,snap);pool.free_snapshot(snap)
        assert pool.future_trusted(0,1)==pool.future_trusted(1,1)
        revision=state['core']['roster']['revision'];state=pool.step_diagnostic(0,step['choices'],revision)
        assert pool.step_diagnostic(1,step['choices'],revision)==state
        assert pool.rewards_diagnostic(0)==pool.rewards_diagnostic(1)==step['rewards']
        assert pool.future_trusted(0)==pool.future_trusted(1)==step['future']
        assert pool.future_trusted(0,1)==pool.future_trusted(1,1)
        assert pool.callbacks_trusted(0)==pool.callbacks_trusted(1)==step['callbacks']
        trace=[{k:t[k] for k in ('channel','occurrence','word')} for t in step['trace'] if 'channel' in t]
        assert pool.future_trusted(0,2)==pool.future_trusted(1,2)==trace
    assert ref['complete']
    with pytest.raises(ValueError,match='admission'):pool.reset_training()

@pytest.mark.parametrize('kind',[True,-1,4,1.0,None])
def test_bad_export_kind_rejected(pool,kind):
    with pytest.raises(ValueError):pool.future_trusted(0,kind)

def test_preview_has_no_fabricated_battle_future(pool,cases):
    reset(pool,cases[0][0])
    with pytest.raises(ValueError):pool.future_trusted(0)

def test_state_exports_are_detached(pool,cases):
    row,_=cases[0];reset(pool,row);pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
    v=pool.future_trusted(0);v['mons'].clear();assert len(pool.future_trusted(0)['mons'])==12

def test_no_unclassified_native_fields(pool):
    contract=json.loads((ROOT/'config/selfplay/callback_contract.json').read_text())
    assert contract['status']=='partial_future_contract_not_admission'
    for name,row in contract['structs'].items():
        source=Path(pool.build['artifacts'][row['source']]['path']).read_text(encoding='utf-8-sig')
        body=re.search(r'\bstruct\s+'+name+r'\s*\{([^}]+)\}',source,re.S)[1]
        assert set(re.findall(r'\b(\w+)\s*:',body))==set(row['fields']),name
        assert all(v in ('raw_snapshot_only','independent_extension_projection_or_actor','native_callback_metadata') for v in row['fields'].values())
    assert contract['remaining']

def test_patch_rejects_incomplete_callback_history(pool,cases):
    row,_=cases[0];reset(pool,row);state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
    uid=state['core']['roster']['active'][0];m=state['core']['roster']['mons'][uid]
    pool.patch_trusted(0,{'uid':uid,'hp':m['hp'],'status':0,'status_time':0,'stages':[0]*7,'pp':m['pp'],'active_move_actions':0,'stall_counter':0,'stall_duration':0})
    with pytest.raises(ValueError):pool.callbacks_trusted(0)
    assert pool.future_trusted(0)

@pytest.mark.parametrize('unknown',['ability','queue','priority','holder','pokemon_holder'])
def test_reference_metadata_rejects_unknown_fields_and_mechanics(unknown):
    script=r"""
const {callbackMetadata}=require('./scripts/selfplay_callback_state');
const p={abilityState:{id:'static',target:null,effectOrder:0},itemState:{id:'',effectOrder:0},statusState:{id:'',effectOrder:0},speciesState:{id:'raichu',effectOrder:0},volatiles:{}};
const b={effectOrder:0,field:{terrainState:{id:'',effectOrder:0}},queue:{list:[]}};
const kind=process.argv[1];
if(kind==='ability')p.abilityState.unsupported=true;
if(kind==='queue')b.queue.list.push({choice:'residual',unsupported:true});
if(kind==='priority')b.queue.list.push({choice:'move',fractionalPriority:0.5});
if(kind==='holder')b.field.terrainState.target={};
if(kind==='pokemon_holder')b.field.terrainState.target=p;
try{callbackMetadata({battle:b},[p]);process.exit(2);}catch(e){if(!/Unsupported/.test(e.message))throw e;}
"""
    p=subprocess.run(['node','-e',script,unknown],cwd=ROOT,capture_output=True,text=True,timeout=15)
    assert p.returncode==0,p.stderr

def test_terrain_field_holder_has_the_absent_holder_normal_form():
    script=r"""
const assert=require('node:assert/strict'),{callbackMetadata}=require('./scripts/selfplay_callback_state');
const b={effectOrder:0,field:{terrainState:{id:'',effectOrder:0}},queue:{list:[]}};
const before=callbackMetadata({battle:b},[]);b.field.terrainState.target=b.field;
assert.deepEqual(callbackMetadata({battle:b},[]),before);
"""
    p=subprocess.run(['node','-e',script],cwd=ROOT,capture_output=True,text=True,timeout=15)
    assert p.returncode==0,p.stderr

def test_curated_natural_thaw_callback_source(pool,tmp_path):
    schedule=json.loads((ROOT/'tmp/selfplay-p3i-curated-final-01/schedule.json').read_text())
    row=next(r for r in schedule['games'] if r['id']==14)
    (tmp_path/'schedule.json').write_text(json.dumps({'games':[row]}))
    run=subprocess.run(['node',str(ROOT/'scripts/selfplay_callback_oracle.js'),pool.build['engine_root'],pool.build['artifacts']['cohort.json']['path'],pool.build['artifacts']['dex.json']['path'],str(tmp_path/'schedule.json'),str(tmp_path/'reference.jsonl')],capture_output=True,text=True,timeout=30)
    assert run.returncode==0,run.stderr
    ref=next(references(tmp_path/'reference.jsonl'));reset(pool,row)
    state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
    for step in ref['boundaries']:
        state=pool.step_diagnostic(0,step['choices'],state['core']['roster']['revision']);pool.rewards_diagnostic(0)
        assert pool.callbacks_trusted(0)==step['callbacks']
    assert ref['boundaries'][7]['callbacks']['mons'][1]['status']=={'id':'','target':1,'effectOrder':0,'source':7}
