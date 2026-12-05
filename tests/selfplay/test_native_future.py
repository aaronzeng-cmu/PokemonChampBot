"""Trusted state and consumed-word contract; admission deliberately remains closed."""
import json
import os
from pathlib import Path
import re
import subprocess
import pytest
from scripts.check_selfplay_preview import prospective,reset
from scripts.check_selfplay_future import references
from src.doubles.selfplay.future import NativeFuturePool

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/os.environ.get('SELFPLAY_FUTURE_BUILD','tmp/selfplay-p3i-build-final-01/build-manifest.json')

@pytest.fixture(scope='module')
def pool():
    with NativeFuturePool(BUILD,2) as p:yield p

@pytest.fixture(scope='module')
def cases(tmp_path_factory,pool):
    rows=prospective(8)['games'];out=tmp_path_factory.mktemp('future-reference')
    (out/'schedule.json').write_text(json.dumps({'games':rows}))
    p=subprocess.run(['node',str(ROOT/'scripts/selfplay_future_oracle.js'),pool.build['engine_root'],pool.build['artifacts']['cohort.json']['path'],pool.build['artifacts']['dex.json']['path'],str(out/'schedule.json'),str(out/'reference.jsonl')],capture_output=True,text=True,timeout=90)
    assert p.returncode==0,p.stderr
    return list(zip(rows,references(out/'reference.jsonl'),strict=True))

@pytest.mark.parametrize('case',range(8))
def test_canonical_extension_chance_and_complete_snapshot(pool,cases,case):
    row,ref=cases[case];reset(pool,row);state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
    assert pool.future_trusted(0)==ref['initial']['future']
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
        trace=[{k:t[k] for k in ('channel','occurrence','word')} for t in step['trace'] if 'channel' in t]
        assert pool.future_trusted(0,2)==pool.future_trusted(1,2)==trace
    assert ref['complete']
    with pytest.raises(ValueError,match='admission'):pool.reset_training()

@pytest.mark.parametrize('kind',[True,-1,3,1.0,None])
def test_bad_export_kind_rejected(pool,kind):
    with pytest.raises(ValueError):pool.future_trusted(0,kind)

def test_preview_has_no_fabricated_battle_future(pool,cases):
    reset(pool,cases[0][0])
    with pytest.raises(ValueError):pool.future_trusted(0)

def test_state_exports_are_detached(pool,cases):
    row,_=cases[0];reset(pool,row);pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
    v=pool.future_trusted(0);v['mons'].clear();assert len(pool.future_trusted(0)['mons'])==12

def test_no_unclassified_native_fields(pool):
    contract=json.loads((ROOT/'config/selfplay/future_contract.json').read_text())
    assert contract['status']=='partial_future_contract_not_admission'
    for name,row in contract['structs'].items():
        source=Path(pool.build['artifacts'][row['source']]['path']).read_text(encoding='utf-8-sig')
        body=re.search(r'\bstruct\s+'+name+r'\s*\{([^}]+)\}',source,re.S)[1]
        assert set(re.findall(r'\b(\w+)\s*:',body))==set(row['fields']),name
        assert all(v in ('raw_snapshot_only','independent_extension_projection_or_actor') for v in row['fields'].values())
    assert contract['remaining']

@pytest.mark.parametrize('unknown',['field','side','volatile','transformed'])
def test_reference_extension_rejects_unsupported_future(unknown):
    # The independent inspector must reject rather than erase new semantics.
    script=r'''
const {futureExtension}=require('./scripts/selfplay_future_state');
const p={volatiles:{},set:{nature:'Hardy',item:'',evs:{},ivs:{}},moveSlots:[],gender:'',level:50};
const b={field:{pseudoWeather:{},weather:'',terrain:'',terrainState:{}},sides:[{sideConditions:{}}],requestState:'move'};
const kind=process.argv[1];
if(kind==='field')b.field.pseudoWeather.trickroom={};
if(kind==='side')b.sides[0].sideConditions.tailwind={};
if(kind==='volatile')p.volatiles.taunt={};
if(kind==='transformed')p.transformed=true;
try{futureExtension({battle:b,rewardDelivered:false},[p],{natures:{hardy:1},items:{},moves:{}},{7:0,8:0,9:0,10:0});process.exit(2);}catch(e){if(!/Unsupported future/.test(e.message))throw e;}
'''
    p=subprocess.run(['node','-e',script,unknown],cwd=ROOT,capture_output=True,text=True,timeout=15)
    assert p.returncode==0,p.stderr
