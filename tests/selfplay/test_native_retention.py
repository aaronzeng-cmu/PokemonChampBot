"""Trusted state and consumed-word contract; admission deliberately remains closed."""
import json
import os
from pathlib import Path
import re
import subprocess
import pytest
from scripts.check_selfplay_preview import prospective,reset
from scripts.check_selfplay_retention import references
from src.doubles.selfplay.retention import NativeRetentionPool,audit_contract

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/os.environ.get('SELFPLAY_RETENTION_BUILD','tmp/selfplay-p3k-build-final-01/build-manifest.json')

@pytest.fixture(scope='module')
def pool():
    with NativeRetentionPool(BUILD,2) as p:yield p

@pytest.fixture(scope='module')
def cases(tmp_path_factory,pool):
    rows=prospective(8)['games'];out=tmp_path_factory.mktemp('future-reference')
    (out/'schedule.json').write_text(json.dumps({'games':rows}))
    p=subprocess.run(['node',str(ROOT/'scripts/selfplay_retention_oracle.js'),pool.build['engine_root'],pool.build['artifacts']['cohort.json']['path'],pool.build['artifacts']['dex.json']['path'],str(out/'schedule.json'),str(out/'reference.jsonl')],capture_output=True,text=True,timeout=90)
    assert p.returncode==0,p.stderr
    return list(zip(rows,references(out/'reference.jsonl'),strict=True))

@pytest.mark.parametrize('case',range(8))
def test_canonical_extension_chance_and_complete_snapshot(pool,cases,case):
    row,ref=cases[case];reset(pool,row);state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
    assert pool.future_trusted(0)==ref['initial']['future']
    assert pool.callbacks_trusted(0)==ref['initial']['callbacks']
    assert pool.retention_trusted(0)==ref['initial']['retention']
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
        assert pool.retention_trusted(0)==pool.retention_trusted(1)==step['retention']
        trace=[{k:t[k] for k in ('channel','occurrence','word')} for t in step['trace'] if 'channel' in t]
        assert pool.future_trusted(0,2)==pool.future_trusted(1,2)==trace
    assert ref['complete']
    with pytest.raises(ValueError,match='admission'):pool.reset_training()

@pytest.mark.parametrize('kind',[True,-1,5,1.0,None])
def test_bad_export_kind_rejected(pool,kind):
    with pytest.raises(ValueError):pool.future_trusted(0,kind)

def test_preview_has_no_fabricated_battle_future(pool,cases):
    reset(pool,cases[0][0])
    with pytest.raises(ValueError):pool.future_trusted(0)

def test_state_exports_are_detached(pool,cases):
    row,_=cases[0];reset(pool,row);pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
    v=pool.future_trusted(0);v['mons'].clear();assert len(pool.future_trusted(0)['mons'])==12

def test_patch_rejects_incomplete_callback_history(pool,cases):
    row,_=cases[0];reset(pool,row);state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
    uid=state['core']['roster']['active'][0];m=state['core']['roster']['mons'][uid]
    pool.patch_trusted(0,{'uid':uid,'hp':m['hp'],'status':0,'status_time':0,'stages':[0]*7,'pp':m['pp'],'active_move_actions':0,'stall_counter':0,'stall_duration':0})
    with pytest.raises(ValueError):pool.callbacks_trusted(0)
    assert pool.future_trusted(0)
    with pytest.raises(ValueError):pool.retention_trusted(0)

def test_retained_type_closure_and_nested_journal_fields(pool):
    contract=json.loads((ROOT/'config/selfplay/retention_contract.json').read_text())
    report=audit_contract(pool.build,contract)
    assert report['types']==17 and report['fields']==131
    assert {'SetInput','JournalArg','JournalEvent','DispatchEvent','J'}<=set(contract['types'])
    assert report['status']=='partial_future_contract_not_admission'
    assert report['remaining']
    assert all(r['lexical_occurrences'] for r in report['rows'])

@pytest.mark.parametrize('mutation',['nested_type','field','declaration','evidence'])
def test_inventory_rejects_missing_or_changed_classification(pool,mutation):
    contract=json.loads((ROOT/'config/selfplay/retention_contract.json').read_text())
    if mutation=='nested_type':del contract['types']['SetInput']
    if mutation=='field':del contract['types']['PreviewEnv']['fields']['journal_cursor']
    if mutation=='declaration':contract['types']['PreviewEnv']['declaration']+=' extra:u32'
    if mutation=='evidence':contract['types']['MonState']['fields']['hp']['evidence']=''
    with pytest.raises(ValueError):audit_contract(pool.build,contract)

@pytest.mark.parametrize('group',['battle','side','pokemon','field','move_slot'])
def test_reference_key_guard_rejects_new_runtime_field(group):
    script="const {inspectKeys}=require('./scripts/selfplay_retention_state');try{inspectKeys({newRuntimeField:1},process.argv[1]);process.exit(2);}catch(e){if(!/Unclassified/.test(e.message))throw e;}"
    r=subprocess.run(['node','-e',script,group],cwd=ROOT,capture_output=True,text=True,timeout=15)
    assert r.returncode==0,r.stderr

@pytest.mark.parametrize('mutation',['event','faint','mechanic','slot','stats'])
def test_reference_retention_rejects_unsupported_state(pool,tmp_path,mutation):
    # Inject reference-only unsupported state immediately before first inspection.
    source=(ROOT/'scripts/selfplay_retention_oracle.js').read_text().replace('require("./','require("'+str(ROOT/'scripts').replace('\\','/')+'/')
    code={'event':'b.eventDepth=1;','faint':'b.faintQueue.push({});','mechanic':'all.find(Boolean).forceSwitchFlag=true;',
          'slot':'all.find(Boolean).baseMoveSlots[0]={...all.find(Boolean).baseMoveSlots[0]};',
          'stats':'all.find(Boolean).baseMaxhp+=1;'}[mutation]
    source=source.replace('  attachCallbackAudit(e);',code+'\n  attachCallbackAudit(e);')
    (tmp_path/'oracle.js').write_text(source)
    (tmp_path/'schedule.json').write_text(json.dumps({'games':prospective(8)['games'][:1]}))
    b=pool.build
    r=subprocess.run(['node',str(tmp_path/'oracle.js'),b['engine_root'],b['artifacts']['cohort.json']['path'],b['artifacts']['dex.json']['path'],str(tmp_path/'schedule.json'),str(tmp_path/'reference.jsonl')],capture_output=True,text=True,timeout=30)
    assert r.returncode!=0 and 'Unsupported' in r.stderr,r.stderr

