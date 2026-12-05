"""Lifecycle integration checks; deliberately do not assert training admission."""
import ctypes as C
import json
import os
from pathlib import Path
import subprocess

import pytest

from src.doubles.selfplay.battle import NativeBattlePool,BattleState,BattleChoice
from src.doubles.selfplay.dispatch import DispatchEvent
from scripts.check_selfplay_battle import compare_state,projection,difference,sorted_menus
from src.doubles.selfplay.provenance import digest
from scripts.audit_selfplay_admission import verify_manifest

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/os.environ.get('SELFPLAY_BATTLE_BUILD','tmp/selfplay-p3c-build-12/build-manifest.json')
RUN=ROOT/'tmp/selfplay-p3c-check-13'
CURATED=ROOT/'tmp/selfplay-p3c-curated-13'


@pytest.fixture(scope='module')
def pool():
    with NativeBattlePool(BUILD,width=2) as p: yield p


@pytest.fixture(scope='module')
def reference(tmp_path_factory,pool):
    verify_manifest(RUN/'run-manifest.json');verify_manifest(CURATED/'run-manifest.json')
    out=tmp_path_factory.mktemp('native-lifecycle-reference')
    scheduled=json.loads((RUN/'schedule.json').read_text())['games']
    rows=scheduled[:8]+[scheduled[i] for i in (67,114,115)]
    rows+=json.loads((CURATED/'schedule.json').read_text())['games'][:5]
    blocked=json.loads(json.dumps(rows[11]));blocked['label']='Struggle-versus-Protect';blocked['patches']=blocked['patches'][:2]
    blocked['scripted'][0][2:]=[{'kind':1,'slot':3,'target':0,'mega':0}]*2
    rows.append(blocked)
    lower=json.loads(json.dumps(rows[12]));lower['patches'][0]['stages']=[0,0,-6,0,0,0,0];rows.append(lower)
    induced={'seed':0,'teams':[0,1],'permutations':[list(range(6))]*2,'bring':[0,2,1,3,3,0,1,2],'mode':'cts','cap':200,'label':'Static-induced-speed-tie'}
    state=reset(pool,induced);p=state['core']['roster']['mons'][2]
    induced['patches']=[{'uid':2,'hp':p['hp'],'status':0,'status_time':0,'stages':[0,0,0,0,-4,0,0],'pp':p['pp'],'active_move_actions':0,'stall_counter':0,'stall_duration':0}]
    induced['scripted']=[[{'kind':1,'slot':2,'target':1,'mega':0},{'kind':1,'slot':2,'target':0,'mega':0},
                          {'kind':1,'slot':0,'target':1,'mega':0},{'kind':1,'slot':1,'target':1,'mega':0}]]
    rows.append(induced)
    for i,row in enumerate(rows): row['id']=i
    schedule=out/'schedule.json';schedule.write_text(json.dumps({'games':rows}))
    result=out/'reference.json'
    run=subprocess.run(['node',str(ROOT/'scripts/selfplay_battle_oracle.js'),pool.build['engine_root'],
        pool.build['artifacts']['cohort.json']['path'],pool.build['artifacts']['dex.json']['path'],str(schedule),str(result)],
        capture_output=True,text=True,timeout=60)
    assert run.returncode==0,run.stderr
    return list(zip(rows,json.loads(result.read_text())))


def reset(pool,row,index=0):
    state=pool.reset_diagnostic(index,row['bring'],row['seed'],row['teams'],row['permutations'])
    for patch in row.get('patches',[]): pool.patch_diagnostic(index,**patch)
    return pool.state_trusted(index)


@pytest.mark.parametrize('case',range(19))
def test_fresh_reference_complete_games_menus_rewards_snapshots(pool,reference,case):
    row,ref=reference[case];state=reset(pool,row);assert ref['complete']
    assert not compare_state(projection(state,pool.ids['moves']['struggle']),ref['initial']['state'])
    for boundary in ref['boundaries']:
        snap=pool.snapshot_trusted(0);before_history=pool.history_trusted(0)
        state=pool.step_diagnostic(0,boundary['choices'],state['core']['roster']['revision'])
        pool.restore_trusted(1,snap);pool.free_snapshot(snap)
        assert pool.history_trusted(1)==before_history
        twin=pool.step_diagnostic(1,boundary['choices'],state['core']['roster']['revision']-1)
        assert twin==state
        assert pool.history_trusted(1)==pool.history_trusted(0)
        assert not compare_state(projection(state,pool.ids['moves']['struggle']),boundary['state'])
        assert not difference(sorted_menus(pool.menus_diagnostic(0)),sorted_menus(boundary['menus']))
        assert pool.rewards_diagnostic(0)==pool.rewards_diagnostic(1)==boundary['rewards']
        assert pool.rewards_diagnostic(0)==[0,0]
    assert state['core']['roster']['phase']==4
    frozen=digest({'state':pool.state_trusted(0),'history':pool.history_trusted(0)})
    with pytest.raises(ValueError,match='rejection 4'): pool.step_diagnostic(0,boundary['choices'],state['core']['roster']['revision'])
    assert digest({'state':pool.state_trusted(0),'history':pool.history_trusted(0)})==frozen


@pytest.mark.parametrize('bad',('stale','slot','mega','target','duplicate_switch','pass'))
def test_atomic_rejections_own_all_state(pool,reference,bad):
    row,_=reference[0];state=reset(pool,row);choices=sum([m['pairs'][0] for m in pool.menus_diagnostic(0)],[])
    revision=state['core']['roster']['revision']
    if bad=='stale': revision+=1
    elif bad=='slot': choices[0]={'kind':1,'slot':99,'target':0,'mega':0}
    elif bad=='mega': choices[0]['mega']=2
    elif bad=='target': choices[0]['target']=99
    elif bad=='pass': choices[0]={'kind':0,'slot':0,'target':0,'mega':0}
    else: choices[1]=dict(choices[0])
    before=digest({'state':state,'history':pool.history_trusted(0)})
    with pytest.raises(ValueError): pool.step_diagnostic(0,choices,revision)
    assert before==digest({'state':pool.state_trusted(0),'history':pool.history_trusted(0)})


@pytest.mark.parametrize('value',(-1,True,1.5,2**32))
def test_exact_abi_integers(pool,value):
    with pytest.raises(ValueError): pool.reset_diagnostic(0,[0,1,2,3,0,1,2,3],value)


def test_struggle_preserves_original_sets_and_blocks_mega(pool,reference):
    row,ref=next(pair for pair in reference if pair[0].get('label')=='PP-exhaustion-Struggle');state=reset(pool,row)
    original=[(m['species'],m['original_item'],m['base_ability'],m['moves']) for m in state['core']['roster']['mons']]
    menus=pool.menus_diagnostic(0)
    assert all(a['mega']==0 for side in menus for pair in side['pairs'] for a in pair)
    assert all(a['kind']!=1 or a['slot']==4 for side in menus for pair in side['pairs'] for a in pair)
    state=pool.step_diagnostic(0,ref['boundaries'][0]['choices'],0)
    assert original==[(m['species'],m['original_item'],m['base_ability'],m['moves']) for m in state['core']['roster']['mons']]
    assert all(e['detail']!=pool.ids['moves']['struggle'] for e in pool.history_trusted(0) if e['kind']==2)
    assert len([e for e in pool.history_trusted(0) if e['kind']==1 and e['detail']==pool.ids['moves']['struggle']])==4


def test_snapshot_ownership_and_failed_buffers(pool,reference):
    reset(pool,reference[0][0]);snap=pool.snapshot_trusted(0);pool.free_snapshot(snap)
    with pytest.raises(ValueError): pool.restore_trusted(1,snap)
    state=BattleState();C.memset(C.byref(state),0xA5,C.sizeof(state));before=bytes(state)
    assert pool.lib.pb_read(pool.handle,99,C.byref(state))==1;assert bytes(state)==before
    events=(DispatchEvent*1)();C.memset(events,0xA5,C.sizeof(events));before=bytes(events)
    assert pool.lib.pb_history(pool.handle,0,events,0)==2;assert bytes(events)==before


def test_training_gate_remains_closed(pool):
    with pytest.raises(ValueError,match='no training admission'): pool.reset_training()


def test_selected_source_team_gate_rejects_mutation(pool):
    row=json.loads((RUN/'schedule.json').read_text())['games'][0];state=reset(pool,row)
    # Direct ABI input cannot change a source set, even if the result is legal elsewhere.
    from src.doubles.selfplay.general_state import SetInput
    sets=(SetInput*12)()
    for out,mon in zip(sets,state['core']['roster']['mons']):
        for name,_ in SetInput._fields_:
            if name in ('points','ivs','moves'): getattr(out,name)[:]=mon[name]
            else: setattr(out,name,mon[name])
    sets[0].points[0]+=1
    before=pool.state_trusted(0)
    assert pool.lib.pb_reset(pool.handle,0,sets,(C.c_uint32*8)(*row['bring']),1)==3
    assert pool.state_trusted(0)==before
