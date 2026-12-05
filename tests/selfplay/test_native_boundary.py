"""Native side-local boundaries and the full public prefix through entry."""
import ctypes as C
import json
import os
from pathlib import Path
import subprocess

import pytest
from scripts.check_selfplay_preview import prospective,reset
from src.doubles.selfplay.boundary import NativeBoundaryPool
from src.doubles.selfplay.general_observation import project_actor
from src.doubles.selfplay.provenance import digest

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/os.environ.get('SELFPLAY_BOUNDARY_BUILD','tmp/selfplay-p3e-build-final-01/build-manifest.json')


@pytest.fixture(scope='module')
def pool():
    with NativeBoundaryPool(BUILD,2) as pool:yield pool


@pytest.fixture(scope='module')
def reference(tmp_path_factory,pool):
    rows=prospective(8)['games']
    for i,seed in enumerate(([0]*4,[65535]*4,[65535,0,65535,0],[0,65535,0,65535])):
        rows.append({**rows[i],'id':8+i,'construction_seed':seed,'seed':seed[0],'cap':0})
    # Mirror exact same lead order exercises Gen5 team/entry ties, terrain
    # ownership and opposing Intimidate/Competitive public evidence.
    for teams,bring in (([0,0],[1,5,0,2]*2),([1,1],[5,3,0,1]*2),([1,0],[5,3,0,1,5,2,0,1])):
        rows.append({**rows[0],'id':len(rows),'teams':teams,'permutations':[list(range(6))]*2,'bring':bring,'cap':0})
    out=tmp_path_factory.mktemp('boundary-reference');schedule=out/'schedule.json';result=out/'reference.json'
    schedule.write_text(json.dumps({'games':rows}))
    run=subprocess.run(['node',str(ROOT/'scripts/selfplay_boundary_oracle.js'),pool.build['engine_root'],
        pool.build['artifacts']['cohort.json']['path'],pool.build['artifacts']['dex.json']['path'],str(schedule),str(result)],capture_output=True,text=True,timeout=60)
    assert run.returncode==0,run.stderr
    return list(zip(rows,json.loads(result.read_text()),strict=True))


@pytest.mark.parametrize('case',range(15))
def test_full_entry_dto_and_both_independent_actors(pool,reference,case):
    row,ref=reference[case];reset(pool,row)
    for side in range(2):assert pool.preview_view(0,side)==ref['preview']['views'][side]
    pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
    for side in range(2):
        assert pool.preview_view(0,side)==ref['initial']['views'][side]
        actor=pool.preview_actor(0,side)
        assert actor.as_json()==ref['initial']['actors'][side]==project_actor(ref['initial']['views'][side],pool.dex).as_json()
        assert all(not a.flags.writeable for a in (*actor.observation.values(),actor.pairs,actor.preview_orders))


@pytest.mark.parametrize('case',range(8))
def test_complete_games_own_requests_masks_waits_and_terminal(pool,reference,case):
    row,ref=reference[case];reset(pool,row);state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
    for step in ref['boundaries']:
        snap=pool.snapshot_trusted(0);pool.restore_trusted(1,snap);pool.free_snapshot(snap)
        revision=state['core']['roster']['revision'];state=pool.step_diagnostic(0,step['choices'],revision)
        assert state==pool.step_diagnostic(1,step['choices'],revision)
        for side in range(2):
            assert pool.side_components(0,side)==pool.side_components(1,side)==step['components'][side]
            with pytest.raises(ValueError,match='rejection 3'):pool.preview_actor(0,side)
            with pytest.raises(ValueError,match='rejection 3'):pool.preview_view(0,side)
        assert pool.rewards_diagnostic(0)==step['rewards']
        assert pool.rewards_diagnostic(0)==[0,0]
    assert ref['complete'] and state['core']['roster']['phase']==4
    with pytest.raises(ValueError):pool.reset_training()


@pytest.mark.parametrize('side',(True,0.0,-1,2,None))
def test_side_validation_is_strict(pool,side):
    with pytest.raises(ValueError):pool.side_components(0,side)


def test_entry_rejections_preserve_owned_public_prefix_and_components(pool,reference):
    row,ref=reference[0];reset(pool,row);pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
    before=digest({'state':pool.state_trusted(0),'components':[pool.side_components(0,s) for s in range(2)],'views':[pool.preview_view(0,s) for s in range(2)]})
    for revision in (0,2):
        with pytest.raises(ValueError):pool.step_diagnostic(0,ref['boundaries'][0]['choices'],revision)
        assert digest({'state':pool.state_trusted(0),'components':[pool.side_components(0,s) for s in range(2)],'views':[pool.preview_view(0,s) for s in range(2)]})==before
    snap=pool.snapshot_trusted(0);pool.step_diagnostic(0,ref['boundaries'][0]['choices'],1);pool.restore_trusted(0,snap);pool.free_snapshot(snap)
    assert pool.preview_view(0,0)==ref['initial']['views'][0]


def test_component_export_is_detached_and_buffer_check_precedes_write(pool,reference):
    row,_=reference[0];reset(pool,row);pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
    expected=pool.side_components(0,0);altered=pool.side_components(0,0);altered['own'][0]['hp']['hp']=-99
    assert pool.side_components(0,0)==expected
    n=C.c_size_t();guard=(C.c_uint8*8)(*([231]*8))
    assert pool.lib.ppv_json(pool.handle,0,0,2,guard,8,C.byref(n))==2
    assert list(guard)==[231]*8 and n.value>8
    assert pool.lib.ppv_json(pool.handle,0,2,2,None,0,C.byref(n))==1
    assert pool.lib.ppv_json(pool.handle,0,0,3,None,0,C.byref(n))==1


def test_trusted_patch_invalidates_full_actor_and_struggle_has_request_slot_one(pool):
    pool.reset_preview_diagnostic(0,[1,12,13,14],42)
    pool.submit_preview_diagnostic(0,[[0,1,2,3],[0,1,2,3]],0)
    p=pool.state_trusted(0)['core']['roster']['mons'][0]
    patch={'uid':0,'hp':p['hp'],'status':0,'status_time':0,'stages':[0]*7,'pp':[0]*4,
        'active_move_actions':0,'stall_counter':0,'stall_duration':0}
    before=pool.preview_view(0,0);bad={**patch,'hp':0}
    with pytest.raises(ValueError):pool.patch_trusted(0,bad)
    assert pool.preview_view(0,0)==before
    pool.patch_trusted(0,patch)
    for export in (pool.preview_view,pool.preview_actor):
        with pytest.raises(ValueError,match='rejection 3'):export(0,0)
    own=pool.side_components(0,0)
    assert own['own_menu'][0]=={'moves':[{'move':'Struggle','id':'struggle','target':'randomNormal','disabled':False}]}
    moves=[a for a in own['request']['slots'][0] if a['kind']=='move']
    assert moves==[{'actor_slot':0,'code':9,'kind':'move','move_slot':1,'move_id':'struggle','target':0,'mechanic':'none'}]
