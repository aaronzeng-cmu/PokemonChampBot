"""Native preview contract, independent oracle and adversarial actor boundary."""
import ctypes as C
import json
import os
from pathlib import Path
import subprocess

import pytest
from scripts.check_selfplay_preview import prospective, reset, entry
from scripts.check_selfplay_battle import compare_state, projection, sorted_menus
from src.doubles.selfplay.general_observation import project_actor
from src.doubles.selfplay.general_state import SetInput
from src.doubles.selfplay.preview import NativePreviewPool,U,PreviewState
from src.doubles.selfplay.provenance import digest

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/os.environ.get('SELFPLAY_PREVIEW_BUILD','tmp/selfplay-p3d-build-02/build-manifest.json')


@pytest.fixture(scope='module')
def pool():
    with NativePreviewPool(BUILD,width=2) as pool:yield pool


@pytest.fixture(scope='module')
def reference(tmp_path_factory,pool):
    out=tmp_path_factory.mktemp('preview-reference');schedule=prospective(8)
    schedule['previews']=schedule['previews'][:8]
    for i,seed in enumerate(([0]*4,[65535]*4,[65535,0,65535,0],[0,65535,0,65535])):
        row=json.loads(json.dumps(schedule['previews'][i]));row['construction_seed']=seed;row['id']=8+i;schedule['previews'].append(row)
    path=out/'schedule.json';path.write_text(json.dumps(schedule));result=out/'reference.json'
    run=subprocess.run(['node',str(ROOT/'scripts/selfplay_preview_oracle.js'),pool.build['engine_root'],
        pool.build['artifacts']['cohort.json']['path'],pool.build['artifacts']['dex.json']['path'],str(path),str(result)],capture_output=True,text=True,timeout=60)
    assert run.returncode==0,run.stderr
    return list(zip(schedule['previews'],json.loads(result.read_text()),strict=True))


@pytest.mark.parametrize('case',range(12))
def test_complete_fresh_preview_dto_native_actor_and_two_independent_adapters(pool,reference,case):
    row,ref=reference[case];state=reset(pool,row)
    assert {k:state[k] for k in ref['construction']}==ref['construction']
    for side in range(2):
        view=pool.preview_view(0,side);actor=pool.preview_actor(0,side)
        assert view==ref['views'][side]
        assert actor.as_json()==ref['actors'][side]==project_actor(ref['views'][side],pool.dex).as_json()
        assert all(not a.flags.writeable for a in (*actor.observation.values(),actor.pairs,actor.preview_orders))
        assert len(actor.preview_orders)==360
    root=pool.snapshot_trusted(0)
    orders=row['selections'][0]
    selected=pool.submit_preview_diagnostic(0,orders,0)
    assert entry(selected)==ref['selections'][0]['entry']
    assert pool.rewards_diagnostic(0)==[0,0]
    with pytest.raises(ValueError,match='rejection 3'):pool.preview_actor(0,0)
    pool.restore_trusted(1,root);pool.free_snapshot(root)
    clone=pool.submit_preview_diagnostic(1,orders,0)
    assert clone==selected
    assert pool.history_trusted(0)==pool.history_trusted(1)


def baseline(pool,reference):
    row,ref=reference[0];reset(pool,row)
    return row,ref,digest({'state':pool.preview_state_trusted(0),'views':[pool.preview_view(0,s) for s in range(2)],'history':pool.history_trusted(0)})


def unchanged(pool,frozen):
    assert digest({'state':pool.preview_state_trusted(0),'views':[pool.preview_view(0,s) for s in range(2)],'history':pool.history_trusted(0)})==frozen


@pytest.mark.parametrize('bad',('duplicate-second-side','range','stale','bool','float','negative','overflow','missing-side','incomplete-side'))
def test_invalid_preview_selection_never_commits_either_side(pool,reference,bad):
    row,_,frozen=baseline(pool,reference);orders=[row['bring'][:4],row['bring'][4:]];revision=0
    if bad=='duplicate-second-side':orders[1][3]=orders[1][0]
    elif bad=='range':orders[1][3]=6
    elif bad=='stale':revision=1
    elif bad in ('bool','float','negative','overflow'):orders[1][3]={'bool':True,'float':1.0,'negative':-1,'overflow':2**32}[bad]
    elif bad=='missing-side':orders=orders[:1]
    else:orders[1]=orders[1][:3]
    with pytest.raises(ValueError):pool.submit_preview_diagnostic(0,orders,revision)
    unchanged(pool,frozen)


@pytest.mark.parametrize('bad',('mode','seed','unsupported-set','duplicate-set'))
def test_raw_native_reset_rejects_before_mutating_either_roster(pool,reference,bad):
    row,_,frozen=baseline(pool,reference);out=PreviewState()
    assert pool.lib.ppv_read(pool.handle,0,C.byref(out))==0
    seed=(U*4)(*row['construction_seed']);mode=0
    if bad=='mode':mode=2
    elif bad=='seed':seed[3]=65536
    elif bad=='unsupported-set':out.sets[11].moves[3]=out.sets[11].moves[0]
    else:out.sets[11]=out.sets[10]
    assert pool.lib.ppv_reset(pool.handle,0,out.sets,seed,row['seed'],mode) in (2,3)
    unchanged(pool,frozen)


@pytest.mark.parametrize('side',(True,0.0,-1,2,None))
def test_actor_side_is_strict(pool,reference,side):
    baseline(pool,reference)
    with pytest.raises(ValueError):pool.preview_actor(0,side)


def test_undersized_json_buffer_writes_no_partial_actor(pool,reference):
    _,_,frozen=baseline(pool,reference);out=(C.c_uint8*10)(*[171]*10);n=C.c_size_t(991)
    assert pool.lib.ppv_json(pool.handle,0,0,1,out,len(out),C.byref(n))==2
    assert list(out)==[171]*10 and n.value>10
    assert pool.lib.ppv_json(pool.handle,0,2,1,out,len(out),C.byref(n))==1
    assert list(out)==[171]*10
    unchanged(pool,frozen)


def test_detached_read_only_actor_never_calls_reference_or_adapters(pool,reference,monkeypatch):
    _,_,frozen=baseline(pool,reference)
    def forbidden(*args,**kwargs):raise AssertionError('Actor used a reference route')
    monkeypatch.setattr('src.doubles.selfplay.general_observation.project_actor',forbidden)
    monkeypatch.setattr(subprocess,'Popen',forbidden)
    actor=pool.preview_actor(0,0);view=pool.preview_view(0,0)
    view['observation']['own'][0]['hp']['hp']=0
    view['observation']['public']['preview']['foe'].clear()
    assert actor.phase=='preview'
    assert pool.preview_view(0,0)['observation']['own'][0]['hp']['hp']>0
    unchanged(pool,frozen)


def test_preview_snapshots_cross_slots_but_not_pools(pool,reference):
    baseline(pool,reference);root=pool.snapshot_trusted(0)
    with NativePreviewPool(BUILD) as other:
        with pytest.raises(ValueError,match='not owned'):other.restore_trusted(0,root)
    pool.restore_trusted(1,root)
    assert pool.preview_state_trusted(0)==pool.preview_state_trusted(1)
    assert pool.preview_actor(0,1).as_json()==pool.preview_actor(1,1).as_json()
    pool.free_snapshot(root)
    with pytest.raises(ValueError,match='not owned'):pool.restore_trusted(1,root)


def test_pre_preview_battle_actions_fail_and_post_preview_actor_never_falls_back(pool,reference):
    row,_,frozen=baseline(pool,reference)
    with pytest.raises(ValueError,match='rejection 4'):pool.step_diagnostic(0,[dict(kind=0,slot=0,target=0,mega=0)]*4,0)
    with pytest.raises(ValueError,match='rejection 4'):pool.rewards_diagnostic(0)
    unchanged(pool,frozen)
    pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
    selected=digest({'state':pool.state_trusted(0),'preview':pool.preview_state_trusted(0),'history':pool.history_trusted(0)})
    with pytest.raises(ValueError,match='rejection 2'):pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],1)
    with pytest.raises(ValueError,match='rejection 3'):pool.preview_view(0,0)
    with pytest.raises(ValueError,match='admission gates'):pool.reset_training()
    assert digest({'state':pool.state_trusted(0),'preview':pool.preview_state_trusted(0),'history':pool.history_trusted(0)})==selected
