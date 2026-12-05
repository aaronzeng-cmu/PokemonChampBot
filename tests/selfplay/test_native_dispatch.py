"""Native diagnostic lifecycle, independently resolved turns and atomic errors."""
import ctypes as C
import json
import os
from pathlib import Path
import subprocess

import pytest

from scripts.check_selfplay_dispatch import differences,projection,schedule_for
from src.doubles.selfplay.dispatch import DiagnosticDispatchPool,DispatchEvent,DispatchState,TurnChoice

ROOT=Path(__file__).resolve().parents[2]
BUILD=Path(os.environ.get("SELFPLAY_DISPATCH_BUILD",ROOT/"tmp/selfplay-p3b-dispatch-build-07/build-manifest.json"))


@pytest.fixture(scope="module")
def pool():
    with DiagnosticDispatchPool(BUILD,width=2) as p: yield p


@pytest.fixture(scope="module")
def reference(pool,tmp_path_factory):
    out=tmp_path_factory.mktemp("dispatch-oracle")
    schedule=schedule_for(pool)
    schedule.pop("status_probes") # Large stochastic campaign is a separate gate.
    # Select deterministic fixtures spanning original, status, stall, threshold
    # and multi-turn prefixes. A fresh pinned simulator resolves them once.
    wanted=["original-slot:6:makeitrain","original-slot:4:makeitrain","status:0:2","status:11:6",
        "mixed-original-turn","freeze-prefix:0:1","freeze-prefix:0:3","freeze-prefix:5:3",
        "freeze-prefix:11:2","hp-threshold:11:1","stall:0:3","three-turn-prefix"]
    rows=[]
    for label in wanted:
        rows.extend([r for r in schedule["fixtures"] if r["label"]==label][:3])
    schedule["fixtures"]=rows
    assert len(rows)==34
    (out/"schedule.json").write_text(json.dumps(schedule),encoding="utf-8")
    command=["node",str(ROOT/"scripts/selfplay_dispatch_oracle.js"),pool.build["engine_root"],
        pool.build["artifacts"]["cohort.json"]["path"],pool.build["artifacts"]["dex.json"]["path"],str(out/"schedule.json"),str(out/"reference.json")]
    run=subprocess.run(command,capture_output=True,text=True,timeout=60)
    assert run.returncode==0,run.stderr
    return list(zip(rows,json.loads((out/"reference.json").read_text())))


@pytest.mark.parametrize("case",range(34))
def test_independent_lifecycle_turns(pool,reference,case):
    row,ref=reference[case]
    pool.reset_diagnostic(0,row["bring"],row["seed"])
    for patch in row["patches"]:pool.patch_diagnostic(0,**patch)
    state=pool.state_trusted(0)
    assert not differences(projection(state),ref["initial"])
    for cs,expected in zip(row["turns"],ref["results"]):
        state=pool.turn_diagnostic(0,cs,state["roster"]["revision"])
        assert not differences(projection(state),expected["state"])


BRING=[1,5,0,2,0,5,1,2]
CHOICES=[{"slot":0,"target":1,"flags":0},{"slot":1,"target":0,"flags":0},
    {"slot":3,"target":0,"flags":0},{"slot":0,"target":1,"flags":0}]


def current(pool,index=0):return pool.state_trusted(index),pool.history_trusted(index)


@pytest.mark.parametrize("change,code",[("stale",6),("mega",3),("pivot",3),("slot",2),("self-target",2),("pp",2),("fake-out",2)])
def test_rejection_preserves_state_history_and_revision(pool,change,code):
    pool.reset_diagnostic(0,BRING,42);cs=[dict(c) for c in CHOICES];revision=0
    if change=="stale":revision=1
    if change=="mega":cs[3]["flags"]=1
    if change=="pivot":cs[3]["slot"]=3
    if change=="slot":cs[3]["slot"]=4
    if change=="self-target":cs[3]["target"]=-2
    if change in ("pp","fake-out"):
        p=pool.state_trusted(0)["roster"]["mons"][1]
        pp=p["pp"].copy()
        if change=="pp":pp[0]=0
        else:cs[0]["slot"]=2
        pool.patch_diagnostic(0,uid=1,hp=p["hp"],status=0,status_time=0,stages=p["stages"],pp=pp,
            active_move_actions=int(change=="fake-out"),stall_counter=0,stall_duration=0)
    before=current(pool)
    with pytest.raises(ValueError,match=str(code)):pool.turn_diagnostic(0,cs,revision)
    assert current(pool)==before


def test_tie_created_by_static_rolls_back_entire_turn(pool):
    pool.reset_diagnostic(0,[0,2,1,3,3,0,1,2],0)
    p=pool.state_trusted(0)["roster"]["mons"][2];stages=[0]*7;stages[4]=-4 # Arcanine speed 52
    pool.patch_diagnostic(0,uid=2,hp=p["hp"],status=0,status_time=0,stages=stages,pp=p["pp"],
        active_move_actions=0,stall_counter=0,stall_duration=0)
    cs=[{"slot":0,"target":1,"flags":0},{"slot":2,"target":0,"flags":0},
        {"slot":2,"target":1,"flags":0},{"slot":3,"target":0,"flags":0}]
    before=current(pool)
    # Rillaboom's Fake Out hits Static Raichu. Seed 0 paralyzes Rillaboom,
    # whose effective speed becomes 52 and ties Arcanine after an action.
    with pytest.raises(ValueError,match="3"):pool.turn_diagnostic(0,cs,0)
    assert current(pool)==before


def test_snapshots_restore_full_owned_history_and_deterministic_future(pool):
    pool.reset_diagnostic(0,BRING,42);snap=pool.snapshot_trusted(0)
    before=current(pool);state=pool.turn_diagnostic(0,CHOICES,0);future=current(pool)
    assert state["roster"]["revision"]==1
    pool.restore_trusted(1,snap);assert current(pool,1)==before
    pool.turn_diagnostic(1,CHOICES,0);assert current(pool,1)==future
    pool.restore_trusted(0,snap);assert current(pool)==before
    pool.free_snapshot(snap)
    with pytest.raises(ValueError,match="owned"):pool.restore_trusted(0,snap)


def test_native_read_and_history_buffers_unchanged_on_error(pool):
    pool.reset_diagnostic(0,BRING,42);out=DispatchState();C.memset(C.byref(out),0xA5,C.sizeof(out));before=bytes(out)
    assert pool.lib.pd_read(pool.handle,99,C.byref(out))==1;assert bytes(out)==before
    rows=(DispatchEvent*1)();C.memset(rows,0x5A,C.sizeof(rows));before=bytes(rows)
    assert pool.lib.pd_history_len(pool.handle,0)>1
    assert pool.lib.pd_history(pool.handle,0,rows,1)==2;assert bytes(rows)==before


@pytest.mark.parametrize("value",[True,1.0,-1,1<<32])
def test_bridge_rejects_ctypes_integer_wrapping(pool,value):
    pool.reset_diagnostic(0,BRING,42);before=current(pool)
    cs=[dict(c) for c in CHOICES];cs[3]["slot"]=value
    with pytest.raises(ValueError,match="exact ABI"):pool.turn_diagnostic(0,cs,0)
    assert current(pool)==before


def test_roster_ties_and_duplicate_bring_reject_without_reset(pool):
    pool.reset_diagnostic(0,BRING,42);before=current(pool)
    for bring in ([0,1,2,3,2,3,0,1],[1,1,0,2,0,5,1,2]):
        with pytest.raises(ValueError):pool.reset_diagnostic(0,list(bring),42)
        assert current(pool)==before


def test_diagnostic_build_cannot_admit_training(pool):
    assert pool.build["native_training_teams_admitted"]==0
    with pytest.raises(ValueError,match="no training admission"):pool.reset_training()


def test_cross_pool_snapshot_ownership_is_enforced(pool):
    pool.reset_diagnostic(0,BRING,42);snap=pool.snapshot_trusted(0)
    with DiagnosticDispatchPool(BUILD) as other:
        with pytest.raises(ValueError,match="owned"):other.restore_trusted(0,snap)
    pool.free_snapshot(snap)


def test_invalid_freeze_duration_patch_is_atomic(pool):
    pool.reset_diagnostic(0,BRING,42);before=current(pool);p=before[0]["roster"]["mons"][1]
    with pytest.raises(ValueError):pool.patch_diagnostic(0,uid=1,hp=p["hp"],status=6,status_time=0,stages=p["stages"],pp=p["pp"],
        active_move_actions=0,stall_counter=0,stall_duration=0)
    assert current(pool)==before
