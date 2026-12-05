"""Actual native/P2 boundary regressions. Requires an explicit local Rust build."""
import copy
import json
import os
from pathlib import Path
import random

import pytest

from src.doubles.selfplay.fast_env import FastPool
from src.doubles.selfplay.fast_batch import FastBatchPool
from src.doubles.selfplay.fast_oracle import FastOracle, compare, native_core

ROOT=Path(__file__).resolve().parents[2]


@pytest.fixture
def pool():
    build=os.environ.get("SELFPLAY_FAST_BUILD")
    if not build:
        pytest.fail("Build scripts/build_selfplay_fast.py and set SELFPLAY_FAST_BUILD to its manifest")
    with FastBatchPool(Path(build),2) as p:
        yield p


def teams(pool):return [[copy.deepcopy(p["set"]) for p in pool.dex["species"]] for _ in range(2)]


@pytest.mark.parametrize("seed",[31001,2654466763,1027612357,31004,0,2**32-1])
@pytest.mark.parametrize("mode",["cts","ots"])
def test_terminal_parity_with_replacements_history_and_stall(pool,seed,mode):
    rng=random.Random(seed);v=pool.reset(0,teams(pool),seed,information_mode=mode)
    with FastOracle(pool) as oracle:
        ref=oracle.batch([oracle.reset_op(0,teams(pool),seed,mode)])[0]
        assert compare(pool,0,ref) is None
        for _ in range(256):
            choices=[view.choose(rng) for view in v]
            result=pool.step_batch([(0,choices)])[0]
            ref=oracle.batch([{"op":"step","id":"0","choices":choices}])[0]
            assert result["ok"],result
            assert compare(pool,0,ref) is None
            assert result["rewards"]==ref["rewards"]
            assert result["completed_turns"]==ref["completed_turns"]
            v=result["views"]
            if v[0].phase=="terminal":
                assert result["terminal_reason"]=="all_brought_fainted"
                assert sorted(result["rewards"])==[-1,1]
                old=native_core(pool,0)
                rejected=pool.step_batch([(0,[None,None])])[0]
                assert rejected["error_code"]==4 and rejected["rewards"]==[0,0]
                assert native_core(pool,0)==old
                break
        else:pytest.fail("Nonterminal game")


def test_batch_errors_are_atomic_and_do_not_block_other_environment(pool):
    for i in range(2):pool.reset(i,teams(pool),37)
    choice={"decision_id":"0","order":["r0","r1","r2","r3"]}
    before=native_core(pool,0)
    bad=dict(choice,order=["r0"]*4)
    result=pool.step_batch([(0,[choice,bad]),(1,[choice,choice])])
    assert result[0]["error_code"]==2 and result[1]["ok"]
    assert native_core(pool,0)==before
    stale=dict(choice,decision_id="9")
    assert pool.step_batch([(0,[stale,choice])])[0]["error_code"]==6
    assert native_core(pool,0)==before
    with pytest.raises(ValueError):pool.step_batch([(0,[choice,choice]),(0,[choice,choice])])


def test_native_snapshot_restores_exact_history_masks_and_chance(pool):
    v=pool.reset(0,teams(pool),31001);rng=random.Random(31001)
    for _ in range(4):v=pool.step(0,[x.choose(rng) for x in v])
    token=pool.snapshot_trusted(0);choices=[x.choose(rng) for x in v]
    expected=[x.as_json() for x in pool.step(0,choices)];core=native_core(pool,0)
    pool.restore_trusted(0,token)
    assert [x.as_json() for x in pool.step(0,choices)]==expected
    assert native_core(pool,0)==core
    pool.release_snapshot(token)
    with pytest.raises(ValueError):pool.restore_trusted(0,token)
    with pytest.raises(ValueError):pool.restore_trusted(1,123)


def test_actor_privacy_detachment_and_opponent_permutation(pool):
    a=pool.reset(0,teams(pool),1)
    t=copy.deepcopy(teams(pool));t[1].reverse()
    b=pool.reset(1,t,9999)
    assert a[0].as_json()==b[0].as_json()
    assert set(a[0].observation)=={"own","foe","preview","sheet","field","events"}
    saved=a[0].as_json();array=a[0].observation["own"]
    array.flags.writeable=True;array[:]=0
    assert pool.view(0,0).as_json()==saved


@pytest.mark.parametrize("mutation",["species","ability","moves","evs","ivs","nature","item","level"])
def test_unsupported_set_never_silently_approximated(pool,mutation):
    t=copy.deepcopy(teams(pool));s=t[0][0]
    if mutation in ("evs","ivs"):s[mutation]["hp"]+=1
    elif mutation=="moves":s[mutation]=["shadowball","protect"]
    elif mutation=="level":s[mutation]=49
    else:s[mutation]="unsupported"
    with pytest.raises(ValueError):pool.reset(0,t,37)


@pytest.mark.parametrize("bad",[
    {"decision_id":"0","codes":[1,2]},
    {"decision_id":"0","order":[0,1,2,3]},
    {"decision_id":"0","order":["r0","r1","r2","r3"],"extra":True},
    {"decision_id":"4294967296","order":["r0","r1","r2","r3"]},
])
def test_bad_wire_choices_are_rejected_before_mutation(pool,bad):
    pool.reset(0,teams(pool),37);before=native_core(pool,0)
    with pytest.raises(ValueError):pool.step_batch([(0,[bad,bad])])
    assert native_core(pool,0)==before


@pytest.mark.parametrize("name",["dead_foe_target","dead_foe_slot_zero"])
def test_minimized_both_foes_fainted_retains_dead_target_identity(pool,name):
    fixture=json.loads((ROOT/f"tests/fixtures/selfplay_fast/{name}.json").read_text())
    pool.reset(0,teams(pool),fixture["seed"],information_mode=fixture["mode"])
    with FastOracle(pool) as oracle:
        oracle.batch([oracle.reset_op(0,teams(pool),fixture["seed"],fixture["mode"])])
        for choices in fixture["choices"]:
            pool.step(0,choices)
            expected=oracle.batch([{"op":"step","id":"0","choices":choices}])[0]
            assert compare(pool,0,expected) is None


def test_batch_reset_is_independent_atomic_and_clears_history(pool):
    pool.reset(0,teams(pool),37);before=native_core(pool,0)
    invalid=copy.deepcopy(teams(pool));invalid[0][0]["ability"]="unsupported"
    result=pool.reset_batch([{"index":0,"teams":invalid,"seed":99},{"index":1,"teams":teams(pool),"seed":38,"information_mode":"ots"}])
    assert not result[0]["ok"] and result[1]["ok"]
    assert native_core(pool,0)==before and pool.view(1,0).observation["field"][1]==1
    choice={"decision_id":"0","order":["r0","r1","r2","r3"]}
    pool.step(1,[choice,choice])
    assert len(pool.view(1,0).observation["events"])
    reset=pool.reset_batch([{"index":1,"teams":teams(pool),"seed":38}])[0]
    assert reset["ok"] and reset["views"][0].phase=="preview" and not len(reset["views"][0].observation["events"])


def test_unknown_set_mechanics_are_rejected_before_reset(pool):
    pool.reset(0,teams(pool),37);before=native_core(pool,0)
    for bad in ("malformed",None,[[{}]],teams(pool)):
        if isinstance(bad,list) and len(bad)==2:bad[0][0]["teraType"]="Ghost"
        r=pool.reset_batch([{"index":0,"teams":bad,"seed":38}])[0]
        assert not r["ok"] and native_core(pool,0)==before


def test_roster_strings_cannot_be_mistaken_for_move_codes(pool):
    pool.reset(0,teams(pool),37)
    preview={"decision_id":"0","order":["r0","r1","r2","r3"]}
    pool.step(0,[preview,preview]);before=native_core(pool,0)
    bad={"decision_id":"1","codes":["r3",14]}
    with pytest.raises(ValueError):pool.step_batch([(0,[bad,bad])])
    assert native_core(pool,0)==before
