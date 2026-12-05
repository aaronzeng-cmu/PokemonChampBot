"""Whole-game callback evidence, disclosure and transactional journal behavior."""
import json
import os
from pathlib import Path
import subprocess

import pytest
from scripts.check_selfplay_preview import prospective,reset
from src.doubles.selfplay.journal import NativeJournalPool

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/os.environ.get('SELFPLAY_JOURNAL_BUILD','tmp/selfplay-p3f-build-final-02/build-manifest.json')

@pytest.fixture(scope='module')
def pool():
    with NativeJournalPool(BUILD,2) as pool:yield pool

@pytest.fixture(scope='module')
def reference(tmp_path_factory,pool):
    # Include the residual speed-tie regressions found during development.
    all_rows=prospective(64)['games'];rows=[all_rows[i] for i in [*range(8),9,10,21,22,32,62]];out=tmp_path_factory.mktemp('journal-reference')
    rows.append({**all_rows[0],'id':1000,'seed':3,'teams':[0,1],'permutations':[list(range(6))]*2,
        'bring':[3,0,1,2,1,2,3,4],'mode':'ots','cap':200,'construction_seed':[3,12,13,14],
        'scripted':[[{'kind':1,'slot':0,'target':2,'mega':1},{'kind':1,'slot':0,'target':1,'mega':0},
            {'kind':1,'slot':1,'target':1,'mega':1},{'kind':1,'slot':0,'target':1,'mega':0}]]})
    (out/'schedule.json').write_text(json.dumps({'games':rows}))
    run=subprocess.run(['node',str(ROOT/'scripts/selfplay_journal_oracle.js'),pool.build['engine_root'],pool.build['artifacts']['cohort.json']['path'],pool.build['artifacts']['dex.json']['path'],str(out/'schedule.json'),str(out/'reference.json')],capture_output=True,text=True,timeout=60)
    assert run.returncode==0,run.stderr
    return list(zip(rows,json.loads((out/'reference.json').read_text()),strict=True))

@pytest.mark.parametrize('case',range(15))
def test_complete_public_evidence_and_snapshot_replay(pool,reference,case):
    row,ref=reference[case];reset(pool,row)
    with pytest.raises(ValueError,match='rejection 3'):pool.public_journal(0,0)
    state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
    for side in range(2):assert pool.public_journal(0,side)==ref['initial']['journals'][side]
    for step in ref['boundaries']:
        before=[pool.public_journal(0,s) for s in range(2)]
        with pytest.raises(ValueError):pool.step_diagnostic(0,step['choices'],state['core']['roster']['revision']+1)
        assert before==[pool.public_journal(0,s) for s in range(2)]
        snap=pool.snapshot_trusted(0);pool.restore_trusted(1,snap);pool.free_snapshot(snap)
        revision=state['core']['roster']['revision'];state=pool.step_diagnostic(0,step['choices'],revision)
        assert state==pool.step_diagnostic(1,step['choices'],revision)
        for side in range(2):
            actual=pool.public_journal(0,side)
            assert actual==pool.public_journal(1,side)==step['journals'][side]
            assert actual['events'][:len(before[side]['events'])]==before[side]['events']
            assert pool.side_components(0,side)==step['components'][side]
            with pytest.raises(ValueError,match='rejection 3'):pool.preview_actor(0,side)
    assert ref['complete'] and state['core']['roster']['phase']==4
    assert pool.public_journal(0,0)['events'][-1]['type']=='win'
    with pytest.raises(ValueError,match='admission'):pool.reset_training()
    # Returned mutable JSON is detached from the native journal.
    actual['events'].clear();assert pool.public_journal(0,1)['events']

def test_trusted_patch_invalidates_public_history(pool,reference):
    row,_=reference[0];reset(pool,row);state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
    uid=state['core']['roster']['active'][0];mon=state['core']['roster']['mons'][uid]
    pool.patch_trusted(0,{'uid':uid,'hp':mon['hp'],'status':0,'status_time':0,'stages':[0]*7,'pp':mon['pp'],'active_move_actions':0,'stall_counter':0,'stall_duration':0})
    for side in range(2):
        with pytest.raises(ValueError,match='rejection 3'):pool.public_journal(0,side)

@pytest.mark.parametrize('side',(True,0.0,-1,2,None))
def test_journal_side_validation(pool,side):
    with pytest.raises(ValueError):pool.public_journal(0,side)
