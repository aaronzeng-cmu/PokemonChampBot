"""Complete native player knowledge and independently encoded actors."""
import json
import os
from pathlib import Path
import subprocess

import pytest
from scripts.check_selfplay_preview import prospective,reset
from src.doubles.selfplay.knowledge import NativeKnowledgePool
from src.doubles.selfplay.general_observation import project_actor
from scripts.check_selfplay_knowledge import reference_actor,references

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/os.environ.get('SELFPLAY_KNOWLEDGE_BUILD','tmp/selfplay-p3h-build-final-01/build-manifest.json')

@pytest.fixture(scope='module')
def pool():
    with NativeKnowledgePool(BUILD,2) as pool:yield pool

@pytest.fixture(scope='module')
def reference(tmp_path_factory,pool):
    # Include the residual speed-tie regressions found during development.
    all_rows=prospective(64)['games'];rows=[all_rows[i] for i in [*range(8),9,10,21,22,32,62]];out=tmp_path_factory.mktemp('journal-reference')
    rows.append({**all_rows[0],'id':1000,'seed':3,'teams':[0,1],'permutations':[list(range(6))]*2,
        'bring':[3,0,1,2,1,2,3,4],'mode':'ots','cap':200,'construction_seed':[3,12,13,14],
        'scripted':[[{'kind':1,'slot':0,'target':2,'mega':1},{'kind':1,'slot':0,'target':1,'mega':0},
            {'kind':1,'slot':1,'target':1,'mega':1},{'kind':1,'slot':0,'target':1,'mega':0}]]})
    (out/'schedule.json').write_text(json.dumps({'games':rows}))
    run=subprocess.run(['node',str(ROOT/'scripts/selfplay_knowledge_oracle.js'),pool.build['engine_root'],pool.build['artifacts']['cohort.json']['path'],pool.build['artifacts']['dex.json']['path'],str(out/'schedule.json'),str(out/'reference.json')],capture_output=True,text=True,timeout=60)
    assert run.returncode==0,run.stderr
    return list(zip(rows,references(out/'reference.json'),strict=True))

@pytest.mark.parametrize('case',range(15))
def test_complete_public_evidence_and_snapshot_replay(pool,reference,case):
    row,ref=reference[case];reset(pool,row)
    with pytest.raises(ValueError,match='rejection 3'):pool.public_journal(0,0)
    state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
    for side in range(2):assert pool.public_journal(0,side)==ref['initial']['journals'][side]
    for step in ref['boundaries']:
        before=[pool.public_journal(0,s) for s in range(2)];views=[pool.preview_view(0,s) for s in range(2)];actors=[pool.preview_actor(0,s).as_json() for s in range(2)]
        with pytest.raises(ValueError):pool.step_diagnostic(0,step['choices'],state['core']['roster']['revision']+1)
        assert before==[pool.public_journal(0,s) for s in range(2)]
        assert views==[pool.preview_view(0,s) for s in range(2)]
        assert actors==[pool.preview_actor(0,s).as_json() for s in range(2)]
        snap=pool.snapshot_trusted(0);pool.restore_trusted(1,snap);pool.free_snapshot(snap)
        revision=state['core']['roster']['revision'];state=pool.step_diagnostic(0,step['choices'],revision)
        assert state==pool.step_diagnostic(1,step['choices'],revision)
        for side in range(2):
            actual=pool.public_journal(0,side)
            assert actual==pool.public_journal(1,side)==step['journals'][side]
            assert actual['events'][:len(before[side]['events'])]==before[side]['events']
            assert pool.side_components(0,side)==step['components'][side]
            view=pool.preview_view(0,side);actor=pool.preview_actor(0,side).as_json()
            assert view==pool.preview_view(1,side)==step['views'][side]
            assert actor==pool.preview_actor(1,side).as_json()==reference_actor(step['actors'][side])
            assert actor==project_actor(step['views'][side],pool.dex).as_json()
            assert all(not a.flags.writeable for a in pool.preview_actor(0,side).observation.values())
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
        for export in (pool.public_journal,pool.preview_view,pool.preview_actor):
            with pytest.raises(ValueError,match='rejection 3'):export(0,side)
        assert pool.side_components(0,side)

@pytest.mark.parametrize('side',(True,0.0,-1,2,None))
def test_journal_side_validation(pool,side):
    with pytest.raises(ValueError):pool.public_journal(0,side)

@pytest.mark.parametrize('case',range(7))
def test_repair_prefixes_full_knowledge(pool,tmp_path,case):
    rows=json.loads((ROOT/'tests/fixtures/selfplay_journal/repairs.json').read_text())['games'];row=rows[case]
    schedule=tmp_path/'schedule.json';schedule.write_text(json.dumps({'games':[row]}))
    output=tmp_path/'reference.json'
    run=subprocess.run(['node',str(ROOT/'scripts/selfplay_knowledge_oracle.js'),pool.build['engine_root'],pool.build['artifacts']['cohort.json']['path'],pool.build['artifacts']['dex.json']['path'],str(schedule),str(output)],capture_output=True,text=True,timeout=60)
    assert run.returncode==0,run.stderr
    ref=next(references(output));reset(pool,row);state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
    for step in ref['boundaries']:
        state=pool.step_diagnostic(0,step['choices'],state['core']['roster']['revision'])
        for side in range(2):
            assert pool.preview_view(0,side)==step['views'][side]
            assert pool.preview_actor(0,side).as_json()==reference_actor(step['actors'][side])==project_actor(step['views'][side],pool.dex).as_json()


def test_actor_exports_are_detached_and_pool_isolated(pool,reference):
    row,ref=reference[0];reset(pool,row);state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
    snap=pool.snapshot_trusted(0);pool.restore_trusted(1,snap);pool.free_snapshot(snap)
    other=[pool.preview_view(1,s) for s in range(2)]
    state=pool.step_diagnostic(0,ref['boundaries'][0]['choices'],state['core']['roster']['revision'])
    assert other==[pool.preview_view(1,s) for s in range(2)]
    v=pool.preview_view(0,0);v['observation']['public']['creatures'].clear()
    assert pool.preview_view(0,0)['observation']['public']['creatures']
