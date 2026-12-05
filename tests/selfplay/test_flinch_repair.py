"""The selected Struggle regression is diagnostic and never campaign credit."""
from functools import lru_cache
from pathlib import Path
import json
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_gen5 import references
from src.doubles.selfplay.flinch_audit import NativeFlinchPool
from src.doubles.selfplay.gen5 import reset

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/'tmp/selfplay-p3ai-build-01/build-manifest.json'

@lru_cache(maxsize=1)
def regression():
    path=ROOT/'tmp/selfplay-p3ai-regression-01/run-manifest.json';m=verify_manifest(path)
    row=json.loads(Path(m['artifacts']['schedule.json']['path']).read_text())['games'][0]
    ref=next(references(Path(m['artifacts']['reference.jsonl']['path'])))
    return m,row,ref

def test_complete_selected_regression_is_not_admission():
    m,_,ref=regression()
    assert ref['complete'] and m['errors']==0 and m['complete_diagnostic_games']==1
    assert m['flinch_boundary']==m['flinch_restored_boundaries']==len(ref['boundaries'])
    assert m['admission_games']==m['admission_boundaries']==m['native_training_teams_admitted']==0
    assert any(e['move']=='struggle' and e['kind']=='block' for s in ref['boundaries'] for e in s['flinch'])

def test_struggle_block_and_expiry_match_original_after_snapshot_restore():
    _,row,ref=regression()
    with NativeFlinchPool(BUILD) as pool:
        reset(pool,row);pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
        for step in ref['boundaries']:
            revision=pool.state_trusted(0)['core']['roster']['revision']
            target=any(e['move']=='struggle' and e['kind']=='block' for e in step['flinch'])
            if target:
                snap=pool.snapshot_trusted(0);pool.restore_trusted(1,snap);pool.free_snapshot(snap)
            pool.step_diagnostic(0,step['choices'],revision)
            assert pool.flinch_trusted(0)==step['flinch']
            if target:
                pool.step_diagnostic(1,step['choices'],revision)
                assert pool.flinch_trusted(1)==step['flinch']
                assert pool.future_trusted(0,1)==pool.future_trusted(1,1)
                assert [e['move'] for e in step['flinch']]==['fakeout','struggle','']
                return
    raise AssertionError('Struggle block not reached')

def test_only_diagnostic_rust_module_changed_in_repaired_build():
    m=verify_manifest(BUILD);repair=json.loads(Path(m['artifacts']['repair.json']['path']).read_text())
    old=verify_manifest(Path(m['repair_foundation']['path']))
    assert len(repair['unchanged_rust_files'])==37
    assert all(m['artifacts'][n]['sha256']==old['artifacts'][n]['sha256'] for n in repair['unchanged_rust_files'])
    assert not m['native_training_teams_admitted'] and repair['review_required']
