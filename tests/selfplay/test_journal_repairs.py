"""Legal, unpatched reproductions of the four independent review findings."""
import ctypes as C
import json,os,subprocess
from pathlib import Path
import pytest
from scripts.check_selfplay_preview import reset
from src.doubles.selfplay.journal import NativeJournalPool
ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/os.environ.get('SELFPLAY_JOURNAL_REPAIRS_BUILD','tmp/selfplay-p3g-repairs-build-final-04/build-manifest.json')

@pytest.fixture(scope='module')
def reference(tmp_path_factory):
    with NativeJournalPool(BUILD,2) as pool:
        out=tmp_path_factory.mktemp('journal-repairs');schedule=ROOT/'tests/fixtures/selfplay_journal/repairs.json'
        p=subprocess.run(['node',str(ROOT/'scripts/selfplay_journal_oracle.js'),pool.build['engine_root'],pool.build['artifacts']['cohort.json']['path'],pool.build['artifacts']['dex.json']['path'],str(schedule),str(out/'reference.json')],capture_output=True,text=True,timeout=60)
        assert p.returncode==0,p.stderr
        yield pool,list(zip(json.loads(schedule.read_text())['games'],json.loads((out/'reference.json').read_text()),strict=True))

@pytest.mark.parametrize('case',range(7))
def test_reviewed_legal_journal_prefixes(reference,case):
    pool,rows=reference;row,ref=rows[case];reset(pool,row)
    counter=pool.lib.pjr_inert_draws;counter.argtypes=[C.c_void_p,C.c_size_t];counter.restype=C.c_uint32
    state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
    for step in ref['boundaries']:
        snap=pool.snapshot_trusted(0);pool.restore_trusted(1,snap);pool.free_snapshot(snap)
        rev=state['core']['roster']['revision'];state=pool.step_diagnostic(0,step['choices'],rev)
        assert state==pool.step_diagnostic(1,step['choices'],rev)
        expected=max((t['occurrence']+1 for t in step['trace'] if t.get('channel')==10),default=0)
        assert counter(pool.handle,0)==counter(pool.handle,1)==expected
        for side in range(2):assert pool.public_journal(0,side)==pool.public_journal(1,side)==step['journals'][side]
        assert pool.rewards_diagnostic(0)==step['rewards']
    events=pool.public_journal(0,0)['events']
    if case==0:assert any(e['type']=='move' and e['fields'][-1]=='[spread] ' for e in events)
    if case==1:assert any(e['type']=='-boost' and e['fields'][-1]=='0' for e in events)
    with pytest.raises(ValueError):pool.reset_training()
