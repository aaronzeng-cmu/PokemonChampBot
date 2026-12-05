"""Crash/resume, provenance, writer exclusion and monotone failure regressions."""
import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from src.doubles.selfplay import campaign_execution as e
from src.doubles.selfplay.provenance import canonical_bytes,digest,write_json


def evt(kind, shard=0, attempt=1, outcome='succeeded'):
    return {'kind':kind,'shard':shard,'attempt':attempt,'details':{'outcome':outcome}}


def test_event_chain_is_bound_to_header_and_previous_record(tmp_path):
    p=tmp_path/'events';p.touch();events=[]
    for kind in ('started','finished'):
        events.append(e.append_event(p,'a'*64,events,kind,0,1,{'outcome':'succeeded'}))
    assert e.read_events(p,'a'*64)==events
    with pytest.raises(ValueError):e.read_events(p,'b'*64)


@pytest.mark.parametrize('change',['content','truncated','drop-first','reordered','duplicate','blank','json-duplicate','noncanonical'])
def test_journal_corruption_is_never_silently_repaired(change,tmp_path):
    p=tmp_path/'events';p.touch();events=[]
    for kind in ('started','finished'):
        events.append(e.append_event(p,'a'*64,events,kind,0,1,{'outcome':'succeeded'}))
    original=p.read_bytes();lines=original.splitlines(keepends=True)
    if change=='content':data=original.replace(b'succeeded',b'failed')
    elif change=='truncated':data=original[:-4]
    elif change=='drop-first':data=lines[1]
    elif change=='reordered':data=lines[1]+lines[0]
    elif change=='duplicate':data=original+lines[1]
    elif change=='blank':data=original+b'\n'
    elif change=='json-duplicate':data=original.replace(b'"sequence":0',b'"sequence":9,"sequence":0')
    else:data=original.replace(b'"sequence":0',b'"sequence": 0')
    p.write_bytes(data)
    with pytest.raises(ValueError):e.read_events(p,'a'*64)
    assert p.read_bytes()==data


@pytest.mark.parametrize('events',[
    [evt('finished')], [evt('started'),evt('started',1)],
    [evt('started'),evt('finished'),evt('started',attempt=2)],
    [evt('started'),evt('finished'),evt('finished')],
    [evt('started',shard=9)], [evt('started',shard=True)],
    [evt('started',attempt=True)], [evt('started',attempt=2)],
    [evt('unknown')], [evt('started'),evt('finished',outcome='accepted')],
    [evt('started'),evt('finished',shard=1)],
    [evt('started'),evt('finished',outcome='failed'),evt('started',attempt=2),
     evt('finished',attempt=2,outcome='failed'),evt('started',attempt=3)]
])
def test_invalid_execution_state_transitions_reject(events):
    with pytest.raises(ValueError):e.reduce_events(events,[{'index':0},{'index':1}],2)


def test_failure_and_recovery_are_not_erased_by_later_success():
    rows,running=e.reduce_events([evt('started'),evt('finished',outcome='failed'),
        evt('started',attempt=2),evt('recovered',attempt=2)], [{'index':0}],2)
    assert running is None and [a['status'] for a in rows[0]]==['failed','succeeded']
    assert rows[0][1]['recovered']


def test_writer_lock_excludes_another_process_and_releases(tmp_path):
    code="from pathlib import Path; import sys; from src.doubles.selfplay.campaign_execution import writer_lock;\nwith writer_lock(Path(sys.argv[1])): print('owned')"
    args=[sys.executable,'-c',code,str(tmp_path)]
    with e.writer_lock(tmp_path):
        r=subprocess.run(args,capture_output=True,text=True,timeout=30)
        assert r.returncode and 'Another writer owns' in r.stderr
    r=subprocess.run(args,capture_output=True,text=True,timeout=30)
    assert r.returncode==0 and 'owned' in r.stdout


def test_invocations_cannot_be_overwritten(tmp_path):
    p=tmp_path/'invocation';e.write_once(p,{'seed':1})
    before=p.read_bytes()
    with pytest.raises(FileExistsError):e.write_once(p,{'seed':2})
    assert p.read_bytes()==before


@pytest.fixture
def session(tmp_path,monkeypatch):
    """Synthetic controller child; normal-engine integration is a separate run."""
    root=tmp_path;folder=root/'tmp/session';folder.mkdir(parents=True)
    monkeypatch.setattr(e,'ROOT',root)
    path=folder/'run-manifest.json';e.write_once(path,{'fixture':True})
    (folder/'events.jsonl').touch()
    header={'manifest_sha256':'a'*64,'runtime':{'python':{'path':sys.executable}},
            'maximum_attempts_per_shard':2,'build':{'path':'frozen-build','sha256':'b'*64}}
    catalog=[]
    for i in range(2):
        p=folder/f'shard-{i}.json';write_json(p,{'games':[{'id':f'case-{i}'}]})
        catalog.append({'index':i,'schedule':e.binding(p),'ids':[f'case-{i}']})
    monkeypatch.setattr(e,'read_header',lambda p:(copy.deepcopy(header),copy.deepcopy(catalog)))
    outcomes=[];calls=[]
    def validate(p,row,build):
        m=json.loads(p.read_text())
        if not m.get('fixture_valid'):raise ValueError('Synthetic result validation failed')
        return m
    monkeypatch.setattr(e,'validate_result',validate)
    def execute(args,p):
        calls.append(args);kind=outcomes.pop(0) if outcomes else 'succeeded'
        (p/'stdout.txt').write_bytes(b'partial-or-complete stdout\n')
        (p/'stderr.txt').write_bytes(b'error\n' if kind=='failed' else b'')
        if kind=='interrupt':raise KeyboardInterrupt()
        if kind in ('succeeded','invalid'):
            write_json(p/'result/run-manifest.json',{'fixture_valid':kind=='succeeded',
                'complete_diagnostic_games':1,'projected_boundaries':5,'unique_post_entry_words':11})
        else:write_json(p/'result/partial.json',{'partial':True})
        e.write_once(p/'command.json',{'invocation':e.binding(p/'invocation.json'),'exit_code':7 if kind=='failed' else 0,
            'launch_error':None,'seconds':.1,'stdout':e.binding(p/'stdout.txt'),'stderr':e.binding(p/'stderr.txt')})
    monkeypatch.setattr(e,'execute',execute)
    return path,header,catalog,outcomes,calls


def test_successful_resume_does_not_execute_or_count_twice(session):
    path,header,catalog,outcomes,calls=session
    assert not e.run(path,0)['reused'];first=(path.parent/'events.jsonl').read_bytes()
    reused=e.run(path,0)
    assert reused['reused'] and reused['new_game_credit']==0 and len(calls)==1
    assert (path.parent/'events.jsonl').read_bytes()==first
    e.run(path,1);s=e.status(path)
    assert s['all_shards_complete'] and s['clean_execution'] and s['events']==4
    assert (s['diagnostic_games'],s['diagnostic_boundaries'],s['unique_words'])==(2,10,22)
    assert s['admission_games']==s['native_training_teams_admitted']==0
    with pytest.raises(ValueError,match='never authorizes'):e.admission_preflight(path)


def test_failed_attempt_stays_in_completed_session(session):
    path,header,catalog,outcomes,calls=session;outcomes[:]=['failed','succeeded']
    assert e.run(path,0)['outcome']=='failed'
    failed=e.attempt_folder(path.parent,0,1);before=e.binding(failed/'stdout.txt')
    e.run(path,0);e.run(path,1);s=e.status(path)
    assert s['all_shards_complete'] and not s['clean_execution'] and s['failed_attempts']==[[0,1]]
    assert e.binding(failed/'stdout.txt')==before and (failed/'result/partial.json').exists()


def test_two_failed_attempts_hit_frozen_limit(session):
    path,header,catalog,outcomes,calls=session;outcomes[:]=['failed','failed']
    e.run(path,0);e.run(path,0)
    with pytest.raises(ValueError,match='limit'):e.run(path,0)
    assert len(calls)==2 and len(e.status(path)['failed_attempts'])==2


def test_zero_child_exit_without_valid_comparison_is_failure(session):
    path,header,catalog,outcomes,calls=session;outcomes[:]=['invalid']
    assert e.run(path,0)['outcome']=='failed'
    s=e.status(path);assert s['failed_attempts']==[[0,1]] and s['diagnostic_games']==0


def test_interruption_blocks_rerun_without_inventing_exit_status(session):
    path,header,catalog,outcomes,calls=session;outcomes[:]=['interrupt']
    with pytest.raises(KeyboardInterrupt):e.run(path,0)
    assert e.status(path)['unfinished_attempt']==[0,1]
    with pytest.raises(ValueError,match='Unfinished'):e.run(path,1)
    with pytest.raises(ValueError,match='No durable exit'):e.reconcile(path)
    assert len(calls)==1 and e.inspect(path)['unfinished_attempt']==[0,1]


def test_durable_exit_record_can_reconcile_but_recovery_remains_tainted(session,monkeypatch):
    path,header,catalog,outcomes,calls=session;append=e.append_event
    def interrupt_end(*args):
        if args[3]=='finished':raise RuntimeError('parent interrupted after durable exit')
        return append(*args)
    monkeypatch.setattr(e,'append_event',interrupt_end)
    with pytest.raises(RuntimeError):e.run(path,0)
    monkeypatch.setattr(e,'append_event',append)
    assert e.reconcile(path)['recovered'];e.run(path,1)
    s=e.status(path)
    assert s['all_shards_complete'] and not s['clean_execution'] and s['recovered_attempts']==[[0,1]]
    assert e.run(path,0)['reused'] and len(calls)==2


@pytest.mark.parametrize('name',['invocation.json','command.json','stdout.txt','stderr.txt','result/run-manifest.json'])
def test_completed_evidence_cannot_change_on_resume(session,name):
    path,*_=session;e.run(path,0)
    p=e.attempt_folder(path.parent,0,1)/name;p.write_bytes(p.read_bytes()+b' ')
    with pytest.raises(ValueError):e.run(path,1)


def test_failure_partial_artifacts_are_bound_by_deep_audit(session):
    path,header,catalog,outcomes,calls=session;outcomes[:]=['failed'];e.run(path,0)
    p=e.attempt_folder(path.parent,0,1)/'result/partial.json';p.write_bytes(b'changed')
    with pytest.raises(ValueError,match='evidence changed'):e.status(path)


def test_live_inspection_does_not_take_or_write_controller_lock(session):
    path,*_=session
    with e.writer_lock(path.parent):
        before=(path.parent/'events.jsonl').read_bytes();value=e.inspect(path)
        assert not value['deep_evidence_verified'] and value['events']==0
        assert (path.parent/'events.jsonl').read_bytes()==before


@pytest.mark.parametrize('operation',[e.run,e.reconcile,e.status,e.inspect])
def test_external_session_path_rejected_before_lock_file(tmp_path,operation,monkeypatch):
    monkeypatch.setattr(e,'ROOT',tmp_path/'different-workspace')
    path=tmp_path/'run-manifest.json';path.write_text('{}')
    with pytest.raises(ValueError,match='workspace tmp'):
        operation(path,0) if operation is e.run else operation(path)
    assert not (tmp_path/'.writer.lock').exists()


@pytest.mark.parametrize('key',['NODE_OPTIONS','NODE_PATH'])
def test_node_injection_environment_is_not_inherited_as_approved(key,monkeypatch):
    monkeypatch.setenv(key,'unexpected')
    with pytest.raises(ValueError,match='Node injection'):e.runtime()


def test_result_manifest_must_match_frozen_rows(monkeypatch,tmp_path):
    from scripts import audit_selfplay_admission as audit
    p=tmp_path/'actual.json';write_json(p,{'games':[{'id':'changed'}]})
    expected=tmp_path/'expected.json';write_json(expected,{'games':[{'id':'frozen'}]})
    monkeypatch.setattr(audit,'verify_manifest',lambda p:{'artifacts':{'schedule.json':{'path':str(tmp_path/'actual.json')}}})
    with pytest.raises(ValueError,match='substituted'):e.validate_result(tmp_path/'run-manifest.json',{'schedule':{'path':str(expected)}},{})
