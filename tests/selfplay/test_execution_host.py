import contextlib
import json
from pathlib import Path
import pytest
from src.doubles.selfplay import execution_host as h


@pytest.mark.parametrize('error',[False,True])
def test_power_request_releases_on_normal_exit_and_exception(error):
    calls=[];records=[]
    def set_state(flags):calls.append(flags);return h.CONTINUOUS
    with pytest.raises(ValueError) if error else contextlib.nullcontext():
        with h.AwakeRequest(set_state,records.append):
            if error:raise ValueError('child failure')
    assert calls==[h.CONTINUOUS|h.SYSTEM_REQUIRED,h.CONTINUOUS]
    assert records[0]['active'] and records[1]['release_succeeded']
    assert all(not r['persistent_settings_changed'] for r in records)


def test_power_acquisition_failure_blocks_body():
    with pytest.raises(OSError,match='acquire'):
        with h.AwakeRequest(lambda flags:0):pytest.fail('Must not execute')


def test_power_release_failure_is_not_silently_accepted():
    values=iter([h.CONTINUOUS,0])
    with pytest.raises(OSError,match='release'):
        with h.AwakeRequest(lambda flags:next(values)):pass


@pytest.mark.parametrize('run,assessed,certificate,expected',[(0,0,True,True),(1,0,True,False),(0,1,True,False),(0,0,False,False),(None,0,True,False),(False,0,True,False)])
def test_host_cannot_accept_assessment_if_outer_run_failed_or_unknown(run,assessed,certificate,expected):
    assert h.host_verdict(run,assessed,{'campaign_pass':certificate,'complete_admission_certificate':certificate}) is expected


@pytest.mark.parametrize('bad',['shell','retry','deploy','train'])
def test_only_fixed_run_and_assessment_commands_are_available(bad):
    with pytest.raises(ValueError,match='Closed host phase'):h.phase_args(bad,{'runtime':{'python':{'path':'python'}}},Path('unused'))


def test_fixed_commands_use_pinned_python_and_exact_frozen_campaign():
    m={'runtime':{'python':{'path':'PINNED-PYTHON'}},'campaign':{'path':'EXACT-CAMPAIGN'}}
    assert h.phase_args('run',m,Path('job'))[-3:]==['run','--campaign','EXACT-CAMPAIGN']
    assert h.phase_args('assess',m,Path('job'))[-2:]==['--out',str(Path('job')/'assessment')]


def test_started_host_is_never_restarted(tmp_path,monkeypatch):
    p=tmp_path/'job.json';p.touch();(tmp_path/'running.json').write_text('{}')
    monkeypatch.setattr(h,'read_job',lambda p:{})
    with pytest.raises(ValueError,match='cannot be restarted'):h.run_job(p)


def test_invoke_keeps_pid_and_nonzero_exit_without_retry(tmp_path,monkeypatch):
    from src.doubles.selfplay.closed_driver import strict_json
    calls=[]
    class Child:
        pid=1234
        def __init__(self,*args,**kwargs):calls.append(args)
        def wait(self):return 7
    monkeypatch.setattr(h.subprocess,'Popen',Child)
    m={'runtime':{'python':{'path':'pinned'}},'campaign':{'path':'frozen'}}
    result=h.invoke('run',m,tmp_path)
    assert len(calls)==1 and result['exit_code']==7
    assert strict_json(tmp_path/'run-child.json')['pid']==1234
    assert strict_json(tmp_path/'run-command.json')['exit_code']==7


def test_power_request_is_released_if_acquisition_record_cannot_be_written():
    calls=[]
    def setter(flags):calls.append(flags);return h.CONTINUOUS
    def record(row):raise OSError('record failed')
    with pytest.raises(OSError,match='record failed'):
        with h.AwakeRequest(setter,record):pytest.fail('No launch after recording failure')
    assert calls==[h.CONTINUOUS|h.SYSTEM_REQUIRED,h.CONTINUOUS]


def prepared_host(folder,monkeypatch,run_exit=0,assessment_exit=0):
    campaign=folder/'campaign.json';campaign.write_text('{}')
    job={'campaign':h.binding(campaign)}
    path=folder/'job.json';h.write_once(path,{**job,'manifest_sha256':h.digest(job)})
    monkeypatch.setattr(h,'read_job',lambda p:job)
    monkeypatch.setattr(h,'execution_state',lambda:lambda flags:h.CONTINUOUS)
    calls=[]
    def invoke(phase,m,out):
        calls.append(phase)
        so=out/(phase+'-stdout.txt');se=out/(phase+'-stderr.txt')
        so.write_text('');se.write_text('')
        inv=out/(phase+'-invocation.json');h.write_once(inv,{'phase':phase})
        code=run_exit if phase=='run' else assessment_exit
        record={'exit_code':code,'stdout':h.binding(so),'stderr':h.binding(se),'invocation':h.binding(inv)}
        h.write_once(out/(phase+'-command.json'),record)
        if phase=='assess' and code==0:
            p=out/'assessment';p.mkdir()
            # An unlocked nested coordination-named file remains evidence.
            (p/'.writer.lock').write_bytes(b'nested evidence')
            payload={'campaign':job['campaign'],'campaign_pass':True,'complete_admission_certificate':True,'validation_games':6144,'validation_boundaries':100000,'artifacts':{}}
            h.write_once(p/'run-manifest.json',{**payload,'manifest_sha256':h.digest(payload)})
        return record
    monkeypatch.setattr(h,'invoke',invoke)
    return path,calls


@pytest.mark.parametrize('run_exit,assessment_exit',[(0,0),(1,0),(0,1),(1,1)])
def test_complete_host_seals_under_real_os_lock_and_keeps_child_exits(tmp_path,monkeypatch,run_exit,assessment_exit):
    from scripts.audit_selfplay_admission import verify_manifest
    path,calls=prepared_host(tmp_path,monkeypatch,run_exit,assessment_exit)
    actual=h.seal_host
    def held(folder,payload):
        with pytest.raises(ValueError,match='Another writer'):
            with h.writer_lock(folder):pytest.fail('Writer exclusion lost before seal')
        return actual(folder,payload)
    monkeypatch.setattr(h,'seal_host',held)
    result,passed=h.run_job(path);m=verify_manifest(result)
    assert passed is (run_exit==assessment_exit==0)
    assert calls==['run','assess'] and m['run_exit_code']==run_exit and m['assessment_exit_code']==assessment_exit
    assert m['artifact_exclusions']==['.writer.lock'] and '.writer.lock' not in m['artifacts']
    if assessment_exit==0:assert 'assessment/.writer.lock' in m['artifacts']
    assert json.loads((tmp_path/'power-released.json').read_text())['release_succeeded']
    inspected=h.inspect_job(path)
    assert inspected['host_final_manifest_present'] and inspected['campaign_pass']==passed
    assert inspected['host_outer_exit_code'] is None and not inspected['complete_admission_certificate']
    with pytest.raises(ValueError,match='cannot be restarted'):h.run_job(path)
    assert calls==['run','assess']


@pytest.mark.parametrize('failure',['assessment-envelope','assessment-campaign','seal','seal-verify'])
def test_finalization_errors_are_durable_and_never_allow_restart(tmp_path,monkeypatch,failure):
    path,calls=prepared_host(tmp_path,monkeypatch)
    if failure.startswith('assessment'):
        invoke=h.invoke
        def broken(phase,m,out):
            r=invoke(phase,m,out)
            if phase=='assess':
                p=out/'assessment/run-manifest.json';d=json.loads(p.read_text())
                if failure=='assessment-envelope':d['manifest_sha256']='0'*64
                else:d['campaign']={'path':'other','sha256':'0'*64};d['manifest_sha256']=h.digest({k:v for k,v in d.items() if k!='manifest_sha256'})
                p.write_text(json.dumps(d))
            return r
        monkeypatch.setattr(h,'invoke',broken)
    elif failure=='seal':
        def rejected(folder,payload):raise PermissionError('final hash rejected')
        monkeypatch.setattr(h,'seal_host',rejected)
    else:
        from scripts import audit_selfplay_admission as audit
        actual=audit.verify_manifest
        def verify(p):
            if p==tmp_path/'run-manifest.json':raise ValueError('final verification rejected')
            return actual(p)
        monkeypatch.setattr(audit,'verify_manifest',verify)
    with pytest.raises((ValueError,PermissionError)):h.run_job(path)
    error=json.loads((tmp_path/'host-error.json').read_text())
    assert error['phase']==('verify-assessment' if failure.startswith('assessment') else 'seal-host')
    assert json.loads((tmp_path/'power-released.json').read_text())['release_succeeded']
    with pytest.raises(ValueError,match='cannot be restarted'):h.run_job(path)
    assert calls==['run','assess']


def test_absent_host_final_keeps_unknown_outer_exit_for_retained_p3ah():
    path=Path(__file__).resolve().parents[2]/'tmp/selfplay-p3ah-job-01/job.json'
    before=h.file_hash(path);result=h.inspect_job(path)
    assert not result['host_final_manifest_present'] and result['host_outer_exit_code'] is None
    assert result['run_child_exit_code']==1 and result['assess_child_exit_code']==0
    assert not result['campaign_pass'] and not result['complete_admission_certificate']
    assert h.file_hash(path)==before and not (path.parent/'run-manifest.json').exists()


def test_final_manifest_cannot_override_failed_run(tmp_path,monkeypatch):
    path,_=prepared_host(tmp_path,monkeypatch,run_exit=1);result,_=h.run_job(path)
    d=json.loads(result.read_text());d['campaign_pass']=d['complete_admission_certificate']=True
    d['manifest_sha256']=h.digest({k:v for k,v in d.items() if k!='manifest_sha256'});result.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='verdict'):h.inspect_job(path)
