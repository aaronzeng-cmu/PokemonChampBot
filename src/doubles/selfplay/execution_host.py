"""Durable local run/assessment host with an explicitly temporary idle-sleep hold.

No scheduling, retries, persistent power configuration, training or deployment.
The host is started hidden and writes its own child PID/invocation/exit records.
Manual sleep, shutdown and process termination still interrupt the campaign.
"""
from pathlib import Path
import ctypes
import json
import os
import subprocess
import sys
import time

from .production_campaign import read_freeze
from .campaign_execution import write_once, writer_lock, runtime
from .campaign_preparation import binding, fresh_output
from .closed_driver import strict_json
from .provenance import digest, file_hash

ROOT=Path(__file__).resolve().parents[3]
CONTINUOUS=0x80000000
SYSTEM_REQUIRED=0x00000001


def execution_state():
    if os.name!='nt': raise ValueError('Windows temporary power guard required')
    fn=ctypes.WinDLL('kernel32',use_last_error=True).SetThreadExecutionState
    fn.argtypes=[ctypes.c_uint32];fn.restype=ctypes.c_uint32
    return fn


class AwakeRequest:
    def __init__(self, setter=None, record=None):
        self.setter=setter;self.record=record or (lambda x:None)

    def __enter__(self):
        self.setter=self.setter or execution_state()
        previous=int(self.setter(CONTINUOUS|SYSTEM_REQUIRED))
        if not previous: raise OSError('Could not acquire temporary system-awake request')
        try:
            self.record({'active':True,'flags':CONTINUOUS|SYSTEM_REQUIRED,'previous_state':previous,
                         'pid':os.getpid(),'at_unix_ns':time.time_ns(),'persistent_settings_changed':False})
        except Exception:
            self.setter(CONTINUOUS);raise
        return self

    def __exit__(self,kind,value,traceback):
        released=bool(self.setter(CONTINUOUS))
        self.record({'active':False,'release_succeeded':released,'pid':os.getpid(),
                     'at_unix_ns':time.time_ns(),'persistent_settings_changed':False})
        if not released: raise OSError('Could not release temporary system-awake request')


def create(out,campaign):
    from scripts.audit_selfplay_admission import verify_manifest
    out=fresh_output(out);campaign=campaign.resolve();m,_=read_freeze(campaign)
    old=ROOT/'tmp/selfplay-p3ag-release-01/run-manifest.json';prior=verify_manifest(old)
    if prior['campaign_pass'] or prior['complete_admission_certificate'] or prior['original_campaign_reentered']:
        raise ValueError('Prior interrupted campaign disposition changed')
    out.mkdir()
    payload={'schema':'prepared-local-validation-host-v1','campaign':binding(campaign),
             'runtime':runtime(),'source':m['source'],'automatic_assessment':True,
             'system_awake_required':True,'retry_allowed':False,'training_admitted':False,
             'prior_closed_evidence':[binding(old),binding(ROOT/'tmp/selfplay-p3ag-start-01/reconnect-disposition.json'),
                                     prior['assessment']]}
    closed=ROOT/'tmp/selfplay-p3ah-final-release-01/run-manifest.json'
    verify_manifest(closed)
    payload['prior_closed_evidence'].append(binding(closed))
    write_once(out/'job.json',{**payload,'manifest_sha256':digest(payload)})
    return out/'job.json'


def read_job(path):
    path=path.resolve();m=strict_json(path)
    if (not path.is_relative_to(ROOT/'tmp') or path.name!='job.json'
            or digest({k:v for k,v in m.items() if k!='manifest_sha256'})!=m['manifest_sha256']
            or m['schema']!='prepared-local-validation-host-v1' or m['runtime']!=runtime()
            or m['automatic_assessment'] is not True or m['system_awake_required'] is not True
            or m['retry_allowed'] is not False or m['training_admitted'] is not False):
        raise ValueError('Invalid local validation job')
    campaign=Path(m['campaign']['path'])
    if binding(campaign)!=m['campaign']: raise ValueError('Host campaign changed')
    for row in m['prior_closed_evidence']:
        if binding(Path(row['path']))!=row:raise ValueError('Prior interruption evidence changed')
    frozen,_=read_freeze(campaign)
    if frozen['source']!=m['source']: raise ValueError('Host sources differ from frozen campaign')
    return m


def phase_args(name,m,folder):
    args=[m['runtime']['python']['path'],'-u',str(ROOT/'scripts/validate_selfplay_campaign.py')]
    if name=='run':return args+['run','--campaign',m['campaign']['path']]
    if name=='assess':return args+['assess','--campaign',m['campaign']['path'],'--out',str(folder/'assessment')]
    raise ValueError('Closed host phase required')


def invoke(name,m,folder):
    args=phase_args(name,m,folder);path=folder/(name+'-invocation.json')
    write_once(path,{'args':args,'cwd':str(ROOT),'started_at_unix_ns':time.time_ns()})
    stdout=folder/(name+'-stdout.txt');stderr=folder/(name+'-stderr.txt');start=time.perf_counter()
    with stdout.open('xb') as so,stderr.open('xb') as se:
        child=subprocess.Popen(args,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=so,stderr=se)
        write_once(folder/(name+'-child.json'),{'pid':child.pid,'invocation':binding(path)})
        code=child.wait()
    record={'invocation':binding(path),'pid':child.pid,'exit_code':code,'seconds':time.perf_counter()-start,
            'stdout':binding(stdout),'stderr':binding(stderr)}
    write_once(folder/(name+'-command.json'),record)
    return record


def host_verdict(run_exit,assessment_exit,assessment):
    return bool(type(run_exit) is int and type(assessment_exit) is int
                and run_exit==0 and assessment_exit==0 and assessment.get('campaign_pass') is True
                and assessment.get('complete_admission_certificate') is True)


def seal_host(folder,payload):
    """Keep writer exclusion through sealing; the locked byte is not evidence.

    Windows denies reads through another handle to an actively locked byte,
    including handles in this process. Exclude only this root coordination file.
    All child records, nested artifacts and error evidence remain hash bound.
    """
    artifacts={p.relative_to(folder).as_posix():binding(p)
               for p in folder.rglob('*') if p.is_file() and p!=folder/'.writer.lock'}
    payload={**payload,'artifact_exclusions':['.writer.lock'],'artifacts':artifacts}
    path=folder/'run-manifest.json'
    write_once(path,{**payload,'manifest_sha256':digest(payload)})
    from scripts.audit_selfplay_admission import verify_manifest
    verify_manifest(path)
    return path


def inspect_job(path):
    """Read retained outcomes without requiring old frozen sources to be current.

    This is an inspection, never an admission certificate. Missing host exits and
    absent final seals remain unknown even when an assessment exists.
    """
    from scripts.audit_selfplay_admission import verify_manifest
    path=path.resolve();folder=path.parent
    job=strict_json(path)
    if digest({k:v for k,v in job.items() if k!='manifest_sha256'})!=job['manifest_sha256']:
        raise ValueError('Host job envelope changed')
    result={'schema':'local-validation-host-inspection-v1','job':binding(path),
            'host_final_manifest_present':False,'host_outer_exit_code':None,
            'campaign_pass':False,'complete_admission_certificate':False,
            'training_admitted':False,'strength':'unmeasured'}
    for phase in ('run','assess'):
        record=folder/(phase+'-command.json');code=None
        if record.exists():
            row=strict_json(record)
            for k in ('invocation','stdout','stderr'):
                if binding(Path(row[k]['path']))!=row[k]:raise ValueError('Host phase evidence changed')
            code=row['exit_code']
            if code is not None and type(code) is not int:raise ValueError('Invalid host child exit')
        result[phase+'_child_exit_code']=code
    error=folder/'host-error.json';result['host_error']=binding(error) if error.exists() else None
    final=folder/'run-manifest.json'
    if not final.exists():return result
    m=verify_manifest(final)
    if (m['schema']!='completed-local-validation-host-v1' or m['job']!=binding(path)
            or m['campaign']!=job['campaign']
            or m['run_exit_code']!=result['run_child_exit_code']
            or m['assessment_exit_code']!=result['assess_child_exit_code']):
        raise ValueError('Host final record disagrees with durable child records')
    assessment={}
    if result['assess_child_exit_code']==0:
        assessment=verify_manifest(folder/'assessment/run-manifest.json')
        if assessment['campaign']!=job['campaign']:raise ValueError('Wrong campaign assessment')
    power=strict_json(folder/'power-released.json')
    released=power['active'] is False and power['release_succeeded'] is True
    passed=host_verdict(result['run_child_exit_code'],result['assess_child_exit_code'],assessment) and released and not result['host_error']
    if m['campaign_pass']!=passed or m['complete_admission_certificate']!=passed or m['power_request_released']!=released:
        raise ValueError('Host final verdict disagrees with retained evidence')
    result.update(host_final_manifest_present=True,host_manifest=binding(final),campaign_pass=passed)
    return result


def run_job(path):
    path=path.resolve();folder=path.parent
    with writer_lock(folder):
        m=read_job(path)
        if (folder/'running.json').exists() or (folder/'run-manifest.json').exists():
            raise ValueError('Started host cannot be restarted; preserve its existing records')
        write_once(folder/'running.json',{'pid':os.getpid(),'parent_pid':os.getppid(),'at_unix_ns':time.time_ns(),'job':binding(path)})
        def power_record(row):
            write_once(folder/('power-acquired.json' if row['active'] else 'power-released.json'),row)
        phase='acquire-power'
        try:
            with AwakeRequest(record=power_record):
                phase='run'
                run=invoke('run',m,folder)
                # Failure still gets a rejection assessment; no shard is retried.
                read_job(path)
                phase='assess'
                assessed=invoke('assess',m,folder)
            phase='verify-assessment'
            assessment={}
            if assessed['exit_code']==0:
                from scripts.audit_selfplay_admission import verify_manifest
                assessment=verify_manifest(folder/'assessment/run-manifest.json')
                if assessment['campaign']!=m['campaign']:raise ValueError('Wrong campaign assessment')
            passed=host_verdict(run['exit_code'],assessed['exit_code'],assessment)
            payload={'schema':'completed-local-validation-host-v1','job':binding(path),'campaign':m['campaign'],
                'run_exit_code':run['exit_code'],'assessment_exit_code':assessed['exit_code'],
                'campaign_pass':passed,'complete_admission_certificate':passed,'training_admitted':False,
                'native_training_teams_admitted':0,'strength':'unmeasured','power_request_released':True,
                'validation_games':assessment.get('validation_games',0),'validation_boundaries':assessment.get('validation_boundaries',0)}
            phase='seal-host'
            result=seal_host(folder,payload)
            return result,passed
        except Exception as exc:
            write_once(folder/'host-error.json',{'type':type(exc).__name__,'message':str(exc),'at_unix_ns':time.time_ns(),
                'phase':phase,
                'note':'No missing child exit is inferred; do not restart this host'})
            raise
