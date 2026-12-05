"""Canonical one-use host with durable exits and observed resource limits."""
from pathlib import Path
import ctypes
import os
import subprocess
import sys
import time
import psutil
import stat

from .campaign_preparation import binding, seal
from .diverse_design import authority
from .experiment_design import claim
from .experiment_host import limit_violation
from .provenance import write_json
from .restricted_capability import ROOT, require


def storage_bytes(roots):
    """Sample currently present regular files, including concurrent writers.

    Checkpoint and progress files are renamed atomically. Their disappearance
    while enumerating is normal; sealed-artifact verification remains strict.
    One stat also avoids the former is_file/stat time-of-check race.
    """
    total=0
    for root in roots:
        for path in root.rglob('*'):
            try:info=path.stat()
            except FileNotFoundError:continue
            if stat.S_ISREG(info.st_mode):total+=info.st_size
    return total


def run_owned(args,folder,caps,storage_roots):
    folder=Path(folder);folder.mkdir(parents=True)
    start=time.perf_counter();owned={};samples=[];cleanup=[];survivors=[];violation=None;code=None;error=None;child=None
    held=bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)) if os.name=='nt' else False
    write_json(folder/'invocation.json',{'args':args,'cwd':str(ROOT),'started_at_unix_ns':time.time_ns(),
        'caps':caps,'storage_roots':[str(p) for p in storage_roots],'power_held':held,'driver':binding(Path(__file__))})
    def living():
        result=[]
        for pid,birth in owned:
            try:
                p=psutil.Process(pid)
                if p.create_time()==birth and p.is_running():result.append(p)
            except psutil.Error:pass
        return result
    def cleanup_owned():
        for p in reversed(living()):
            try:p.kill();cleanup.append(p.pid)
            except psutil.Error:pass
    try:
        require(held,'Windows power hold required before bounded execution')
        with (folder/'stdout.txt').open('xb') as so,(folder/'stderr.txt').open('xb') as se:
            child=subprocess.Popen(args,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=so,stderr=se,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            process=psutil.Process(child.pid)
            write_json(folder/'child.json',{'pid':child.pid,'created':process.create_time()})
            last_storage=-60.;storage=0
            while child.poll() is None:
                try:members=[process]+process.children(recursive=True)
                except psutil.Error:members=living()
                rss=0
                for p in members:
                    try:
                        key=(p.pid,p.create_time());cpu=p.cpu_times();memory=p.memory_info().rss;rss+=memory
                        row=owned.setdefault(key,{'pid':key[0],'created':key[1],'cpu':0.,'peak_rss':0})
                        row['cpu']=max(row['cpu'],cpu.user+cpu.system);row['peak_rss']=max(row['peak_rss'],memory)
                    except psutil.Error:pass
                elapsed=time.perf_counter()-start
                if elapsed-last_storage>=15:
                    storage=storage_bytes(storage_roots);last_storage=elapsed
                sample={'seconds':elapsed,'sampled_tree_rss':rss,
                    'observed_cpu_lower_bound':sum(r['cpu'] for r in owned.values()),'output_bytes':storage}
                samples.append(sample)
                try:
                    write_json(folder/'progress.partial.json',sample);os.replace(folder/'progress.partial.json',folder/'progress.json')
                except PermissionError:pass
                violation=limit_violation(sample,caps)
                if violation:cleanup_owned();break
                try:child.wait(timeout=.5)
                except subprocess.TimeoutExpired:pass
            code=child.wait(timeout=15);end=time.perf_counter()+5
            while living() and time.perf_counter()<end:time.sleep(.1)
            survivors=[p.pid for p in living()]
            if survivors:cleanup_owned()
            so.flush();os.fsync(so.fileno());se.flush();os.fsync(se.fileno())
    except BaseException as exc:
        error=repr(exc);cleanup_owned()
        if child is not None:
            try:code=child.wait(timeout=15)
            except Exception:pass
        raise
    finally:
        released=bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)) if held else False
        write_json(folder/'power-released.json',{'released':released})
        write_json(folder/'resources.json',{'samples':samples,'processes':list(owned.values())})
        result={'exit_code':code,'timeout':violation=='wall','seconds':time.perf_counter()-start,
            'resource_violation':violation,'error':error,'surviving_descendants_before_cleanup':survivors,
            'owned_cleanup_pids':cleanup,'normal_completion':type(code) is int and code==0 and not violation
                and not error and not cleanup and not survivors and released}
        write_json(folder/'command.json',result)
    return result


def cli_args(command,proposal,sha,integration,approval,out):
    return [sys.executable,'-u',str(ROOT/'scripts/selfplay_diverse_learning.py'),command,
        '--proposal',str(Path(proposal).resolve()),'--sha256',sha,
        '--integration',integration['path'],'--integration-sha256',integration['sha256'],
        '--approval',approval['path'],'--approval-sha256',approval['sha256'],'--out',str(Path(out).resolve())]


def launch(proposal,sha,integration,approval,out):
    import shutil
    m=authority(proposal,sha,integration,approval,out);out=Path(out).resolve();c=m['design']
    require(not out.exists() and psutil.virtual_memory().available>=6*2**30
        and shutil.disk_usage(ROOT).free>=2*c['output_bytes'],'Fresh diverse resource checks required')
    claim(m)
    host=out.parent/(m['run_id']+'.host')
    result=run_owned(cli_args('_execute',proposal,sha,integration,approval,out),host,c,
        [out,out.parent/(out.name+'.audit')])
    require(result['normal_completion'],'Diverse host failed; preserve consumed claim and all evidence')
    from .three_team_pilot_audit import exact_manifest
    audited=out.parent/(out.name+'.audit/run-manifest.json');a=exact_manifest(audited)
    require(a['passed'] is True and a['proposal']==binding(Path(proposal))
        and all(a['verified_counts'][k]==m['budget'][k] for k in a['verified_counts']), 'Complete diverse audit floors required')
    return seal(host,{'schema':'diverse-reference-host-release-v1','pipeline_pass':True,
        'proposal':binding(Path(proposal)),'integration':integration,'approval':approval,
        'result':binding(out/'run-manifest.json'),'audit':binding(audited),
        'native_training_teams':3,'competitive_strength_claim':False})


def capture(proposal,sha,integration,approval,out):
    m=authority(proposal,sha,integration,approval,out);out=Path(out).resolve()
    # Canonical outer directory is itself exclusive. Copying a job directory,
    # changing --out or replaying the same human approval cannot launch again.
    outer=out.parent/(m['run_id']+'.outer')
    caps=dict(m['design'],wall_seconds=m['design']['wall_seconds']+120)
    result=run_owned(cli_args('_host',proposal,sha,integration,approval,out),outer,caps,
        [out,out.parent/(out.name+'.audit'),out.parent/(out.name+'.host')])
    require(result['normal_completion'],'Diverse outer failed/uncertain; never retry')
    return seal(outer,{'schema':'diverse-reference-outer-release-v1','pipeline_pass':True,
        'proposal':binding(Path(proposal)),'host':binding(out.parent/(out.name+'.host/run-manifest.json')),
        'actual_exit':result['exit_code'],'seconds':result['seconds']})
