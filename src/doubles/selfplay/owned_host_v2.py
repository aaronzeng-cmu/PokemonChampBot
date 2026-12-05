"""Fail-closed Windows ownership with kernel containment and lifetime accounting.

This is a new source basis. Frozen diverse_host and old receipts stay unchanged.
An explicit job handshake precedes work; any forced cleanup or unknown mandatory
inspection makes normal_completion false, even with workload exit0.
"""
from pathlib import Path
import ctypes, os, subprocess, sys, time
from .campaign_preparation import binding
from .diverse_host import storage_bytes
from .experiment_host import limit_violation
from .provenance import write_json
from .restricted_capability import ROOT
from .windows_job_v2 import WindowsJob
from .process_ownership_v2 import OwnedProcesses


def run_owned(args,folder,caps,storage_roots,*,grace_seconds=5.,sample_seconds=.25):
    folder=Path(folder).resolve()
    if not folder.is_relative_to(ROOT/'tmp'):raise ValueError('Owned capture must be workspace tmp')
    folder.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();tracker=OwnedProcesses();samples=[];code=None;error=None;violation=None
    job=None;child=None;cleanup=[];survivors=[];unknown=[];confirmed=False;job_final=None
    held=False;released=False;storage=0;last_storage=-60.
    def snapshot():
        nonlocal job_final,storage,last_storage
        pids=job.pids();sample=tracker.sample(pids);job_final=job.accounting()
        elapsed=time.perf_counter()-start
        if elapsed-last_storage>=15:
            storage=storage_bytes(storage_roots);last_storage=elapsed
        value={'seconds':time.perf_counter()-start,'sampled_tree_rss':sample['rss'],
            'observed_cpu_lower_bound':max(sample['cpu'],job_final['cpu_seconds']),
            'output_bytes':storage,'accounting_complete':sample['complete'],
            'live_owned':[{'pid':p,'created':b} for p,b in sample['live']],
            'unknown_owned':[{'pid':p,'created':b} for p,b in sample['unknown']],
            'job':job_final}
        samples.append(value);write_json(folder/'progress.json',value)
        return value,pids
    try:
        if os.name!='nt':raise RuntimeError('Windows host required')
        held=bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
        if not held:raise RuntimeError('Windows power hold failed')
        write_json(folder/'workload.json',args)
        write_json(folder/'invocation.json',{'schema':'owned-host-v2','args':args,'cwd':str(ROOT),
            'started_at_unix_ns':time.time_ns(),'caps':caps,'storage_roots':list(map(str,storage_roots)),
            'power_held':held,'driver':binding(Path(__file__)),
            'bootstrap':binding(ROOT/'scripts/owned_child_bootstrap_v2.py'),
            'ownership':'Non-breakaway Windows job;gate before workload spawn;union of all known births',
            'grace_seconds':grace_seconds,'sample_seconds':sample_seconds})
        job=WindowsJob()
        with (folder/'stdout.txt').open('xb') as so,(folder/'stderr.txt').open('xb') as se:
            child=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts/owned_child_bootstrap_v2.py'),str(folder)],
                cwd=ROOT,stdin=subprocess.PIPE,stdout=so,stderr=se,creationflags=subprocess.CREATE_NO_WINDOW)
            tracker.discover(child.pid,source='blocked-bootstrap-launch')
            job.assign(child)
            if tracker.required_errors:raise RuntimeError('Bootstrap identity unavailable')
            row=next(r for (pid,b),r in tracker.records.items() if pid==child.pid)
            write_json(folder/'child.json',{'pid':child.pid,'created':row['created'],'job_assigned_before_work':True})
            child.stdin.write(b'job-assigned\n');child.stdin.flush();child.stdin.close()
            while child.poll() is None:
                value,_=snapshot();violation=limit_violation(value,caps)
                if violation or not value['accounting_complete']:
                    if not value['accounting_complete']:error='Required process inspection failed;usage/shutdown unknown'
                    break
                try:child.wait(timeout=sample_seconds)
                except subprocess.TimeoutExpired:pass
            # Quiescence is a job membership AND birth inspection result, not root exit alone.
            deadline=time.perf_counter()+grace_seconds
            while not violation and error is None:
                value,pids=snapshot()
                violation=limit_violation(value,caps)
                if not value['accounting_complete']:
                    error='Required process inspection failed;usage/shutdown unknown';break
                if child.poll() is not None and not pids and not value['live_owned']:
                    confirmed=True;break
                if time.perf_counter()>=deadline:break
                time.sleep(sample_seconds)
            value,pids=snapshot()
            survivors=value['live_owned'];unknown=value['unknown_owned']
            if pids or survivors or unknown or error or violation:
                cleanup=[{'pid':p,'created':b} for p,b in tracker.records if p in pids]
                write_json(folder/'termination-request.json',{'at':time.time(),'job_pids':pids,
                    'known_births':cleanup,'unknown':unknown,'forced':True})
                job.terminate();deadline=time.perf_counter()+5
                while time.perf_counter()<deadline:
                    _,pids=snapshot()
                    if not pids:
                        confirmed=True;break
                    time.sleep(sample_seconds)
                write_json(folder/'termination-confirmation.json',{'job_empty':not pids,
                    'confirmed_at':time.time() if not pids else None,'remaining_job_pids':pids})
            code=child.wait(timeout=10)
            so.flush();os.fsync(so.fileno());se.flush();os.fsync(se.fileno())
    except BaseException as exc:
        error=repr(exc)
        if job is not None:
            try:
                pids=job.pids()
                if pids:
                    if not cleanup:cleanup=[{'pid':p,'created':None} for p in pids]
                    job.terminate()
                deadline=time.perf_counter()+5
                while job.pids() and time.perf_counter()<deadline:time.sleep(.1)
                confirmed=not job.pids()
            except BaseException as cleanup_exc:
                tracker.error(None,'job-exception-cleanup',cleanup_exc)
        if child is not None:
            try:
                # Assignment may fail before the handshake. Only this held Popen is terminated.
                if child.poll() is None:
                    child.kill();cleanup.append({'pid':child.pid,'created':None})
                code=child.wait(timeout=10)
            except BaseException as wait_exc:tracker.error(child.pid,'bootstrap-wait',wait_exc)
    finally:
        if job is not None:
            try:job.close()
            except BaseException as exc:error=error or repr(exc)
        if held:released=bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000000))
        write_json(folder/'power-released.json',{'released':released})
        write_json(folder/'resources.json',{'schema':'owned-lifetime-resources-v2','samples':samples,
            'processes':list(tracker.records.values()),'inspection_errors':tracker.errors,
            'short_lived_observations':tracker.observations,'final_job_accounting':job_final})
        forced=(folder/'termination-request.json').exists() or bool(cleanup)
        normal=type(code) is int and code==0 and not violation and not error and not forced and not survivors and not unknown and not tracker.required_errors and confirmed and released
        result={'schema':'owned-host-command-v2','exit_code':code,'seconds':time.perf_counter()-start,
            'timeout':violation=='wall','resource_violation':violation,'error':error,
            'normal_completion':normal,'clean_shutdown_pass':normal,'power_released':released,
            'surviving_descendants_before_cleanup':[r['pid'] for r in survivors],
            'owned_cleanup_pids':[r['pid'] for r in cleanup],'forced_cleanup':forced,
            'unknown_processes':unknown,'required_inspection_errors':tracker.required_errors,
            'post_cleanup_job_empty_confirmed':confirmed,'job_accounting':job_final}
        write_json(folder/'command.json',result)
    return result
