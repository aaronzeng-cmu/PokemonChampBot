"""Real reparented-orphan resources,not just a live parent's descendant tree."""
import json,os,sys
import pytest
from src.doubles.selfplay.owned_host_v2 import run_owned
from src.doubles.selfplay.restricted_capability import ROOT

pytestmark=pytest.mark.skipif(os.name!='nt',reason='Actual Windows job lifecycle')


def run(tmp_path,code,*,cpu=30,rss=512*2**20,grace=3):
    assert tmp_path.is_relative_to(ROOT/'tmp')
    return run_owned([sys.executable,'-c',code],tmp_path/'capture',
        {'wall_seconds':15,'cpu_seconds':cpu,'rss_bytes':rss,'output_bytes':2**28},[tmp_path],
        grace_seconds=grace,sample_seconds=.05)


def test_reparented_orphan_growth_is_in_rss_limit(tmp_path):
    payload='import time;time.sleep(.4);x=bytearray(80*1024*1024);time.sleep(10)'
    # The actual worker exits before the child's growth; only job/lifetime ownership remains.
    code=f'import subprocess,sys;subprocess.Popen([sys.executable,"-c",{payload!r}])'
    r=run(tmp_path,code,rss=64*2**20)
    assert r['resource_violation']=='rss' and r['forced_cleanup'] and not r['normal_completion']
    assert r['post_cleanup_job_empty_confirmed']


def test_reparented_orphan_cpu_is_in_cpu_limit(tmp_path):
    payload='import time;time.sleep(.3);end=time.perf_counter()+4\nwhile time.perf_counter()<end:pass'
    code=f'import subprocess,sys;subprocess.Popen([sys.executable,"-c",{payload!r}])'
    r=run(tmp_path,code,cpu=.5)
    assert r['resource_violation']=='cpu' and r['forced_cleanup'] and not r['normal_completion']
    assert r['post_cleanup_job_empty_confirmed']


def test_kernel_cpu_retains_short_lived_child_time(tmp_path):
    payload='import time;end=time.process_time()+.2\nwhile time.process_time()<end:pass'
    code=f'import subprocess,sys;subprocess.run([sys.executable,"-c",{payload!r}],check=True)'
    r=run(tmp_path,code)
    assert r['normal_completion'] and r['job_accounting']['cpu_seconds']>=.2


def test_job_query_failure_cannot_pass_clean(tmp_path,monkeypatch):
    from src.doubles.selfplay.windows_job_v2 import WindowsJob
    original=WindowsJob.pids;calls=[0]
    def fail_once(self):
        calls[0]+=1
        if calls[0]==2:raise OSError('injected job-query inspection failure')
        return original(self)
    monkeypatch.setattr(WindowsJob,'pids',fail_once)
    r=run(tmp_path,'import time;time.sleep(8)')
    assert not r['normal_completion'] and r['error']
    assert r['post_cleanup_job_empty_confirmed'] and r['power_released']
