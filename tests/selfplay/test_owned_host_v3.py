from pathlib import Path
from types import SimpleNamespace
import json, os, sys
import psutil
import pytest
from src.doubles.selfplay.process_ownership_v2 import OwnedProcesses
from src.doubles.selfplay.owned_host_v3 import run_owned
from src.doubles.selfplay.restricted_capability import ROOT


class FakeProcess:
    def __init__(self,pid,birth=1):
        self.pid=pid;self.birth=birth;self.alive=True;self.denied=False;self.rss=10;self.cpu=1
    def create_time(self):
        if self.denied:raise psutil.AccessDenied(self.pid)
        if not self.alive:raise psutil.NoSuchProcess(self.pid)
        return self.birth
    def is_running(self):return self.alive
    def status(self):return psutil.STATUS_RUNNING
    def cpu_times(self):return SimpleNamespace(user=self.cpu,system=0)
    def memory_info(self):return SimpleNamespace(rss=self.rss)
    def name(self):return 'test-child'
    def exe(self):return 'fake.exe'
    def cmdline(self):return ['fake.exe','fixture']
    def ppid(self):return 0


def test_unknown_status_cannot_pass():
    p=FakeProcess(1);r=OwnedProcesses(lambda pid:p);r.discover(1,source='fixture')
    p.denied=True
    sample=r.sample()
    assert sample['unknown']==[(1,1)] and not sample['complete'] and r.required_errors


def test_known_orphan_stays_in_rss_cpu_accounting():
    p=FakeProcess(1);r=OwnedProcesses(lambda pid:p);assert r.sample([1])['rss']==10
    p.rss=1000;p.cpu=50
    sample=r.sample([])  # no longer appears in a newly enumerated tree
    assert sample['rss']==1000 and sample['cpu']==50 and sample['live']==[(1,1)]


def test_birth_replacement_is_not_owned_or_killed():
    p=FakeProcess(1);r=OwnedProcesses(lambda pid:p);r.sample([1]);p.birth=2
    sample=r.sample([])
    assert sample['live']==[] and sample['unknown']==[] and sample['rss']==0
    assert r.records[(1,1)]['status']=='birth-replaced'


def test_confirmed_exit_is_distinct_from_unknown():
    p=FakeProcess(1);r=OwnedProcesses(lambda pid:p);r.sample([1]);p.alive=False
    assert r.sample()['complete'] and r.records[(1,1)]['status']=='exit-confirmed'


def test_counter_access_denied_is_not_zero_usage_success():
    p=FakeProcess(1);r=OwnedProcesses(lambda pid:p);r.sample([1])
    def denied():raise psutil.AccessDenied(1)
    p.cpu_times=denied
    assert not r.sample()['complete']


def test_metadata_and_parent_identity_retained():
    p=FakeProcess(1);r=OwnedProcesses(lambda pid:p);r.sample([1]);row=r.records[(1,1)]
    assert row['metadata']['cmdline']==['fake.exe','fixture']
    assert row['metadata']['ppid']==0 and row['first_observed']<=row['last_observed']


def capture(case,code,*,rss=2**30,grace=.7):
    folder=case/'capture'
    return run_owned([sys.executable,'-u','-c',code],folder,
        {'wall_seconds':30,'cpu_seconds':30,'rss_bytes':rss,'output_bytes':2**28},[case],
        grace_seconds=grace,sample_seconds=.05)


@pytest.fixture
def case(tmp_path):
    # Tests deliberately require a workspace-local --basetemp.
    assert tmp_path.is_relative_to(ROOT/'tmp')
    return tmp_path


@pytest.mark.skipif(os.name!='nt',reason='Real Windows job tests')
@pytest.mark.parametrize('code',[
    'print("ordinary")',
    'import subprocess,sys; p=subprocess.Popen([sys.executable,"-c","import time;time.sleep(.2)"]);p.wait()',
    # delayed helper exits cooperatively within the declared grace period
    'import subprocess,sys;subprocess.Popen([sys.executable,"-c","import time;time.sleep(.25)"])',
])
def test_real_clean_and_delayed_helper(case,code):
    result=capture(case,code)
    assert result['normal_completion'] and result['post_cleanup_job_empty_confirmed']
    assert not result['owned_cleanup_pids'] and result['power_released']
    resource=json.loads((case/'capture/resources.json').read_text())
    assert resource['processes'] and resource['final_job_accounting']['active_processes']==0
    assert all('exe' in p['metadata'] for p in resource['processes'])


@pytest.mark.skipif(os.name!='nt',reason='Real Windows job tests')
def test_real_orphan_is_detected_terminated_and_confirmed(case):
    result=capture(case,'import subprocess,sys;subprocess.Popen([sys.executable,"-c","import time;time.sleep(20)"])')
    assert not result['normal_completion'] and result['forced_cleanup']
    assert result['surviving_descendants_before_cleanup'] and result['owned_cleanup_pids']
    assert result['post_cleanup_job_empty_confirmed'] and result['power_released']


@pytest.mark.skipif(os.name!='nt',reason='Real Windows job tests')
def test_real_orphan_growth_enforces_rss(case):
    payload='import time;time.sleep(.3);x=bytearray(80*1024*1024);time.sleep(20)'
    code=f'import subprocess,sys,time;subprocess.Popen([sys.executable,"-c",{payload!r}]);time.sleep(2)'
    result=capture(case,code,rss=64*2**20)
    assert result['resource_violation']=='rss' and not result['normal_completion']
    assert result['post_cleanup_job_empty_confirmed']


@pytest.mark.skipif(os.name!='nt',reason='Real Windows job tests')
def test_real_worker_failure_is_not_success(case):
    result=capture(case,'raise SystemExit(7)')
    assert result['exit_code']==7 and not result['normal_completion']
    assert result['post_cleanup_job_empty_confirmed'] and not result['forced_cleanup']


@pytest.mark.skipif(os.name!='nt',reason='Real Windows job tests')
def test_real_capture_reservation_cannot_repeat(case):
    assert capture(case,'pass')['normal_completion']
    with pytest.raises(FileExistsError):capture(case,'pass')


@pytest.mark.skipif(os.name!='nt',reason='Real Windows job tests')
def test_real_inspection_failure_cannot_certify_clean(case,monkeypatch):
    from src.doubles.selfplay import owned_host_v3 as host
    original=host.OwnedProcesses
    class DeniedRegistry(original):
        def inspect(self,key,*,counters=True):
            self.error(key[0],'injected-status',psutil.AccessDenied(key[0]))
            return 'unknown',0
    monkeypatch.setattr(host,'OwnedProcesses',DeniedRegistry)
    result=capture(case,'import time;time.sleep(10)')
    assert not result['normal_completion'] and result['required_inspection_errors']
    assert result['post_cleanup_job_empty_confirmed'] and result['power_released']


@pytest.mark.skipif(os.name!='nt',reason='Real Windows job tests')
def test_assignment_failure_never_launches_workload_or_leaks_bootstrap(case,monkeypatch):
    from src.doubles.selfplay import owned_host_v3 as host
    def denied(self,process):raise OSError('injected job assignment failure')
    monkeypatch.setattr(host.WindowsJob,'assign',denied)
    sentinel=case/'unexpected-workload.txt'
    result=capture(case,f'from pathlib import Path;Path({str(sentinel)!r}).write_text("bad")')
    assert not sentinel.exists() and not result['normal_completion']
    assert result['owned_cleanup_pids'] and result['power_released']


@pytest.mark.skipif(os.name!='nt',reason='Real suspended Windows startup')
def test_delayed_assignment_precedes_all_interpreter_children(case,monkeypatch):
    import time
    from src.doubles.selfplay.windows_job_v3 import WindowsJob
    original=WindowsJob.assign
    def delayed(self,process):
        time.sleep(.3)
        # Even an interpreter executable shim must remain unable to create helpers.
        assert psutil.Process(process.pid).children(recursive=True)==[]
        original(self,process)
    monkeypatch.setattr(WindowsJob,'assign',delayed)
    result=capture(case,'print("assigned before interpreter startup")')
    assert result['normal_completion']
    child=json.loads((case/'capture/child.json').read_text())
    assert child['os_suspended_before_job'] is True
