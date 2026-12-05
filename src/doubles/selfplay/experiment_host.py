"""One canonical owned process tree, hard wall/CPU/RSS/storage guards and receipts."""
from pathlib import Path
import ctypes
import os
import subprocess
import sys
import time

import psutil

from .campaign_preparation import binding, seal
from .experiment_design import authority, claim
from .provenance import write_json
from .restricted_capability import ROOT, require


def limit_violation(sample, c):
    for name, key, budget in [('wall','seconds','wall_seconds'), ('cpu','observed_cpu_lower_bound','cpu_seconds'),
        ('rss','sampled_tree_rss','rss_bytes'), ('storage','output_bytes','output_bytes')]:
        if sample[key] > c[budget]: return name
    return None


def launch(proposal, sha, review, review_sha, out):
    out = Path(out).resolve(); m = authority(proposal, sha, review, review_sha, out); c = m['design']
    require(not out.exists() and psutil.virtual_memory().available >= 6*2**30,
            'Fresh output and at least6GiB available RAM required')
    import shutil
    require(shutil.disk_usage(ROOT).free >= 2*c['output_bytes'], 'Two times output storage cap required free')
    claim(m); host = out.parent/(m['run_id']+'.host'); host.mkdir()
    begin = time.perf_counter(); owned = {}; cleanup = []; samples = []; violation = None
    held = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)) if os.name == 'nt' else False
    write_json(host/'power-hold.json', {'held': held})
    require(held, 'Windows host power hold failed')
    args = [sys.executable, '-u', str(ROOT/'scripts/selfplay_learning_experiment.py'), '_execute',
        '--proposal', str(Path(proposal).resolve()), '--sha256', sha, '--review', str(Path(review).resolve()),
        '--review-sha256', review_sha, '--out', str(out)]
    write_json(host/'invocation.json', {'args': args, 'driver': binding(Path(__file__)),
        'started_unix_ns': time.time_ns(), 'design': c, 'canonical_output': str(out)})
    code = None; error = None; survivors = []
    def live():
        result = []
        for pid, birth in owned:
            try:
                p = psutil.Process(pid)
                if p.create_time() == birth and p.is_running(): result.append(p)
            except psutil.Error: pass
        return result
    try:
        with (host/'stdout.txt').open('xb') as so, (host/'stderr.txt').open('xb') as se:
            child = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=so, stderr=se,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            process = psutil.Process(child.pid); write_json(host/'child.json', {'pid': child.pid, 'created': process.create_time()})
            storage = 0; last_storage = -60.
            while child.poll() is None:
                rss = 0
                try: members = [process]+process.children(recursive=True)
                except psutil.Error: members = live()
                for p in members:
                    try:
                        key = p.pid, p.create_time(); cpu = p.cpu_times(); memory = p.memory_info().rss; rss += memory
                        row = owned.setdefault(key, {'pid': key[0], 'created': key[1], 'cpu_seconds': 0., 'peak_rss': 0})
                        row['cpu_seconds'] = max(row['cpu_seconds'], cpu.user+cpu.system); row['peak_rss'] = max(row['peak_rss'], memory)
                    except psutil.Error: pass
                elapsed = time.perf_counter()-begin
                if elapsed-last_storage >= 60:
                    storage = sum(p.stat().st_size for folder in (out, out.parent/(out.name+'.audit')) if folder.exists()
                        for p in folder.rglob('*') if p.is_file())
                    last_storage = elapsed
                total_cpu = sum(r['cpu_seconds'] for r in owned.values())
                sample = {'seconds': elapsed, 'sampled_tree_rss': rss, 'observed_cpu_lower_bound': total_cpu, 'output_bytes': storage}
                samples.append(sample)
                try:
                    temporary = host/'progress.partial.json'; write_json(temporary, sample)
                    os.replace(temporary, host/'progress.json')
                except PermissionError:
                    # Readers on Windows can briefly deny rename. Progress is
                    # advisory; keep enforcing limits and retain final samples.
                    pass
                violation = limit_violation(sample, c)
                if violation: break
                time.sleep(.5)
            if child.poll() is None:
                for p in reversed(live()):
                    try: p.kill(); cleanup.append(p.pid)
                    except psutil.Error: pass
            code = child.wait(timeout=15)
            end_grace = time.perf_counter()+5
            while live() and time.perf_counter() < end_grace: time.sleep(.1)
            survivors = [p.pid for p in live()]
            for p in reversed(live()):
                try: p.kill(); cleanup.append(p.pid)
                except psutil.Error: pass
    except BaseException as exc:
        error = repr(exc)
        for p in reversed(live()):
            try: p.kill(); cleanup.append(p.pid)
            except psutil.Error: pass
        raise
    finally:
        released = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)) if held else False
        write_json(host/'resources.json', {'samples': samples, 'process_lifetimes': list(owned.values())})
        write_json(host/'power-released.json', {'released': released})
        write_json(host/'command.json', {'actual_exit': code, 'seconds': time.perf_counter()-begin, 'violation': violation,
            'error': error, 'survivors_before_cleanup': survivors, 'owned_cleanup_pids': cleanup,
            'normal_completion': type(code) is int and code == 0 and not violation and not cleanup and not error and released})
    require(type(code) is int and code == 0 and not violation and not survivors and not cleanup and released,
            'Experiment failed/interrupted; preserve canonical attempt and claim; never silently retry')
    from .three_team_pilot_audit import exact_manifest
    from .session_checkpoint import source_guard
    final_audit = out.parent/(out.name+'.audit/run-manifest.json')
    a = exact_manifest(final_audit)
    require(a['passed'] is True and a['proposal'] == binding(Path(proposal))
        and a['verified_counts']['games'] == m['budget']['primary_training_games']
        and a['verified_counts']['replays'] == m['budget']['recovery_replays']
        and a['verified_counts']['evaluation'] == m['budget']['evaluation_games']
        and a['verified_counts']['parity'] == m['budget']['parity_backend_executions'], 'Complete audited budget floors required')
    source_guard(m)
    return seal(host, {'schema': 'restricted-learning-experiment-final-release-v1', 'proposal': binding(Path(proposal)),
        'review': binding(Path(review)), 'result': binding(out/'run-manifest.json'), 'audit': binding(final_audit),
        'actual_exit': 0, 'power_released': released, 'pipeline_pass': True, 'training_teams_admitted': 3,
        'new_team_admissions': 0, 'strength': 'unmeasured'})


def capture(proposal, sha, review, review_sha, out):
    """Capture the actual outer host exit once; a missing exit stays uncertain."""
    from .three_team_pilot_audit import exact_manifest
    out = Path(out).resolve(); m = authority(proposal, sha, review, review_sha, out)
    outer = out.parent/(m['run_id']+'.outer'); outer.mkdir(parents=True)
    args = [sys.executable, '-u', str(ROOT/'scripts/selfplay_learning_experiment.py'), '_host',
        '--proposal', str(Path(proposal).resolve()), '--sha256', sha,
        '--review', str(Path(review).resolve()), '--review-sha256', review_sha, '--out', str(out)]
    write_json(outer/'invocation.json', {'args': args, 'proposal': binding(Path(proposal)), 'review': binding(Path(review)),
        'canonical_output': str(out), 'source_digest': m['source_digest'], 'started_unix_ns': time.time_ns()})
    begin = time.perf_counter(); code = None; timeout = False; cleanup = []; owned = {}; error = None
    child = None
    def remember(process):
        try:
            for p in [process]+process.children(recursive=True): owned[(p.pid,p.create_time())] = True
        except psutil.Error: pass
    def stop():
        for pid,birth in reversed(list(owned)):
            try:
                p = psutil.Process(pid)
                if p.create_time() == birth and p.is_running(): p.kill(); cleanup.append(pid)
            except psutil.Error: pass
    try:
        with (outer/'stdout.txt').open('xb') as so, (outer/'stderr.txt').open('xb') as se:
            child = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=so, stderr=se,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            process = psutil.Process(child.pid)
            write_json(outer/'child.json', {'pid': child.pid, 'created': process.create_time()})
            while child.poll() is None:
                remember(process)
                if time.perf_counter()-begin > m['design']['wall_seconds']+120:
                    timeout = True; stop(); break
                try: child.wait(timeout=.5)
                except subprocess.TimeoutExpired: pass
            code = child.wait(timeout=15)
            so.flush(); os.fsync(so.fileno()); se.flush(); os.fsync(se.fileno())
    except BaseException as exc:
        error = repr(exc); stop()
        if child is not None:
            try: code = child.wait(timeout=15)
            except subprocess.TimeoutExpired: pass
        raise
    finally:
        write_json(outer/'command.json', {'actual_exit': code, 'timeout': timeout, 'error': error,
            'seconds': time.perf_counter()-begin, 'owned_cleanup_pids': cleanup})
    require(type(code) is int and code == 0 and not timeout and not cleanup and error is None,
            'Outer host failed; preserve attempt and never retry silently')
    release = out.parent/(m['run_id']+'.host/run-manifest.json')
    require(exact_manifest(release)['pipeline_pass'] is True, 'Complete host release required')
    return seal(outer, {'schema': 'learning-experiment-outer-release-v1', 'actual_host_exit': 0,
        'release': binding(release), 'proposal': binding(Path(proposal)), 'pipeline_pass': True,
        'training_teams_admitted': 3, 'new_team_admissions': 0, 'strength': 'unmeasured'})


def host_entry(proposal, sha, review, review_sha, out):
    m = authority(proposal, sha, review, review_sha, out)
    outer = Path(out).parent/(m['run_id']+'.outer')
    child = __import__('json').loads((outer/'child.json').read_text())
    invocation = __import__('json').loads((outer/'invocation.json').read_text())
    require(child['pid'] == os.getpid() and child['created'] == psutil.Process().create_time()
        and invocation['proposal'] == binding(Path(proposal)) and invocation['review'] == binding(Path(review))
        and invocation['canonical_output'] == str(Path(out).resolve()) and invocation['source_digest'] == m['source_digest'],
        'Host must belong to original canonical outer capture')
    return launch(proposal, sha, review, review_sha, out)
