"""Fail-closed long-run authority, durable failure paths and final-exit gates."""
from pathlib import Path
from contextlib import nullcontext
import copy
import json
import os
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from src.doubles.selfplay import long_campaign as L
from src.doubles.selfplay.campaign_preparation import binding, seal
from src.doubles.selfplay.campaign_execution import write_once
from src.doubles.selfplay.provenance import digest, write_json


@pytest.fixture
def permits(tmp_path, monkeypatch):
    """Synthetic reviewer inputs, usable only under this mocked proposal reader."""
    monkeypatch.setattr(L, 'ROOT', tmp_path)
    (tmp_path/'tmp').mkdir()
    monkeypatch.setattr(L, 'runtime', lambda: {'python': {'path': sys.executable}})
    monkeypatch.setattr(L.time, 'time_ns', lambda: 200)
    proposal = tmp_path/'proposal.json'; write_json(proposal, {'fixture': True})
    f = {'source_digest': 'test-only', 'build': {'test': 'build', 'path': 'synthetic-test-build'}, 'requirements': {'test': 'gates'},
         'source_obligations': {'obligations': {'rare_protect_transfer': {}, 'flinch_lifetime': {}}},
         'measured': {'test': 'benchmark'}, 'lanes': 4}
    monkeypatch.setattr(L, 'read_proposal', lambda p: (f, {}))
    identity = L.run_identity('a'*32)
    resource = tmp_path/'resources.json'
    write_json(resource, {'proposal': binding(proposal), 'run_identity': identity, 'checked_at_unix_ns': 100,
        **{k: L.RESOURCE_FLOORS[k] for k in ('available_memory_bytes', 'free_disk_bytes', 'logical_cpus')},
        'cpu_percent': 10., 'active_selfplay_processes': [], 'process_inspection_complete': True})
    warning = tmp_path/'warning.json'
    write_json(warning, {'proposal': binding(proposal), 'run_identity': identity, 'start_not_before_unix_ns': 150,
        'expected_finish_window': 'Synthetic test only; never an actual announcement'})
    review = {'schema': L.REVIEW, 'accepted': True, 'proposal': binding(proposal),
        'source_digest': f['source_digest'], 'build': f['build'], 'requirements': f['requirements'],
        'source_obligations_sha256': digest(f['source_obligations']), 'reviewed_measured_basis': f['measured'],
        'contract_source_transfer_accepted': True, 'rare_transfer_accepted': True,
        'all_source_obligations_accepted': list(f['source_obligations']['obligations']),
        'reviewed_for_frozen_plan': True, 'run_identity_policy': L.RUN_POLICY, **L.DENIALS}
    def emit(r=None, a=None):
        # Re-sealing a mutation in a new test folder models a valid envelope
        # with invalid scope, rather than only testing a broken JSON digest.
        rd = tmp_path/'review'; rd.mkdir(exist_ok=True)
        rp = seal(rd, r if r is not None else review)
        launch = {'schema': L.LAUNCH, 'accepted': True, 'proposal': binding(proposal),
            'source_acceptance': binding(rp), 'source_digest': f['source_digest'], 'build': f['build'],
            'runtime': L.runtime(), 'games': 8192, 'lanes': 4, 'shards': 1024, 'shard_size': 8,
            'maximum_attempts_per_shard': 1, 'long_campaign_allowed': True,
            'resource_refresh_pass': True, 'window_announced': True, 'run_identity': identity, **L.DENIALS,
            'resource_record': binding(resource), 'announced_window_record': binding(warning),
            'resource_checked_at_unix_ns': 100, 'launch_not_before_unix_ns': 150, 'launch_not_after_unix_ns': 300}
        if a is not None: launch.update(a)
        ad = tmp_path/'launch'; ad.mkdir(exist_ok=True); ap = seal(ad, launch)
        return proposal, rp, binding(rp)['sha256'], ap, binding(ap)['sha256']
    return emit, review, resource


def test_exact_separate_pinned_reviews_enable_only_job_creation(permits, tmp_path):
    emit, _, _ = permits; args = emit()
    job = L.create(Path(L.run_identity('a'*32)['job_path']).parent, *args)
    m = L.read(job)
    assert m['retry_allowed'] is m['admission'] is False
    assert not (job.parent/'host-started.json').exists()
    assert L.read_job(job)[0] == m


@pytest.mark.parametrize('key,value', [
    ('schema', 'independent-representative-eight-game-benchmark-scopes-acceptance-v2'),
    ('accepted', 1), ('proposal', {}), ('source_digest', 'other'), ('build', {}), ('requirements', {}),
    ('source_obligations_sha256', 'other'), ('reviewed_measured_basis', {}),
    ('contract_source_transfer_accepted', False), ('rare_transfer_accepted', False),
    ('all_source_obligations_accepted', []), ('reviewed_for_frozen_plan', False),
    ('run_identity_policy', {}),
    ('admission', True), ('third_team_admitted', True), ('learner_scaling_allowed', True)])
def test_source_review_scope_mutations_reject_before_output(permits, tmp_path, key, value):
    emit, review, _ = permits
    args = emit({**review, key: value}); out = tmp_path/'tmp/denied'
    with pytest.raises(ValueError): L.create(out, *args)
    assert not out.exists()


@pytest.mark.parametrize('key,value', [
    ('schema', L.REVIEW), ('accepted', 1), ('proposal', {}), ('source_acceptance', {}), ('source_digest', 'other'),
    ('build', {}), ('runtime', {}), ('games', 8191), ('games', 8192.), ('lanes', 2), ('shards', 1023),
    ('shard_size', 4), ('maximum_attempts_per_shard', 2), ('long_campaign_allowed', False),
    ('resource_refresh_pass', False), ('window_announced', False), ('admission', True),
    ('resource_checked_at_unix_ns', True), ('launch_not_before_unix_ns', 301),
    ('launch_not_after_unix_ns', 3601*10**9)])
def test_launch_scope_mutations_reject_before_output(permits, tmp_path, key, value):
    emit, _, _ = permits; args = emit(a={key: value}); out = tmp_path/'tmp/denied'
    with pytest.raises(ValueError): L.create(out, *args)
    assert not out.exists()


@pytest.mark.parametrize('key,value', [('available_memory_bytes', 0), ('available_memory_bytes', True),
    ('free_disk_bytes', 1), ('logical_cpus', 2), ('cpu_percent', float('inf')),
    ('cpu_percent', -1), ('active_selfplay_processes', [{'pid': 123}]),
    ('process_inspection_complete', False), ('checked_at_unix_ns', 99)])
def test_resource_data_not_just_review_booleans(permits, key, value):
    emit, _, resource = permits
    data = L.read(resource); data[key] = value
    # JSON itself rejects infinity in the provenance serializer; a large finite
    # CPU reading exercises the authority predicate instead.
    if value == float('inf'): data[key] = 101
    write_json(resource, data); args = emit()
    with pytest.raises(ValueError): L.authority(*args, launch_time=True)


@pytest.mark.parametrize('when', [149, 301])
def test_expired_or_future_launch_rejected_but_archival_read_remains_possible(permits, monkeypatch, when):
    emit, _, _ = permits; args = emit()
    monkeypatch.setattr(L.time, 'time_ns', lambda: when)
    with pytest.raises(ValueError, match='window'): L.authority(*args, launch_time=True)
    assert L.authority(*args)[0]['lanes'] == 4


def test_pins_and_artifact_content_must_match(permits):
    emit, _, _ = permits; args = list(emit())
    args[2] = '0'*64
    with pytest.raises(ValueError, match='pinned'): L.authority(*args)


@pytest.mark.parametrize('key,value', [('runtime', {}), ('lanes', 2), ('lanes', 4.), ('retry_allowed', True),
    ('admission', True), ('automatic_assessment', False), ('schema', 'three-team-coverage-diagnostic-job-v1'),
    ('source_acceptance', {}), ('freeze', {})])
def test_resealed_job_scope_drift_is_rejected(permits, tmp_path, key, value):
    emit, _, _ = permits
    job = L.create(Path(L.run_identity('a'*32)['job_path']).parent, *emit())
    m = L.read(job); m[key] = value
    m['manifest_sha256'] = digest({k: v for k, v in m.items() if k != 'manifest_sha256'})
    write_json(job, m)
    with pytest.raises((ValueError, KeyError)): L.read_job(job)


def test_no_approval_and_no_output(permits, tmp_path):
    emit, _, _ = permits; args = list(emit()); args[1:3] = [None, None]
    with pytest.raises(ValueError, match='pinned'): L.create(tmp_path/'tmp/denied', *args)
    assert not (tmp_path/'tmp/denied').exists()


def approved_job():
    return Path(L.run_identity('a'*32)['job_path'])


def test_review_reproduction_one_receipt_cannot_create_two_jobs_or_capture_copies(permits, tmp_path, monkeypatch):
    emit, _, _ = permits; args = emit()
    job = L.create(approved_job().parent, *args)
    copied = tmp_path/'tmp/copied-job'
    shutil.copytree(job.parent, copied)
    attempts = []
    monkeypatch.setattr(L.subprocess, 'Popen', lambda argv, **kwargs:
        (attempts.append(argv) or SimpleNamespace(pid=1234, wait=lambda: 0)))
    with pytest.raises(ValueError, match='canonical job'): L.create(tmp_path/'tmp/job-b', *args)
    with pytest.raises(ValueError, match='Copied or relocated'): L.read_job(copied/'job.json')
    with pytest.raises(ValueError): L.capture(copied/'job.json', tmp_path/'tmp/second-outer')
    assert attempts == []
    assert L.capture(job, Path(L.read(job)['run_identity']['capture_path'])) is True
    assert len(attempts) == 1
    with pytest.raises(ValueError): L.capture(job, tmp_path/'tmp/third-outer')
    with pytest.raises(ValueError): L.create(tmp_path/'tmp/job-c', *args)
    assert len(attempts) == 1
    assert not any((tmp_path/'tmp'/n).exists() for n in ('job-b', 'job-c', 'second-outer', 'third-outer'))


@pytest.mark.parametrize('kind', ['run-id', 'job-path', 'capture-path', 'creation-claim'])
def test_resealed_copy_cannot_redirect_approval(permits, tmp_path, kind):
    emit, _, _ = permits
    job = L.create(approved_job().parent, *emit())
    copied = tmp_path/'tmp/copied-job'; shutil.copytree(job.parent, copied)
    m = L.read(copied/'job.json')
    if kind == 'run-id': m['run_identity'] = L.run_identity('b'*32)
    if kind == 'job-path': m['run_identity']['job_path'] = str(copied/'job.json')
    if kind == 'capture-path': m['run_identity']['capture_path'] = str(tmp_path/'tmp/other-outer')
    if kind == 'creation-claim': m['creation_claim'] = {}
    m['manifest_sha256'] = digest({k: v for k, v in m.items() if k != 'manifest_sha256'})
    write_json(copied/'job.json', m)
    with pytest.raises(ValueError): L.read_job(copied/'job.json')


@pytest.mark.parametrize('run_id', [None, True, '', 'a'*31, 'a'*33, 'A'*32, '../'+'a'*29, 'g'*32])
def test_unclassified_run_identity_rejected(permits, run_id):
    emit, _, _ = permits
    args = emit(a={'run_identity': {'run_id': run_id}})
    with pytest.raises(ValueError): L.authority(*args)


@pytest.mark.parametrize('kind', ['missing', 'other-job', 'other-capture', 'extra-key', 'old-launch-schema', 'old-source-schema'])
def test_identity_scope_and_old_approvals_fail_closed(permits, kind):
    emit, r, _ = permits
    identity = L.run_identity('a'*32)
    if kind == 'missing': args = emit(a={'run_identity': {}})
    elif kind == 'old-launch-schema': args = emit(a={'schema': 'independent-exact-three-team-long-launch-acceptance-v1'})
    elif kind == 'old-source-schema': args = emit(r={**r, 'schema': 'independent-exact-three-team-long-source-acceptance-v1'})
    else:
        if kind == 'other-job': identity['job_path'] += '-copy'
        if kind == 'other-capture': identity['capture_path'] += '-copy'
        if kind == 'extra-key': identity['other_root'] = 'ignored'
        args = emit(a={'run_identity': identity})
    with pytest.raises(ValueError): L.authority(*args)


def test_readiness_closes_after_approval_consumed(permits):
    emit, _, _ = permits; args = emit()
    _, _, _, approval = L.authority(*args)
    L.creation_preflight(approval, args[-1])
    L.create(approved_job().parent, *args)
    with pytest.raises(ValueError, match='already claimed'): L.creation_preflight(approval, args[-1])


def test_real_cli_readiness_rejects_consumed_launch(permits, monkeypatch, capsys):
    from scripts.run_selfplay_long_campaign import main
    emit, _, _ = permits; args = emit()
    argv = ['run_selfplay_long_campaign.py', 'check', '--proposal', str(args[0]), '--review', str(args[1]),
            '--review-sha256', args[2], '--launch', str(args[3]), '--launch-sha256', args[4]]
    monkeypatch.setattr(sys, 'argv', argv)
    assert main() == 0
    assert json.loads(capsys.readouterr().out)['run_identity'] == L.run_identity('a'*32)
    L.create(approved_job().parent, *args)
    with pytest.raises(ValueError, match='already claimed'): main()
    assert capsys.readouterr().out == ''


def test_concurrent_creation_consumes_approval_once(permits, monkeypatch):
    emit, _, _ = permits; args = emit()
    original = L.authority; barrier = threading.Barrier(2)
    def authority(*args, **kwargs):
        result = original(*args, **kwargs); barrier.wait(timeout=10); return result
    monkeypatch.setattr(L, 'authority', authority)
    def create():
        try: return L.create(approved_job().parent, *args)
        except (ValueError, FileExistsError): return None
    with ThreadPoolExecutor(max_workers=2) as pool: results = list(pool.map(lambda _: create(), range(2)))
    assert sum(p is not None for p in results) == 1
    assert (L.claim_folder(args[-1])/'created.json').exists()


def test_concurrent_capture_uses_one_shared_atomic_slot(permits, monkeypatch):
    emit, _, _ = permits
    job = L.create(approved_job().parent, *emit()); out = Path(L.read(job)['run_identity']['capture_path'])
    original = L.read_job; barrier = threading.Barrier(2); attempts = []
    def read_job(*args, **kwargs):
        result = original(*args, **kwargs); barrier.wait(timeout=10); return result
    monkeypatch.setattr(L, 'read_job', read_job)
    monkeypatch.setattr(L.subprocess, 'Popen', lambda argv, **kwargs:
        (attempts.append(argv) or SimpleNamespace(pid=1234, wait=lambda: 0)))
    def capture():
        try: return L.capture(job, out)
        except (ValueError, FileExistsError): return False
    with ThreadPoolExecutor(max_workers=2) as pool: results = list(pool.map(lambda _: capture(), range(2)))
    assert results.count(True) == len(attempts) == 1


def test_two_real_python_processes_authorize_one_mock_host_spawn(permits, tmp_path):
    emit, _, _ = permits; args = emit()
    job = L.create(approved_job().parent, *args)
    config = tmp_path/'process-fixture.json'
    write_json(config, {'root': str(tmp_path), 'job': str(job), 'proposal': L.read_proposal(args[0])[0]})
    code = r'''
from pathlib import Path
from types import SimpleNamespace
import os,sys,time,json
from src.doubles.selfplay import long_campaign as L
from src.doubles.selfplay.provenance import write_json
c=json.loads(Path(sys.argv[1]).read_text());root=Path(c['root']);job=Path(c['job'])
L.ROOT=root;L.runtime=lambda:{'python':{'path':sys.executable}}
L.read_proposal=lambda path:(c['proposal'],{});L.time.time_ns=lambda:200
original=L.read_job
def ready(*a,**k):
    result=original(*a,**k)
    write_json(root/('ready-'+str(os.getpid())+'.json'),{'ready':True})
    deadline=time.monotonic()+10
    while len(list(root.glob('ready-*.json')))<2:
        if time.monotonic()>deadline:raise RuntimeError('fixture rendezvous timed out')
        time.sleep(.01)
    return result
def mock_spawn(argv,**kwargs):
    write_json(root/('host-attempt-'+str(os.getpid())+'.json'),{'argv':argv,'new_battles':0})
    return SimpleNamespace(pid=1234,wait=lambda:0)
L.read_job=ready;L.subprocess.Popen=mock_spawn
try:accepted=L.capture(job,Path(L.read(job)['run_identity']['capture_path']))
except (ValueError,FileExistsError):accepted=False
write_json(root/('result-'+str(os.getpid())+'.json'),{'accepted':accepted})
'''
    processes = [subprocess.Popen([sys.executable, '-c', code, str(config)], cwd=Path(__file__).resolve().parents[2],
                  stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(2)]
    for process in processes:
        stdout, stderr = process.communicate(timeout=20)
        assert process.returncode == 0, (stdout.decode(errors='replace'), stderr.decode(errors='replace'))
    results = [L.read(p) for p in tmp_path.glob('result-*.json')]
    assert len(results) == 2 and sum(r['accepted'] is True for r in results) == 1
    assert len(list(tmp_path.glob('host-attempt-*.json'))) == 1


@pytest.mark.parametrize('stage', ['claim-record', 'run-directory'])
def test_interrupted_creation_claim_never_resets(permits, monkeypatch, stage):
    emit, _, _ = permits; args = emit()
    original_write = L.write_once; original_mkdir = Path.mkdir
    def write(path, value):
        if path.name == 'created.json' and stage == 'claim-record': raise OSError('interrupted claim write')
        return original_write(path, value)
    def mkdir(path, *args, **kwargs):
        if path == approved_job().parent.parent and stage == 'run-directory': raise OSError('interrupted directory creation')
        return original_mkdir(path, *args, **kwargs)
    monkeypatch.setattr(L, 'write_once', write); monkeypatch.setattr(Path, 'mkdir', mkdir)
    with pytest.raises(OSError): L.create(approved_job().parent, *args)
    assert L.claim_folder(args[-1]).exists() and not approved_job().exists()
    with pytest.raises(ValueError, match='already claimed'): L.create(approved_job().parent, *args)


def test_interrupted_global_capture_before_local_marker_blocks_any_retry(permits, monkeypatch, tmp_path):
    emit, _, _ = permits
    job = L.create(approved_job().parent, *emit()); m = L.read(job)
    original = L.write_once; attempts = []
    def write(path, value):
        if path == job.parent/'capture-started.json': raise OSError('interrupted before local marker')
        return original(path, value)
    monkeypatch.setattr(L, 'write_once', write)
    monkeypatch.setattr(L.subprocess, 'Popen', lambda *a, **k: attempts.append(a))
    with pytest.raises(OSError): L.capture(job, Path(m['run_identity']['capture_path']))
    assert (L.claim_folder(m['launch_acceptance']['sha256'])/'capture-started.json').exists()
    assert not (job.parent/'capture-started.json').exists()
    with pytest.raises(ValueError, match='preserve uncertainty'): L.read_job(job)
    with pytest.raises(ValueError): L.capture(job, tmp_path/'tmp/retry-outer')
    assert attempts == [] and not (tmp_path/'tmp/retry-outer').exists()


def test_restoring_unstarted_directory_cannot_erase_shared_capture(permits, monkeypatch, tmp_path):
    emit, _, _ = permits
    job = L.create(approved_job().parent, *emit()); m = L.read(job)
    snapshot = tmp_path/'tmp/snapshot'; shutil.copytree(job.parent, snapshot)
    monkeypatch.setattr(L.subprocess, 'Popen', lambda *a, **k: SimpleNamespace(pid=1234, wait=lambda: 0))
    L.capture(job, Path(m['run_identity']['capture_path']))
    preserved = job.parent.with_name('preserved-attempt')
    assert job.parent.resolve().is_relative_to(tmp_path.resolve()) and preserved.resolve().is_relative_to(tmp_path.resolve())
    job.parent.rename(preserved)
    shutil.copytree(snapshot, job.parent)
    with pytest.raises(ValueError, match='preserve uncertainty'): L.read_job(job)


def test_archival_job_read_after_window_expiry_retains_same_claim(permits, monkeypatch):
    emit, _, _ = permits
    job = L.create(approved_job().parent, *emit()); m = L.read(job)
    monkeypatch.setattr(L.subprocess, 'Popen', lambda *a, **k: SimpleNamespace(pid=1234, wait=lambda: 0))
    L.capture(job, Path(m['run_identity']['capture_path']))
    claim = L.capture_claim(job, m, required=True)
    monkeypatch.setattr(L.time, 'time_ns', lambda: 301)
    assert L.read_job(job)[0] == m
    assert L.capture_claim(job, m, required=True) == claim
    with pytest.raises(ValueError, match='window'): L.read_job(job, launch_time=True)


def mock_job(tmp_path, monkeypatch):
    job = tmp_path/'job.json'; write_once(job, {})
    f = {'lanes': 4, 'build': {}, 'shards': [{'index': i, 'schedule': str(i)} for i in range(8)]}
    m = {'lanes': 4, 'runtime': {'python': {'path': sys.executable}},
         'run_identity': {'run_id': 'test-only', 'job_path': str(job),
                          'capture_path': str(tmp_path.parent/(tmp_path.name+'-outer'))},
         'creation_claim': {'test': 'creation'}}
    monkeypatch.setattr(L, 'capture_claim', lambda *a, **k: {'test': 'capture'})
    monkeypatch.setattr(L, 'read_job', lambda *a, **k: (m, f, {'engine': {'manifest_path': ''}, 'engine_root': ''}))
    monkeypatch.setattr(L, 'source_guard', lambda f: None)
    monkeypatch.setattr(L, 'verify_engine_manifest', lambda *a: None)
    monkeypatch.setattr(L, 'shard_args', lambda m, f, folder, s: [str(s['index'])])
    write_once(tmp_path/'host-started.json', {'pid': os.getppid()})
    return job, m, f


@pytest.mark.parametrize('fail', [None, 0])
def test_controller_real_durable_paths_single_attempt_and_lane_failure(tmp_path, monkeypatch, fail):
    job, _, _ = mock_job(tmp_path, monkeypatch); seen = []
    def execute(args, folder):
        seen.append(int(args[0]))
        write_once(folder/'command.json', {'exit_code': 1 if int(args[0]) == fail else 0, 'launch_error': None})
    monkeypatch.setattr(L, 'execute', execute)
    assert L.controller(job) is (fail is None)
    assert len(seen) == (8 if fail is None else 7)
    assert len(seen) == len(set(seen))
    if fail == 0: assert 4 not in seen
    with pytest.raises(ValueError, match='Single controller'): L.controller(job)


def test_direct_controller_cannot_start_battles(tmp_path, monkeypatch):
    job, _, _ = mock_job(tmp_path, monkeypatch)
    write_json(tmp_path/'host-started.json', {'pid': -1})
    with pytest.raises(ValueError, match='actual host child'): L.controller(job)
    assert not (tmp_path/'controller-lock').exists()


@pytest.mark.parametrize('failed_phase', [None, 'run', 'assess'])
def test_host_actual_child_failures_and_statistics_do_not_imply_final_success(tmp_path, monkeypatch, failed_phase):
    job, _, _ = mock_job(tmp_path, monkeypatch)
    (tmp_path/'host-started.json').unlink()  # fixture marker belongs to controller tests only
    write_once(tmp_path/'capture-started.json', {'pid': os.getppid()})
    monkeypatch.setattr(L, 'AwakeRequest', lambda **kwargs: nullcontext())
    monkeypatch.setattr(L, 'seal_host', lambda *a: None)
    calls = []
    def invoke(phase, path, m):
        calls.append(phase)
        return {'exit_code': 1 if phase == failed_phase else 0}
    monkeypatch.setattr(L, 'invoke', invoke)
    monkeypatch.setattr(L, 'verify_manifest', lambda p: {'job': binding(job), 'collection_integrity_pass': True,
        'historical_family_pass': False, 'extension_validation_pass': False})
    # binding is still real: successful mock assessment must actually exist.
    (tmp_path/'assessment').mkdir(); write_once(tmp_path/'assessment/run-manifest.json', {})
    assert L.host(job) is (failed_phase is None)
    result = L.read(tmp_path/'host-result.json')
    assert result['statistical_validation_pass'] is result['admission'] is result['complete_admission_certificate'] is False
    assert calls == ['run', 'assess']
    with pytest.raises(ValueError, match='Single host'): L.host(job)


def test_capture_survives_missing_outer_exit_without_restarting(permits, tmp_path, monkeypatch):
    emit, _, _ = permits
    identity = L.run_identity('a'*32)
    job = L.create(Path(identity['job_path']).parent, *emit())
    out = Path(identity['capture_path'])
    class LaunchFailure:
        def __init__(self, *a, **k): raise OSError('synthetic launch failure')
    monkeypatch.setattr(L.subprocess, 'Popen', LaunchFailure)
    with pytest.raises(OSError): L.capture(job, out)
    assert (job.parent/'capture-started.json').exists()
    assert (L.claim_folder(L.read(job)['launch_acceptance']['sha256'])/'capture-started.json').exists()
    assert not (out/'command.json').exists()
    with pytest.raises(ValueError): L.capture(job, out)
    with pytest.raises(ValueError): L.capture(job, tmp_path/'tmp/different-capture')
    assert not (tmp_path/'tmp/different-capture').exists()


def test_real_invoke_keeps_execution_and_assessment_timers_separate(tmp_path, monkeypatch):
    child = tmp_path/'child.py'; child.write_text('print("bounded process; no battles")', encoding='utf-8')
    monkeypatch.setattr(L, 'CLI', child)
    job = tmp_path/'job.json'; write_once(job, {})
    m = {'runtime': {'python': {'path': sys.executable}}}
    run = L.invoke('run', job, m); assess = L.invoke('assess', job, m)
    assert run['exit_code'] == assess['exit_code'] == 0
    assert run['invocation'] != assess['invocation']
    assert L.audit_phase(tmp_path, 'run', m, job) == run
    assert L.audit_phase(tmp_path, 'assess', m, job) == assess


def test_aggregate_rejects_missing_complete_shards_before_engine_or_io(tmp_path):
    write_once(tmp_path/'controller-result.json', {'execution_pass': True, 'results': []})
    with pytest.raises(ValueError, match='Complete single-attempt'):
        L.aggregate({}, {'shards': [{}]}, {}, tmp_path)


@pytest.mark.parametrize('key', ['exit_code', 'pid', 'args', 'cwd'])
def test_final_outer_exit_cannot_be_inferred_from_assessment(tmp_path, monkeypatch, key):
    job, m, f = mock_job(tmp_path, monkeypatch)
    m['freeze'] = {'fixture': 'freeze'}
    monkeypatch.setattr(L, 'fresh_output', lambda p: p)
    def manifests(path):
        if path.parent.name == 'assessment':
            return {'schema': 'exact-three-team-long-assessment-v2', 'job': binding(job), 'freeze': m['freeze'],
                'collection_integrity_pass': True, 'final_outer_audit_required': True,
                'run_identity': m['run_identity'], 'creation_claim': m['creation_claim'], 'capture_claim': {'test': 'capture'}}
        return {'schema': 'exact-three-team-long-host-v2', 'job': binding(job), 'collection_integrity_pass': True,
            'admission': False, 'complete_admission_certificate': False,
            'run_identity': m['run_identity'], 'creation_claim': m['creation_claim'], 'capture_claim': {'test': 'capture'}}
    monkeypatch.setattr(L, 'verify_manifest', manifests)
    capture = tmp_path.parent/(tmp_path.name+'-outer'); capture.mkdir()
    outer = capture/'command.json'
    c = {'args': [sys.executable, '-u', str(L.CLI), 'host', '--job', str(job)], 'cwd': str(L.ROOT),
        'pid': os.getppid(), 'exit_code': 0}
    c[key] = None; write_once(outer, c)
    with pytest.raises(ValueError, match='Actual outer'): L.final_audit(job, outer, tmp_path.parent/(tmp_path.name+'-final'))
    assert not (tmp_path/'final').exists()


@pytest.mark.parametrize('mutation', [None, 'receipt-id', 'receipt-frame', 'missing-receipt', 'extra-receipt',
    'actor-count', 'proof-count', 'dependency-count', 'restored-count', 'boolean-count',
    'schedule', 'admitted', 'errors', 'samples', 'missing-reference', 'extra-reference', 'incomplete', 'wrong-game',
    'extra-shard', 'extra-attempt'])
def test_strict_aggregate_checks_sealed_semantics_not_only_hashes(tmp_path, monkeypatch, mutation):
    monkeypatch.setattr(L, 'verify_engine_manifest', lambda *a: None)
    monkeypatch.setattr(L, 'source_guard', lambda *a: None)
    monkeypatch.setattr(L, 'collect', lambda game, row: {'id': row['id'], 'unique_words': 3})
    monkeypatch.setattr(L, 'sample', lambda game, row, abilities: {'id': row['id']})
    monkeypatch.setattr(L, 'historical_evaluate', lambda xs: {'games': len(xs)})
    monkeypatch.setattr(L, 'evaluate', lambda xs: {'games': len(xs)})
    schedule = tmp_path/'schedule.json'
    row = {'id': 12, 'construction_seed': [1, 2, 3, 4]}
    write_once(schedule, {'games': [row]})
    dex = tmp_path/'dex.json'; write_once(dex, {'abilities': []})
    f = {'games': 1, 'shards': [{'index': 0, 'schedule': 's'}], 'build': {'test': 'build', 'path': 'synthetic-test-build'},
        'sources': {}, 'artifacts': {'s': binding(schedule)}}
    m = {'runtime': {'python': {'path': sys.executable}}}
    p = tmp_path/'shards/0000'; p.mkdir(parents=True); result = p/'result'; result.mkdir()
    args = L.shard_args(m, f, tmp_path, f['shards'][0])
    write_once(p/'invocation.json', {'args': args, 'cwd': str(L.ROOT), 'attempt': 1})
    for name in ('stdout', 'stderr'): (p/(name+'.txt')).write_bytes(b'')
    write_once(p/'command.json', {'invocation': binding(p/'invocation.json'), 'exit_code': 0,
        'launch_error': None, 'stdout': binding(p/'stdout.txt'), 'stderr': binding(p/'stderr.txt')})
    write_once(tmp_path/'controller-result.json', {'execution_pass': True, 'results': [
        {'index': 0, 'command': binding(p/'command.json'), 'exit_code': 0}]})
    game = {'id': 13 if mutation == 'wrong-game' else 12, 'complete': mutation != 'incomplete',
            'boundaries': [{'frame': 1}]}
    receipt = {'game': 12, 'boundary': 0, 'reference_sha256': digest(game['boundaries'][0])}
    if mutation == 'receipt-id': receipt['game'] = 13
    if mutation == 'receipt-frame': receipt['reference_sha256'] = 'other'
    (result/'receipts.jsonl').write_text('' if mutation == 'missing-receipt' else
        json.dumps(receipt)+'\n'+(json.dumps(receipt)+'\n' if mutation == 'extra-receipt' else ''), encoding='utf-8')
    (result/'reference.jsonl').write_text('' if mutation == 'missing-reference' else
        json.dumps(game)+'\n'+(json.dumps(game)+'\n' if mutation == 'extra-reference' else ''), encoding='utf-8')
    write_once(result/'historical-samples.json', [] if mutation == 'samples' else [{'id': 12, 'unique_words': 3}])
    counts = {'complete_games': 1, 'boundaries': 1, 'restored_boundaries': 1, 'actor_sides': 8,
        'proof_states': 4, 'previews': 1, 'entries': 1, 'dependency_mutation_rejections': 27, 'historical_events': 3}
    for label, key in [('actor-count', 'actor_sides'), ('proof-count', 'proof_states'),
                       ('dependency-count', 'dependency_mutation_rejections'), ('restored-count', 'restored_boundaries')]:
        if mutation == label: counts[key] -= 1
    if mutation == 'boolean-count': counts['complete_games'] = True
    seal(result, {'schema': 'native-diversity-certification-run-v1', 'build': f['build'],
        'schedule_sha256': 'other' if mutation == 'schedule' else binding(schedule)['sha256'],
        'errors': 1 if mutation == 'errors' else 0, 'native_training_teams_admitted': 1 if mutation == 'admitted' else 0,
        'complete_supported_domain_contract': False, 'counts': counts})
    if mutation == 'extra-shard': (tmp_path/'shards/9999').mkdir()
    if mutation == 'extra-attempt': write_once(p/'attempt-2.json', {})
    b = {'engine': {'manifest_path': ''}, 'engine_root': '', 'artifacts': {'dex.json': binding(dex)}}
    if mutation is None:
        assert L.aggregate(m, f, b, tmp_path)['counts'] == counts
    else:
        with pytest.raises((ValueError, StopIteration)):
            L.aggregate(m, f, b, tmp_path)


@pytest.fixture(scope='module')
def prepared_reader(tmp_path_factory):
    # Real source closure, all 1024 headers, actual native overlay verification.
    folder = tmp_path_factory.mktemp('long-reader')
    proposal = L.prepare(folder/'proposal')
    return proposal, L.basis()


@pytest.mark.parametrize('mutation', [None, 'source-omitted', 'capsule-omitted', 'lane-boolean',
    'attempts', 'requirements', 'reserved-schedule', 'shard-catalog', 'source-obligations', 'shard-index-boolean', 'identity-policy'])
def test_real_proposal_reader_rejects_drift(prepared_reader, monkeypatch, mutation):
    path, basis = prepared_reader
    f = L.read(path)
    original = L.verify_manifest
    monkeypatch.setattr(L, 'basis', lambda: basis)
    if mutation == 'source-omitted':
        f['sources'].pop('src/doubles/selfplay/long_campaign.py'); f['source_digest'] = digest(f['sources'])
    if mutation == 'capsule-omitted': f['artifacts'].pop('source/scripts/run_selfplay_long_campaign.py')
    if mutation == 'lane-boolean': f['lanes'] = True
    if mutation == 'attempts': f['maximum_attempts_per_shard'] = 2
    if mutation == 'requirements': f['requirements'] = {}
    if mutation == 'reserved-schedule': f['artifacts']['schedule.json'] = f['artifacts']['allocation.json']
    if mutation == 'shard-catalog': f['shards'][1]['ids'] = f['shards'][0]['ids']
    if mutation == 'shard-index-boolean': f['shards'][1]['index'] = True
    if mutation == 'source-obligations': f['source_obligations']['obligations'].pop('rare_protect_transfer')
    if mutation == 'identity-policy': f['run_identity_policy'] = {}
    monkeypatch.setattr(L, 'verify_manifest', lambda p: f if p == path else original(p))
    if mutation is None:
        result, _ = L.read_proposal(path)
        assert result['games'] == 8192 and len(result['shards']) == 1024
        assert all(result['sources'][n] == h for n, h in basis[0]['sources'].items())
    else:
        with pytest.raises(ValueError): L.read_proposal(path)


def test_final_closure_uses_unchanged_full_gate_and_never_admits(tmp_path, monkeypatch):
    from src.doubles.selfplay.diversity_campaign_gates import SOURCE_OBLIGATIONS
    from src.doubles.selfplay.campaign_statistics import family
    from src.doubles.selfplay.diversity_mechanics_statistics import specification
    job, m, f = mock_job(tmp_path, monkeypatch)
    monkeypatch.setattr(L, 'fresh_output', lambda p: p)
    m['freeze'] = {'fixture': 'freeze'}
    f['source_obligations'] = {'obligations': {k: {'evidence_ready': True} for k in SOURCE_OBLIGATIONS}}
    review = tmp_path/'review'; review.mkdir()
    m['source_acceptance'] = binding(seal(review, {'accepted': True, 'contract_source_transfer_accepted': True,
        'rare_transfer_accepted': True, 'reviewed_for_frozen_plan': True}))
    launch = tmp_path/'launch'; launch.mkdir()
    m['launch_acceptance'] = binding(seal(launch, {'resource_refresh_pass': True, 'window_announced': True}))
    counts = {'complete_games': 8192, 'boundaries': 123456}
    h = {'games': 8192, 'boundaries': 123456, 'test_count': 22, 'ordinary_family_pass': True,
        'tests': [{'id': name, 'coverage_pass': True, 'precision_pass': True, 'distribution_rejected': False,
                   'eligible_games': 1000} for name, _ in family()]}
    x = {'games': 8192, 'boundaries': 123456, 'extension_validation_pass': True,
        'highhorsepower': {'coverage_pass': True, 'precision_pass': True, 'distribution_pass': True,
                          'eligible_games': 1000, 'half_width': .02},
        'interactions': {name: {'pass': True, 'eligible_games': n} for name, n in specification()['interaction_minimum_eligible_games'].items()}}
    a_dir = tmp_path/'assessment'; a_dir.mkdir()
    for name, data in [('counts', counts), ('historical', []), ('extension', []),
                       ('historical_statistics', h), ('extension_statistics', x)]: write_once(a_dir/(name+'.json'), data)
    runs = []
    for i in range(1024):
        folder = tmp_path/'shards'/f'{i:04d}'/'result'; folder.mkdir(parents=True)
        write_once(folder/'run-manifest.json', {'test': i}); runs.append(binding(folder/'run-manifest.json'))
    a = {'schema': 'exact-three-team-long-assessment-v2', 'job': binding(job), 'freeze': m['freeze'],
        'collection_integrity_pass': True, 'final_outer_audit_required': True, 'runs': runs, 'counts': counts,
        'run_identity': m['run_identity'], 'creation_claim': m['creation_claim'], 'capture_claim': {'test': 'capture'}}
    seal(a_dir, a)
    write_once(tmp_path/'power-released.json', {'active': False, 'release_succeeded': True})
    write_once(tmp_path/'host-result.json', {'collection_integrity_pass': True, 'run_exit': 0, 'assessment_exit': 0,
        'assessment': binding(a_dir/'run-manifest.json'), 'admission': False, 'complete_admission_certificate': False})
    seal(tmp_path, {'schema': 'exact-three-team-long-host-v2', 'job': binding(job),
        'collection_integrity_pass': True, 'admission': False, 'complete_admission_certificate': False,
        'run_identity': m['run_identity'], 'creation_claim': m['creation_claim'], 'capture_claim': {'test': 'capture'}})
    capture = tmp_path.parent/(tmp_path.name+'-outer'); capture.mkdir()
    write_once(tmp_path/'capture-started.json', {'output': str(capture)})
    outer = capture/'command.json'
    args = [sys.executable, '-u', str(L.CLI), 'host', '--job', str(job)]
    write_once(capture/'invocation.json', {'args': args, 'cwd': str(L.ROOT)})
    write_once(capture/'child.json', {'pid': os.getppid(), 'invocation': binding(capture/'invocation.json')})
    for name in ('outer-stdout', 'outer-stderr'): (tmp_path/name).write_bytes(b'')
    write_once(outer, {'args': [sys.executable, '-u', str(L.CLI), 'host', '--job', str(job)],
        'cwd': str(L.ROOT), 'pid': os.getppid(), 'exit_code': 0, 'seconds': 300.,
        'invocation': binding(capture/'invocation.json'),
        'stdout': binding(tmp_path/'outer-stdout'), 'stderr': binding(tmp_path/'outer-stderr')})
    monkeypatch.setattr(L, 'audit_phase', lambda folder, phase, *args: {'seconds': 10. if phase == 'run' else 20.})
    monkeypatch.setattr(L, 'historical_evaluate', lambda data: h)
    monkeypatch.setattr(L, 'evaluate', lambda data: x)
    result = L.read(L.final_audit(job, outer, tmp_path.parent/(tmp_path.name+'-final')))
    assert result['validation_evidence_pass'] is True
    assert result['admission'] is result['complete_admission_certificate'] is result['third_team_admitted'] is False
    assert result['independent_final_verdict_required'] is True
    assert result['execution_seconds'] == 10. and result['assessment_seconds'] == 20. and result['complete_host_seconds'] == 300.
