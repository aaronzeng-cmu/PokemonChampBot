"""Exact prospective three-team validation, isolated from admitted training.

Preparation and saved-trace inspection confer no execution authority. Execution
requires two separately supplied, digest-pinned review receipts. Those pins are
operator trust inputs, not signatures or proof of reviewer identity. Never issue
them here. Final evidence also requires the actual outer host exit, which cannot
be known by the host's own assessment child.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import shutil
import subprocess
import time

from scripts.audit_selfplay_admission import verify_manifest
from .campaign_preparation import binding, fresh_output, seal
from .campaign_execution import write_once, runtime, writer_lock, execute
from .execution_host import AwakeRequest, seal_host
from .diversity_coverage_execution import source_guard, audit_command, shard_args
from .diversity_allocation_repair import read_contract
from .diversity_campaign_gates import SPEC, COMPARISONS, decision
from .diversity_historical import collect
from .diversity_mechanics_statistics import sample, evaluate
from .campaign_statistics import evaluate as historical_evaluate
from .engine_validation import verify_engine_manifest
from .provenance import digest, file_hash
from .validation_sources import import_closure

ROOT = Path(__file__).resolve().parents[3]
CLI = ROOT / 'scripts/run_selfplay_long_campaign.py'
PARENT = ROOT / 'tmp/selfplay-p3bb-representative-proposal-02/run-manifest.json'
PARENT_SHA = 'aeb6eb1897bafa5aa085095568d6bdd23c079d36b54b9ef3fdf6cf5e7a68e3e1'
MEASURED = ROOT / 'tmp/selfplay-p3bc-final-release-01/run-manifest.json'
MEASURED_SHA = '192e22b7e969eaaebbdc4da9d05d7189fa7f53755db4e0c00f49f4a059d11ee2'
SUPERSEDED = ROOT / 'tmp/selfplay-p3bd-proposal-01/run-manifest.json'
SUPERSEDED_SHA = '3cc5642435c9e180a016784a8a5bb34444b61a5aeb6bb4747335ce2e2dc66b62'
REPAIR_REVIEW = ROOT / 'tmp/p3bd-independent-review-01/review/run-manifest.json'
REPAIR_REVIEW_SHA = '88498d69d9fe90ea1284e91ff95cc750574cf07af4ec64841b3781b27fc7221b'
EXTRA = {'src/doubles/selfplay/long_campaign.py', 'scripts/run_selfplay_long_campaign.py',
         'tests/selfplay/test_long_campaign.py'}
DENIALS = {'admission': False, 'complete_admission_certificate': False,
           'third_team_admitted': False, 'learner_scaling_allowed': False}
# Conservative project launch floors, not author settings or resource bounds.
RESOURCE_FLOORS = {'available_memory_bytes': 4*1024**3, 'free_disk_bytes': 100*1024**3,
                   'logical_cpus': 4, 'maximum_cpu_percent': 50}
PROPOSAL = 'pending-exact-three-team-long-controller-v2'
REVIEW = 'independent-exact-three-team-long-source-acceptance-v2'
LAUNCH = 'independent-exact-three-team-long-launch-acceptance-v2'
RUN_POLICY = {'schema': 'approval-bound-single-run-v1', 'run_id': '32 lowercase hexadecimal characters',
    'job': 'tmp/selfplay-long-runs/<run_id>/job/job.json',
    'capture': 'tmp/selfplay-long-runs/<run_id>/outer',
    'claims': 'tmp/selfplay-long-launch-claims/<launch_receipt_sha256>',
    'creation_and_capture_atomic_claims': True, 'automatic_claim_reset': False}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def bound(record):
    path = Path(record['path'])
    if binding(path) != record:
        raise ValueError('Changed long-campaign binding')
    return path


def exact(record, expected, message):
    if any(type(record.get(k)) is not type(v) or digest(record.get(k)) != digest(v)
           for k, v in expected.items()):
        raise ValueError(message)


def canonical_path(path):
    """Reject relocated junction/symlink roots as well as directory aliases."""
    if path.resolve() != path:
        raise ValueError('Canonical run/claim paths must not traverse links')
    return path


def run_identity(run_id):
    if type(run_id) is not str or len(run_id) != 32 or any(c not in '0123456789abcdef' for c in run_id):
        raise ValueError('Approval requires a fixed 32-character lowercase hexadecimal run ID')
    root = canonical_path(ROOT/'tmp/selfplay-long-runs'/run_id)
    return {'run_id': run_id, 'job_path': str(canonical_path(root/'job/job.json')),
            'capture_path': str(canonical_path(root/'outer'))}


def claim_folder(launch_sha):
    if type(launch_sha) is not str or len(launch_sha) != 64 or any(c not in '0123456789abcdef' for c in launch_sha):
        raise ValueError('Exact launch-receipt hash required for shared claims')
    return canonical_path(ROOT/'tmp/selfplay-long-launch-claims'/launch_sha)


def basis():
    if file_hash(PARENT) != PARENT_SHA or file_hash(MEASURED) != MEASURED_SHA:
        raise ValueError('Exact preserved benchmark basis required')
    parent = verify_manifest(PARENT)
    source_guard(parent)
    measured = verify_manifest(MEASURED)
    if measured['strict_parity_pass'] is not True:
        raise ValueError('Complete measured parity required')
    if file_hash(SUPERSEDED) != SUPERSEDED_SHA or file_hash(REPAIR_REVIEW) != REPAIR_REVIEW_SHA:
        raise ValueError('Exact superseded proposal and independent repair review required')
    verify_manifest(SUPERSEDED)  # Preserve its capsules; current orchestration is intentionally repaired.
    repair = verify_manifest(REPAIR_REVIEW)
    if repair['accepted'] is not False or repair['findings'][0]['id'] != 'launch-approval-reuse':
        raise ValueError('Launch-reuse repair evidence changed')
    contract = bound(parent['contract'])
    c = read_contract(contract)
    return parent, c


def prepare(out):
    """Freeze the original reserved schedule; never construct jobs or battles."""
    out = fresh_output(out)
    parent, c = basis()
    s = read(bound(c['artifacts']['long-proposal.json']))
    allocation = read(bound(c['artifacts']['long-4-lanes.json']))
    by_id = {r['id']: r for r in s['games']}
    ordered = [by_id[i] for i in allocation['execution_order']]
    if (len(by_id) != 8192 or len(ordered) != 8192 or allocation['shard_size'] != 8
            or len({tuple(r['construction_seed']) for r in ordered}) != 8192):
        raise ValueError('Exact unique held-back workload required')
    sources = {n: file_hash(ROOT/n) for n in sorted(import_closure(ROOT, set(parent['sources']) | EXTRA))}
    out.mkdir()
    write_once(out/'schedule.json', s)
    write_once(out/'allocation.json', allocation)
    write_once(out/'source-obligations.json', c['source_obligations'])
    shards = []
    for i in range(1024):
        rows = ordered[8*i:8*i+8]
        name = f'schedules/{i:04d}.json'
        (out/name).parent.mkdir(exist_ok=True)
        write_once(out/name, {**s, 'games': rows})
        shards.append({'index': i, 'schedule': name, 'ids': [r['id'] for r in rows]})
    for n in sources:
        p = out/'source'/n
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/n, p)
    return seal(out, {'schema': PROPOSAL, 'parent': binding(PARENT), 'measured': binding(MEASURED),
        'superseded_proposal': binding(SUPERSEDED), 'repair_review': binding(REPAIR_REVIEW),
        'foundation': parent['contract'], 'build': c['build'], 'requirements': binding(SPEC),
        'source_obligations': c['source_obligations'], 'sources': sources, 'source_digest': digest(sources),
        'games': 8192, 'lanes': 4, 'shard_size': 8, 'shards': shards, 'maximum_attempts_per_shard': 1,
        'resource_floors': RESOURCE_FLOORS, 'run_identity_policy': RUN_POLICY,
        'long_campaign_allowed': False, 'execution_authority_issued': False, **DENIALS,
        'origin': 'Project validation defaults; not disclosed author settings', 'strength': 'unmeasured'})


def read_proposal(path):
    f = verify_manifest(path)
    exact(f, {'schema': PROPOSAL, 'games': 8192, 'lanes': 4, 'shard_size': 8,
        'maximum_attempts_per_shard': 1, 'long_campaign_allowed': False,
        'execution_authority_issued': False, 'resource_floors': RESOURCE_FLOORS,
        'run_identity_policy': RUN_POLICY, **DENIALS}, 'Exact unlaunched long proposal required')
    parent, c = basis()
    source_guard(f)
    expected_sources = import_closure(ROOT, set(parent['sources']) | EXTRA)
    if (set(f['sources']) != expected_sources or f['parent'] != binding(PARENT)
            or f['measured'] != binding(MEASURED) or f['foundation'] != parent['contract']
            or f['build'] != c['build'] or f['requirements'] != binding(SPEC)
            or f['superseded_proposal'] != binding(SUPERSEDED) or f['repair_review'] != binding(REPAIR_REVIEW)
            or f['source_obligations'] != c['source_obligations']):
        raise ValueError('Long proposal dependency or argument changed')
    if any(f['artifacts'].get('source/'+n, {}).get('sha256') != h for n, h in f['sources'].items()):
        raise ValueError('Incomplete long source capsules')
    if read(bound(f['artifacts']['source-obligations.json'])) != c['source_obligations']:
        raise ValueError('Changed source obligation capsule')
    s = read(bound(c['artifacts']['long-proposal.json']))
    allocation = read(bound(c['artifacts']['long-4-lanes.json']))
    if (digest(read(bound(f['artifacts']['schedule.json']))) != digest(s)
            or digest(read(bound(f['artifacts']['allocation.json']))) != digest(allocation)):
        raise ValueError('Reserved schedule or allocation changed')
    by_id = {r['id']: r for r in s['games']}
    ordered = [by_id[i] for i in allocation['execution_order']]
    expected_catalog = [{'index': i, 'schedule': f'schedules/{i:04d}.json',
        'ids': [r['id'] for r in ordered[8*i:8*i+8]]} for i in range(1024)]
    if digest(f['shards']) != digest(expected_catalog):
        raise ValueError('Exact complete 1024-shard catalog required')
    for shard in f['shards']:
        expected = {**s, 'games': [by_id[i] for i in shard['ids']]}
        if digest(read(bound(f['artifacts'][shard['schedule']]))) != digest(expected):
            raise ValueError('Shard content changed')
    b = verify_manifest(bound(f['build']))
    from scripts.build_selfplay_diversity_coverage import verify_runtime_build
    verify_runtime_build(b)
    return f, b


def pinned(path, sha):
    if path is None or type(sha) is not str or len(sha) != 64 or file_hash(path) != sha:
        raise ValueError('Separate operator-pinned independent acceptance required')
    return verify_manifest(path)


def authority(proposal, review, review_sha, launch, launch_sha, *, launch_time=False):
    """Validate explicit external trust inputs before output, power or subprocess."""
    f, b = read_proposal(proposal)
    r = pinned(review, review_sha)
    exact(r, {'schema': REVIEW, 'accepted': True, 'proposal': binding(proposal),
        'source_digest': f['source_digest'], 'build': f['build'], 'requirements': f['requirements'],
        'source_obligations_sha256': digest(f['source_obligations']), 'reviewed_measured_basis': f['measured'],
        'run_identity_policy': RUN_POLICY,
        'contract_source_transfer_accepted': True, 'rare_transfer_accepted': True,
        'all_source_obligations_accepted': list(f['source_obligations']['obligations']),
        'reviewed_for_frozen_plan': True, **DENIALS}, 'Complete source/rare-transfer acceptance required')
    a = pinned(launch, launch_sha)
    if type(a.get('run_identity')) is not dict:
        raise ValueError('Separate launch approval must specify one canonical run identity')
    identity = run_identity(a['run_identity'].get('run_id'))
    exact(a, {'schema': LAUNCH, 'accepted': True, 'proposal': binding(proposal),
        'source_acceptance': binding(review), 'source_digest': f['source_digest'], 'build': f['build'],
        'runtime': runtime(), 'games': 8192, 'lanes': 4, 'shards': 1024, 'shard_size': 8,
        'maximum_attempts_per_shard': 1, 'long_campaign_allowed': True,
        'run_identity': identity,
        'resource_refresh_pass': True, 'window_announced': True, **DENIALS},
        'Separate exact long-launch acceptance required')
    resources = read(bound(a['resource_record']))
    warning = read(bound(a['announced_window_record']))
    for evidence in (resources, warning):
        exact(evidence, {'proposal': binding(proposal), 'run_identity': identity}, 'Prelaunch evidence is for another proposal or run')
    for key in ('available_memory_bytes', 'free_disk_bytes', 'logical_cpus'):
        if type(resources.get(key)) is not int or resources[key] < RESOURCE_FLOORS[key]:
            raise ValueError('Insufficient or unmeasured launch resources: '+key)
    cpu = resources.get('cpu_percent')
    if type(cpu) not in (int, float) or not 0 <= cpu <= RESOURCE_FLOORS['maximum_cpu_percent']:
        raise ValueError('CPU headroom unmeasured or insufficient')
    if resources.get('active_selfplay_processes') != [] or resources.get('process_inspection_complete') is not True:
        raise ValueError('Existing or uninspectable self-play process blocks launch')
    for key in ('resource_checked_at_unix_ns', 'launch_not_before_unix_ns', 'launch_not_after_unix_ns'):
        if type(a.get(key)) is not int or a[key] <= 0:
            raise ValueError('Explicit bounded launch window required')
    if not (a['resource_checked_at_unix_ns'] <= a['launch_not_before_unix_ns'] <= a['launch_not_after_unix_ns']
            and a['launch_not_after_unix_ns'] - a['resource_checked_at_unix_ns'] <= 3600*10**9):
        raise ValueError('Fresh resource and launch window must fit one hour')
    if resources.get('checked_at_unix_ns') != a['resource_checked_at_unix_ns']:
        raise ValueError('Resource timestamp detached')
    if (warning.get('start_not_before_unix_ns') != a['launch_not_before_unix_ns']
            or type(warning.get('expected_finish_window')) is not str or not warning['expected_finish_window'].strip()):
        raise ValueError('Announced execution/finish window detached')
    if launch_time and not a['launch_not_before_unix_ns'] <= time.time_ns() <= a['launch_not_after_unix_ns']:
        raise ValueError('Launch window expired or not yet open; never silently refresh it')
    return f, b, r, a


def creation_preflight(approval, launch_sha):
    """Same read-only single-use check for readiness and creation; mkdir wins races."""
    if claim_folder(launch_sha).exists():
        raise ValueError('Launch approval creation already claimed; no restart or fresh-directory retry')
    root = Path(approval['run_identity']['job_path']).parent.parent
    if root.exists():
        raise ValueError('Canonical run directory already exists; preserve it without retry')


def create(out, proposal, review, review_sha, launch, launch_sha):
    out = fresh_output(out)
    f, _, _, a = authority(proposal, review, review_sha, launch, launch_sha, launch_time=True)
    identity = a['run_identity']
    if out != Path(identity['job_path']).parent:
        raise ValueError('Launch approval is bound to one canonical job path')
    creation_preflight(a, launch_sha)
    # Exclusive mkdir consumes creation even if the process dies before it can
    # write a job. This shared record must never be removed to make a retry fit.
    claims = claim_folder(launch_sha)
    claims.parent.mkdir(exist_ok=True)
    claims.mkdir()
    write_once(claims/'created.json', {'schema': 'single-long-run-creation-claim-v1',
        'run_identity': identity, 'launch_acceptance': binding(launch), 'freeze': binding(proposal),
        'source_acceptance': binding(review), 'runtime': runtime(), 'pid': os.getpid(), 'at_unix_ns': time.time_ns()})
    canonical_path(ROOT/'tmp/selfplay-long-runs').mkdir(exist_ok=True)
    out.parent.mkdir()
    out.mkdir()
    p = {'schema': 'exact-three-team-long-job-v2', 'freeze': binding(proposal),
        'run_identity': identity, 'creation_claim': binding(claims/'created.json'),
        'source_acceptance': binding(review), 'launch_acceptance': binding(launch), 'runtime': runtime(),
        'automatic_assessment': True, 'retry_allowed': False, 'admission': False, 'lanes': f['lanes']}
    write_once(out/'job.json', {**p, 'manifest_sha256': digest(p)})
    return out/'job.json'


def read_job(path, *, launch_time=False):
    path = path.resolve()
    if path.name != 'job.json' or not path.is_relative_to(ROOT/'tmp'):
        raise ValueError('Workspace long job required')
    m = read(path)
    exact(m, {'schema': 'exact-three-team-long-job-v2', 'runtime': runtime(), 'automatic_assessment': True,
        'retry_allowed': False, 'admission': False, 'lanes': 4}, 'Long job scope changed')
    if digest({k: v for k, v in m.items() if k != 'manifest_sha256'}) != m['manifest_sha256']:
        raise ValueError('Long job digest changed')
    f, b, _, a = authority(bound(m['freeze']), bound(m['source_acceptance']), m['source_acceptance']['sha256'],
        bound(m['launch_acceptance']), m['launch_acceptance']['sha256'], launch_time=launch_time)
    exact(m, {'run_identity': a['run_identity']}, 'Job run identity differs from approval')
    if path != Path(a['run_identity']['job_path']):
        raise ValueError('Copied or relocated job is not the approved canonical job')
    claims = claim_folder(m['launch_acceptance']['sha256'])
    if m['creation_claim'] != binding(claims/'created.json'):
        raise ValueError('Shared creation claim missing or detached')
    exact(read(bound(m['creation_claim'])), {'schema': 'single-long-run-creation-claim-v1',
        'run_identity': a['run_identity'], 'launch_acceptance': m['launch_acceptance'], 'freeze': m['freeze'],
        'source_acceptance': m['source_acceptance'], 'runtime': m['runtime']}, 'Shared creation claim scope changed')
    capture_claim(path, m)
    return m, f, b


def capture_claim(job, m, *, required=False):
    """Read shared capture provenance without renewing or clearing uncertainty."""
    claim = claim_folder(m['launch_acceptance']['sha256'])/'capture-started.json'
    local = job.parent/'capture-started.json'
    if not required and not claim.exists() and not local.exists() and not (job.parent/'host-started.json').exists():
        return None
    if not claim.exists() or not local.exists():
        raise ValueError('Incomplete shared capture claim; preserve uncertainty without retry')
    record = read(claim)
    exact(record, {'schema': 'single-long-run-capture-claim-v1', 'run_identity': m['run_identity'],
        'launch_acceptance': m['launch_acceptance'], 'job': binding(job),
        'output': m['run_identity']['capture_path']}, 'Shared capture claim scope changed')
    exact(read(local), {**record, 'launch_capture_claim': binding(claim)}, 'Local capture marker detached from shared claim')
    return binding(claim)


def aggregate(m, f, b, folder):
    """Shared strict assessment over complete shards; never creates sample credit."""
    result = read(folder/'controller-result.json')
    if result['execution_pass'] is not True or [r['index'] for r in result['results']] != list(range(len(f['shards']))):
        raise ValueError('Complete single-attempt execution required')
    if {p.name for p in (folder/'shards').iterdir()} != {f"{s['index']:04d}" for s in f['shards']}:
        raise ValueError('Unexpected or missing shard directory')
    verify_engine_manifest(Path(b['engine']['manifest_path']), Path(b['engine_root']))
    abilities = {r['id']: r['numeric_id'] for r in read(b['artifacts']['dex.json']['path'])['abilities']}
    historical, extension, runs = [], [], []
    counts = dict.fromkeys(('complete_games', 'boundaries', 'restored_boundaries', 'actor_sides',
        'proof_states', 'previews', 'entries', 'dependency_mutation_rejections', 'historical_events'), 0)
    ids, seeds = set(), set()
    for s, rec in zip(f['shards'], result['results'], strict=True):
        p = folder/'shards'/f"{s['index']:04d}"
        if {q.name for q in p.iterdir()} != {'invocation.json', 'command.json', 'stdout.txt', 'stderr.txt', 'result'}:
            raise ValueError('Unexpected shard attempt artifact')
        audit_command(p, shard_args(m, f, folder, s))
        if rec['command'] != binding(p/'command.json') or type(rec['exit_code']) is not int or rec['exit_code'] != 0:
            raise ValueError('Controller command binding changed')
        run = p/'result/run-manifest.json'
        r = verify_manifest(run)
        exact(r, {'schema': 'native-diversity-certification-run-v1', 'build': f['build'], 'errors': 0,
            'native_training_teams_admitted': 0, 'complete_supported_domain_contract': False,
            'schedule_sha256': f['artifacts'][s['schedule']]['sha256']}, 'Run scope changed')
        for name, h in f['sources'].items():
            a = r['artifacts'].get('source/'+name)
            if a is not None and a['sha256'] != h:
                raise ValueError('Run source capsule changed')
        rows = read(bound(f['artifacts'][s['schedule']]))['games']
        local, n = [], 0
        with bound(r['artifacts']['reference.jsonl']).open(encoding='utf-8') as refs, bound(r['artifacts']['receipts.jsonl']).open(encoding='utf-8') as receipts:
            for row, line in zip(rows, refs, strict=True):
                seed = tuple(row['construction_seed'])
                if row['id'] in ids or seed in seeds:
                    raise ValueError('Repeated game or constructor seed')
                ids.add(row['id']); seeds.add(seed)
                game = json.loads(line)
                exact(game, {'id': row['id'], 'complete': True}, 'Complete reference game identity changed')
                local.append(collect(game, row)); extension.append(sample(game, row, abilities))
                for j, frame in enumerate(game['boundaries']):
                    receipt = json.loads(next(receipts))
                    if receipt['game'] != row['id'] or receipt['boundary'] != j or receipt['reference_sha256'] != digest(frame):
                        raise ValueError('Detached differential receipt')
                    n += 1
            if next(receipts, None) is not None:
                raise ValueError('Extra differential receipt')
        expected = {'complete_games': len(rows), 'boundaries': n, 'restored_boundaries': n,
            'actor_sides': 4*(len(rows)+n), 'proof_states': 2*(len(rows)+n),
            'previews': len(rows), 'entries': len(rows), 'dependency_mutation_rejections': 27*len(rows),
            'historical_events': sum(x['unique_words'] for x in local)}
        exact(r['counts'], expected, 'Complete comparison count reconciliation failed')
        if local != read(bound(r['artifacts']['historical-samples.json'])):
            raise ValueError('Recomputed application samples differ')
        for k, v in expected.items(): counts[k] += v
        historical.extend(local); runs.append(binding(run))
    if len(historical) != f['games'] or len(ids) != f['games'] or len(seeds) != f['games']:
        raise ValueError('Missing exact complete workload')
    source_guard(f)
    return {'historical': historical, 'extension': extension, 'historical_statistics': historical_evaluate(historical),
        'extension_statistics': evaluate(extension), 'counts': counts, 'runs': runs}


def save_aggregate(out, data):
    out.mkdir()
    for name in ('historical', 'extension', 'historical_statistics', 'extension_statistics', 'counts'):
        write_once(out/(name+'.json'), data[name])


def assess(path):
    m, f, b = read_job(path)
    out = fresh_output(path.parent/'assessment')
    start = time.perf_counter()
    data = aggregate(m, f, b, path.parent)
    save_aggregate(out, data)
    return seal(out, {'schema': 'exact-three-team-long-assessment-v2', 'job': binding(path), 'freeze': m['freeze'],
        'run_identity': m['run_identity'], 'creation_claim': m['creation_claim'], 'capture_claim': capture_claim(path, m, required=True),
        'runs': data['runs'], 'counts': data['counts'], 'collection_integrity_pass': True,
        'historical_family_pass': data['historical_statistics']['ordinary_family_pass'],
        'extension_validation_pass': data['extension_statistics']['extension_validation_pass'],
        'assessment_seconds_before_seal': time.perf_counter()-start,
        'actual_outer_exit_verified': False, 'validation_evidence_pass': False,
        'final_outer_audit_required': True, **DENIALS, 'strength': 'unmeasured'})


def audit_phase(folder, phase, m, job):
    inv = folder/(phase+'-invocation.json')
    child = read(folder/(phase+'-child.json'))
    c = read(folder/(phase+'-command.json'))
    exact(read(inv), {'args': [m['runtime']['python']['path'], '-u', str(CLI), phase, '--job', str(job)],
        'cwd': str(ROOT)}, 'Host child invocation changed')
    exact(c, {'invocation': binding(inv), 'pid': child['pid'], 'exit_code': 0}, 'Actual child exit missing or failed')
    if child['invocation'] != binding(inv):
        raise ValueError('Host child PID detached')
    for k in ('stdout', 'stderr'):
        if c[k] != binding(folder/(phase+'-'+k+'.txt')):
            raise ValueError('Host child log changed')
    return c


def final_audit(job, outer, out):
    """Only a passive outer exit capture can close evidence; never admit teams."""
    out = fresh_output(out)
    if out.is_relative_to(job.parent):
        raise ValueError('Final release must be outside the sealed host')
    m, f, _ = read_job(job)
    folder = job.parent
    host = verify_manifest(folder/'run-manifest.json')
    a = verify_manifest(folder/'assessment/run-manifest.json')
    claim = capture_claim(job, m, required=True)
    identity = {'run_identity': m['run_identity'], 'creation_claim': m['creation_claim'], 'capture_claim': claim}
    exact(host, {'schema': 'exact-three-team-long-host-v2', 'job': binding(job), **identity,
        'collection_integrity_pass': True, 'admission': False, 'complete_admission_certificate': False}, 'Normal durable host required')
    exact(a, {'schema': 'exact-three-team-long-assessment-v2', 'job': binding(job), 'freeze': m['freeze'], **identity,
        'collection_integrity_pass': True, 'final_outer_audit_required': True}, 'Complete assessment required')
    expected_args = [m['runtime']['python']['path'], '-u', str(CLI), 'host', '--job', str(job)]
    if outer.resolve() != Path(m['run_identity']['capture_path'])/'command.json':
        raise ValueError('Final outer record is not the approved canonical capture')
    c = read(outer)
    exact(c, {'args': expected_args, 'cwd': str(ROOT), 'exit_code': 0,
        'pid': read(folder/'host-started.json')['pid']}, 'Actual outer host invocation/PID/exit required')
    inv = outer.parent/'invocation.json'
    child = read(outer.parent/'child.json')
    exact(read(inv), {'args': expected_args, 'cwd': str(ROOT)}, 'Actual outer invocation detached')
    exact(child, {'pid': c['pid'], 'invocation': binding(inv)}, 'Actual outer child detached')
    if c['invocation'] != binding(inv) or Path(read(folder/'capture-started.json')['output']) != outer.parent:
        raise ValueError('Actual outer capture detached')
    for k in ('stdout', 'stderr'): bound(c[k])
    run = audit_phase(folder, 'run', m, job)
    assessment = audit_phase(folder, 'assess', m, job)
    durations = [run.get('seconds'), assessment.get('seconds'), c.get('seconds')]
    if (any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in durations)
            or durations[2] < durations[0]+durations[1]):
        raise ValueError('Execution, assessment and outer timing scopes do not reconcile')
    result = read(folder/'host-result.json')
    exact(result, {'collection_integrity_pass': True, 'run_exit': 0, 'assessment_exit': 0,
        'assessment': binding(folder/'assessment/run-manifest.json'), 'admission': False,
        'complete_admission_certificate': False}, 'Host result detached')
    power = read(folder/'power-released.json')
    if power.get('active') is not False or power.get('release_succeeded') is not True:
        raise ValueError('Temporary power hold not durably released')
    counts = read(folder/'assessment/counts.json')
    if type(counts['complete_games']) is not int or counts['complete_games'] != 8192 or len(a['runs']) != 1024 or a['counts'] != counts:
        raise ValueError('Exact long campaign incomplete')
    if {p.name for p in (folder/'shards').iterdir()} != {f'{i:04d}' for i in range(1024)}:
        raise ValueError('Final shard directory membership changed')
    for i, rec in enumerate(a['runs']):
        if rec != binding(folder/'shards'/f'{i:04d}'/'result/run-manifest.json'):
            raise ValueError('Assessment run detached')
    h = historical_evaluate(read(folder/'assessment/historical.json'))
    x = evaluate(read(folder/'assessment/extension.json'))
    if h != read(folder/'assessment/historical_statistics.json') or x != read(folder/'assessment/extension_statistics.json'):
        raise ValueError('Final statistical recomputation differs')
    execution = {'scheduled_games': 8192, 'complete_games': 8192, 'unique_games': 8192,
        'boundaries': counts['boundaries'], 'mismatches': 0, 'unexplained_exits': 0,
        'all_actual_exits_zero': True, 'all_single_attempts': True, 'receipts_reconciled': True,
        'all_complete_comparisons': dict.fromkeys(COMPARISONS, True)}
    r = verify_manifest(bound(m['source_acceptance']))
    launch = verify_manifest(bound(m['launch_acceptance']))
    verdict = decision(execution, h, x, f['source_obligations'], review=r, benchmark=r, prelaunch=launch)
    out.mkdir()
    for name, value in (('execution', execution), ('historical-statistics', h), ('extension-statistics', x), ('verdict', verdict)):
        write_once(out/(name+'.json'), value)
    return seal(out, {'schema': 'exact-three-team-long-final-evidence-v2', 'host': binding(folder/'run-manifest.json'), **identity,
        'assessment': binding(folder/'assessment/run-manifest.json'), 'actual_outer': binding(outer),
        'source_acceptance': m['source_acceptance'], 'launch_acceptance': m['launch_acceptance'],
        'execution_seconds': run['seconds'], 'assessment_seconds': assessment['seconds'],
        'complete_host_seconds': c['seconds'], 'validation_evidence_pass': verdict['validation_evidence_pass'],
        'failure_reasons': verdict['failure_reasons'], 'independent_final_verdict_required': True,
        'new_admission': 0, **DENIALS, 'strength': 'unmeasured'})


def inspect_saved(benchmark, out):
    """Exercise the new aggregation on old battles, with zero campaign credit."""
    from .diversity_coverage_execution import read_job as bounded_job
    out = fresh_output(out)
    parent = verify_manifest(PARENT)
    if file_hash(PARENT) != PARENT_SHA:
        raise ValueError('Exact saved-source parent required')
    source_guard(parent)
    names = import_closure(ROOT, set(parent['sources']) | EXTRA)
    sources = {n: file_hash(ROOT/n) for n in sorted(names)}
    measured = verify_manifest(MEASURED)
    if file_hash(MEASURED) != MEASURED_SHA or measured['strict_parity_pass'] is not True:
        raise ValueError('Exact saved benchmark release required')
    # The release binds the complete prior audit, which binds this execution.
    audit = verify_manifest(bound(measured['audit']))
    if binding(benchmark) != audit['execution']:
        raise ValueError('Only the sealed P3BC saved benchmark may be inspected')
    record = verify_manifest(benchmark)
    historical, extension, counts, runs = [], [], {}, []
    for rec in record['cases']['4']['jobs']:
        job = bound(rec)
        m, f, b = bounded_job(job)
        data = aggregate(m, f, b, job.parent)
        for key, value in data['counts'].items(): counts[key] = counts.get(key, 0)+value
        historical.extend(data['historical']); extension.extend(data['extension']); runs.extend(data['runs'])
    if counts['complete_games'] != 128:
        raise ValueError('All 128 saved four-lane games required')
    historical.sort(key=lambda x: x['id']); extension.sort(key=lambda x: x['id'])
    if len({r['id'] for r in historical}) != 128:
        raise ValueError('Duplicate saved game across jobs')
    data = {'historical': historical, 'extension': extension, 'counts': counts,
        'historical_statistics': historical_evaluate(historical), 'extension_statistics': evaluate(extension)}
    prior = read(bound(record['cases']['4']['audit']))
    # Same reducer input ordering (job order, then shard index) as the old audit.
    if digest(historical) != prior['historical_samples_sha256'] or digest(extension) != prior['extension_samples_sha256']:
        raise ValueError('Saved sample hashes differ')
    for key, expected in (('historical_statistics', prior['historical']),
                          ('extension_statistics', prior['extension'])):
        if data[key] != expected:
            raise ValueError('Saved benchmark statistics differ')
    save_aggregate(out, data)
    for n in EXTRA:
        p = out/'source'/n
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/n, p)
    source_guard({'sources': sources, 'source_digest': digest(sources)})
    return seal(out, {'schema': 'saved-long-aggregation-inspection-v1', 'benchmark': binding(benchmark),
        'source_parent': binding(PARENT), 'sources': sources, 'source_digest': digest(sources),
        'runs': runs, 'counts': counts, 'new_battles': 0, 'new_statistical_credit': 0,
        'full_campaign_validation_pass': False, **DENIALS, 'strength': 'unmeasured'})


def capture(job, out):
    """One durable outer invocation; disappearance without its exit is uncertain."""
    out = fresh_output(out)
    if out.is_relative_to(job.parent):
        raise ValueError('Outer capture must be outside the host seal')
    m, _, _ = read_job(job, launch_time=True)
    if out != Path(m['run_identity']['capture_path']):
        raise ValueError('Launch approval is bound to one canonical outer capture')
    claim = claim_folder(m['launch_acceptance']['sha256'])/'capture-started.json'
    record = {'schema': 'single-long-run-capture-claim-v1', 'run_identity': m['run_identity'],
        'launch_acceptance': m['launch_acceptance'], 'job': binding(job),
        'pid': os.getpid(), 'at_unix_ns': time.time_ns(), 'output': str(out)}
    write_once(claim, record)  # Exactly one winner across copies/processes/directories.
    write_once(job.parent/'capture-started.json', {**record, 'launch_capture_claim': binding(claim)})
    out.mkdir()
    args = [m['runtime']['python']['path'], '-u', str(CLI), 'host', '--job', str(job)]
    write_once(out/'invocation.json', {'args': args, 'cwd': str(ROOT), 'at_unix_ns': time.time_ns()})
    start = time.perf_counter()
    with (out/'stdout.txt').open('xb') as so, (out/'stderr.txt').open('xb') as se:
        child = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=so, stderr=se)
        write_once(out/'child.json', {'pid': child.pid, 'invocation': binding(out/'invocation.json')})
        code = child.wait()
        so.flush(); os.fsync(so.fileno()); se.flush(); os.fsync(se.fileno())
    write_once(out/'command.json', {'args': args, 'cwd': str(ROOT), 'pid': child.pid, 'exit_code': code,
        'invocation': binding(out/'invocation.json'), 'seconds': time.perf_counter()-start,
        'stdout': binding(out/'stdout.txt'), 'stderr': binding(out/'stderr.txt')})
    return code == 0


def controller(path):
    folder=path.parent
    m,f,b=read_job(path)
    if read(folder/'host-started.json')['pid'] != os.getppid():
        raise ValueError('Controller must be the actual host child')
    lock=folder/'controller-lock';lock.mkdir(exist_ok=True)
    with writer_lock(lock):
        if (folder/'controller-started.json').exists():raise ValueError('Single controller attempt; no restart or retry')
        write_once(folder/'controller-started.json',{'pid':os.getpid(),'at_unix_ns':time.time_ns()})
        verify_engine_manifest(Path(b['engine']['manifest_path']),Path(b['engine_root']))
        # Create the common parent before concurrent mkdir calls. Windows can
        # report a transient access denial when lanes race to create it.
        (folder/'shards').mkdir()
        def lane(shards):
            results=[]
            for s in shards:
                source_guard(f);p=folder/'shards'/f"{s['index']:04d}";p.mkdir()
                args=shard_args(m,f,folder,s)
                write_once(p/'invocation.json',{'args':args,'cwd':str(ROOT),'started_at_unix_ns':time.time_ns(),'attempt':1})
                execute(args,p);source_guard(f)
                c=json.loads((p/'command.json').read_text());ok=type(c['exit_code']) is int and c['exit_code']==0 and c['launch_error'] is None
                results.append({'index':s['index'],'command':binding(p/'command.json'),'exit_code':c['exit_code']})
                if not ok:break
            return results
        with ThreadPoolExecutor(max_workers=m['lanes']) as pool:
            futures=[pool.submit(lane,f['shards'][i::m['lanes']]) for i in range(m['lanes'])]
            results=sorted([r for future in futures for r in future.result()],key=lambda r:r['index'])
        ok=len(results)==len(f['shards']) and all(type(r['exit_code']) is int and r['exit_code']==0 for r in results)
        write_once(folder/'controller-result.json',{'schema':'exact-three-team-long-controller-result-v2','results':results,'execution_pass':ok})
        return ok


def invoke(phase,path,m):
    folder=path.parent;p=folder/(phase+'-invocation.json')
    args=[m['runtime']['python']['path'],'-u',str(CLI),phase,'--job',str(path)]
    write_once(p,{'args':args,'cwd':str(ROOT),'started_at_unix_ns':time.time_ns()});start=time.perf_counter()
    with (folder/(phase+'-stdout.txt')).open('xb') as so,(folder/(phase+'-stderr.txt')).open('xb') as se:
        child=subprocess.Popen(args,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=so,stderr=se)
        write_once(folder/(phase+'-child.json'),{'pid':child.pid,'invocation':binding(p)});code=child.wait()
        so.flush();os.fsync(so.fileno());se.flush();os.fsync(se.fileno())
    c={'invocation':binding(p),'pid':child.pid,'exit_code':code,'seconds':time.perf_counter()-start,
       'stdout':binding(folder/(phase+'-stdout.txt')),'stderr':binding(folder/(phase+'-stderr.txt'))}
    write_once(folder/(phase+'-command.json'),c);return c


def host(path):
    folder=path.parent
    m,_,_=read_job(path, launch_time=True)
    if read(folder/'capture-started.json')['pid'] != os.getppid():
        raise ValueError('Host must be the durably captured outer child')
    # The host owns the root lock through sealing; the controller owns a distinct
    # subordinate lock and releases it before the host hashes nested artifacts.
    with writer_lock(folder):
        read_job(path, launch_time=True)
        if (folder/'host-started.json').exists():raise ValueError('Single host attempt; no restart')
        write_once(folder/'host-started.json',{'pid':os.getpid(),'at_unix_ns':time.time_ns()})
        try:
            with AwakeRequest(record=lambda v:write_once(folder/('power-acquired.json' if v['active'] else 'power-released.json'),v)):
                run=invoke('run',path,m);assessment=invoke('assess',path,m)
            passed=type(run['exit_code']) is int and run['exit_code']==0 and type(assessment['exit_code']) is int and assessment['exit_code']==0
            a=None
            if passed:
                p=folder/'assessment/run-manifest.json';a=verify_manifest(p)
                passed=a['collection_integrity_pass'] is True and a['job']==binding(path)
            write_once(folder/'host-result.json',{'collection_integrity_pass':passed,'run_exit':run['exit_code'],
                'assessment_exit':assessment['exit_code'],'assessment':binding(folder/'assessment/run-manifest.json') if a else None,
                'statistical_validation_pass':bool(a and a['historical_family_pass'] and a['extension_validation_pass']),
                'admission':False,'complete_admission_certificate':False})
            seal_host(folder,{'schema':'exact-three-team-long-host-v2','job':binding(path),
                             'run_identity':m['run_identity'],'creation_claim':m['creation_claim'],
                             'capture_claim':capture_claim(path,m,required=True),
                             'collection_integrity_pass':passed,'admission':False,'complete_admission_certificate':False})
            return passed
        except BaseException as exc:
            write_once(folder/'host-error.json',{'error':type(exc).__name__+': '+str(exc),'at_unix_ns':time.time_ns()})
            raise
