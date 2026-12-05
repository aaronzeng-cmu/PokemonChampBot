"""Durable, single-writer diagnostic execution over an immutable preparation.

Completed shards resume without another simulator call. Failures, interruptions
and recovered final records remain visible. This revision has no admission path.
The journal is a corruption/order detector, not a signature or trusted approval.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from config.regulation import REGULATION
from .campaign_preparation import (SOURCES as PREPARATION_SOURCES, binding,
                                   fresh_output, read_preparation as read_legacy_preparation)
from .closed_driver import strict_json
from .provenance import canonical_bytes, digest, file_hash

ROOT = Path(__file__).resolve().parents[3]
SOURCES = PREPARATION_SOURCES + ('src/doubles/selfplay/campaign_execution.py',
    'scripts/run_selfplay_campaign.py', 'config/selfplay/campaign_execution.json',
    'scripts/selfplay_moonblast_policy.js', 'config/regulation.py')

def read_preparation(path):
    if strict_json(path).get('schema')=='reviewed-campaign-preparation-v1':
        from .production_campaign import read_preparation as reader
        return reader(path)
    return read_legacy_preparation(path)


def specification():
    d = strict_json(ROOT/'config/selfplay/campaign_execution.json')
    if (d['schema'] != 'diagnostic-campaign-execution-v1'
            or type(d['maximum_attempts_per_shard']) is not int
            or d['maximum_attempts_per_shard'] != 2 or d['outer_wall_timeout'] is not None
            or d['reference_child_timeout_seconds'] != 1800
            or d['admission_campaign_allowed'] is not False or d['admission'] is not False):
        raise ValueError('Diagnostic execution specification drift')
    return d


def write_once(path, value):
    """No replacement of a prior invocation, result or source binding."""
    with path.open('xb') as f:
        f.write(canonical_bytes(value) + b'\n')
        f.flush()
        os.fsync(f.fileno())


@contextmanager
def writer_lock(folder):
    """OS-owned lock releases on process death; never remove a competing lock."""
    with (folder/'.writer.lock').open('a+b') as f:
        if f.seek(0, os.SEEK_END) == 0:
            f.write(b'\0'); f.flush()
        f.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError('Another writer owns this diagnostic session') from exc
        try:
            yield
        finally:
            f.seek(0)
            if os.name == 'nt':
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def runtime():
    """Bind actual interpreter/Node and inherited switches without dumping PATH."""
    node = shutil.which('node')
    if not node:
        raise ValueError('Node executable required')
    switches = {k: v for k, v in os.environ.items()
                if k.upper() in {'PATH','PATHEXT','CONDA_PREFIX'}
                or k.upper().startswith(('PYTHON','NODE','SELFPLAY_'))}
    if os.environ.get('NODE_OPTIONS') or os.environ.get('NODE_PATH'):
        raise ValueError('Unbound Node injection/search switches rejected')
    if sys.version_info[:2] != (3, 11) or Path(sys.prefix).name != 'PokemonChampBot':
        raise ValueError('PokemonChampBot Python 3.11 environment required')
    return {'python': binding(Path(sys.executable)), 'python_version': sys.version,
            'node': binding(Path(node)), 'inherited_switches_sha256': digest(switches),
            'bound_environment_keys': sorted(switches)}


def create(out, preparation):
    from scripts.audit_selfplay_admission import verify_manifest
    out = fresh_output(out)
    prepared, schedule = read_preparation(preparation)
    policy, execution_runtime = specification(), runtime()
    out.mkdir(parents=True)
    catalog = []
    for i, shard in enumerate(prepared['shards']):
        p = Path(prepared['artifacts'][shard['schedule']]['path'])
        catalog.append({'index': i, 'schedule': binding(p), 'ids': shard['ids']})
    for name in SOURCES:
        p = out/'source'/name; p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, p)
    write_once(out/'catalog.json', catalog)
    payload = {'schema': 'diagnostic-campaign-session-v1', 'format_id': REGULATION.doubles_format,
        'created_at_unix_ns': time.time_ns(), 'preparation': binding(preparation),
        'build': prepared['build'], 'scheduled_games': len(schedule['games']),
        'runtime': execution_runtime, 'maximum_attempts_per_shard': 1 if prepared['schema']=='reviewed-campaign-preparation-v1' else policy['maximum_attempts_per_shard'],
        'comparator': 'reviewed-production' if prepared['schema']=='reviewed-campaign-preparation-v1' else 'legacy-diagnostic',
        'admission_campaign_allowed': False, 'complete_supported_domain_contract': False,
        'native_training_teams_admitted': 0, 'admission_games': 0, 'admission_boundaries': 0,
        'artifacts': {p.relative_to(out).as_posix(): binding(p) for p in out.rglob('*') if p.is_file()}}
    path = out/'run-manifest.json'
    write_once(path, {**payload, 'manifest_sha256': digest(payload)})
    verify_manifest(path)
    # Only the journal and attempt directories grow; the header stays immutable.
    with (out/'events.jsonl').open('xb') as f:
        f.flush(); os.fsync(f.fileno())
    return path


def read_header(path):
    from scripts.audit_selfplay_admission import verify_manifest
    from scripts.audit_selfplay_transitions import source_check
    path = path.resolve()
    if not path.is_relative_to(ROOT/'tmp'):
        raise ValueError('Workspace tmp session required')
    m = verify_manifest(path)
    if any('source/'+name not in m['artifacts'] for name in SOURCES) or 'catalog.json' not in m['artifacts']:
        raise ValueError('Complete execution implementation/catalog bindings required')
    if (m['schema'] != 'diagnostic-campaign-session-v1'
            or m['format_id'] != REGULATION.doubles_format
            or m['admission_campaign_allowed'] is not False
            or m['complete_supported_domain_contract'] is not False
            or any(m[k] != 0 for k in ('native_training_teams_admitted','admission_games','admission_boundaries'))
            or m['maximum_attempts_per_shard'] != (1 if m.get('comparator')=='reviewed-production' else specification()['maximum_attempts_per_shard'])):
        raise ValueError('Diagnostic session cannot be promoted')
    source_check(m)
    if m['runtime'] != runtime():
        raise ValueError('Execution runtime/environment changed')
    p = Path(m['preparation']['path'])
    if file_hash(p) != m['preparation']['sha256']:
        raise ValueError('Session preparation changed')
    prepared, schedule = read_preparation(p)
    expected_comparator='reviewed-production' if prepared['schema']=='reviewed-campaign-preparation-v1' else 'legacy-diagnostic'
    if m.get('comparator','legacy-diagnostic')!=expected_comparator:raise ValueError('Unbound session comparator')
    catalog = strict_json(path.parent/'catalog.json')
    expected = [{'index': i, 'schedule': binding(Path(prepared['artifacts'][s['schedule']]['path'])),
                 'ids': s['ids']} for i, s in enumerate(prepared['shards'])]
    if (catalog != expected or m['build'] != prepared['build']
            or m['scheduled_games'] != len(schedule['games'])):
        raise ValueError('Session catalog/build changed')
    return m, catalog


def read_events(path, header_sha):
    return decode_events(path.read_bytes(), header_sha)


def decode_events(data, header_sha):
    result, previous = [], header_sha
    for index, line in enumerate(data.splitlines(keepends=True)):
        try:
            e = json.loads(line)
            body = {k: v for k, v in e.items() if k != 'event_sha256'}
            valid = (canonical_bytes(e)+b'\n' == line and type(e['sequence']) is int
                     and e['sequence'] == index and e['previous_sha256'] == previous
                     and e['event_sha256'] == digest(body))
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ValueError('Corrupt/torn execution journal; preserve it for inspection') from exc
        if not valid:
            raise ValueError('Execution journal order, content or prefix changed')
        result.append(e); previous = e['event_sha256']
    return result


def append_event(path, header_sha, events, kind, shard, attempt, details):
    body = {'sequence': len(events), 'previous_sha256': events[-1]['event_sha256'] if events else header_sha,
            'kind': kind, 'shard': shard, 'attempt': attempt, 'details': details,
            'at_unix_ns': time.time_ns()}
    e = {**body, 'event_sha256': digest(body)}
    with path.open('ab') as f:
        f.write(canonical_bytes(e)+b'\n'); f.flush(); os.fsync(f.fileno())
    return e


def reduce_events(events, catalog, maximum_attempts):
    """Strict state machine: start -> finish/recover; never discard a failure."""
    shards = {s['index']: [] for s in catalog}
    running = None
    for e in events:
        shard, attempt = e['shard'], e['attempt']
        if type(shard) is not int or shard not in shards or type(attempt) is not int:
            raise ValueError('Unknown shard/attempt in journal')
        rows = shards[shard]
        if e['kind'] == 'started':
            if (running is not None or attempt != len(rows)+1 or attempt > maximum_attempts
                    or any(r['status'] == 'succeeded' for r in rows)):
                raise ValueError('Concurrent, repeated, excess or post-success attempt')
            running = (shard, attempt)
            rows.append({'attempt': attempt, 'status': 'running', 'start': e})
        elif e['kind'] in ('finished','recovered'):
            if running != (shard, attempt):
                raise ValueError('Unmatched terminal execution event')
            if e['details'].get('outcome') not in ('succeeded','failed'):
                raise ValueError('Unknown execution outcome')
            rows[-1].update(status=e['details']['outcome'], end=e, recovered=e['kind']=='recovered')
            running = None
        else:
            raise ValueError('Unknown execution journal event')
    return shards, running


def attempt_folder(folder, shard, attempt):
    # Callers first validate these as indices in the immutable catalog.
    return folder/'attempts'/f'shard-{shard:04d}-attempt-{attempt:02d}'


def validate_result(path, row, build):
    from scripts.audit_selfplay_admission import verify_manifest
    from scripts.check_selfplay_campaign_statistics import validate_run
    m = verify_manifest(path)
    rows = strict_json(Path(m['artifacts']['schedule.json']['path']))['games']
    expected = strict_json(Path(row['schedule']['path']))['games']
    if rows != expected:
        raise ValueError('Child substituted the frozen shard')
    validate_run(m, rows, build)
    return m


def command_for(header, row, attempt):
    script='scripts/check_selfplay_production_campaign.py' if header.get('comparator')=='reviewed-production' else 'scripts/check_selfplay_campaign.py'
    return [header['runtime']['python']['path'], '-u', str(ROOT/script),
            '--build', header['build']['path'], '--schedule', row['schedule']['path'],
            '--out', str(attempt/'result')]


def read_command(folder, header, row, start_event):
    invocation_path, command_path = folder/'invocation.json', folder/'command.json'
    if binding(invocation_path) != start_event['details']['invocation']:
        raise ValueError('Invocation changed after attempt start')
    invocation, command = strict_json(invocation_path), strict_json(command_path)
    args = command_for(header, row, folder)
    if (invocation['args'] != args or invocation['cwd'] != str(ROOT)
            or invocation['runtime'] != header['runtime'] or command['invocation'] != binding(invocation_path)
            or command['stdout'] != binding(folder/'stdout.txt')
            or command['stderr'] != binding(folder/'stderr.txt')):
        raise ValueError('Child command/log provenance changed')
    code = command['exit_code']
    if code is not None and type(code) is not int:
        raise ValueError('Invalid child exit status')
    return command


def check_record(folder, header, row, start_event):
    """Validate the exit record against the pre-spawn invocation, files and result."""
    command = read_command(folder, header, row, start_event)
    code = command['exit_code']
    error, m = command.get('launch_error'), None
    if code == 0 and not error:
        try:
            m = validate_result(folder/'result/run-manifest.json', row, header['build'])
        except (ValueError, KeyError, OSError) as exc:
            error = type(exc).__name__ + ': ' + str(exc)
    outcome = 'succeeded' if code == 0 and not error and m is not None else 'failed'
    failed_files = {p.relative_to(folder).as_posix(): binding(p) for p in (folder/'result').rglob('*') if p.is_file()} if outcome=='failed' else {}
    return {'command': binding(folder/'command.json'), 'outcome': outcome,
            'result': binding(folder/'result/run-manifest.json') if m else None,
            'retained_failure_files': failed_files,
            'validation_error': error,
            'child_exit_code': code}


def audit_attempts(folder, header, catalog, events, *, deep=True):
    shards, running = reduce_events(events, catalog, header['maximum_attempts_per_shard'])
    for index, attempts in shards.items():
        for a in attempts:
            p = attempt_folder(folder, index, a['attempt'])
            if binding(p/'invocation.json') != a['start']['details']['invocation']:
                raise ValueError('Recorded invocation changed')
            if a['status'] != 'running':
                recorded = a['end']['details']
                command = read_command(p, header, catalog[index], a['start'])
                if (binding(p/'command.json') != recorded['command']
                        or command['exit_code'] != recorded['child_exit_code']
                        or recorded['result'] is not None and binding(p/'result/run-manifest.json') != recorded['result']):
                    raise ValueError('Completed attempt/validation evidence changed')
                if deep and check_record(p, header, catalog[index], a['start']) != recorded:
                    raise ValueError('Completed attempt/validation evidence changed')
    return shards, running


def execute(args, folder):
    """Stream both outputs to retained files, preserving partial output on interruption.

    No outer wall watchdog is promised. The pinned comparator bounds its Node
    reference child to 1800 s and its native work by the frozen cases/row caps.
    A killed parent leaves a running journal entry; it is never silently retried.
    """
    start = time.perf_counter()
    error, code = None, None
    with (folder/'stdout.txt').open('xb') as stdout, (folder/'stderr.txt').open('xb') as stderr:
        try:
            code = subprocess.run(args, cwd=ROOT, stdout=stdout, stderr=stderr, check=False).returncode
        except OSError as exc:
            error = type(exc).__name__ + ': ' + str(exc)
        stdout.flush(); os.fsync(stdout.fileno()); stderr.flush(); os.fsync(stderr.fileno())
    write_once(folder/'command.json', {'invocation': binding(folder/'invocation.json'),
        'exit_code': code, 'launch_error': error, 'seconds': time.perf_counter()-start,
        'stdout': binding(folder/'stdout.txt'), 'stderr': binding(folder/'stderr.txt')})


def run(path, shard):
    path = session_path(path); folder = path.parent
    with writer_lock(folder):
        header, catalog = read_header(path)
        if type(shard) is not int or not 0 <= shard < len(catalog):
            raise ValueError('Frozen shard index required')
        journal = folder/'events.jsonl'
        events = read_events(journal, header['manifest_sha256'])
        shards, running = audit_attempts(folder, header, catalog, events, deep=False)
        if running is not None:
            raise ValueError('Unfinished recorded attempt blocks execution; inspect/reconcile it first')
        successful = next((a for a in shards[shard] if a['status']=='succeeded'), None)
        if successful:
            return {'reused': True, 'new_game_credit': 0, 'result': successful['end']['details']['result']}
        attempt = len(shards[shard])+1
        if attempt > header['maximum_attempts_per_shard']:
            raise ValueError('Frozen diagnostic attempt limit reached')
        p = attempt_folder(folder, shard, attempt)
        p.mkdir(parents=True, exist_ok=False)
        args = command_for(header, catalog[shard], p)
        write_once(p/'invocation.json', {'args': args, 'cwd': str(ROOT), 'runtime': header['runtime'],
                   'started_at_unix_ns': time.time_ns(), 'outer_wall_timeout': None})
        start = append_event(journal, header['manifest_sha256'], events, 'started', shard, attempt,
                             {'invocation': binding(p/'invocation.json')})
        execute(args, p)
        # Re-check all frozen inputs after execution, before recording success.
        read_header(path)
        details = check_record(p, header, catalog[shard], start)
        append_event(journal, header['manifest_sha256'], events+[start], 'finished', shard, attempt, details)
        return {'reused': False, 'outcome': details['outcome'], 'result': details['result'],
                'new_game_credit': 0, 'admission_games': 0}


def reconcile(path):
    path = session_path(path); folder = path.parent
    with writer_lock(folder):
        header, catalog = read_header(path)
        journal = folder/'events.jsonl'; events = read_events(journal, header['manifest_sha256'])
        shards, running = audit_attempts(folder, header, catalog, events, deep=False)
        if running is None:
            raise ValueError('No unfinished recorded attempt')
        shard, attempt = running; p = attempt_folder(folder, shard, attempt)
        if not (p/'command.json').is_file():
            raise ValueError('No durable exit record; cannot infer child completion or rerun safely')
        details = check_record(p, header, catalog[shard], shards[shard][-1]['start'])
        append_event(journal, header['manifest_sha256'], events, 'recovered', shard, attempt, details)
        return {'recovered': True, 'outcome': details['outcome'], 'clean_execution': False}


def status(path):
    path = session_path(path); folder = path.parent
    with writer_lock(folder):
        header, catalog = read_header(path)
        events = read_events(folder/'events.jsonl', header['manifest_sha256'])
        shards, running = audit_attempts(folder, header, catalog, events)
        completed, failures, recoveries = [], [], []
        for index, attempts in shards.items():
            for a in attempts:
                if a['status']=='failed': failures.append([index,a['attempt']])
                if a.get('recovered'): recoveries.append([index,a['attempt']])
                if a['status']=='succeeded':
                    m = strict_json(Path(a['end']['details']['result']['path']))
                    completed.append({'shard': index, 'result': a['end']['details']['result'],
                                      'games': m['complete_diagnostic_games'],
                                      'boundaries': m['projected_boundaries'],
                                      'unique_words': m['unique_post_entry_words']})
        return {'schema': 'diagnostic-campaign-execution-status-v1', 'session': binding(path),
            'journal': binding(folder/'events.jsonl'), 'tail_sha256': events[-1]['event_sha256'] if events else header['manifest_sha256'],
            'events': len(events), 'completed_shards': completed, 'failed_attempts': failures,
            'recovered_attempts': recoveries, 'unfinished_attempt': list(running) if running else None,
            'all_shards_complete': len(completed)==len(catalog),
            'clean_execution': not failures and not recoveries and running is None,
            'diagnostic_games': sum(c['games'] for c in completed),
            'diagnostic_boundaries': sum(c['boundaries'] for c in completed),
            'unique_words': sum(c['unique_words'] for c in completed),
            'admission_campaign_allowed': False, 'native_training_teams_admitted': 0,
            'complete_supported_domain_contract': False, 'admission_games': 0,
            'admission_boundaries': 0, 'strength': 'unmeasured'}


def admission_preflight(path):
    status(path)
    raise ValueError('Pending independent connected-source/rare-gate review; diagnostic execution never authorizes admission')


def session_path(path):
    path = path.resolve()
    if not path.is_relative_to(ROOT/'tmp') or path.name != 'run-manifest.json' or not path.is_file():
        raise ValueError('Existing workspace tmp session header required')
    return path


def inspect(path):
    """Nonmutating live journal prefix; deliberately not a deep evidence audit."""
    import hashlib
    path = session_path(path)
    header, catalog = read_header(path)
    data = (path.parent/'events.jsonl').read_bytes()
    events = decode_events(data, header['manifest_sha256'])
    shards, running = reduce_events(events, catalog, header['maximum_attempts_per_shard'])
    return {'schema':'diagnostic-execution-live-prefix-v1', 'journal_prefix_sha256':hashlib.sha256(data).hexdigest(),
            'events':len(events), 'unfinished_attempt':list(running) if running else None,
            'shard_statuses':{str(i):[a['status'] for a in rows] for i,rows in shards.items()},
            'deep_evidence_verified':False, 'admission_campaign_allowed':False,
            'native_training_teams_admitted':0, 'admission_games':0, 'admission_boundaries':0}
