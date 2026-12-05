"""Fresh validation over immutable diagnostic machinery and a separate acceptance.

Old headers/flags remain diagnostic. Only the final complete assessment can
certify this frozen validation; it never changes the team corpus or trains.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import random
import shutil
import threading
import time

from config.regulation import REGULATION
from . import campaign_execution as execution
from .accepted_contract import SPEC, read_contract, validate_document
from .archive_statistics_contract import pinned_dependencies
from .campaign_preparation import binding, fresh_output, prepare, seal, validate_schedule
from .campaign_statistics import evaluate, sample
from .closed_driver import strict_json
from .provenance import digest, file_hash, write_json

ROOT = Path(__file__).resolve().parents[3]
PLAN = 'config/selfplay/admission_campaign.json'
SOURCES = (PLAN, 'src/doubles/selfplay/admission_campaign.py',
           'scripts/validate_selfplay_campaign.py', 'tests/selfplay/test_admission_campaign.py',
           'src/doubles/selfplay/execution_host.py', 'scripts/host_selfplay_campaign.py',
           'tests/selfplay/test_execution_host.py')


def plan():
    p = strict_json(ROOT / PLAN)
    if (p['schema'] != 'fresh-accepted-campaign-plan-v1'
            or p['games'] != 6144 or p['template_repetitions'] != 96
            or p['lanes'] != 2 or p['shard_size'] != 16
            or p['project_seed'] != 2026101802 or p['campaign_tag'] != 'p3ah' or p['minimum_free_bytes'] != 2**35
            or p['training_admitted'] is not False
            or file_hash(SPEC) != p['accepted_contract_sha256']):
        raise ValueError('Frozen campaign plan/accepted contract changed')
    return p


def historical_schedules():
    """Inventory schedule-like JSON in all existing tmp evidence, before outcomes.

    Skip large reference streams, engines, build/test caches and copied sources.
    Include selected/search schedules and nested review/session schedules.
    """
    found = []
    for base, dirs, names in os.walk(ROOT / 'tmp'):
        dirs[:] = [n for n in dirs if n not in ('source', 'engine', 'node_modules', '.git', '__pycache__')
                   and not n.startswith(('pytest-', 'rust-', 'target'))]
        for n in names:
            if n.endswith('.json') and ('schedule' in n.lower() or n.startswith('shard-')):
                path = Path(base) / n
                d = strict_json(path)
                if isinstance(d, dict) and isinstance(d.get('games'), list):
                    found.append((path, d['games']))
    return sorted(found)


def collect_seeds(schedules):
    constructors, policies = set(), set()
    for _, rows in schedules:
        for row in rows:
            if isinstance(row, dict):
                seed = row.get('construction_seed')
                if isinstance(seed, list) and len(seed) == 4 and all(type(x) is int for x in seed):
                    constructors.add(tuple(seed))
                if type(row.get('seed')) is int:
                    policies.add(row['seed'])
    return constructors, policies


def new_schedule(template, p, used_constructors, used_policies):
    rng = random.Random(p['project_seed']); rows = []
    constructors, policies = set(used_constructors), set(used_policies)
    for i in range(p['games']):
        row = json.loads(json.dumps(template['games'][i % len(template['games'])]))
        while True:
            c = tuple(rng.randrange(65536) for _ in range(4))
            if c not in constructors: break
        constructors.add(c)
        while True:
            s = rng.randrange(2**32)
            if s not in policies: break
        policies.add(s)
        row.update(id=f"{p['campaign_tag']}-admission-{i:05d}", construction_seed=list(c), seed=s)
        rows.append(row)
    return validate_schedule({**template, 'origin': 'Fresh frozen validation; no historical sample credit', 'games': rows})


def copy_sources(out, names):
    for n in sorted(names):
        dest = out / 'source' / n
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(ROOT / n, dest)


def seal_freeze(out, payload):
    # Session attempt directories and journals grow. Their immutable headers
    # bind catalog/sources, and final assessment binds the completed journals.
    artifacts = {p.relative_to(out).as_posix(): binding(p) for p in out.rglob('*')
                 if p.is_file() and not any(part.endswith('-session') for part in p.relative_to(out).parts)}
    payload = {**payload, 'artifacts':artifacts}
    execution.write_once(out/'run-manifest.json', {**payload,'manifest_sha256':digest(payload)})
    return out/'run-manifest.json'


def freeze(out):
    out = fresh_output(out); p = plan(); accepted = read_contract()
    template = strict_json(ROOT / p['template']); validate_schedule(template)
    if len(template['games']) * p['template_repetitions'] != p['games']:
        raise ValueError('Fixed template allocation changed')
    history = historical_schedules(); constructors, policies = collect_seeds(history)
    schedule = new_schedule(template, p, constructors, policies)
    out.mkdir()
    write_json(out / 'schedule.json', schedule)
    write_json(out / 'historical-seeds.json', {
        'schedules': [binding(path) for path, _ in history],
        'constructor_seeds': sorted(map(list, constructors)), 'policy_seeds': sorted(policies),
        'scan_scope': 'All tmp schedule/shard JSON outside source/engine/build/test caches; actual schedule rows only'})
    write_json(out / 'accepted-contract.json', accepted)
    build = ROOT / accepted['inputs']['build']['path']; lanes = []
    for lane in range(p['lanes']):
        # Whole contiguous shards alternate lanes; full global order is retained.
        lane_rows = [r for i, r in enumerate(schedule['games']) if (i // p['shard_size']) % p['lanes'] == lane]
        path = out / f'lane-{lane}-schedule.json'; write_json(path, {**schedule, 'games': lane_rows})
        prep = prepare(out / f'lane-{lane}-preparation', build, path, p['shard_size'])
        session = execution.create(out / f'lane-{lane}-session', prep)
        lanes.append(binding(session))
    validate_document(accepted)
    copy_sources(out, set(accepted['sources']) | set(SOURCES))
    return seal_freeze(out, {'schema': 'frozen-accepted-validation-campaign-v1', 'format_id': REGULATION.doubles_format,
        'accepted_contract': binding(SPEC), 'plan': p, 'template': binding(ROOT / p['template']),
        'build': binding(build), 'lanes': lanes, 'scheduled_games': p['games'],
        'requirements': accepted['requirements'], 'frozen_at_unix_ns': time.time_ns(),
        'stopping_rule': p['stopping_rule'], 'source': {n: file_hash(ROOT/n) for n in set(accepted['sources']) | set(SOURCES)},
        'historical_admission_credit': 0, 'training_admitted': False,
        'complete_admission_certificate': False, 'native_training_teams_admitted': 0})


def read_freeze(path):
    from scripts.audit_selfplay_admission import verify_manifest
    path = path.resolve()
    m = verify_manifest(path); p = plan()
    if (m['schema'] != 'frozen-accepted-validation-campaign-v1' or m['plan'] != p
            or m['format_id'] != REGULATION.doubles_format or m['accepted_contract'] != binding(SPEC)
            or m['scheduled_games'] != p['games'] or m['training_admitted'] is not False
            or m['complete_admission_certificate'] is not False or m['historical_admission_credit'] != 0):
        raise ValueError('Campaign freeze drift/promotion')
    accepted = validate_document(strict_json(path.parent/'accepted-contract.json'))
    if (m['requirements'] != accepted['requirements'] or set(m['source']) != set(accepted['sources']) | set(SOURCES)
            or m['build'] != binding(ROOT/accepted['inputs']['build']['path'])
            or m['template'] != binding(ROOT/p['template'])):
        raise ValueError('Missing accepted requirements/source bindings')
    for n, sha in m['source'].items():
        if file_hash(ROOT/n) != sha: raise ValueError('Frozen implementation changed: '+n)
    schedule = validate_schedule(strict_json(path.parent/'schedule.json'))
    h = strict_json(path.parent/'historical-seeds.json')
    constructors = {tuple(c) for c in h['constructor_seeds']}; policies = set(h['policy_seeds'])
    if schedule != new_schedule(strict_json(Path(m['template']['path'])), p, constructors, policies):
        raise ValueError('Frozen schedule differs from predeclared seed/template generation')
    flat = []
    for i, lane in enumerate(m['lanes']):
        lane_path = Path(lane['path'])
        if lane_path != path.parent/f'lane-{i}-session/run-manifest.json': raise ValueError('External lane substitution')
        if binding(lane_path) != lane: raise ValueError('Session header changed')
        header, catalog = execution.read_header(lane_path)
        rows = [r for entry in catalog for r in strict_json(Path(entry['schedule']['path']))['games']]
        expected = [r for j,r in enumerate(schedule['games']) if (j//p['shard_size'])%p['lanes']==i]
        if rows != expected or header['build'] != m['build']: raise ValueError('Lane schedule/build substitution')
        flat.extend(rows)
    if len(m['lanes']) != p['lanes'] or len(flat) != m['scheduled_games']: raise ValueError('Lane coverage changed')
    return m, schedule


def check_lane_events(events, catalog):
    shards, running = execution.reduce_events(events, catalog, 1)
    starts = [e['shard'] for e in events if e['kind']=='started']
    if starts != list(range(len(starts))): raise ValueError('Out-of-order or replaced shard')
    if running is not None or any(a['status']!='succeeded' or a.get('recovered') for rows in shards.values() for a in rows):
        raise ValueError('Failure/recovery/unfinished attempt blocks new campaign execution')
    return len(starts)


def ordered_single_attempts(events):
    starts = [e for e in events if e['kind']=='started']
    return ([e['shard'] for e in starts] == list(range(len(starts)))
            and all(e['attempt']==1 for e in starts))


def run(path):
    """Two local lanes, each single-writer; no reruns or substitute shards."""
    path = path.resolve()
    with execution.writer_lock(path.parent):
        m, _ = read_freeze(path); read_contract()
        stopped = threading.Event(); progress = threading.Lock()
        for row in m['lanes']:
            session=Path(row['path']); header,catalog=execution.read_header(session)
            check_lane_events(execution.read_events(session.parent/'events.jsonl',header['manifest_sha256']),catalog)
        def lane_body(row):
            session = Path(row['path']); header, catalog = execution.read_header(session)
            events = execution.read_events(session.parent/'events.jsonl', header['manifest_sha256'])
            first = check_lane_events(events, catalog)
            for i in range(first, len(catalog)):
                if stopped.is_set(): return
                if shutil.disk_usage(ROOT).free < m['plan']['minimum_free_bytes']:
                    stopped.set(); raise ValueError('Frozen free-disk reserve reached; no shard launched')
                validate_document(strict_json(path.parent/'accepted-contract.json'))
                for n in SOURCES:
                    if file_hash(ROOT/n)!=m['source'][n]:
                        stopped.set(); raise ValueError('Campaign implementation changed before next shard')
                result = execution.run(session, i)
                if result.get('outcome') != 'succeeded': stopped.set()
                with progress:
                    print(json.dumps({'lane':session.parent.name,'shard':i,**result}),flush=True)
                if stopped.is_set(): return
        def lane_worker(row):
            try: lane_body(row)
            except BaseException:
                stopped.set(); raise
        try:
            with ThreadPoolExecutor(max_workers=m['plan']['lanes']) as workers:
                futures = [workers.submit(lane_worker, row) for row in m['lanes']]
                for f in futures: f.result()
        except BaseException:
            stopped.set(); raise
        if stopped.is_set(): raise ValueError('Campaign stopped after retained failure; no retry allowed')


def decision(requirements, statuses, statistics):
    complete = all(s['all_shards_complete'] for s in statuses)
    clean = all(s['clean_execution'] for s in statuses)
    games = sum(s['diagnostic_games'] for s in statuses); boundaries = sum(s['diagnostic_boundaries'] for s in statuses)
    reasons = []
    if not complete: reasons.append('incomplete-frozen-schedule')
    if not clean: reasons.append('failed-recovered-or-unfinished-attempt')
    if not all(s.get('ordered_single_attempts',False) for s in statuses): reasons.append('execution-order-or-attempt-count')
    if games < requirements['full_games']: reasons.append('full-game-floor')
    if boundaries < requirements['boundaries']: reasons.append('boundary-floor')
    if statistics is None or not statistics['ordinary_family_pass']: reasons.append('ordinary-family-gates')
    return {'campaign_pass':not reasons,'failure_reasons':reasons,'validation_games':games,'validation_boundaries':boundaries}


def assess(path, out):
    from scripts.audit_selfplay_admission import verify_manifest
    from scripts.check_selfplay_campaign_statistics import validate_run
    from scripts.check_selfplay_gen5 import references
    out = fresh_output(out)
    with execution.writer_lock(path.parent):
        m, schedule = read_freeze(path); accepted = read_contract()
        journal_paths = [Path(row['path']).parent/'events.jsonl' for row in m['lanes']]
        journal_bindings = [binding(p) for p in journal_paths]
        statuses = [execution.status(Path(row['path'])) for row in m['lanes']]
        for row,s in zip(m['lanes'],statuses,strict=True):
            session=Path(row['path']);header,_=execution.read_header(session)
            s['ordered_single_attempts']=ordered_single_attempts(execution.read_events(session.parent/'events.jsonl',header['manifest_sha256']))
        runs = [row['result'] for s in statuses for row in s['completed_shards']]
        stat = None; samples = []; guard = None
        if all(s['all_shards_complete'] and s['clean_execution'] for s in statuses):
            manifests = [verify_manifest(Path(row['path'])) for row in runs]
            guard = pinned_dependencies(manifests)
            for result in manifests:
                rows = strict_json(Path(result['artifacts']['schedule.json']['path']))['games']
                validate_run(result, rows, m['build'])
                for row, game in zip(rows, references(Path(result['artifacts']['reference.jsonl']['path'])), strict=True):
                    if row['id'] != game['id']: raise ValueError('Reference record substituted')
                    samples.append(sample(game))
            positions = {r['id']:i for i,r in enumerate(schedule['games'])}
            if len(samples)!=len(positions) or {s['id'] for s in samples}!=set(positions): raise ValueError('Missing/duplicate campaign samples')
            samples.sort(key=lambda s:positions[s['id']]); stat = evaluate(samples)
            if (stat['games'],stat['boundaries']) != (sum(s['diagnostic_games'] for s in statuses),sum(s['diagnostic_boundaries'] for s in statuses)):
                raise ValueError('Statistical/full comparison totals disagree')
            if pinned_dependencies(manifests) != guard: raise ValueError('Statistical dependencies changed during assessment')
        validate_document(accepted); read_freeze(path)
        if [binding(p) for p in journal_paths]!=journal_bindings: raise ValueError('Execution changed during assessment')
        verdict = decision(m['requirements'], statuses, stat)
        out.mkdir(); write_json(out/'execution-status.json',statuses); write_json(out/'samples.json',samples)
        write_json(out/'statistics.json',stat); write_json(out/'statistical-provenance.json',guard)
        copy_sources(out, set(m['source']))
        payload = {'schema':'accepted-frozen-campaign-assessment-v1','campaign':binding(path),
            'accepted_contract':binding(SPEC),'requirements':m['requirements'],**verdict,
            'ordinary_null':'ideal_iid_diagnostic_only','historical_admission_credit':0,
            'complete_admission_certificate':verdict['campaign_pass'], 'native_training_teams_admitted':0,
            'training_admitted':False,'strength':'unmeasured','runs':runs,
            'journals':journal_bindings,
            'failed_attempts':[s['failed_attempts'] for s in statuses],
            'recovered_attempts':[s['recovered_attempts'] for s in statuses]}
        return seal(out,payload)
