"""Freeze and reconcile diagnostic shards before an independently reviewed gate.

Pending preparation is deliberately not an accepted admission contract. This
revision cannot start or certify admission, even if a caller flips output flags.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

from config.regulation import REGULATION
from .closed_driver import strict_json, validate_schedule as base_validate
from .campaign_statistics import DESIGN, specification as statistics_specification, nominal_requirements
from .provenance import digest, file_hash, write_json

ROOT = Path(__file__).resolve().parents[3]
SOURCES = ('src/doubles/selfplay/campaign_preparation.py',
           'src/doubles/selfplay/campaign_statistics.py',
           'config/selfplay/campaign_driver.json', 'config/selfplay/campaign_statistics.json',
           'scripts/check_selfplay_campaign.py', 'scripts/prepare_selfplay_campaign.py',
           'scripts/check_selfplay_campaign_statistics.py', 'scripts/selfplay_campaign_driver.js',
           'scripts/selfplay_campaign_oracle.js', 'scripts/selfplay_campaign_policy.js')


def specification():
    from .flinch_audit import contract
    old = contract()
    c = strict_json(ROOT / 'config/selfplay/campaign_driver.json')
    expected = {**old, 'schema': 'campaign-gen5-driver-v1',
                'policies': ['burn', 'freeze', 'contact', 'terrain', 'moonblast'],
                'argument': 'Public-view composition of unchanged coverage and Moonblast policies; full flinch/Gen5 comparisons. Diagnostic preparation only; independent source and rare-cell review remains pending.'}
    if c != expected:
        raise ValueError('Campaign driver drift')
    return c


def validate_schedule(s):
    s = base_validate(s, contract=specification(), design_sha=file_hash(DESIGN))
    # Different labels/choice seeds cannot turn a repeated generator seed into
    # an independent sample. Keep the entire prepared schedule unique.
    seeds = [tuple(r['construction_seed']) for r in s['games']]
    if len(set(seeds)) != len(seeds):
        raise ValueError('Repeated constructor seed in prepared schedule')
    return s


def preflight(build_path, schedule_path):
    from .corpus import verify_engine_manifest
    from scripts.audit_selfplay_admission import verify_manifest
    from scripts.audit_selfplay_transitions import source_check
    s = validate_schedule(strict_json(schedule_path))
    if file_hash(build_path) != specification()['foundation_build_sha256']:
        raise ValueError('Exact campaign foundation required')
    b = verify_manifest(build_path)
    source_check(b)
    if (b['format_id'] != REGULATION.doubles_format
            or b.get('flinch_audit_extension') != 'native-flinch-application-audit-v1'
            or b['native_training_teams_admitted'] or b['complete_supported_domain_contract']):
        raise ValueError('Wrong regulation or admission state')
    verify_engine_manifest(Path(b['engine']['manifest_path']), Path(b['engine_root']))
    return s, b


def binding(path):
    return {'path': str(path.resolve()), 'sha256': file_hash(path)}


def fresh_output(path):
    path = path.resolve()
    if path.exists() or not path.is_relative_to(ROOT / 'tmp'):
        raise ValueError('Fresh workspace tmp output required')
    return path


def seal(out, payload):
    payload = {**payload, 'artifacts': {p.relative_to(out).as_posix(): binding(p)
                for p in out.rglob('*') if p.is_file()}}
    write_json(out / 'run-manifest.json', {**payload, 'manifest_sha256': digest(payload)})
    return out / 'run-manifest.json'


def prepare(out, build, schedule, shard_size=64):
    from scripts.audit_selfplay_admission import verify_manifest
    from scripts.audit_selfplay_transitions import source_check
    out = fresh_output(out)
    if type(shard_size) is not int or not 1 <= shard_size <= 256:
        raise ValueError('Shard size must be 1..256')
    s, b = preflight(build, schedule)
    d = statistics_specification()
    candidate_path = ROOT / d['source_candidate']['path']
    candidate = verify_manifest(candidate_path)
    # Handoff prefixes evolve at every milestone; the sealed versions are still
    # verified by verify_manifest. Runtime and argument sources must stay exact.
    source_check({**candidate, 'artifacts': {n: r for n, r in candidate['artifacts'].items()
                  if n not in ('source/docs/AGENT_HANDOFF.md', 'source/docs/selfplay/CONTINUATION.md')}})
    if (candidate['source_argument_independently_reviewed'] or candidate['rare_gate_accepted']
            or candidate['admission_campaign_allowed']):
        raise ValueError('This preparation revision binds only the pending candidate')
    out.mkdir(parents=True)
    shutil.copyfile(schedule, out / 'schedule.json')
    write_json(out / 'nominal-requirements.json', nominal_requirements())
    shards = []
    for offset in range(0, len(s['games']), shard_size):
        name = f'shard-{len(shards):04d}.json'
        write_json(out / name, {**s, 'games': s['games'][offset:offset + shard_size]})
        shards.append({'schedule': name, 'ids': [r['id'] for r in s['games'][offset:offset + shard_size]]})
    for name in SOURCES:
        p = out / 'source' / name
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, p)
    payload = {'schema': 'pending-campaign-preparation-v1', 'frozen_at_unix_ns': time.time_ns(),
               'format_id': REGULATION.doubles_format, 'build': binding(build),
               'source_candidate': binding(candidate_path), 'source': {n: file_hash(ROOT / n) for n in SOURCES},
               'design_sha256': file_hash(DESIGN), 'schedule_sha256': file_hash(out / 'schedule.json'),
               'shards': shards, 'scheduled_games': len(s['games']),
               'admission_minimum': d['admission_minimum'], 'review_status': 'pending_independent_review',
               'diagnostic_execution_allowed': True, 'admission_campaign_allowed': False,
               'post_review_sample_credit': 0, 'complete_supported_domain_contract': False,
               'native_training_teams_admitted': 0, 'admission_games': 0, 'admission_boundaries': 0}
    path = seal(out, payload)
    verify_manifest(path)
    return path


def read_preparation(path):
    from scripts.audit_selfplay_admission import verify_manifest
    from scripts.audit_selfplay_transitions import source_check
    m = verify_manifest(path)
    if (m['schema'] != 'pending-campaign-preparation-v1'
            or m['review_status'] != 'pending_independent_review'
            or m['admission_campaign_allowed'] is not False
            or m['diagnostic_execution_allowed'] is not True
            or m['complete_supported_domain_contract'] is not False
            or any(m[k] != 0 for k in ('post_review_sample_credit', 'native_training_teams_admitted',
                                      'admission_games', 'admission_boundaries'))):
        raise ValueError('Unreviewed preparation cannot be promoted')
    source_check(m)
    for key in ('build', 'source_candidate'):
        row = m[key]
        if file_hash(Path(row['path'])) != row['sha256']:
            raise ValueError('Changed preparation binding')
        verify_manifest(Path(row['path']))
    d = statistics_specification()
    if (m['format_id'] != REGULATION.doubles_format
            or m['build']['sha256'] != specification()['foundation_build_sha256']
            or m['admission_minimum'] != d['admission_minimum']
            or m['design_sha256'] != file_hash(DESIGN)
            or m['source_candidate']['sha256'] != d['source_candidate']['sha256']):
        raise ValueError('Unbound preparation design/source candidate')
    schedule_path = Path(m['artifacts']['schedule.json']['path'])
    if file_hash(schedule_path) != m['schedule_sha256']:
        raise ValueError('Changed prepared schedule')
    s = validate_schedule(strict_json(schedule_path))
    if len(s['games']) != m['scheduled_games']:
        raise ValueError('Changed prepared count')
    flattened = []
    for shard in m['shards']:
        rows = validate_schedule(strict_json(Path(m['artifacts'][shard['schedule']]['path'])))['games']
        if [r['id'] for r in rows] != shard['ids']:
            raise ValueError('Changed shard identities')
        flattened.extend(rows)
    if flattened != s['games']:
        raise ValueError('Shards must partition the exact schedule in order')
    return m, s


def require_admission_ready(path):
    read_preparation(path)
    raise ValueError('Independent connected-source and rare-gate review required; pending preparation never authorizes admission')
