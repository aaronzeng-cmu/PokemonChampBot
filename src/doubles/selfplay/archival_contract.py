"""A separate, review-gated contract over closed historical execution.

No campaign execution, current-source guard override, or admission mutation is
provided here. Original sources are data verified against their frozen capsule.
"""
from pathlib import Path, PurePosixPath
import json
import shutil

from config.regulation import REGULATION
from .accepted_contract import REQUIREMENTS
from .archive_statistics_contract import pinned_dependencies, runtime as statistical_runtime
from .campaign_preparation import binding, fresh_output, seal, validate_schedule
from .closed_driver import strict_json
from .provenance import digest, file_hash
from .validation_sources import import_closure
from . import reviewed_validation as reviewed
from . import campaign_execution as execution

ROOT = Path(__file__).resolve().parents[3]
POLICY = 'config/selfplay/archival_reassessment.json'
EXTRA = {POLICY, 'src/doubles/selfplay/archival_contract.py',
         'src/doubles/selfplay/archival_reassessment.py',
         'scripts/reassess_selfplay_archive.py', 'tests/selfplay/test_archival_reassessment.py'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def envelope(path):
    m = strict_json(path)
    require(digest({k:v for k,v in m.items() if k != 'manifest_sha256'}) == m.get('manifest_sha256'),
            'Manifest envelope changed: ' + str(path))
    return m


def local(path):
    path = Path(path).resolve()
    require(path.is_relative_to(ROOT) and path.is_file(), 'Missing/foreign archival input: ' + str(path))
    return path


def checked(row):
    path = local(row['path'])
    require(binding(path) == row, 'Archival input bytes changed: ' + str(path))
    return path


def manifest(path, deep=True, skip=()):
    """Check immutable original files, never import their saved source code."""
    path = local(path)
    m = envelope(path)
    if deep:
        for name, row in m.get('artifacts', {}).items():
            if name not in skip:
                checked(row)
    return m


def capsule(m, sources, deep=True):
    rows = {n.removeprefix('source/'):r for n,r in m['artifacts'].items() if n.startswith('source/')}
    require(set(rows) == set(sources), 'Incomplete/substituted historical source capsule')
    for name, row in rows.items():
        require(row['sha256'] == sources[name], 'Historical source binding differs: ' + name)
        if deep:
            checked(row)
    if deep and rows:
        roots = {Path(r['path']).resolve().parents[len(PurePosixPath(n).parts)-1] for n,r in rows.items()}
        require(len(roots) == 1, 'Historical capsule roots differ')
        folder = next(iter(roots))
        require({p.resolve() for p in folder.rglob('*') if p.is_file()}
                == {Path(r['path']).resolve() for r in rows.values()}, 'Historical capsule membership changed')


def source_names():
    return import_closure(ROOT, reviewed.source_names() | EXTRA)


def policy():
    p = strict_json(ROOT / POLICY)
    expected = {'schema':'archival-reassessment-policy-v1', 'expected_games':6144,
        'expected_shards':384, 'expected_lanes':4, 'games_per_shard':16,
        'maximum_game_bytes':2**29, 'minimum_free_bytes':2**36,
        'transform':'action-delimited-application-v1', 'benchmark_indices':[0,128,256,316],
        'benchmark_workers':[1,2], 'source_inventory':'explicit-inputs-and-local-python-import-closure-v1',
        'original_verdict_preserved':True, 'historical_execution_reused':True,
        'new_battle_execution_allowed':False, 'training_admission_allowed':False, 'strength':'unmeasured'}
    require({k:v for k,v in p.items() if k != 'inputs'} == expected, 'Archival policy/gates drift')
    require(set(p['inputs']) == {'original_failure','repair_acceptance','repair_release','reviewed_basis'},
            'Incomplete archival trust roots')
    return p


def roots(p):
    inputs = {k:{'path':str((ROOT/r['path']).resolve()),'sha256':r['sha256']} for k,r in p['inputs'].items()}
    for row in inputs.values():
        checked(row)
    failure = manifest(Path(inputs['original_failure']['path']))
    acceptance = manifest(Path(inputs['repair_acceptance']['path']))
    repair = manifest(Path(inputs['repair_release']['path']))
    basis, build = reviewed.read_basis()
    require(inputs['reviewed_basis'] == binding(reviewed.SPEC), 'Different active reviewed basis')
    require(failure['schema'] == 'closed-production-validation-failure-release-v1'
            and failure['closed'] is True and failure['campaign_pass'] is False
            and failure['actual_outer_exit'] == 1 and failure['child_exits'] == [0,1]
            and failure['recorded_execution_games'] == p['expected_games']
            and failure['single_attempt_shards'] == p['expected_shards'], 'Wrong/unpreserved original failure')
    require(acceptance['schema'] == 'independent-production-integration-acceptance-v1'
            and acceptance['accepted'] is True and acceptance['diagnostic_execution_verified'] is True
            and acceptance['archival_reassessment_accepted'] is False
            and acceptance['current_sources_sha256'] == digest(basis['sources'])
            and acceptance['native_build_sha256'] == basis['inputs']['build']['sha256']
            and acceptance['required_gates'] == REQUIREMENTS, 'Repair acceptance/source/build mismatch')
    require(repair['source_digest'] == acceptance['current_sources_sha256'], 'Repair release not accepted')
    host_path = checked(failure['artifacts']['host'])
    host = manifest(host_path)
    outer = strict_json(checked(failure['artifacts']['outer']))
    require(host['run_exit_code'] == 0 and host['assessment_exit_code'] == 1
            and host['campaign_pass'] is False and host['power_request_released'] is True
            and outer['exit_code'] == 1
            and not (host_path.parent/'assessment/run-manifest.json').exists(), 'Original failed verdict changed')
    for key in ('stdout','stderr'):checked(outer[key])
    return inputs, failure, acceptance, repair, basis, build


def original_catalog(failure, p):
    """Freeze all identities and partitions; large trace hashes remain pending."""
    frozen_path = checked(failure['artifacts']['freeze'])
    frozen = manifest(frozen_path)
    require(frozen['schema'] == 'frozen-reviewed-production-campaign-v1'
            and frozen['plan']['purpose'] == 'admission-validation'
            and frozen['scheduled_games'] == p['expected_games']
            and frozen['requirements'] == REQUIREMENTS and frozen['format_id'] == REGULATION.doubles_format
            and len(frozen['lanes']) == p['expected_lanes'], 'Wrong original campaign/domain/gates')
    original_basis = strict_json(frozen_path.parent/'basis.json')
    require(digest(original_basis['sources']) == digest(frozen['source'])
            and len(frozen['source']) == 168 and original_basis['integration_review_accepted'] is True,
            'Wrong original 168-source accepted basis')
    capsule({'artifacts':{n:r for n,r in frozen['artifacts'].items() if n.startswith('source/')}}, frozen['source'])
    schedule = validate_schedule(strict_json(frozen_path.parent/'schedule.json'))
    require(len(schedule['games']) == p['expected_games'], 'Original full schedule missing')
    from .production_campaign import allocate
    assigned = allocate(schedule['games'], p['expected_lanes'])
    entries = []
    headers = []
    for lane, (header_row, expected) in enumerate(zip(frozen['lanes'], assigned, strict=True)):
        path = checked(header_row)
        require(path == frozen_path.parent/f'lane-{lane}-session/run-manifest.json', 'Original lane substituted')
        head = manifest(path)
        require(head['schema'] == 'diagnostic-campaign-session-v1'
                and head['comparator'] == 'reviewed-production' and head['maximum_attempts_per_shard'] == 1
                and head['build'] == frozen['build'] and head['format_id'] == frozen['format_id']
                and head['scheduled_games'] == len(expected), 'Original session/build/attempt drift')
        prep_path = checked(head['preparation'])
        prep = manifest(prep_path)
        require(prep['source'] == frozen['source'] and prep['build'] == frozen['build']
                and prep['basis'] == frozen['basis'], 'Original preparation source/basis drift')
        require(strict_json(prep_path.parent/'schedule.json')['games'] == expected, 'Original lane rows changed')
        catalog = strict_json(checked(head['artifacts']['catalog.json']))
        intended = [{'index':i,'schedule':prep['artifacts'][s['schedule']],'ids':s['ids']}
                    for i,s in enumerate(prep['shards'])]
        require(catalog == intended and len(catalog) == 96, 'Missing/replaced original catalog')
        journal = path.parent/'events.jsonl'
        events = execution.decode_events(journal.read_bytes(), head['manifest_sha256'])
        require([(e['kind'],e['shard'],e['attempt']) for e in events]
                == [(kind,i,1) for i in range(96) for kind in ('started','finished')],
                'Original attempt failed/recovered/retried/incomplete')
        flat = []
        for i, row in enumerate(catalog):
            rows = validate_schedule(strict_json(checked(row['schedule'])))['games']
            require(len(rows) == p['games_per_shard'] and [g['id'] for g in rows] == row['ids'], 'Original shard identities changed')
            flat.extend(rows)
            event = events[2*i+1]
            detail = event['details']
            require(detail['outcome'] == 'succeeded' and type(detail['child_exit_code']) is int
                    and detail['child_exit_code'] == 0 and detail['validation_error'] is None
                    and detail['retained_failure_files'] == {}, 'Original failed/uncertain attempt')
            attempt = execution.attempt_folder(path.parent,i,1)
            require(detail['result']['path'] == str(attempt/'result/run-manifest.json'), 'Original result path substituted')
            result = manifest(checked(detail['result']), deep=False)
            index = len(entries)
            require(detail['result'] == failure['artifacts'][f'shard-{index:03d}-result']
                    and detail['command'] == failure['artifacts'][f'shard-{index:03d}-command'],
                    'Original result not bound by the independently retained failure')
            entries.append({'index':index, 'lane':lane, 'shard':i, 'header':header_row,
                'journal':binding(journal), 'schedule':row['schedule'], 'ids':row['ids'],
                'result':detail['result'], 'command':detail['command'],
                'invocation':events[2*i]['details']['invocation'],
                'reference':result['artifacts']['reference.jsonl'],
                'recorded_boundaries':result['projected_boundaries']})
        require(flat == expected, 'Missing/duplicated/substituted schedule partition')
        headers.append({'header':header_row,'journal':binding(journal),'preparation':head['preparation']})
    require(len(entries) == p['expected_shards'], 'Incomplete original shard set')
    ids = [gid for row in entries for gid in row['ids']]
    require(len(set(ids)) == len(ids) == p['expected_games'] and set(ids) == {g['id'] for g in schedule['games']},
            'Missing/duplicate original game')
    require(sum(e['recorded_boundaries'] for e in entries) == failure['recorded_execution_boundaries'],
            'Original boundary totals disagree')
    return frozen_path, frozen, schedule, entries, headers


def freeze(out):
    out = fresh_output(out)
    p = policy()
    inputs, failure, accepted, repair, basis, build = roots(p)
    old_path, old, schedule, entries, headers = original_catalog(failure,p)
    require({n for n in old['source'] if old['source'][n] != basis['sources'].get(n)}
            == {'scripts/selfplay_effects_state.js','src/doubles/selfplay/reviewed_validation.py'},
            'Unreviewed difference from original execution')
    original_manifests = [manifest(Path(e['result']['path']),deep=False) for e in entries]
    statistical = pinned_dependencies(original_manifests)
    out.mkdir()
    from .provenance import write_json
    write_json(out/'catalog.json',entries)
    write_json(out/'schedule.json',schedule)
    for name in sorted(source_names()):
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    return seal(out,{'schema':'frozen-archival-reassessment-contract-v1','policy':p,'inputs':inputs,
        'format_id':REGULATION.doubles_format,'original_freeze':binding(old_path),'original_headers':headers,
        'original_sources':old['source'],'original_build':old['build'],
        'original_basis_inputs':strict_json(old_path.parent/'basis.json')['inputs'],
        'repaired_basis_sources':basis['sources'],'original_source_capsule':{
            n.removeprefix('source/'):r for n,r in old['artifacts'].items() if n.startswith('source/')},
        'sources':{n:file_hash(ROOT/n) for n in sorted(source_names())},
        'runtime':{'statistical':statistical_runtime(),'execution':execution.runtime()},
        'statistical_consumer':statistical,'requirements':REQUIREMENTS,
        'expected_games':p['expected_games'],'expected_shards':p['expected_shards'],
        'recorded_boundaries':failure['recorded_execution_boundaries'],
        'original_verdict_preserved':True,'historical_execution_reused':True,
        'new_battle_games':0,'complete_reference_integrity_checked':False,
        'archival_implementation_accepted':False,'training_admitted':False,'strength':'unmeasured'})


def validate_catalog(entries, schedule, expected_shards=384, games_per_shard=16):
    require(len(entries) == expected_shards and [e['index'] for e in entries] == list(range(expected_shards)),
            'Incomplete archival catalog')
    for key in ('result','command','reference','schedule'):
        require(len({e[key]['path'] for e in entries}) == len(entries), 'Duplicate archival '+key)
    ids = [gid for row in entries for gid in row['ids']]
    require(all(len(e['ids']) == games_per_shard for e in entries)
            and len(set(ids)) == len(ids) == len(schedule['games'])
            and set(ids) == {g['id'] for g in schedule['games']}, 'Missing/duplicate/substituted archival games')


def read_contract(path):
    path = local(path)
    m = manifest(path)
    require(m['schema'] == 'frozen-archival-reassessment-contract-v1'
            and m['policy'] == policy() and m['requirements'] == REQUIREMENTS
            and m['format_id'] == REGULATION.doubles_format and m['expected_games'] == 6144
            and m['expected_shards'] == 384 and m['original_verdict_preserved'] is True
            and m['historical_execution_reused'] is True and m['new_battle_games'] == 0
            and m['archival_implementation_accepted'] is False and m['training_admitted'] is False,
            'Archival contract scope/gates changed')
    require(set(m['sources']) == source_names(), 'Archival runtime source inventory changed')
    for name, sha in m['sources'].items():
        require(file_hash(ROOT/name) == sha, 'Archival runtime source changed: '+name)
    require(m['runtime'] == {'statistical':statistical_runtime(),'execution':execution.runtime()},
            'Archival runtime/environment changed')
    inputs, *_ = roots(m['policy'])
    require(inputs == m['inputs'], 'Archival trust roots changed')
    checked(m['original_freeze'])
    for row in m['original_basis_inputs'].values():
        original = {'path':str((ROOT/row['path']).resolve()),'sha256':row['sha256']}
        input_path = checked(original)
        if input_path.suffix == '.json':
            item = strict_json(input_path)
            if 'manifest_sha256' in item:
                manifest(input_path)
    for row in m['original_source_capsule'].values():checked(row)
    for row in m['original_headers']:
        for binding_row in row.values():checked(binding_row)
    entries = strict_json(Path(path).parent/'catalog.json')
    schedule = validate_schedule(strict_json(Path(path).parent/'schedule.json'))
    validate_catalog(entries, schedule)
    return m, entries, schedule


def acceptance(path, contract_path, m):
    a = manifest(path)
    require(a.get('schema') == 'independent-archival-reassessment-acceptance-v1'
            and a.get('accepted') is True and a.get('contract') == binding(contract_path)
            and a.get('source_digest') == digest(m['sources'])
            and a.get('repair_acceptance') == m['inputs']['repair_acceptance']
            and a.get('required_gates') == REQUIREMENTS
            and a.get('expected_games') == 6144 and a.get('expected_shards') == 384
            and a.get('original_verdict_preserved') is True
            and a.get('new_battle_execution_allowed') is False
            and a.get('training_admission_allowed') is False,
            'Separate independent archival implementation acceptance required')
    target = Path(a.get('assessment_output','')).resolve()
    require(target.is_relative_to(ROOT/'tmp') and target != ROOT/'tmp'
            and a.get('maximum_attempts') == 1 and type(a.get('maximum_attempts')) is int
            and type(a.get('workers')) is int and a['workers'] in m['policy']['benchmark_workers'],
            'Single exact assessment destination/worker allocation required')
    return a
