"""Seal the pending campaign implementation, evidence and preservation audit."""
from pathlib import Path
import argparse
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import SHOWDOWN_DIR
from scripts.audit_selfplay_admission import verify_manifest
from scripts.audit_selfplay_transitions import bound, read, source_check, tests
from scripts.check_selfplay_campaign_statistics import validate_run
from src.doubles.selfplay.campaign_preparation import fresh_output, read_preparation
from src.doubles.selfplay.campaign_statistics import evaluate
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest, file_hash, git_inventory, write_json

START = ROOT / 'tmp/selfplay-p3ad-start-01'
BUILD = ROOT / 'tmp/selfplay-p3aa-build-02/build-manifest.json'
MODIFIED = {'docs/AGENT_HANDOFF.md', 'docs/selfplay/CONTINUATION.md'}
ADDED = {'config/selfplay/campaign_driver.json', 'config/selfplay/campaign_statistics.json',
         'src/doubles/selfplay/campaign_preparation.py', 'src/doubles/selfplay/campaign_statistics.py',
         'scripts/selfplay_campaign_driver.js', 'scripts/selfplay_campaign_oracle.js',
         'scripts/selfplay_campaign_policy.js', 'scripts/check_selfplay_campaign.py',
         'scripts/check_selfplay_campaign_statistics.py', 'scripts/prepare_selfplay_campaign.py',
         'tests/selfplay/test_campaign_preparation.py', 'scripts/audit_selfplay_campaign_preparation.py',
         'docs/selfplay/P3AD_CAMPAIGN_PREPARATION.md'}


def audit(out):
    out = fresh_output(out)
    before = {r['path']: r['sha256'] for r in read(START/'source.json')['source_tree']['files']}
    after = {r['path']: r['sha256'] for r in git_inventory(ROOT)['source_tree']['files']}
    if ({n for n in before if before[n] != after.get(n)} != MODIFIED
            or set(after) - set(before) != ADDED):
        raise ValueError('Unexpected workspace edits')
    for row in read(START/'prior-documents.json'):
        p = Path(row['frozen_path'])
        if file_hash(p) != row['sha256'] or not (ROOT/row['path']).read_bytes().endswith(p.read_bytes()):
            raise ValueError('Old handoff suffix changed')
    for row in read(START/'prior-manifests.json'):
        if file_hash(Path(row['path'])) != row['sha256']:
            raise ValueError('Prior seal changed')
    old_path = ROOT/'tmp/selfplay-p3ac-release-01/run-manifest.json'
    old = verify_manifest(old_path)
    build = verify_manifest(BUILD)
    source_check(build)
    history = {}
    rows = old['preservation']['historical_manifests_verified'] + [old['preservation']['prior_release'], bound(old_path)]
    rows += [r for r in old['artifacts'].values() if Path(r['path']).name in ('run-manifest.json','build-manifest.json')]
    for row in rows:
        p = Path(row['path'])
        if file_hash(p) != row['sha256']:
            raise ValueError('Historical manifest changed')
        key = str(p.resolve())
        if key not in history:
            history[key] = {**bound(p), 'manifest_sha256': verify_manifest(p)['manifest_sha256']}
    for row in build['reference_release']['runtime']:
        if file_hash(ROOT/row['path']) != row['sha256']:
            raise ValueError('P2 runtime changed')
    engines = [verify_engine_manifest(p, r) for p, r in (
        (ROOT/'tmp/selfplay-p0-verification-06/engine.json', Path(build['engine_root'])),
        (ROOT/'tmp/selfplay-p0-audit-04/engine.json', SHOWDOWN_DIR))]
    paths = {name: ROOT/f'tmp/selfplay-p3ad-{name}-01/run-manifest.json'
             for name in ('preparation', 'shard0', 'shard1', 'statistics', 'benchmark')}
    manifests = {name: verify_manifest(p) for name, p in paths.items()}
    for m in manifests.values():
        source_check(m)
        if any(m.get(k, 0) for k in ('native_training_teams_admitted', 'admission_games', 'admission_boundaries', 'post_review_sample_credit')) or m.get('complete_supported_domain_contract', False):
            raise ValueError('Unexpected admission promotion')
    prepared, schedule = read_preparation(paths['preparation'])
    freeze = read(START/'diagnostic-freeze.json')
    if (freeze['cases'] != 64 or not freeze['before_outcomes']
            or freeze['schedule_sha256'] != file_hash(START/'schedule.json')
            or schedule != read(START/'schedule.json') or prepared['scheduled_games'] != 64
            or prepared['admission_campaign_allowed'] or prepared['review_status'] != 'pending_independent_review'):
        raise ValueError('Preparation freeze/acceptance drift')
    for row in freeze['templates']:
        if file_hash(Path(row['path'])) != row['sha256']:
            raise ValueError('Source roster template changed')
    boundaries = words = 0
    for index, name in enumerate(('shard0', 'shard1')):
        m = manifests[name]
        rows = read(paths['preparation'].parent/f'shard-{index:04d}.json')['games']
        validate_run(m, rows, prepared['build'])
        if read(Path(m['artifacts']['schedule.json']['path']))['games'] != rows:
            raise ValueError('Shard substitution')
        boundaries += m['projected_boundaries']; words += m['unique_post_entry_words']
    statistics = manifests['statistics']
    computed = evaluate(read(paths['statistics'].parent/'samples.json'))
    if read(paths['statistics'].parent/'statistics.json') != computed:
        raise ValueError('Statistical verdict disagreement')
    if (statistics['test_count'] != 22 or statistics['games'] != 64
            or statistics['boundaries'] != boundaries or statistics['unique_words'] != words
            or not statistics['all_frozen_shards_accounted'] or statistics['prior_families_pooled']
            or statistics['preparation']['sha256'] != file_hash(paths['preparation'])
            or statistics['review_status'] != 'pending_independent_review'
            or statistics['admission_campaign_allowed']):
        raise ValueError('Wrong ordinary-family scope')
    if {r['sha256'] for r in statistics['runs']} != {file_hash(paths['shard0']), file_hash(paths['shard1'])}:
        raise ValueError('Wrong shard bindings')
    for stage in ('targeted', 'prepare', 'shard0', 'shard1', 'statistics', 'cross', 'cross-mixed', 'benchmark',
                  'selfplay_tests', 'adjacent_tests', 'p2-replay', 'rust_current', 'rust_dispatch', 'rust_fast'):
        if read(START/(stage+'-command.json'))['exit_code']:
            raise ValueError('Final command failed: '+stage)
    rejection = read(START/'admission-reject-command.json')
    if rejection['exit_code'] != 1 or 'pending preparation never authorizes admission' not in rejection['stderr']:
        raise ValueError('Missing expected admission rejection')
    counts = [tests(START/'selfplay-tests-01.xml'), tests(START/'adjacent-tests-01.xml')]
    targeted = tests(START/'targeted-tests-01.xml')
    if counts != [1512, 83] or targeted != 44:
        raise ValueError('Incomplete Python verification')
    for name, count in [('rust_current',90), ('rust_dispatch',10), ('rust_fast',2)]:
        if f'{count} passed' not in read(START/(name+'-command.json'))['stdout']:
            raise ValueError('Incomplete Rust verification')
    cross = read(START/'uninstrumented.json')
    mixed = read(START/'uninstrumented-mixed.json')
    if cross['errors'] or cross['games'] != 8 or mixed['errors'] or mixed['games'] != 32:
        raise ValueError('Uninstrumented original comparison failed')
    replay = json.loads(read(START/'p2-replay-command.json')['stdout'])
    if (replay['verified_transitions'], replay['verified_final_states']) != (240,16):
        raise ValueError('P2 replay failed')
    bench = manifests['benchmark']
    if (bench['campaign']['sha256'] != file_hash(paths['shard0'])
            or bench['games_per_repetition'] != 32 or len(bench['results']) != 3
            or len({r['sequence_sha256'] for r in bench['results']}) != 1):
        raise ValueError('Diagnostic benchmark incomplete')
    out.mkdir(parents=True)
    preservation = {'starting_files':len(before), 'unaffected_files_verified':len(before)-2,
        'modified':sorted(MODIFIED), 'added':sorted(ADDED), 'prior_release':bound(old_path),
        'historical_manifests_verified':list(history.values()), 'engines':engines,
        'p2_runtime_files_preserved':len(build['reference_release']['runtime'])}
    write_json(out/'preservation.json', preservation)
    for name in sorted(ADDED | MODIFIED):
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    external = [old_path, BUILD, *paths.values(), ROOT/'docs/selfplay/P3YAB_REVIEW.md']
    external += [p for p in START.rglob('*') if p.is_file() and not any(x.startswith('pytest-') for x in p.relative_to(START).parts)]
    external += sorted((ROOT/'tmp').glob('p3ad-*.py'))
    payload = {'schema':'pending-campaign-preparation-release-v1', 'diagnostic_complete_games':64,
        'boundaries':boundaries, 'unique_actual_words':words, 'ordinary_family_tests':22,
        'ordinary_family_pass':statistics['ordinary_family_pass'],
        'coverage_missing':statistics['coverage_missing'], 'precision_missing':statistics['precision_missing'],
        'distribution_rejections':statistics['distribution_rejections'], 'python_tests':sum(counts),
        'selfplay_tests':counts[0], 'adjacent_tests':counts[1], 'new_targeted_tests':44,
        'rust_test_executions':102, 'distinct_declared_rust_tests':94,
        'uninstrumented_games':40, 'uninstrumented_boundaries':cross['boundaries']+mixed['boundaries'],
        'diagnostic_games_per_second':bench['median_diagnostic_games_per_second'],
        'review_status':'pending_independent_review', 'rare_gate_accepted':False,
        'admission_campaign_allowed':False, 'prior_families_pooled':False,
        'post_review_sample_credit':0, 'complete_supported_domain_contract':False,
        'native_training_teams_admitted':0, 'native_training_families_admitted':0,
        'admission_games':0, 'admission_boundaries':0, 'strength':'unmeasured',
        'p2_replay':replay, 'preservation':preservation,
        'remaining':['Independent P3ac connected-source/R3/rare-cell review plus this implementation',
          'Separate accepted revision binding exact independent review and a complete prospective contract',
          'Freeze fresh complete admission and 22-cell schedules after acceptance; no pilot/historical credit',
          'At least 1000 full games and 100000 boundaries, all mechanic/actor/journal/retained/restored gates; no selected witnesses or pooling',
          'Only after certification: collection throughput, diversity expansion and policy training'],
        'artifacts':{**{p.relative_to(out).as_posix():bound(p) for p in out.rglob('*') if p.is_file()},
                     **{'evidence/'+str(i):bound(p) for i,p in enumerate(external)}}}
    write_json(out/'run-manifest.json', {**payload,'manifest_sha256':digest(payload)})
    verify_manifest(out/'run-manifest.json')
    print(json.dumps({k:v for k,v in payload.items() if k not in ('artifacts','preservation','p2_replay')}))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    audit(p.parse_args().out)
