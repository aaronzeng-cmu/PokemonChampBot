"""Seal fresh targeted coverage and isolated integer-law evidence; admission zero."""
from __future__ import annotations
import argparse,json,shutil,sys,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.settings import SHOWDOWN_DIR
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.coverage_driver import validate_schedule
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import file_hash,digest,write_json,git_inventory
START=ROOT/'tmp/selfplay-p3x-start-01';BUILD=ROOT/'tmp/selfplay-p3w-build-01/build-manifest.json'
SHARDS=('burn','freeze','contact-a','contact-b','terrain')
MODIFIED={'docs/AGENT_HANDOFF.md','docs/selfplay/CONTINUATION.md'}
ADDED={'config/selfplay/coverage_driver.json','config/selfplay/coverage_statistics.json','config/selfplay/integer_law.json',
 'src/doubles/selfplay/coverage_driver.py','src/doubles/selfplay/integer_law.py',
 'scripts/check_selfplay_coverage.py','scripts/selfplay_coverage_driver.js','scripts/selfplay_coverage_policy.js','scripts/selfplay_coverage_oracle.js','scripts/check_selfplay_coverage_statistics.py',
 'scripts/check_selfplay_integer_law.py','scripts/selfplay_integer_law.js','scripts/audit_selfplay_coverage.py',
 'tests/selfplay/test_coverage_gate.py','tests/selfplay/test_integer_law.py','docs/selfplay/P3X_TARGETED_CHANCE_COVERAGE.md'}
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def bound(p):return {'path':str(p.resolve()),'sha256':file_hash(p)}
def source_check(m):
    for name,r in m['artifacts'].items():
        if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=r['sha256']:raise ValueError('Current evidence source drift: '+name)
def tests(p):
    cases=ET.parse(p).getroot().findall('.//testcase')
    if any(c.find(k) is not None for c in cases for k in ('error','failure','skipped')):raise ValueError('Unclean tests: '+str(p))
    return len(cases)
def audit(out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    before={r['path']:r['sha256'] for r in read(START/'source.json')['source_tree']['files']};after={r['path']:r['sha256'] for r in git_inventory(ROOT)['source_tree']['files']}
    if {p for p in before if before[p]!=after.get(p)}!=MODIFIED or set(after)-set(before)!=ADDED:raise ValueError('Unexpected root changes')
    for r in read(START/'prior-documents.json'):
        p=Path(r['frozen_path'])
        if file_hash(p)!=r['sha256'] or not (ROOT/r['path']).read_bytes().endswith(p.read_bytes()):raise ValueError('Frozen handoff suffix lost')
    old_path=ROOT/'tmp/selfplay-p3w-release-01/run-manifest.json';old=verify_manifest(old_path);b=verify_manifest(BUILD);source_check(b)
    for row in read(START/'prior-manifests.json'):
        if file_hash(Path(row['path']))!=row['sha256']:raise ValueError('Previous seal rewritten')
        verify_manifest(Path(row['path']))
    history={};rows=old['preservation']['historical_manifests_verified']+[old['preservation']['prior_release']]
    rows += [r for r in old['artifacts'].values() if Path(r['path']).name in ('run-manifest.json','build-manifest.json')]
    for row in rows:
        p=Path(row['path']);key=str(p.resolve())
        if file_hash(p)!=row['sha256']:raise ValueError('Historical manifest changed')
        if key not in history:
            m=verify_manifest(p);history[key]={**bound(p),'manifest_sha256':m['manifest_sha256']}
    for row in b['reference_release']['runtime']:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('P2 source changed')
    engines=[verify_engine_manifest(p,r) for p,r in [(ROOT/'tmp/selfplay-p0-verification-06/engine.json',Path(b['engine_root'])),(ROOT/'tmp/selfplay-p0-audit-04/engine.json',SHOWDOWN_DIR)]]
    paths=[ROOT/f'tmp/selfplay-p3x-{name}-final-01/run-manifest.json' for name in SHARDS];runs=[verify_manifest(p) for p in paths]
    for name,m in zip(SHARDS,runs,strict=True):
        source_check(m)
        if read(START/f'{name}-command.json')['exit_code'] or m['errors'] or m['build']['sha256']!=file_hash(BUILD) or m['gen5_previews']!=256 or m['complete_diagnostic_games']!=256 or m['native_training_teams_admitted'] or m['admission_games'] or m['admission_boundaries']:raise ValueError('Unclean fixed native campaign')
        n=m['projected_boundaries']
        for key in ('gen5_boundaries','gen5_restored_boundaries','chance_boundaries','future_boundaries','ordered_chance_boundaries','raw_snapshot_states','snapshots','logging_boundaries','dependencies_boundaries','queue_boundaries','forward_boundaries','payload_boundaries','constructor_boundaries','transport_boundaries','control_boundaries','omission_boundaries','retention_boundaries','callback_boundaries','callback_draw_boundaries'):
            if m[key]!=n:raise ValueError('Inherited boundary comparison missing: '+key)
        if any(m[k]!=2*n for k in ('full_actor_sides','full_dto_sides','snapshot_actor_sides')):raise ValueError('Independent actors omitted')
    frozen=read(START/'design-freeze.json')
    for key,path in [('design_sha256',ROOT/'config/selfplay/coverage_statistics.json'),('schedule_sha256',START/'schedule.json'),('closed_contract_sha256',ROOT/'config/selfplay/coverage_driver.json'),('original_family_unchanged',ROOT/'config/selfplay/effects_statistics.json')]:
        if frozen[key]!=file_hash(path):raise ValueError('Prospective design changed')
    for row in read(START/'runtime-source-freeze.json')['files']:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('Main runtime source changed')
    if len(validate_schedule(strict_json(START/'schedule.json'))['games'])!=1280:raise ValueError('Fixed schedule incomplete')
    stats_path=ROOT/'tmp/selfplay-p3x-statistics-01/run-manifest.json';stats=verify_manifest(stats_path);source_check(stats)
    result=read(stats_path.parent/'statistics.json')
    if stats['schema']!='coverage-effect-statistics-v1' or stats['games']!=1280 or stats['complete_games']!=1280 or stats['test_count']!=25 or stats['prior_family_pooled'] or stats['native_training_teams_admitted'] or stats['complete_supported_domain_contract']:raise ValueError('Statistics scope changed')
    if stats['boundaries']!=sum(m['projected_boundaries'] for m in runs) or stats['unique_words']!=sum(m['unique_post_entry_words'] for m in runs):raise ValueError('Statistical denominator changed')
    if stats['coverage_missing']!=[t['id'] for t in result['tests'] if not t['coverage_pass']] or stats['precision_missing']!=[t['id'] for t in result['tests'] if not t['precision_pass']] or stats['applied_family_pass']!=(not stats['coverage_missing'] and not stats['precision_missing'] and not stats['distribution_rejections']):raise ValueError('Statistical failure hidden')
    law_path=ROOT/'tmp/selfplay-p3x-integer-law-02/run-manifest.json';law=verify_manifest(law_path);source_check(law)
    if law['partitions']!=14 or law['integer_bins']!=1257 or law['boundary_probes']!=5028 or law['native_range_checks']!=5028 or law['original_stall_callback_checks']!=4368 or law['normal_battle_games'] or law['supplied_words_are_normal_samples'] or law['independent_machine_checked_semantic_proof'] or law['native_training_teams_admitted']:raise ValueError('Primitive probes misclassified')
    integer_freeze=read(START/'integer-design-freeze.json');revision=read(START/'integer-contract-revision.json')
    if integer_freeze['spec_sha256']!=revision['old_spec_sha256'] or file_hash(ROOT/'config/selfplay/integer_law.json')!=revision['new_spec_sha256']:raise ValueError('Law source-binding revision changed')
    counts=[tests(START/'selfplay-tests-02.xml'),tests(START/'adjacent-tests-01.xml')]
    targeted=tests(START/'coverage-tests-01.xml')+tests(START/'law-tests-02.xml')
    if counts!=[1243,83] or targeted!=60:raise ValueError('Final Python tests incomplete')
    for label,count in [('rust_current',86),('rust_dispatch',10),('rust_fast',2)]:
        r=read(START/f'{label}-command.json')
        if r['exit_code'] or f'{count} passed' not in r['stdout']:raise ValueError('Rust tests failed')
    cross=[read(START/f'uninstrumented-{name}.json') for name in SHARDS]
    if any(r['errors'] or r['games']!=8 for r in cross):raise ValueError('Original uninstrumented subset failed')
    bench_path=ROOT/'tmp/selfplay-p3x-benchmark-01/run-manifest.json';bench=verify_manifest(bench_path)
    if bench['campaign']['sha256']!=file_hash(paths[0]) or bench['games_per_repetition']!=64 or len(bench['results'])!=3 or len({r['sequence_sha256'] for r in bench['results']})!=1:raise ValueError('Benchmark incomplete')
    replay_command=read(START/'p2-replay-command.json');replay=json.loads(replay_command['stdout'])
    if replay_command['exit_code'] or (replay['verified_transitions'],replay['verified_final_states'])!=(240,16):raise ValueError('Fresh P2 replay failed')
    dev_path=ROOT/'tmp/selfplay-p3x-dev-01/run-manifest.json';dev=verify_manifest(dev_path)
    if dev['errors'] or dev['complete_diagnostic_games']!=8 or dev['projected_boundaries']!=187:raise ValueError('Development evidence changed')
    out.mkdir(parents=True)
    preservation={'starting_files':len(before),'unaffected_files_verified':len(before)-2,'added':sorted(ADDED),'modified':sorted(MODIFIED),'prior_release':bound(old_path),'historical_manifests_verified':list(history.values()),'engines':engines,'p2_runtime_files_preserved':len(b['reference_release']['runtime'])}
    write_json(out/'preservation.json',preservation)
    for name in sorted(MODIFIED|ADDED):
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    initial_law=ROOT/'tmp/selfplay-p3x-integer-law-01/run-manifest.json';verify_manifest(initial_law)
    external=[old_path,BUILD,stats_path,law_path,initial_law,bench_path,dev_path,*paths]
    external += [p for p in START.rglob('*') if p.is_file() and not any(x.startswith('pytest-') for x in p.relative_to(START).parts)]
    external += sorted((ROOT/'tmp').glob('p3x-*.py'))
    payload={'schema':'targeted-coverage-release-v1','games':1280,'boundaries':stats['boundaries'],'unique_actual_words':stats['unique_words'],'test_count':25,'coverage_missing':stats['coverage_missing'],'precision_missing':stats['precision_missing'],'distribution_rejections':stats['distribution_rejections'],'applied_family_pass':stats['applied_family_pass'],'prior_family_pooled':False,'python_tests':sum(counts),'selfplay_tests':counts[0],'adjacent_tests':counts[1],'targeted_tests':targeted,'rust_test_executions':98,'distinct_rust_tests':90,'uninstrumented_games':40,'uninstrumented_boundaries':sum(r['boundaries'] for r in cross),'isolated_boundary_probes':5028,'isolated_stall_checks':4368,'normal_games_from_probes':0,'preservation':preservation,'p2_replay':replay,'complete_supported_domain_contract':False,'native_training_teams_admitted':0,'native_training_families_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured','remaining':['Close every remaining applied coverage/precision failure; primitive integer partition does not replace full-game proc or reachability evidence','Certify transient flinch, conditional constructor/entry/order interactions and complete PRNG/future-state equivalence with independent semantic review','Freeze complete contract and exact pool, then >=1000 full-game/>=100000-boundary admission campaign','Only after admission measure collection throughput, expand teams and train'],
      'artifacts':{**{p.relative_to(out).as_posix():bound(p) for p in out.rglob('*') if p.is_file()},**{'evidence/'+str(i):bound(p) for i,p in enumerate(external)}}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k not in ('preservation','artifacts','p2_replay')}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.out)
