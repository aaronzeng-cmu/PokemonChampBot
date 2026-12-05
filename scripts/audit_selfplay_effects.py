"""Seal closed-driver/applied-effect diagnostics while preserving admission zero."""
from __future__ import annotations
import argparse,json,shutil,subprocess,sys,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.settings import SHOWDOWN_DIR
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.closed_driver import validate_schedule,strict_json
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import write_json,file_hash,digest,git_inventory

START=ROOT/'tmp/selfplay-p3w-start-01'
BUILD=ROOT/'tmp/selfplay-p3w-build-01/build-manifest.json'
POLICIES=('uniform','freeze','protect','focus')
MODIFIED={'docs/AGENT_HANDOFF.md','docs/selfplay/CONTINUATION.md'}
ADDED={'config/selfplay/closed_driver.json','config/selfplay/effects_statistics.json',
 'src/doubles/selfplay/closed_driver.py','src/doubles/selfplay/effects_statistics.py',
 'scripts/check_selfplay_effects.py','scripts/selfplay_closed_driver.js',
 'scripts/selfplay_effects_oracle.js','scripts/selfplay_effects_state.js',
 'scripts/check_selfplay_effects_statistics.py','scripts/audit_selfplay_effects.py',
 'tests/selfplay/test_effects_gate.py','scripts/build_selfplay_parting_cap.py',
 'tools/selfplay_general/parting_cap.rs','docs/selfplay/P3W_CLOSED_DRIVER_APPLIED_EFFECTS.md'}
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def bound(p):return {'path':str(p.resolve()),'sha256':file_hash(p)}
def source_check(m):
    for name,r in m['artifacts'].items():
        if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=r['sha256']:raise ValueError('Evidence source drift: '+name)
def tests(path):
    cases=ET.parse(path).getroot().findall('.//testcase')
    if any(c.find(k) is not None for c in cases for k in ('error','failure','skipped')):raise ValueError('Unclean tests: '+str(path))
    return len(cases)

def audit(out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    before={r['path']:r['sha256'] for r in read(START/'source.json')['source_tree']['files']}
    after={r['path']:r['sha256'] for r in git_inventory(ROOT)['source_tree']['files']}
    changed={p for p in before if before[p]!=after.get(p)};added=set(after)-set(before)
    if changed!=MODIFIED or added!=ADDED:raise ValueError(f'Unexpected source changes: modified={sorted(changed)}, added={sorted(added)}')
    for r in read(START/'prior-documents.json'):
        frozen=Path(r['frozen_path'])
        if file_hash(frozen)!=r['sha256'] or not (ROOT/r['path']).read_bytes().endswith(frozen.read_bytes()):raise ValueError('Old handoff bytes lost')
    old_path=ROOT/'tmp/selfplay-p3v-release-01/run-manifest.json';old=verify_manifest(old_path);b=verify_manifest(BUILD)
    source_check(b)
    if b['parting_cap_repair']['sha256']!='d0f252113cea35426c230ac17fda8c45005f277df09b0d4734d1d3b1f87d4c42' or b['parting_cap_repair']['retained_layout_changed']:raise ValueError('Native repair foundation/layout changed')
    from scripts.build_selfplay_parting_cap import OLD,NEW
    if b['parting_cap_repair']['runtime_edits']!={'battle_core.rs':[[OLD,NEW]]}:raise ValueError('Additional native runtime edits')
    for r in read(START/'prior-manifests.json'):
        if file_hash(Path(r['path']))!=r['sha256']:raise ValueError('Earlier seal rewritten')
        verify_manifest(Path(r['path']))
    historical={}
    earlier=old['preservation']['historical_manifests_verified']+[old['preservation']['prior_release']]
    earlier += [r for r in old['artifacts'].values() if Path(r['path']).name in ('run-manifest.json','build-manifest.json')]
    for r in earlier:
        p=Path(r['path'])
        if file_hash(p)!=r['sha256']:raise ValueError('Historical evidence changed')
        if str(p.resolve()) not in historical:
            m=verify_manifest(p);historical[str(p.resolve())]={**bound(p),'manifest_sha256':m['manifest_sha256']}
    for row in b['reference_release']['runtime']:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('P2 runtime changed')
    engines=[verify_engine_manifest(p,r) for p,r in [(ROOT/'tmp/selfplay-p0-verification-06/engine.json',Path(b['engine_root'])),(ROOT/'tmp/selfplay-p0-audit-04/engine.json',SHOWDOWN_DIR)]]
    failed=read(START/'failed-native-attempt-02/record.json');failed_paths=[]
    for row in failed['runs']:
        path=Path(row['path']);m=verify_manifest(path);failed_paths.append(path)
        if file_hash(path)!=row['sha256'] or m['errors']!=int(row['policy']=='protect'):raise ValueError('Original complete native attempt changed')
    paths=[ROOT/f'tmp/selfplay-p3w-{policy}-final-03/run-manifest.json' for policy in POLICIES]
    runs=[verify_manifest(p) for p in paths]
    for policy,m in zip(POLICIES,runs,strict=True):
        source_check(m);command=read(START/f'{policy}-command.json')
        reuse=read(Path(m['artifacts']['reference-reuse.json']['path']))
        if reuse['sha256']!=file_hash(ROOT/f'tmp/selfplay-p3w-{policy}-final-02/run-manifest.json') or reuse['source_generation_rerun'] or not reuse['every_native_comparison_rerun'] or file_hash(Path(m['artifacts']['reference.jsonl']['path']))!=reuse['original_reference']['sha256']:raise ValueError('Original transcript changed or native comparison omitted')
        if command['exit_code'] or m['build']['sha256']!=file_hash(BUILD) or m['errors'] or m['complete_diagnostic_games']!=128 or m['gen5_previews']!=128 or m['native_training_teams_admitted'] or m['admission_games'] or m['admission_boundaries']:raise ValueError('Unclean applied-effect campaign')
        n=m['projected_boundaries']
        for key in ('gen5_boundaries','gen5_restored_boundaries','chance_boundaries','future_boundaries','ordered_chance_boundaries','raw_snapshot_states','snapshots','logging_boundaries','dependencies_boundaries','queue_boundaries','forward_boundaries','payload_boundaries','constructor_boundaries','transport_boundaries','control_boundaries','omission_boundaries','retention_boundaries','callback_boundaries','callback_draw_boundaries'):
            if m[key]!=n:raise ValueError('Inherited comparison omitted: '+key)
        if any(m[k]!=2*n for k in ('full_actor_sides','full_dto_sides','snapshot_actor_sides')):raise ValueError('Independent actors omitted')
    stats_path=ROOT/'tmp/selfplay-p3w-statistics-01/run-manifest.json';stats=verify_manifest(stats_path);source_check(stats)
    result=read(stats_path.parent/'statistics.json');previous=read(stats_path.parent/'previous-opportunities.json')
    # This release seals diagnostic outcomes, including failed statistical gates.
    # No missing coverage, wide interval or rejection can become an admission pass.
    if stats['games']!=512 or stats['complete_games']!=512 or stats['test_count']!=25 or stats['native_training_teams_admitted'] or stats['complete_supported_domain_contract']:raise ValueError('Statistics incomplete or admission changed')
    if stats['boundaries']!=sum(m['projected_boundaries'] for m in runs) or stats['unique_words']!=sum(m['unique_post_entry_words'] for m in runs):raise ValueError('Actual-word denominators changed')
    if stats['coverage_missing']!=[t['id'] for t in result['tests'] if not t['coverage_pass']] or stats['precision_missing']!=[t['id'] for t in result['tests'] if not t['precision_pass']] or stats['applied_family_pass']!=not_missing(stats):raise ValueError('Incomplete gates hidden')
    if previous['test_count']!=40 or previous['distribution_rejections']!=stats['previous_opportunity_rejections']:raise ValueError('Earlier opportunity tests omitted')
    freeze=read(START/'design-freeze.json')
    revision=read(START/'closed-contract-revision.json')
    if freeze['design_sha256']!=file_hash(ROOT/'config/selfplay/effects_statistics.json') or freeze['schedule_sha256']!=file_hash(START/'schedule.json') or freeze['closed_contract_sha256']!=revision['prior_contract_sha256'] or revision['current_contract_sha256']!=file_hash(ROOT/'config/selfplay/closed_driver.json') or revision['new_build_sha256']!=file_hash(BUILD):raise ValueError('Prospective design or explicit repair revision changed')
    if len(validate_schedule(strict_json(START/'schedule.json'))['games'])!=512:raise ValueError('Frozen schedule incomplete')
    counts=[tests(START/'selfplay-tests-03.xml'),tests(START/'adjacent-tests-01.xml')]
    if counts!=[1183,83] or tests(START/'targeted-tests-04.xml')!=50:raise ValueError('Final regressions missing')
    native=read(BUILD.parent/'native-test-command.json')
    if native['exit_code'] or '86 passed' not in native['stdout']:raise ValueError('Repaired native regressions failed')
    for label,count in [('rust_dispatch',10),('rust_fast',2)]:
        command=read(START/f'{label}-command.json')
        if command['exit_code'] or f'{count} passed' not in command['stdout']:raise ValueError('Rust regression failed')
    cross=[read(START/f'uninstrumented-{policy}-final.json') for policy in POLICIES]
    if any(r['errors'] or r['games']!=8 for r in cross):raise ValueError('Original reference crosscheck failed')
    repair_cross=read(START/'uninstrumented-cap-regression.json')
    if repair_cross['errors'] or repair_cross['games']!=1 or repair_cross['boundaries']!=36:raise ValueError('Uninstrumented repair witness failed')
    bench_path=ROOT/'tmp/selfplay-p3w-benchmark-01/run-manifest.json';bench=verify_manifest(bench_path)
    if bench['campaign']['sha256']!=file_hash(paths[0]) or bench['games_per_repetition']!=64 or len(bench['results'])!=3 or len({r['sequence_sha256'] for r in bench['results']})!=1:raise ValueError('Benchmark incomplete')
    regression_path=ROOT/'tmp/selfplay-p3w-cap-regression-01/run-manifest.json';regression=verify_manifest(regression_path)
    if regression['errors'] or regression['projected_boundaries']!=36 or regression['complete_diagnostic_games']!=1:raise ValueError('Reached repair regression missing')
    external=[old_path,BUILD,stats_path,bench_path,regression_path,*paths,*failed_paths]
    for listing in sorted(START.rglob('*-files.json')):
        for row in read(listing):
            p=Path(row['path'])
            if file_hash(p)!=row['sha256']:raise ValueError('Recorded development/interrupted output changed')
            external.append(p)
    out.mkdir(parents=True)
    replay_command=read(START/'p2-replay-command.json')
    if replay_command['exit_code']:raise ValueError('Fresh P2 replay failed')
    shutil.copyfile(START/'p2-replay-command.json',out/'p2-replay-command.json')
    replay=json.loads(replay_command['stdout'])
    if (replay['verified_transitions'],replay['verified_final_states'])!=(240,16):raise ValueError('P2 replay incomplete')
    preservation={'starting_files':len(before),'unaffected_files_verified':len(before)-2,'modified':sorted(MODIFIED),'added':sorted(ADDED),'prior_release':bound(old_path),'historical_manifests_verified':list(historical.values()),'engines':engines,'p2_runtime_files_preserved':len(b['reference_release']['runtime']),'interrupted_attempt':bound(START/'interrupted-attempt-01/record.json')}
    write_json(out/'preservation.json',preservation)
    for name in sorted(MODIFIED|ADDED):
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    external += [p for p in START.rglob('*') if p.is_file() and not any(part.startswith('pytest-') for part in p.relative_to(START).parts)]
    external += sorted((ROOT/'tmp').glob('p3w-*.py'))
    external=list(dict.fromkeys(external))
    payload={'schema':'closed-driver-applied-effect-release-v1','games':512,'boundaries':stats['boundaries'],'unique_actual_words':stats['unique_words'],'statistical_tests':25,'coverage_missing':stats['coverage_missing'],'precision_missing':stats['precision_missing'],'distribution_rejections':stats['distribution_rejections'],'applied_family_pass':stats['applied_family_pass'],'previous_opportunity_tests':40,'previous_opportunity_coverage_missing':stats['previous_opportunity_coverage_missing'],'python_tests':sum(counts),'selfplay_tests':counts[0],'adjacent_tests':counts[1],'targeted_tests':50,'rust_test_executions':98,'distinct_rust_tests':90,'uninstrumented_games':32,'uninstrumented_boundaries':sum(r['boundaries'] for r in cross),'native_repair':'Reached capped Parting Shot hit still consumes two Update events; old build and failed run retained','preservation':preservation,'p2_replay':replay,'historical_build_unresolved_keys':2,'argument_status':'Closed diagnostic entry enforced; semantic review and full contract remain incomplete','complete_supported_domain_contract':False,'native_training_teams_admitted':0,'native_training_families_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured','remaining':['Close missing applied-effect coverage and realized precision using a new prospective diagnostic campaign; certify transient flinch and remaining ordering/application interactions','Review complete PRNG/future-state and constructor/entry conditional reachability arguments with enforced driver; preserve historical unresolved overlays','Freeze complete contract; run exact-team/opponent-pool admission >=1000 full games and >=100000 boundaries','Then measure collection throughput and expand admitted diversity'],
      'artifacts':{**{p.relative_to(out).as_posix():bound(p) for p in out.rglob('*') if p.is_file()},**{'evidence/'+str(i):bound(p) for i,p in enumerate(external)}}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k not in ('artifacts','preservation','p2_replay')}))

def not_missing(stats):return not stats['coverage_missing'] and not stats['precision_missing'] and not stats['distribution_rejections']
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.out)
