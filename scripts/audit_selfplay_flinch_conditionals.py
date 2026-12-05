"""Seal isolated flinch and prospective conditional diagnostics, zero admission."""
from pathlib import Path
import argparse,json,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.settings import SHOWDOWN_DIR
from scripts.audit_selfplay_admission import verify_manifest
from scripts.audit_selfplay_transitions import source_check,tests,bound,read
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.coverage_driver import validate_schedule
from src.doubles.selfplay.conditional_chance import evaluate
from src.doubles.selfplay.provenance import file_hash,digest,write_json,git_inventory
START=ROOT/'tmp/selfplay-p3z-start-01';BUILD=ROOT/'tmp/selfplay-p3w-build-01/build-manifest.json'
NAMES=('terrain-a','terrain-b','contact')
MODIFIED={'docs/AGENT_HANDOFF.md','docs/selfplay/CONTINUATION.md'}
ADDED={'config/selfplay/conditional_chance.json','config/selfplay/flinch_transitions.json',
 'src/doubles/selfplay/conditional_chance.py','src/doubles/selfplay/flinch_transitions.py',
 'scripts/check_selfplay_conditionals.py','scripts/check_selfplay_conditional_statistics.py',
 'scripts/check_selfplay_flinch_transitions.py','scripts/selfplay_flinch_transitions.js',
 'tools/selfplay_general/flinch_fixtures.rs','tests/selfplay/test_conditional_chance.py',
 'tests/selfplay/test_flinch_transitions.py','scripts/audit_selfplay_flinch_conditionals.py',
 'docs/selfplay/P3Z_FLINCH_CONDITIONAL_STARTUP.md'}

def clean_game_run(m,count):
    source_check(m)
    if m['errors'] or m['complete_diagnostic_games']!=count or m['gen5_previews']!=count or m['build']['sha256']!=file_hash(BUILD):raise ValueError('Unclean exact-build campaign')
    n=m['projected_boundaries']
    for k in ('gen5_boundaries','gen5_restored_boundaries','chance_boundaries','future_boundaries','ordered_chance_boundaries','raw_snapshot_states','snapshots','logging_boundaries','dependencies_boundaries','queue_boundaries','forward_boundaries','payload_boundaries','constructor_boundaries','transport_boundaries','control_boundaries','omission_boundaries','retention_boundaries','callback_boundaries','callback_draw_boundaries'):
        if m[k]!=n:raise ValueError('Missing full comparison: '+k)
    if any(m[k]!=2*n for k in ('full_actor_sides','full_dto_sides','snapshot_actor_sides')):raise ValueError('Missing actor comparison')
    return n

def audit(out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp required')
    before={r['path']:r['sha256'] for r in read(START/'source.json')['source_tree']['files']};after={r['path']:r['sha256'] for r in git_inventory(ROOT)['source_tree']['files']}
    if {p for p in before if before[p]!=after.get(p)}!=MODIFIED or set(after)-set(before)!=ADDED:raise ValueError('Unexpected workspace changes')
    for row in read(START/'prior-documents.json'):
        p=Path(row['frozen_path'])
        if file_hash(p)!=row['sha256'] or not (ROOT/row['path']).read_bytes().endswith(p.read_bytes()):raise ValueError('Prior handoff lost')
    old_path=ROOT/'tmp/selfplay-p3y-release-01/run-manifest.json';old=verify_manifest(old_path);b=verify_manifest(BUILD);source_check(b)
    for row in read(START/'prior-manifests.json'):
        if file_hash(Path(row['path']))!=row['sha256']:raise ValueError('Prior seal changed')
    history={};rows=old['preservation']['historical_manifests_verified']+[old['preservation']['prior_release']]
    rows += [r for r in old['artifacts'].values() if Path(r['path']).name in ('run-manifest.json','build-manifest.json')]
    for row in rows:
        p=Path(row['path']);key=str(p.resolve())
        if file_hash(p)!=row['sha256']:raise ValueError('Historical manifest changed')
        if key not in history:
            m=verify_manifest(p);history[key]={**bound(p),'manifest_sha256':m['manifest_sha256']}
    for row in b['reference_release']['runtime']:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('P2 runtime changed')
    engines=[verify_engine_manifest(p,r) for p,r in [(ROOT/'tmp/selfplay-p0-verification-06/engine.json',Path(b['engine_root'])),(ROOT/'tmp/selfplay-p0-audit-04/engine.json',SHOWDOWN_DIR)]]
    main_paths=[ROOT/f'tmp/selfplay-p3z-{n}-01/run-manifest.json' for n in NAMES];mains=[verify_manifest(p) for p in main_paths]
    boundaries=sum(clean_game_run(m,256) for m in mains);words=sum(m['unique_post_entry_words'] for m in mains)
    recovery=read(START/'main-manifest-reverification.json');interruption=read(START/'main-wrapper-interruption.json')
    if recovery['exit_code'] or [r['sha256'] for r in recovery['runs']]!=[file_hash(p) for p in main_paths] or interruption['wrapper_exit_code']!=1:raise ValueError('Missing honest main wrapper/reverification evidence')
    for name in NAMES:
        if not (START/(name+'-invocation.json')).is_file():raise ValueError('Exact main invocation missing')
    schedule=validate_schedule(strict_json(START/'schedule.json'));design=strict_json(ROOT/'config/selfplay/conditional_chance.json')
    frozen=read(START/'conditional-design-freeze.json')
    for key,p in [('design_sha256',ROOT/'config/selfplay/conditional_chance.json'),('schedule_sha256',START/'schedule.json'),('old_closed_contract_sha256',ROOT/'config/selfplay/coverage_driver.json')]:
        if file_hash(p)!=frozen[key]:raise ValueError('Conditional design changed')
    if len(schedule['games'])!=768:raise ValueError('Incomplete prospective schedule')
    for name,sha in frozen['previous_designs'].items():
        if file_hash(ROOT/name)!=sha:raise ValueError('Old statistical family changed')
    for row in read(START/'runtime-freeze.json')['files']:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('Main runtime changed')
    stats_path=ROOT/'tmp/selfplay-p3z-statistics-01/run-manifest.json';stats=verify_manifest(stats_path);source_check(stats)
    samples=read(stats_path.parent/'samples.json');recalculated=evaluate(samples,design)
    if any(stats[k]!=v for k,v in recalculated.items()) or stats['schema']!='conditional-startup-statistics-v1' or stats['games']!=768 or stats['complete_games']!=768 or stats['test_count']!=8 or stats['boundaries']!=boundaries:raise ValueError('Conditional statistics scope or verdict mismatch')
    if stats['runs']!=[bound(p) for p in main_paths]:raise ValueError('Conditional campaign substitution')
    fixture_path=ROOT/'tmp/selfplay-p3z-flinch-02/run-manifest.json';fixture=verify_manifest(fixture_path);source_check(fixture)
    if fixture['errors'] or fixture['fixture_count']!=1536 or fixture['compared_stages']!=4608 or fixture['restored_native_residuals']!=1536 or fixture['normal_battle_games'] or fixture['natural_frequency_samples'] or fixture['native_runtime_sources_edited'] or fixture['supported_driver_reachability_proved']:raise ValueError('Isolated fixtures misclassified')
    for row in read(fixture_path.parent/'native-source-bindings.json'):
        if b['artifacts'][row['path']]['sha256']!=row['sha256'] or file_hash(fixture_path.parent/row['path'])!=row['sha256']:raise ValueError('Copied native source changed')
    if list(fixture_path.parent.glob('*.dll')):raise ValueError('Fixture must not create training DLL')
    fixture_freeze=read(START/'flinch-design-freeze-02.json')
    if file_hash(ROOT/'config/selfplay/flinch_transitions.json')!=fixture_freeze['sha256'] or digest(read(fixture_path.parent/'fixtures.json'))!=fixture_freeze['fixtures_sha256']:raise ValueError('Revised unit matrix drift')
    failed_path=ROOT/'tmp/selfplay-p3z-flinch-01/run-manifest.json';failed=verify_manifest(failed_path)
    if failed['errors']!=[['.192.stages.1.lines.length',4,3]] or read(START/'flinch-command.json')['exit_code']!=1:raise ValueError('Failed setup attempt lost')
    counts=[tests(START/'selfplay-tests-02.xml'),tests(START/'adjacent-tests-01.xml')];targeted=tests(START/'conditional-tests-01.xml')+tests(START/'flinch-tests-02.xml')
    if counts!=[1301+targeted,83]:raise ValueError('Missing final Python tests')
    for name in ('selfplay_tests_02','adjacent_tests','stats','flinch-02','p2-replay','benchmark','dev'):
        if read(START/(name+'-command.json'))['exit_code']:raise ValueError('Failed command '+name)
    for p,count in [(fixture_path.parent/'native-tests-command.json',89),(START/'rust_dispatch-command.json',10),(START/'rust_fast-command.json',2)]:
        row=read(p)
        if row['exit_code'] or f'{count} passed' not in row['stdout']:raise ValueError('Rust tests failed')
    crosses=[read(START/(n+'-uninstrumented.json')) for n in NAMES]
    for name,cross in zip(NAMES,crosses,strict=True):
        if cross['errors'] or cross['games']!=8 or read(START/('uninstrumented-'+name+'-command.json'))['exit_code']:raise ValueError('Original subset failed')
    bench_path=ROOT/'tmp/selfplay-p3z-benchmark-01/run-manifest.json';bench=verify_manifest(bench_path)
    if bench['campaign']['sha256']!=file_hash(main_paths[0]) or bench['games_per_repetition']!=64 or len(bench['results'])!=3 or len({r['sequence_sha256'] for r in bench['results']})!=1:raise ValueError('Benchmark failed')
    replay_command=read(START/'p2-replay-command.json');replay=json.loads(replay_command['stdout'])
    if replay_command['exit_code'] or (replay['verified_transitions'],replay['verified_final_states'])!=(240,16):raise ValueError('Fresh P2 replay failed')
    dev_path=ROOT/'tmp/selfplay-p3z-dev-01/run-manifest.json';dev=verify_manifest(dev_path);clean_game_run(dev,4)
    for component in (*mains,stats,fixture,failed,bench,dev):
        if component.get('native_training_teams_admitted',0) or component.get('admission_games',0) or component.get('admission_boundaries',0) or component.get('complete_supported_domain_contract',False):raise ValueError('Unexpected admission promotion')
    review=read(START/'review-binding.json')
    if file_hash(ROOT/review['path'])!=review['sha256']:raise ValueError('Review changed')
    out.mkdir(parents=True);preservation={'starting_files':len(before),'unaffected_files_verified':len(before)-2,'added':sorted(ADDED),'modified':sorted(MODIFIED),'prior_release':bound(old_path),'historical_manifests_verified':list(history.values()),'engines':engines,'p2_runtime_files_preserved':len(b['reference_release']['runtime'])};write_json(out/'preservation.json',preservation)
    for name in sorted(ADDED|MODIFIED):
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    external=[old_path,BUILD,*main_paths,stats_path,fixture_path,failed_path,bench_path,dev_path]
    external += [p for p in START.rglob('*') if p.is_file() and not any(x.startswith('pytest-') for x in p.relative_to(START).parts)]
    external += sorted((ROOT/'tmp').glob('p3z-*.py'))
    payload={'schema':'flinch-conditional-release-v1','games':768,'boundaries':boundaries,'unique_actual_words':words,'conditional_tests':stats['tests'],'conditional_family_pass':stats['conditional_family_pass'],'prior_families_pooled':False,'isolated_fixtures':1536,'isolated_stages':4608,'natural_games_from_fixtures':0,'failed_fixture_attempt_preserved':bound(failed_path),'python_tests':sum(counts),'selfplay_tests':counts[0],'adjacent_tests':counts[1],'targeted_tests':targeted,'rust_test_executions':101,'distinct_rust_tests':93,'uninstrumented_games':24,'uninstrumented_boundaries':sum(c['boundaries'] for c in crosses),'preservation':preservation,'p2_replay':replay,'complete_supported_domain_contract':False,'native_training_teams_admitted':0,'native_training_families_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured','remaining':['Normal-driver transient-flinch context/state export and independent complete application-boundary review','Conditional startup/ordering source argument and complete PRNG/future-state proof; eight empirical cells are not general IID evidence','Original P3w/P3x families remain incomplete; rare Protect 243/729 reachability or reviewed alternative gate remains','Freeze complete contract before new >=1000-game/>=100000-boundary admission; then collection throughput, diversity and policy training'],'artifacts':{**{p.relative_to(out).as_posix():bound(p) for p in out.rglob('*') if p.is_file()},**{'evidence/'+str(i):bound(p) for i,p in enumerate(external)}}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k not in ('artifacts','preservation','p2_replay','conditional_tests')}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.out)
