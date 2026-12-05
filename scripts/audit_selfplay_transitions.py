"""Seal Moonblast and isolated Protect evidence, preserving zero admission."""
from pathlib import Path
import argparse,json,shutil,sys,xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.settings import SHOWDOWN_DIR
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.moonblast_driver import validate_schedule
from src.doubles.selfplay.provenance import file_hash,digest,write_json,git_inventory
START=ROOT/'tmp/selfplay-p3y-start-01';BUILD=ROOT/'tmp/selfplay-p3w-build-01/build-manifest.json'
MODIFIED={'docs/AGENT_HANDOFF.md','docs/selfplay/CONTINUATION.md'}
ADDED={'config/selfplay/moonblast_driver.json','config/selfplay/moonblast_statistics.json','config/selfplay/protect_transitions.json','config/selfplay/protect_reachability.json',
 'src/doubles/selfplay/moonblast_driver.py','src/doubles/selfplay/moonblast_statistics.py','src/doubles/selfplay/protect_transitions.py',
 'scripts/check_selfplay_moonblast.py','scripts/check_selfplay_moonblast_statistics.py','scripts/selfplay_moonblast_driver.js','scripts/selfplay_moonblast_policy.js','scripts/selfplay_moonblast_oracle.js',
 'scripts/check_selfplay_protect_transitions.py','scripts/selfplay_protect_transitions.js','scripts/check_selfplay_protect_reachability.py','tools/selfplay_general/protect_fixtures.rs',
 'tests/selfplay/test_moonblast.py','tests/selfplay/test_protect_transitions.py','tests/selfplay/test_protect_reachability.py','scripts/audit_selfplay_transitions.py','docs/selfplay/P3Y_MOONBLAST_PROTECT_TRANSITIONS.md'}

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def bound(p):return {'path':str(p.resolve()),'sha256':file_hash(p)}
def source_check(m):
    for n,r in m['artifacts'].items():
        if n.startswith('source/') and file_hash(ROOT/n.removeprefix('source/'))!=r['sha256']:raise ValueError('Current evidence source drift: '+n)
def tests(p):
    cases=ET.parse(p).getroot().findall('.//testcase')
    if any(c.find(k) is not None for c in cases for k in ('error','failure','skipped')):raise ValueError('Unclean tests')
    return len(cases)

def audit(out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp required')
    before={r['path']:r['sha256'] for r in read(START/'source.json')['source_tree']['files']};after={r['path']:r['sha256'] for r in git_inventory(ROOT)['source_tree']['files']}
    if {p for p in before if before[p]!=after.get(p)}!=MODIFIED or set(after)-set(before)!=ADDED:raise ValueError('Unexpected workspace changes')
    for row in read(START/'prior-documents.json'):
        p=Path(row['frozen_path'])
        if file_hash(p)!=row['sha256'] or not (ROOT/row['path']).read_bytes().endswith(p.read_bytes()):raise ValueError('Old handoff suffix lost')
    old_path=ROOT/'tmp/selfplay-p3x-release-01/run-manifest.json';old=verify_manifest(old_path);b=verify_manifest(BUILD);source_check(b)
    for row in read(START/'prior-manifests.json'):
        if file_hash(Path(row['path']))!=row['sha256']:raise ValueError('Prior seal rewritten')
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
    main_path=ROOT/'tmp/selfplay-p3y-moonblast-01/run-manifest.json';main=verify_manifest(main_path);source_check(main)
    if main['errors'] or main['complete_diagnostic_games']!=256 or main['gen5_previews']!=256 or main['build']['sha256']!=file_hash(BUILD) or main['native_training_teams_admitted'] or read(START/'main-command.json')['exit_code']:raise ValueError('Unclean main campaign')
    n=main['projected_boundaries']
    for k in ('gen5_boundaries','gen5_restored_boundaries','chance_boundaries','future_boundaries','ordered_chance_boundaries','raw_snapshot_states','snapshots','logging_boundaries','dependencies_boundaries','queue_boundaries','forward_boundaries','payload_boundaries','constructor_boundaries','transport_boundaries','control_boundaries','omission_boundaries','retention_boundaries','callback_boundaries','callback_draw_boundaries'):
        if main[k]!=n:raise ValueError('Missing full comparison: '+k)
    if any(main[k]!=2*n for k in ('full_actor_sides','full_dto_sides','snapshot_actor_sides')):raise ValueError('Missing actors')
    frozen=read(START/'design-freeze.json')
    for key,p in [('design_sha256',ROOT/'config/selfplay/moonblast_statistics.json'),('schedule_sha256',START/'schedule.json'),('contract_sha256',ROOT/'config/selfplay/moonblast_driver.json')]:
        if file_hash(p)!=frozen[key]:raise ValueError('Prospective design changed')
    for name,sha in frozen['previous_designs'].items():
        if file_hash(ROOT/name)!=sha:raise ValueError('Old family changed')
    for row in read(START/'runtime-freeze.json')['files']:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('Main runtime changed')
    if len(validate_schedule(strict_json(START/'schedule.json'))['games'])!=256:raise ValueError('Incomplete schedule')
    stats_path=ROOT/'tmp/selfplay-p3y-statistics-01/run-manifest.json';stats=verify_manifest(stats_path);source_check(stats)
    if stats['schema']!='moonblast-effect-statistics-v1' or stats['games']!=256 or stats['complete_games']!=256 or stats['test_count']!=1 or stats['prior_families_pooled'] or stats['boundaries']!=n or stats['unique_words']!=main['unique_post_entry_words']:raise ValueError('Statistics scope mismatch')
    cell=stats['tests'][0]
    if stats['cell_pass']!=(cell['coverage_pass'] and cell['precision_pass'] and not cell['distribution_rejected']):raise ValueError('False statistical verdict')
    protect_path=ROOT/'tmp/selfplay-p3y-protect-01/run-manifest.json';protect=verify_manifest(protect_path);source_check(protect)
    if protect['errors'] or protect['fixture_count']!=660 or protect['compared_stages']!=1980 or protect['restored_native_residuals']!=660 or protect['normal_battle_games'] or protect['natural_frequency_samples'] or protect['native_runtime_sources_edited'] or protect['supported_driver_reachability_proved']:raise ValueError('Isolated fixtures misclassified')
    bindings=read(protect_path.parent/'native-source-bindings.json')
    for row in bindings:
        if b['artifacts'][row['path']]['sha256']!=row['sha256'] or file_hash(protect_path.parent/row['path'])!=row['sha256']:raise ValueError('Copied native source changed')
    if list(protect_path.parent.glob('*.dll')):raise ValueError('Fixture must not create training library')
    if file_hash(ROOT/'config/selfplay/protect_transitions.json')!=read(START/'protect-design-freeze.json')['spec_sha256']:raise ValueError('Fixture matrix drift')
    reach_path=ROOT/'tmp/selfplay-p3y-reachability-01/run-manifest.json';reach=verify_manifest(reach_path);source_check(reach)
    if reach['scanned_historical_games']!=1280 or not reach['outcome_selected'] or reach['natural_frequency_samples'] or reach['independent_games_credit'] or reach['all_counter_reachability_proved'] or reach['admission_games']:raise ValueError('Witnesses misclassified')
    if sorted(reach['found_counters']+reach['missing_counters'])!=[3,9,27,81,243,729] or file_hash(ROOT/'config/selfplay/protect_reachability.json')!=read(START/'reachability-design-freeze.json')['spec_sha256']:raise ValueError('Reachability scope changed')
    fresh=verify_manifest(reach_path.parent/'fresh/run-manifest.json');source_check(fresh)
    if fresh['errors'] or fresh['complete_diagnostic_games']!=reach['selected_witness_games'] or read(reach_path.parent/'uninstrumented.json')['errors']:raise ValueError('Witness rerun failed')
    counts=[tests(START/'selfplay-tests-01.xml'),tests(START/'adjacent-tests-01.xml')];targeted=sum(tests(START/name) for name in ('moonblast-tests-01.xml','protect-tests-01.xml','reachability-tests-01.xml'))
    if counts!=[1301,83] or targeted!=58:raise ValueError('Final Python tests incomplete')
    for p,count in [(protect_path.parent/'native-tests-command.json',89),(START/'rust_dispatch-command.json',10),(START/'rust_fast-command.json',2)]:
        row=read(p)
        if row['exit_code'] or f'{count} passed' not in row['stdout']:raise ValueError('Rust tests failed')
    cross=read(START/'uninstrumented.json')
    if cross['errors'] or cross['games']!=16:raise ValueError('Original subset failed')
    bench_path=ROOT/'tmp/selfplay-p3y-benchmark-01/run-manifest.json';bench=verify_manifest(bench_path)
    if bench['campaign']['sha256']!=file_hash(main_path) or bench['games_per_repetition']!=64 or len(bench['results'])!=3 or len({r['sequence_sha256'] for r in bench['results']})!=1:raise ValueError('Benchmark failed')
    replay_command=read(START/'p2-replay-command.json');replay=json.loads(replay_command['stdout'])
    if replay_command['exit_code'] or (replay['verified_transitions'],replay['verified_final_states'])!=(240,16):raise ValueError('Fresh P2 replay failed')
    dev_path=ROOT/'tmp/selfplay-p3y-dev-01/run-manifest.json';dev=verify_manifest(dev_path)
    if dev['errors'] or dev['complete_diagnostic_games']!=4:raise ValueError('Development evidence failed')
    for component in (main,stats,protect,reach,fresh,bench,dev):
        if component.get('native_training_teams_admitted',0) or component.get('admission_games',0) or component.get('admission_boundaries',0) or component.get('complete_supported_domain_contract',False):raise ValueError('Unexpected admission promotion')
    review=read(START/'review-binding.json')
    if file_hash(ROOT/review['path'])!=review['sha256']:raise ValueError('Review changed')
    out.mkdir(parents=True);preservation={'starting_files':len(before),'unaffected_files_verified':len(before)-2,'added':sorted(ADDED),'modified':sorted(MODIFIED),'prior_release':bound(old_path),'historical_manifests_verified':list(history.values()),'engines':engines,'p2_runtime_files_preserved':len(b['reference_release']['runtime'])};write_json(out/'preservation.json',preservation)
    for name in sorted(ADDED|MODIFIED):
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    external=[old_path,BUILD,main_path,stats_path,protect_path,reach_path,reach_path.parent/'fresh/run-manifest.json',bench_path,dev_path]
    external += [p for p in START.rglob('*') if p.is_file() and not any(x.startswith('pytest-') for x in p.relative_to(START).parts)]
    external += sorted((ROOT/'tmp').glob('p3y-*.py'))+sorted((ROOT/'tmp').glob('p3y-*.js'))
    payload={'schema':'moonblast-protect-release-v1','games':256,'boundaries':n,'unique_actual_words':main['unique_post_entry_words'],'moonblast':cell,'moonblast_cell_pass':stats['cell_pass'],'prior_families_pooled':False,'isolated_fixtures':660,'isolated_stages':1980,'natural_games_from_fixtures':0,'witness_found_counters':reach['found_counters'],'witness_missing_counters':reach['missing_counters'],'outcome_selected_witness_games':reach['selected_witness_games'],'witness_boundaries':reach['fresh_witness_boundaries'],'frequency_credit_from_witnesses':0,'python_tests':sum(counts),'selfplay_tests':counts[0],'adjacent_tests':counts[1],'targeted_tests':targeted,'rust_test_executions':101,'distinct_rust_tests':93,'uninstrumented_games':16,'uninstrumented_boundaries':cross['boundaries'],'preservation':preservation,'p2_replay':replay,'complete_supported_domain_contract':False,'native_training_teams_admitted':0,'native_training_families_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured','remaining':['Original P3w/P3x applied families remain incomplete; new one-cell family does not retroactively repair or pool them','Rare supported-driver reachability and a reviewed alternative proof contract, transient flinch and conditional entry/ordering semantics','Complete independent PRNG/future-state argument before frozen >=1000-game/>=100000-boundary admission','Collection throughput, certified diversity expansion and policy training only after admission'],'artifacts':{**{p.relative_to(out).as_posix():bound(p) for p in out.rglob('*') if p.is_file()},**{'evidence/'+str(i):bound(p) for i,p in enumerate(external)}}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k not in ('artifacts','preservation','p2_replay')}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.out)
