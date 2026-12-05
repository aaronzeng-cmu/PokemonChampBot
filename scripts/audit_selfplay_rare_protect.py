"""Seal rare Protect witnesses and supplied flinch clear kernels; no admission."""
from pathlib import Path
import argparse,sys,json,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.settings import SHOWDOWN_DIR
from scripts.audit_selfplay_admission import verify_manifest
from scripts.audit_selfplay_transitions import bound,read,tests,source_check
from scripts.audit_selfplay_flinch_audit import FIELDS
from src.doubles.selfplay.rare_protect import validate_schedule,design
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import file_hash,git_inventory,write_json,digest
START=ROOT/'tmp/selfplay-p3ab-start-01';BUILD=ROOT/'tmp/selfplay-p3aa-build-02/build-manifest.json'
MODIFIED={'docs/AGENT_HANDOFF.md','docs/selfplay/CONTINUATION.md'}
ADDED={'scripts/selfplay_rare_protect_policy.js','scripts/selfplay_rare_protect_profile.js','config/selfplay/rare_protect.json','config/selfplay/rare_protect_driver.json','tools/selfplay_general/rare_protect_search.rs','src/doubles/selfplay/rare_protect.py','scripts/selfplay_rare_protect_driver.js','scripts/selfplay_rare_protect_oracle.js','scripts/check_selfplay_rare_protect.py','scripts/search_selfplay_rare_protect.py','scripts/check_selfplay_rare_protect_evidence.py','tools/selfplay_general/flinch_lifetime_fixtures.rs','scripts/selfplay_flinch_lifetime.js','src/doubles/selfplay/flinch_lifetime.py','scripts/check_selfplay_flinch_lifetime.py','tests/selfplay/test_rare_protect.py','tests/selfplay/test_flinch_lifetime.py','scripts/audit_selfplay_rare_protect.py','docs/selfplay/P3AB_PROTECT_REACHABILITY_FLINCH_LIFETIME.md'}
ADDED|={'config/selfplay/rare_protect_success.json','src/doubles/selfplay/rare_protect_success.py','tools/selfplay_general/rare_protect_success_search.rs','scripts/search_selfplay_rare_protect_success.py','scripts/check_selfplay_rare_protect_success.py','tests/selfplay/test_rare_protect_success.py'}
def complete(m,count):
    source_check(m);n=m['projected_boundaries']
    if m['errors'] or m['complete_diagnostic_games']!=count or m['gen5_previews']!=count or m['build']['sha256']!=file_hash(BUILD):raise ValueError('Unclean exact-build complete campaign')
    if any(m[k]!=n for k in FIELDS) or any(m[k]!=2*n for k in ('full_actor_sides','full_dto_sides','snapshot_actor_sides')):raise ValueError('Missing complete comparison')
    return n
def audit(out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp required')
    before={r['path']:r['sha256'] for r in read(START/'source.json')['source_tree']['files']};after={r['path']:r['sha256'] for r in git_inventory(ROOT)['source_tree']['files']}
    if {n for n in before if before[n]!=after.get(n)}!=MODIFIED or set(after)-set(before)!=ADDED:raise ValueError('Unexpected workspace edits')
    for row in read(START/'prior-documents.json'):
        q=Path(row['frozen_path'])
        if file_hash(q)!=row['sha256'] or not (ROOT/row['path']).read_bytes().endswith(q.read_bytes()):raise ValueError('Old handoff suffix lost')
    old_path=ROOT/'tmp/selfplay-p3aa-release-01/run-manifest.json';old=verify_manifest(old_path);b=verify_manifest(BUILD);source_check(b)
    for row in read(START/'prior-manifests.json'):
        if file_hash(Path(row['path']))!=row['sha256']:raise ValueError('Prior seal changed')
    history={};rows=old['preservation']['historical_manifests_verified']+[old['preservation']['prior_release']]+[r for r in old['artifacts'].values() if Path(r['path']).name in ('run-manifest.json','build-manifest.json')]
    for row in rows:
        q=Path(row['path']);key=str(q.resolve())
        if file_hash(q)!=row['sha256']:raise ValueError('Historical seal changed')
        if key not in history:history[key]={**bound(q),'manifest_sha256':verify_manifest(q)['manifest_sha256']}
    foundation=verify_manifest(ROOT/'tmp/selfplay-p3w-build-01/build-manifest.json')
    for row in foundation['reference_release']['runtime']:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('P2 runtime changed')
    engines=[verify_engine_manifest(q,r) for q,r in [(ROOT/'tmp/selfplay-p0-verification-06/engine.json',Path(b['engine_root'])),(ROOT/'tmp/selfplay-p0-audit-04/engine.json',SHOWDOWN_DIR)]]
    paths={k:ROOT/f'tmp/selfplay-p3ab-{v}/run-manifest.json' for k,v in [('search','search-01'),('witness','witnesses-01'),('evidence','evidence-02'),('lifetime','lifetime-01'),('dev','dev-01'),('benchmark','benchmark-01'),('success_search','success-search-01'),('success_witness','success-witness-01'),('success_evidence','success-evidence-01')]};manifests={k:verify_manifest(q) for k,q in paths.items()}
    for k in ('search','witness','evidence','lifetime','dev','success_search','success_witness','success_evidence'):source_check(manifests[k])
    m=manifests['witness'];n=complete(m,8);complete(manifests['dev'],1)
    s=manifests['search'];ev=manifests['evidence'];life=manifests['lifetime'];d=design()
    freeze=read(paths['search'].parent/'search-freeze.json')
    if freeze['design']!=d or freeze['build_sha256']!=file_hash(BUILD):raise ValueError('Prospective search design changed')
    for name,sha in freeze['sources'].items():
        if file_hash(ROOT/name)!=sha:raise ValueError('Frozen search source changed')
    schedule=validate_schedule(read(paths['search'].parent/'selected-schedule.json'))
    if len(schedule['games'])!=8 or s['trials']!=105021121 or s['selected_seeds']!=8 or ev['boundaries']!=n or ev['games']!=8 or ev['errors'] or not ev['all_six_counters_have_supported_driver_witnesses']:raise ValueError('Missing exact selected witnesses')
    if ev['campaign']['sha256']!=file_hash(paths['witness']) or ev['search']['sha256']!=file_hash(paths['search']):raise ValueError('Evidence input drift')
    for counter in ('3','9','27','81','243','729'):
        if ev['counter_contexts'][counter]!={'attempts':8,'successes':0 if counter=='729' else 8,'failures':8 if counter=='729' else 0}:raise ValueError('Witness context count drift')
    if life['fixture_count']!=288 or life['compared_stages']!=576 or life['private_clone_continuations']!=288 or life['errors'] or life['native_runtime_sources_edited'] or life['normal_faint_switch_internal_points_exported'] or life['source_general_lifetime_proof']:raise ValueError('Incomplete isolated clear kernels')
    for row in read(paths['lifetime'].parent/'native-source-bindings.json'):
        if file_hash(paths['lifetime'].parent/row['path'])!=b['artifacts'][row['path']]['sha256']:raise ValueError('Native clear copy edited')
    cross=read(START/'uninstrumented.json')
    if cross['errors'] or cross['games']!=8 or cross['boundaries']!=n:raise ValueError('Original uninstrumented check failed')
    success_n=complete(manifests['success_witness'],1);ss=manifests['success_search'];se=manifests['success_evidence']
    from src.doubles.selfplay.rare_protect_success import design as success_design
    sf=read(paths['success_search'].parent/'search-freeze.json')
    if sf['design']!=success_design() or ss['trials']!=5004382041 or ss['selected_seeds']!=1:raise ValueError('Separate success design/bound changed')
    for name,sha in sf['sources'].items():
        if file_hash(ROOT/name)!=sha:raise ValueError('Separate success frozen source changed')
    if se['errors'] or se['counter_729_successes']!=1 or se['boundaries']!=success_n or se['campaign']['sha256']!=file_hash(paths['success_witness']) or se['search']['sha256']!=file_hash(paths['success_search']):raise ValueError('Missing actual counter-729 success')
    sc=read(START/'success-uninstrumented.json')
    if sc['errors'] or sc['games']!=1 or sc['boundaries']!=success_n:raise ValueError('Uninstrumented successful witness failed')
    counts=[tests(START/'selfplay-tests-01.xml'),tests(START/'adjacent-tests-01.xml')];targeted=tests(START/'targeted-tests-01.xml')
    extra_tests=tests(START/'success-targeted-tests-01.xml')
    if counts!=[1418,83] or targeted!=46 or extra_tests!=10:raise ValueError('Incomplete Python tests')
    for path,count in [(paths['lifetime'].parent/'rust-tests-command.json',92),(paths['search'].parent/'rust-tests-command.json',2),(paths['success_search'].parent/'rust-tests-command.json',2),(START/'rust_dispatch-command.json',10),(START/'rust_fast-command.json',2)]:
        cmd=read(path)
        if cmd['exit_code'] or f'{count} passed' not in cmd['stdout']:raise ValueError('Rust tests failed')
    for label in ('search','dev','witnesses','cross','selfplay_tests','adjacent_tests','targeted','success_targeted','rust_dispatch','rust_fast','p2-replay','benchmark','success-search','success-witness','success-cross','success-evidence'):
        if read(START/(label+'-command.json'))['exit_code']:raise ValueError('Final command failed: '+label)
    replay=json.loads(read(START/'p2-replay-command.json')['stdout'])
    if (replay['verified_transitions'],replay['verified_final_states'])!=(240,16):raise ValueError('P2 replay failed')
    bench=manifests['benchmark']
    if bench['campaign']['sha256']!=file_hash(paths['witness']) or bench['games_per_repetition']!=8 or bench['boundaries_per_repetition']!=n or len(bench['results'])!=3 or len({r['sequence_sha256'] for r in bench['results']})!=1:raise ValueError('Incomplete measured diagnostic benchmark')
    for m in manifests.values():
        if m.get('native_training_teams_admitted',0) or m.get('admission_games',0) or m.get('admission_boundaries',0) or m.get('complete_supported_domain_contract',False):raise ValueError('Unexpected admission promotion')
    out.mkdir(parents=True);preservation={'starting_files':len(before),'unaffected_files_verified':len(before)-2,'modified':sorted(MODIFIED),'added':sorted(ADDED),'prior_release':bound(old_path),'historical_manifests_verified':list(history.values()),'engines':engines,'p2_runtime_files_preserved':len(foundation['reference_release']['runtime'])};write_json(out/'preservation.json',preservation)
    for name in sorted(ADDED|MODIFIED):
        q=out/'source'/name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,q)
    external=[old_path,BUILD,*paths.values(),ROOT/'tmp/selfplay-p3ab-evidence-01/run-manifest.json',ROOT/'scripts/benchmark_selfplay_gen5.py']
    external += [q for q in START.rglob('*') if q.is_file() and not any(x.startswith('pytest-') for x in q.relative_to(START).parts)]
    external += sorted((ROOT/'tmp').glob('p3ab-*.py'))
    payload={'schema':'rare-protect-flinch-lifetime-release-v1','selected_complete_games':9,'boundaries':n+success_n,'unique_actual_post_entry_words':manifests['witness']['unique_post_entry_words']+manifests['success_witness']['unique_post_entry_words'],'selected_initial_seed_trials':s['trials'],'separate_success_trials':ss['trials'],'counter_contexts_first_search':ev['counter_contexts'],'separate_counter_729_successes':1,'isolated_clear_contexts':288,'isolated_compared_stages':576,'private_clone_continuations':288,'original_uninstrumented_games':9,'original_uninstrumented_boundaries':n+success_n,'python_tests':sum(counts)+extra_tests,'selfplay_tests':counts[0]+extra_tests,'full_selfplay_suite_tests':counts[0],'separate_later_success_tests':extra_tests,'adjacent_tests':counts[1],'new_targeted_tests':targeted+extra_tests,'rust_test_executions':108,'distinct_rust_tests':100,'new_rust_tests':6,'preservation':preservation,'p2_replay':replay,'measured_diagnostic_games_per_second':bench['median_diagnostic_games_per_second'],'complete_supported_domain_contract':False,'native_training_teams_admitted':0,'native_training_families_admitted':0,'natural_frequency_samples':0,'independent_games_credit':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured','remaining':['Independent source completeness/flinch lifetime control-flow review; direct clear kernels and source sites do not export every normal internal clear point','Connected constructor/entry/conditional PRNG/future-state argument, including output-only diagnostic retention','Review prospective replacement of rare Protect frequency cells; selected witnesses do not repair original families','Freeze complete contract before new >=1000-game/>=100000-boundary full admission, then collection/diversity/training'],'artifacts':{**{q.relative_to(out).as_posix():bound(q) for q in out.rglob('*') if q.is_file()},**{'evidence/'+str(i):bound(q) for i,q in enumerate(external)}}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k not in ('artifacts','preservation','p2_replay')}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.out)
