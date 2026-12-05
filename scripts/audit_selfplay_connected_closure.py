"""Seal review-ready connected arguments and a prospectively unaccepted gate."""
from pathlib import Path
import argparse,sys,json,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.settings import SHOWDOWN_DIR
from scripts.audit_selfplay_admission import verify_manifest
from scripts.audit_selfplay_transitions import bound,read,tests,source_check
from scripts.audit_selfplay_flinch_audit import FIELDS
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import file_hash,git_inventory,write_json,digest
START=ROOT/'tmp/selfplay-p3ac-start-01';BUILD=ROOT/'tmp/selfplay-p3aa-build-02/build-manifest.json'
MODIFIED={'docs/AGENT_HANDOFF.md','docs/selfplay/CONTINUATION.md'}
ADDED={'src/doubles/selfplay/flinch_flow.py','scripts/selfplay_closure_sources.js','src/doubles/selfplay/prng_closure.py','config/selfplay/connected_contract.json','src/doubles/selfplay/flinch_before_move.py','tools/selfplay_general/flinch_before_move_fixtures.rs','scripts/selfplay_flinch_before_move.js','scripts/check_selfplay_closure_transitions.py','src/doubles/selfplay/connected_closure.py','scripts/check_selfplay_connected_closure.py','src/doubles/selfplay/rare_protect_gate.py','scripts/check_selfplay_rare_protect_gate.py','config/selfplay/rare_protect_replacement.json','tests/selfplay/test_connected_closure.py','tests/selfplay/test_rare_protect_gate.py','scripts/audit_selfplay_connected_closure.py','docs/selfplay/P3AC_CONNECTED_SOURCE_CONTRACT.md'}
ADDED|={'src/doubles/selfplay/future_influence.py','scripts/check_selfplay_future_influence.py'}
def audit(out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp required')
    before={r['path']:r['sha256'] for r in read(START/'source.json')['source_tree']['files']};after={r['path']:r['sha256'] for r in git_inventory(ROOT)['source_tree']['files']}
    if {n for n in before if before[n]!=after.get(n)}!=MODIFIED or set(after)-set(before)!=ADDED:raise ValueError('Unexpected workspace edits')
    for row in read(START/'prior-documents.json'):
        q=Path(row['frozen_path'])
        if file_hash(q)!=row['sha256'] or not (ROOT/row['path']).read_bytes().endswith(q.read_bytes()):raise ValueError('Prior handoff suffix lost')
    old_path=ROOT/'tmp/selfplay-p3ab-release-01/run-manifest.json';old=verify_manifest(old_path);b=verify_manifest(BUILD);source_check(b)
    for row in read(START/'prior-manifests.json'):
        if file_hash(Path(row['path']))!=row['sha256']:raise ValueError('Old seal changed')
    history={};rows=old['preservation']['historical_manifests_verified']+[old['preservation']['prior_release']]+[r for r in old['artifacts'].values() if Path(r['path']).name in ('run-manifest.json','build-manifest.json')]
    for row in rows:
        q=Path(row['path']);key=str(q.resolve())
        if file_hash(q)!=row['sha256']:raise ValueError('Historical manifest changed')
        if key not in history:history[key]={**bound(q),'manifest_sha256':verify_manifest(q)['manifest_sha256']}
    for row in b['reference_release']['runtime']:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('P2 runtime changed')
    engines=[verify_engine_manifest(q,r) for q,r in [(ROOT/'tmp/selfplay-p0-verification-06/engine.json',Path(b['engine_root'])),(ROOT/'tmp/selfplay-p0-audit-04/engine.json',SHOWDOWN_DIR)]]
    paths={k:ROOT/f'tmp/selfplay-p3ac-{k}-01/run-manifest.json' for k in ('closure','gate','protect','before_move','main','benchmark','future','flinch-evidence')};ms={k:verify_manifest(q) for k,q in paths.items()}
    for k,m in ms.items():source_check(m)
    closure=ms['closure'];gate=ms['gate']
    if not closure['source_argument_candidate_ready'] or closure['review_status']!='pending_independent_review' or closure['validation']['source_proofs']!=13:raise ValueError('Connected argument incomplete')
    flow=read(paths['closure'].parent/'flinch_model.json');controls=read(paths['closure'].parent/'negative_controls.json');original=read(paths['closure'].parent/'original_candidate_decisions.json');native=read(paths['closure'].parent/'native_candidate_decisions.json')
    if not flow['conditional_model_pass'] or flow['abstract_states']!=23733 or flow['counterexample'] is not None or any(v is None for v in controls.values()):raise ValueError('Abstract proof/negative controls failed')
    if original['remaining_unresolved']!=0 or sum(len(v) for v in original['keys'].values())!=213 or native['types']!=18 or native['fields']!=141:raise ValueError('Candidate future-state classification changed')
    if gate['gate_accepted'] or gate['admission_campaign_allowed'] or gate['review_status']!='pending_independent_review' or not gate['replacement_evidence_ready'] or gate['complementary_fresh_statistical_cells']!=22:raise ValueError('Unreviewed gate was promoted')
    future=ms['future']
    if future['inherited_partial_fields']!=27 or future['status']!='pending_independent_review' or future['connected_argument']['sha256']!=file_hash(paths['closure']) or future['source_semantics_inferred_by_scanner']:raise ValueError('Concrete future-field supplement missing')
    for k,n,stages in [('protect',660,1980),('before_move',40,80)]:
        m=ms[k]
        if m['errors'] or m['fixtures']!=n or m['compared_stages']!=stages or m['private_clone_continuations']!=n or m['build']['sha256']!=file_hash(BUILD) or m['native_runtime_sources_edited']:raise ValueError('Current-build unit matrix incomplete')
        for row in read(paths[k].parent/'native-source-bindings.json'):
            if file_hash(paths[k].parent/row['path'])!=b['artifacts'][row['path']]['sha256']:raise ValueError('Copied native runtime changed')
        c=read(paths[k].parent/'rust-tests-command.json')
        if c['exit_code'] or '93 passed' not in c['stdout']:raise ValueError('Current native/fixture tests failed')
    freeze=read(START/'diagnostic-freeze.json')
    if not freeze['before_outcomes'] or freeze['cases']!=128 or freeze['schedule_sha256']!=file_hash(START/'schedule.json') or freeze['build_sha256']!=file_hash(BUILD):raise ValueError('Prospective diagnostic freeze changed')
    main=ms['main'];n=main['projected_boundaries']
    if main['errors'] or main['complete_diagnostic_games']!=128 or main['gen5_previews']!=128 or main['build']['sha256']!=file_hash(BUILD):raise ValueError('Unclean diagnostic campaign')
    if any(main[k]!=n for k in FIELDS) or any(main[k]!=2*n for k in ('full_actor_sides','full_dto_sides','snapshot_actor_sides')) or main['flinch_boundary']!=n or main['flinch_restored_boundaries']!=n:raise ValueError('Missing complete comparison')
    flinch=ms['flinch-evidence']
    if flinch['errors'] or flinch['games']!=128 or flinch['boundaries']!=n or flinch['statistical_frequency_claim'] or any(flinch['events'].get(k,0)!=main.get('flinch_events_'+k,0) for k in ('apply','block','expire')):raise ValueError('Normal flinch word ownership/application evidence failed')
    cross=read(START/'uninstrumented.json')
    if cross['errors'] or cross['games']!=12:raise ValueError('Uninstrumented original check failed')
    counts=[tests(START/'selfplay-tests-01.xml'),tests(START/'adjacent-tests-01.xml')];targeted=tests(START/'targeted-tests-01.xml')
    extra_tests=tests(START/'future-targeted-tests-01.xml')
    if counts!=[1466,83] or targeted!=38 or extra_tests!=2:raise ValueError('Incomplete Python tests')
    for label,count in [('rust_dispatch',10),('rust_fast',2)]:
        c=read(START/(label+'-command.json'))
        if c['exit_code'] or f'{count} passed' not in c['stdout']:raise ValueError('Adjacent Rust tests failed')
    for label in ('protect','before_move','closure','gate','main','cross','p2-replay','benchmark','selfplay_tests','adjacent_tests','targeted','future_targeted','future','flinch-evidence','rust_dispatch','rust_fast'):
        if read(START/(label+'-command.json'))['exit_code']:raise ValueError('Final command failed: '+label)
    replay=json.loads(read(START/'p2-replay-command.json')['stdout'])
    if (replay['verified_transitions'],replay['verified_final_states'])!=(240,16):raise ValueError('P2 replay failed')
    bench=ms['benchmark']
    if bench['campaign']['sha256']!=file_hash(paths['main']) or bench['games_per_repetition']!=64 or len(bench['results'])!=3 or len({r['sequence_sha256'] for r in bench['results']})!=1:raise ValueError('Diagnostic benchmark failed')
    for m in ms.values():
        if m.get('native_training_teams_admitted',0) or m.get('admission_games',0) or m.get('admission_boundaries',0) or m.get('complete_supported_domain_contract',False):raise ValueError('Unexpected admission promotion')
    out.mkdir(parents=True);preservation={'starting_files':len(before),'unaffected_files_verified':len(before)-2,'modified':sorted(MODIFIED),'added':sorted(ADDED),'prior_release':bound(old_path),'historical_manifests_verified':list(history.values()),'engines':engines,'p2_runtime_files_preserved':len(b['reference_release']['runtime'])};write_json(out/'preservation.json',preservation)
    for name in sorted(ADDED|MODIFIED):
        q=out/'source'/name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,q)
    external=[old_path,BUILD,*paths.values(),ROOT/'docs/selfplay/P3YAB_REVIEW.md',ROOT/'scripts/benchmark_selfplay_flinch_audit.py']
    external += [q for q in START.rglob('*') if q.is_file() and not any(x.startswith('pytest-') for x in q.relative_to(START).parts)]
    external += sorted((ROOT/'tmp').glob('p3ac-*.py'))
    payload={'schema':'connected-source-argument-release-v1','diagnostic_complete_games':128,'boundaries':n,'unique_actual_words':main['unique_post_entry_words'],'flinch_events':{k:main.get('flinch_events_'+k,0) for k in ('apply','block','expire')},'abstract_states':23733,'source_argument_cases':13,'source_argument_candidate_ready':True,'source_argument_independently_reviewed':False,'rare_gate_accepted':False,'admission_campaign_allowed':False,'original_candidate_unresolved_keys':0,'original_decisions_pending_review':213,'native_fields':141,'native_types':18,'concrete_inherited_partial_field_arguments':27,'isolated_contexts':700,'isolated_compared_stages':2060,'private_clone_continuations':700,'python_tests':sum(counts)+extra_tests,'selfplay_tests':counts[0]+extra_tests,'full_selfplay_suite_tests':counts[0],'separate_later_future_tests':extra_tests,'adjacent_tests':counts[1],'new_targeted_tests':40,'rust_test_executions':198,'distinct_declared_rust_tests':100,'new_rust_tests':3,'uninstrumented_games':12,'uninstrumented_boundaries':cross['boundaries'],'p2_replay':replay,'preservation':preservation,'diagnostic_games_per_second':bench['median_diagnostic_games_per_second'],'complete_supported_domain_contract':False,'native_training_teams_admitted':0,'native_training_families_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured','remaining':['Independent review of F0-F7/R0-R4 source-case completeness and simulation relation, including the 27 explicit inherited-field influence arguments','Independent prospective approval of rare Protect replacement and fresh complementary statistic obligations','Then freeze exact admitted domain/build/reference/team/opponent/statistic contract and run new >=1000-full-game/>=100000-boundary campaign; no historical diagnostic credit','After admission, measure collection path and expand certified diversity/training'],'artifacts':{**{q.relative_to(out).as_posix():bound(q) for q in out.rglob('*') if q.is_file()},**{'evidence/'+str(i):bound(q) for i,q in enumerate(external)}}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k not in ('artifacts','preservation','p2_replay')}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.out)
