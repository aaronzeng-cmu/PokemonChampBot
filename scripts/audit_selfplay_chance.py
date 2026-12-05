"""Seal the startup and semantic chance milestone with admission still closed."""
from __future__ import annotations
import argparse,copy,json,shutil,subprocess,sys,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.settings import SHOWDOWN_DIR
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from scripts.build_selfplay_chance import transforms,FOUNDATION,retained_contract,validate_contract
from src.doubles.selfplay.dependencies_contract import core_read_sites,validate_dependencies_arguments
from src.doubles.selfplay.retention import audit_contract
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest,file_hash,git_inventory,write_json
START=ROOT/'tmp/selfplay-p3t-start-01';BUILD=ROOT/'tmp/selfplay-p3t-build-final-03/build-manifest.json'
LABELS=('original','curated','priorfresh','reviewfresh','fresh-a','fresh-b','fresh')
BASE_LABELS=LABELS[:-1]
PRIOR_LABELS=('original','curated','priorfresh','fresh')
ADDED={'config/selfplay/chance_contract.json','tools/selfplay_general/chance.rs','src/doubles/selfplay/chance.py','scripts/build_selfplay_chance.py','scripts/selfplay_chance_state.js','scripts/selfplay_chance_oracle.js','scripts/check_selfplay_chance.py','scripts/benchmark_selfplay_chance.py','scripts/selfplay_chance_primitives.js','scripts/check_selfplay_chance_primitives.py','scripts/check_selfplay_chance_witnesses.py','scripts/selfplay_chance_horizon.js','scripts/check_selfplay_chance_horizon.py','scripts/audit_selfplay_chance.py','tests/selfplay/test_chance_lifecycle.py','docs/selfplay/P3T_CHANCE_LIFECYCLE.md'}
MODIFIED={'docs/AGENT_HANDOFF.md','docs/selfplay/CONTINUATION.md'}
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def bound(p):return {'path':str(p),'sha256':file_hash(p)}
def verify_sources(m):
    for name,row in m['artifacts'].items():
        if 'source/' in name and file_hash(ROOT/name.split('source/',1)[1])!=row['sha256']:raise ValueError('Current source binding changed: '+name)
def audit(out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    before={r['path']:r['sha256'] for r in read(START/'source.json')['source_tree']['files']};after={r['path']:r['sha256'] for r in git_inventory(ROOT)['source_tree']['files']}
    if {p for p in before if before[p]!=after.get(p)}!=MODIFIED or set(after)-set(before)!=ADDED:raise ValueError('Unexpected workspace changes')
    for row in read(START/'prior-documents.json'):
        p=Path(row['frozen_path'])
        if file_hash(p)!=row['sha256'] or not (ROOT/row['path']).read_bytes().endswith(p.read_bytes()):raise ValueError('Prior continuation changed')
    previous=verify_manifest(ROOT/'tmp/selfplay-p3s-release-01/run-manifest.json')
    prior=[]
    for row in previous['preservation']['prior_releases']+[bound(ROOT/'tmp/selfplay-p3s-release-01/run-manifest.json')]:
        p=Path(row['path']);m=verify_manifest(p)
        if file_hash(p)!=row['sha256']:raise ValueError('Prior release changed')
        prior.append({**bound(p),'manifest_sha256':m['manifest_sha256']})
    if len(prior)!=26:raise ValueError('Missing previous releases')
    old_runs=list(previous['preservation']['prior_campaigns'])
    old_runs +=[bound(ROOT/f'tmp/selfplay-p3s-{label}-final-03/run-manifest.json') for label in BASE_LABELS]
    for row in old_runs:
        p=Path(row['path']);m=verify_manifest(p)
        if file_hash(p)!=row['sha256'] or m['errors'] or m['native_training_teams_admitted']:raise ValueError('Prior campaign changed')
    if len(old_runs)!=42:raise ValueError('Missing prior campaigns')
    build=verify_manifest(BUILD);base=verify_manifest(FOUNDATION);history=verify_manifest(Path(base['history_certificate']['path']));contract=read(ROOT/'config/selfplay/chance_contract.json');validate_contract(contract)
    if build['chance_foundation']['sha256']!=file_hash(FOUNDATION) or file_hash(FOUNDATION)!=contract['foundation_sha256'] or build['native_training_teams_admitted'] or build['complete_supported_domain_contract'] or build['chance_extension']!='native-chance-lifecycle-v1':raise ValueError('Dependency foundation changed')
    native_names=lambda m:{n for n in m['artifacts'] if '/' not in n and n.endswith('.rs')}
    if native_names(build)!=native_names(base)|{'chance.rs'}:raise ValueError('Unexpected native source file')
    for name,row in base['artifacts'].items():
        if '/' not in name and name.endswith('.json') and name!='reference-decisions.json' and not name.endswith('-command.json') and row['sha256']!=build['artifacts'][name]['sha256']:raise ValueError('Native static metadata changed: '+name)
        if '/' in name or not name.endswith('.rs'):continue
        if name not in transforms() and name!='combined.rs' and row['sha256']!=build['artifacts'][name]['sha256']:raise ValueError('Native source bytes changed')
        expected=Path(row['path']).read_text(encoding='utf-8-sig')
        for old,new in transforms().get(name,[]):expected=replace_once(expected,old,new)
        if name=='combined.rs':expected+='\ninclude!("chance.rs");\n'
        if expected!=Path(build['artifacts'][name]['path']).read_text(encoding='utf-8-sig'):raise ValueError('Unexpected native edit: '+name)
    if Path(build['artifacts']['chance.rs']['path']).read_bytes()!=(ROOT/'tools/selfplay_general/chance.rs').read_bytes():raise ValueError('New native module changed')
    retained=retained_contract(base)
    if retained!=read(Path(build['artifacts']['chance-retention-contract.json']['path'])):raise ValueError('Chance retention changed')
    inv=audit_contract(build,retained)
    if (inv['types'],inv['fields'])!=(17,135) or inv!=read(Path(build['artifacts']['chance-retention-inventory.json']['path'])):raise ValueError('Chance retained fields unclassified')
    if build['artifacts']['reference-decisions.json']['sha256']!=base['artifacts']['reference-decisions.json']['sha256'] or build['remaining_unresolved_reference_keys']!=2:raise ValueError('Complete PRNG decisions remain unresolved')
    edits=read(START/'diagnostic-fork-edits.json')
    for key,old,new in [('oracle','scripts/selfplay_dependencies_oracle.js','scripts/selfplay_chance_oracle.js'),('checker','scripts/check_selfplay_dependencies.py','scripts/check_selfplay_chance.py'),('benchmark','scripts/benchmark_selfplay_dependencies.py','scripts/benchmark_selfplay_chance.py')]:
        expected=(ROOT/old).read_text(encoding='utf-8')
        for a,b in edits[key]:expected=replace_once(expected,a,b)
        if expected!=(ROOT/new).read_text(encoding='utf-8'):raise ValueError('Unrecorded diagnostic fork change')
    paths={k:ROOT/f'tmp/selfplay-p3t-{k}-final-03/run-manifest.json' for k in LABELS};runs={k:verify_manifest(p) for k,p in paths.items()}
    for m in (base,build,history,*runs.values()):verify_sources(m)
    for k,m in runs.items():
        if m['errors'] or m['build']['sha256']!=file_hash(BUILD) or m['certificate']['sha256']!=file_hash(Path(base['history_certificate']['path'])) or any(m[f] for f in ('native_training_teams_admitted','admission_games','admission_boundaries','legal_prefixes','chance_witness_rejections','dependency_witness_rejections','logging_witness_rejections','timestamp_witness_mutations','queue_witness_rejections','forward_witness_rejections','payload_witness_mutations','constructor_witness_mutations','transport_witness_mutations','control_witness_mutations','witness_mutations')):raise ValueError('Unclean main campaign')
        if any(m['chance_'+suffix]!=m['dependencies_'+suffix] for suffix in ('previews','entries','boundaries')) or m['startup_max_words']>24 or not m['startup_omitted_words']:raise ValueError('Missing startup or semantic comparisons')
        if k!='curated' and (m['semantic_prefix_words']!=m['chance_words'] or sum(m['semantic_roles'].values())!=m['unique_post_entry_words']):raise ValueError('Semantic words missing or duplicated')
        if any(m['dependencies_'+suffix]!=m['queue_'+suffix] or m['logging_'+suffix]!=m['queue_'+suffix] for suffix in ('previews','entries','boundaries')) or m['logging_max_backlog']>950 or m['logging_max_submission_lines']>450:raise ValueError('Missing static/logging comparisons or exceeded bound')
        if (m['queue_previews'],m['queue_entries'],m['queue_boundaries'])!=(m['forward_previews'],m['forward_entries'],m['forward_boundaries']) or m['queue_start_actions']!=m['queue_previews'] or m['queue_actions']!=sum(m['queue_'+k+'_actions'] for k in ('start','move','residual')):raise ValueError('Missing independent queue comparisons')
        if (m['forward_previews'],m['forward_entries'],m['forward_boundaries'])!=(m['payload_previews'],m['payload_entries'],m['payload_boundaries']) or m['forward_table_values']!=37*(m['forward_previews']+m['forward_entries']+m['forward_boundaries']):raise ValueError('Missing independent forward comparisons')
        if m['payload_preview_mons']!=12*m['payload_previews'] or m['payload_retained_mons']!=8*(m['payload_entries']+m['payload_boundaries']) or m['payload_previews']!=m['transport_previews'] or m['payload_entries']!=m['transport_entries'] or m['payload_boundaries']!=m['transport_boundaries']:raise ValueError('Missing payload/reference coverage')
        if m['payload_team_sets']!=12*(m['payload_previews']+m['payload_entries']+m['payload_boundaries']) or m['payload_previews']!=m['constructor_previews'] or m['payload_entries']!=m['constructor_entries'] or m['payload_boundaries']!=m['constructor_boundaries']:raise ValueError('Missing complete source payload checks')
        if m['payload_previews']!=m['payload_entries'] or m['payload_entries']!=m['control_entries'] or m['payload_boundaries']!=m['control_boundaries'] or m['control_boundaries']!=m['omission_boundaries']:raise ValueError('Missing raw requests/control/omission checks')
        for f in ('future_boundaries','ordered_chance_boundaries','raw_snapshot_states','snapshots'):
            if m[f]!=m['projected_boundaries']:raise ValueError('Missing inherited comparison')
        if m['full_actor_sides']!=m['full_dto_sides'] or m['full_actor_sides']!=m['snapshot_actor_sides']:raise ValueError('Missing actors')
        if k!='fresh':
            old=verify_manifest(ROOT/f'tmp/selfplay-p3s-{k}-final-03/run-manifest.json')
            if m['native_sequence_sha256']!=old['native_sequence_sha256'] or m['projected_boundaries']!=old['projected_boundaries']:raise ValueError('Previous numeric sequence changed')
            if read(Path(m['artifacts']['schedule.json']['path']))['games']!=read(Path(old['artifacts']['schedule.json']['path']))['games']:raise ValueError('Regression schedule changed')
        elif m['complete_diagnostic_games']!=256 or read(Path(m['artifacts']['schedule.json']['path']))['games']!=read(START/'fresh-schedule.json')['games']:raise ValueError('Prospective fresh games incomplete')
    if file_hash(START/'fresh-schedule.json')!='f74593187ba5f43ae71c95e3d160b29f2db2f1528731b582da093613110ce8c7':raise ValueError('Fresh schedule changed')
    if set.union(*(set(m['startup_roles']) for m in runs.values()))!=set(contract['startup_roles']) or set.union(*(set(m['semantic_roles']) for m in runs.values()))!=set(contract['semantic_roles']):raise ValueError('Required chance role not exercised')
    if runs['curated']['chance_rejections']!=1188 or runs['curated']['dependencies_rejections']!=594 or runs['curated']['logging_rejections']!=594 or runs['curated']['queue_rejections']!=594 or runs['curated']['forward_rejections']!=594 or runs['curated']['payload_rejections']!=594 or runs['curated']['control_rejections']!=594 or runs['curated']['late_actor_rejections']!=2296 or runs['curated']['patched_journal_rejections']!=1188:raise ValueError('Patched domain changed')
    wp=ROOT/'tmp/selfplay-p3t-witnesses-final-03/run-manifest.json';w=verify_manifest(wp);verify_sources(w)
    if w['errors'] or w['build']['sha256']!=file_hash(BUILD) or any(w[f] for f in ('native_training_teams_admitted','admission_games','admission_boundaries')) or (w['complete_diagnostic_games'],w['legal_prefixes'])!=(117,91) or len(w['profiles'])!=12 or any(not p['reference_equal'] or not p['native_equal'] or (p['profile']=='domain-timestamp' and (p['mutations'] or not p['timestamp_mutations'])) or (p['profile']!='domain-timestamp' and not p['mutations']) for p in w['profiles']):raise ValueError('Incomplete queue witnesses')
    for label in ('basis','mutants'):
        nested=verify_manifest(wp.parent/label/'run-manifest.json');verify_sources(nested)
        if nested['errors'] or any(nested['dependencies_'+suffix]!=nested['queue_'+suffix] or nested['logging_'+suffix]!=nested['queue_'+suffix] for suffix in ('previews','entries','boundaries')) or nested['queue_previews']!=nested['queue_entries'] or nested['queue_boundaries']!=nested['projected_boundaries'] or nested['queue_boundaries']!=nested['forward_boundaries'] or nested['forward_previews']!=nested['forward_entries'] or nested['forward_boundaries']!=nested['projected_boundaries'] or nested['forward_boundaries']!=nested['payload_boundaries']:raise ValueError('Missing witness comparisons')
    for field in ('queue_move_actions','queue_residual_actions','queue_struggle_actions','queue_mega_choices','queue_modified_priorities','control_pivot_states','control_replacement_states','control_wait_sides','control_fainted_reserve_states','control_terminal_states','move_cursor_writes','move_cursor_attribute_reads'):
        if sum(m[field] for m in runs.values())<=0:raise ValueError('Missing coverage '+field)
    bp=ROOT/'tmp/selfplay-p3t-benchmark-01/run-manifest.json';bench=verify_manifest(bp)
    if bench['campaign']['sha256']!=file_hash(paths['original']) or bench['games_per_repetition']!=64 or bench['boundaries_per_repetition']!=911 or len(bench['results'])!=3 or len({r['sequence_sha256'] for r in bench['results']})!=1:raise ValueError('Benchmark mismatch')
    if file_hash(ROOT/'scripts/benchmark_selfplay_chance.py')!=bench['artifacts']['source']['sha256']:raise ValueError('Benchmark source changed')
    counts=[]
    for name in ('selfplay-tests-final-03.xml','adjacent-tests-01.xml'):
        cases=ET.parse(START/name).getroot().findall('.//testcase')
        if any(c.find(t) is not None for c in cases for t in ('failure','error','skipped')):raise ValueError('Test failure/skip')
        counts.append(len(cases))
    if counts!=[1076,83]:raise ValueError('Unexpected test count '+str(counts))
    for row in build['reference_release']['runtime']:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('P2 runtime changed')
    engines=[verify_engine_manifest(p,r) for p,r in ((ROOT/'tmp/selfplay-p0-verification-06/engine.json',Path(build['engine_root'])),(ROOT/'tmp/selfplay-p0-audit-04/engine.json',SHOWDOWN_DIR))]
    out.mkdir(parents=True)
    args=[sys.executable,'-u',str(ROOT/'scripts/check_selfplay_reference.py'),'--replay',str(ROOT/'tmp/selfplay-p2-reference-08')]
    r=subprocess.run(args,capture_output=True,text=True,timeout=120);write_json(out/'p2-replay-command.json',{'args':args,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
    if r.returncode:raise RuntimeError(r.stdout+r.stderr)
    replay=json.loads(r.stdout)
    if (replay['verified_transitions'],replay['verified_final_states'])!=(240,16):raise ValueError('P2 replay mismatch')
    rust=[]
    for label,exe,count in [('P3t lifecycle/semantic chance',BUILD.parent/'native-tests.exe',79),('unchanged dispatcher',ROOT/'tmp/selfplay-p3b-dispatch-build-07/native-tests.exe',10),('unchanged P3a',ROOT/'tmp/selfplay-p3-build-12/native-tests.exe',2)]:
        r=subprocess.run([str(exe)],capture_output=True,text=True,timeout=60)
        if r.returncode or f'{count} passed' not in r.stdout:raise RuntimeError(r.stdout+r.stderr)
        rust.append({'label':label,'args':[str(exe)],'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'passed':count})
    write_json(out/'rust-tests.json',rust)
    hp=ROOT/'tmp/selfplay-p3t-horizon-final-03/run-manifest.json';h=verify_manifest(hp);verify_sources(h)
    if h['errors'] or h['build']['sha256']!=file_hash(BUILD) or (h['complete_diagnostic_games'],h['chance_boundaries'],h['restored_chance_boundaries'],h['terminal_all_previous_export_comparisons'])!=(2,2000,2000,2):raise ValueError('Targeted horizon incomplete')
    hc=ROOT/'tmp/selfplay-p3s-horizon-final-04/run-manifest.json';verify_manifest(hc)
    if file_hash(START/'probability-design.json')!='f77d46a87d101cf0cfc4c8cf75a5369f85ab00f436241c1a7aef9b203f3c7efd':raise ValueError('Prospective probability design changed')
    pp=ROOT/'tmp/selfplay-p3t-primitives-final-03/run-manifest.json';primitive=verify_manifest(pp);verify_sources(primitive)
    if primitive['errors'] or primitive['build']['sha256']!=file_hash(BUILD) or (primitive['sample_seeds'],primitive['gen5_words'],primitive['boundary_range_cases'],primitive['sample_range_cases'],primitive['permutation_cases'],primitive['statistical_cells'])!=(32768,131072,10428,360448,98304,1189) or primitive['maximum_z']>6 or primitive['minimum_pvalue']<primitive['bonferroni_threshold'] or primitive['design']['sha256']!=file_hash(START/'probability-design.json'):raise ValueError('Primitive design/exact/statistical gate failed')
    review=[ROOT/'tmp/p3ir-independent-review/fresh-campaign/run-manifest.json',ROOT/'tmp/p3ir-independent-review/repairs/run-manifest.json']
    for path in review:verify_manifest(path)
    preservation={'starting_files':len(before),'unaffected_files_verified':len(before)-2,'modified':sorted(MODIFIED),'added':sorted(ADDED),'prior_releases':prior,'prior_campaigns':old_runs,'engines':engines,'runtime_files_preserved':len(build['reference_release']['runtime']),'previous_extra_evidence':list({r['path']:r for r in previous.get('first_pass_evidence',[])+previous['preservation'].get('previous_extra_evidence',[])}.values()),'review_evidence':[bound(p) for p in review]}
    write_json(out/'preservation.json',preservation)
    for name in sorted(ADDED|MODIFIED):
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    external=[START/n for n in ('source.json','prior-documents.json','previous-release.json','fresh-schedule.json','dev-schedule.json','horizon-schedule.json','probability-design.json','validation-invocations-02.json','prepare-validation.py','run-validation-02.py','campaigns.py','write-report-02.py','author-forks.py','author-witnesses.py','author-audit-02.py','diagnostic-fork-edits.json','development-stops.json','probe-startup.js','startup-probe.json','selfplay-tests-final-03.xml','adjacent-tests-01.xml','chance-tests-dev-01.xml','chance-tests-dev-02.xml','build-command.json','prepare-final.py','first-pass-invocations.json','terrain-repair.py','first-pass-chance-state.js','chance-tests-dev-03.xml','selfplay-tests-final-01.xml','basis-gate-command.json','targeted-tests-command.json','intermediate-build-command.json','record-gates.py')]+[FOUNDATION,Path(base['history_certificate']['path']),BUILD,bp,wp,hp,hc,pp,*paths.values(),*review]
    verify_manifest(ROOT/'tmp/selfplay-p3t-release-01/run-manifest.json')
    external += [ROOT/'tmp/selfplay-p3t-release-01/run-manifest.json',START/'audit-command.json',START/'clarify-report.py',START/'report-clarification.json']
    external += [START/(name+'-command.json') for name in (*LABELS,'witnesses','primitives','horizon','selfplay_tests','adjacent_tests','benchmark')]
    development=[ROOT/f'tmp/selfplay-p3t-build-dev-{i:02d}/build-manifest.json' for i in range(1,6)]+[ROOT/f'tmp/selfplay-p3t-dev-check-{i:02d}/run-manifest.json' for i in (2,3)]+[ROOT/'tmp/selfplay-p3t-primitives-dev-01/run-manifest.json']
    for path in development:verify_manifest(path)
    external+=development
    external += [START/'first-pass-commands'/p.name for p in sorted((START/'first-pass-commands').glob('*.json'))]
    development += [ROOT/f'tmp/selfplay-p3t-build-final-{i:02d}/build-manifest.json' for i in (1,2)]
    development += [ROOT/'tmp/selfplay-p3t-basis-gate-01/run-manifest.json']
    development += [ROOT/'tmp/selfplay-p3t-primitives-final-01/run-manifest.json']
    for path in development:verify_manifest(path)
    external += development
    partial=[]
    for directory in [ROOT/'tmp/selfplay-p3t-dev-check-01',ROOT/'tmp/selfplay-p3t-witnesses-final-01',ROOT/'tmp/selfplay-p3t-horizon-final-01']:
        partial += [p for p in sorted(directory.rglob('*')) if p.is_file()]
    first_pass=[]
    for label in LABELS:
        path=ROOT/f'tmp/selfplay-p3t-{label}-final-01/run-manifest.json'
        if path.exists():
            m=verify_manifest(path)
            if not m['errors'] or m['native_training_teams_admitted']:raise ValueError('First-pass failure archive changed')
            errors=read(Path(m['artifacts']['errors.json']['path']))
            if len(errors)!=m['errors'] or any(json.loads(e['error'])['difference'][0]!='.startup.draws.length' for e in errors):raise ValueError('Unclassified first-pass failure')
            first_pass.append({**bound(path),'errors':m['errors'],'difference':'.startup.draws.length'})
            external.append(path)
    if sum(r['errors'] for r in first_pass)!=403:raise ValueError('Missing first-pass errors')
    write_json(out/'first-pass-failures.json',{'scope':'Excluded from final passed totals; startup TerrainChange omission exposed before sealing','campaigns':first_pass})
    write_json(out/'partial-development.json',{'scope':'Preserved rejected/failed candidates, excluded from final totals','files':[bound(p) for p in partial]});external+=partial
    for row in preservation['previous_extra_evidence']:
        p=Path(row['path'])
        if file_hash(p)!=row['sha256']:raise ValueError('Prior first-pass evidence changed')
        if p.name in ('run-manifest.json','build-manifest.json'):verify_manifest(p)
        external.append(p)
    fields=('chance_previews','chance_entries','chance_boundaries','chance_rejections','startup_constructor_words','startup_omitted_words','startup_entry_words','semantic_prefix_words','dependencies_previews','dependencies_entries','dependencies_boundaries','dependencies_rejections','logging_previews','logging_entries','logging_boundaries','logging_rejections','logging_prefix_lines','logging_event_calls','logging_submissions','logging_flushes','queue_previews','queue_entries','queue_boundaries','queue_rejections','queue_actions','queue_move_actions','queue_residual_actions','queue_start_actions','queue_struggle_actions','queue_mega_choices','queue_modified_priorities','forward_previews','forward_entries','forward_boundaries','forward_rejections','forward_table_values','complete_diagnostic_games','projected_boundaries','payload_previews','payload_entries','payload_boundaries','payload_rejections','payload_preview_mons','payload_retained_mons','payload_team_sets','move_cursor_writes','move_cursor_attribute_reads','move_cursor_retarget_reads','transport_event_calls','control_pivot_states','control_replacement_states','control_wait_sides','control_fainted_reserve_states','control_terminal_states','unique_post_entry_words','chance_words','full_actor_sides')
    payload={'schema':'native-chance-lifecycle-release-v1','startup_roles':{role:sum(m['startup_roles'].get(role,0) for m in runs.values()) for role in contract['startup_roles']},'semantic_roles':{role:sum(m['semantic_roles'].get(role,0) for m in runs.values()) for role in contract['semantic_roles']},'startup_max_words_observed':max(m['startup_max_words'] for m in runs.values()),'primitive_checks':{k:v for k,v in primitive.items() if k not in ('artifacts','manifest_sha256')},**{k:sum(m[k] for m in runs.values()) for k in fields},'transport_max_backlog':max(m['transport_max_backlog'] for m in runs.values()),'logging_max_backlog_observed':max(m['logging_max_backlog'] for m in runs.values()),'logging_max_submission_lines_observed':max(m['logging_max_submission_lines'] for m in runs.values()),'proved_atomic_line_bound':450,'proved_backlog_bound':950,'horizon_games':2,'horizon_boundaries':2000,
      'witness_complete_games':w['complete_diagnostic_games'],'witness_legal_prefixes':w['legal_prefixes'],'witness_boundaries':w['boundaries'],
      'python_tests':sum(counts),'selfplay_tests':counts[0],'adjacent_tests':counts[1],'rust_test_executions':91,'distinct_rust_tests':83,
      'new_dependency_logging_decisions':0,'new_complete_prng_decisions':0,'remaining_unresolved_reference_keys':2,'complete_supported_domain_contract':False,'preservation':preservation,'p2_replay':replay,
      'native_training_teams_admitted':0,'native_training_families_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured','remaining':contract['remaining'],
      'artifacts':{**{p.relative_to(out).as_posix():bound(p) for p in out.rglob('*') if p.is_file()},**{'evidence/'+str(i):bound(p) for i,p in enumerate(external)}}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k not in ('artifacts','preservation','p2_replay')}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.out)
