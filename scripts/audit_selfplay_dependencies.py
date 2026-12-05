"""Seal the partial static dependency and complete logging milestone with admission still closed."""
from __future__ import annotations
import argparse,copy,json,shutil,subprocess,sys,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.settings import SHOWDOWN_DIR
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from scripts.build_selfplay_dependencies import transforms,FOUNDATION,generated
from src.doubles.selfplay.dependencies_contract import core_read_sites,validate_dependencies_arguments
from src.doubles.selfplay.retention import audit_contract
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest,file_hash,git_inventory,write_json
START=ROOT/'tmp/selfplay-p3s-start-01';BUILD=ROOT/'tmp/selfplay-p3s-build-final-03/build-manifest.json'
LABELS=('original','curated','priorfresh','reviewfresh','fresh-a','fresh-b')
PRIOR_LABELS=('original','curated','priorfresh','fresh')
ADDED={'config/selfplay/dependencies_contract.json','tools/selfplay_general/dependencies.rs','tools/selfplay_general/logging.rs',
 'src/doubles/selfplay/dependencies.py','src/doubles/selfplay/dependencies_contract.py','scripts/build_selfplay_dependencies.py',
 'scripts/selfplay_dependencies_state.js','scripts/selfplay_logging_state.js','scripts/selfplay_dependencies_oracle.js',
 'scripts/check_selfplay_dependencies.py','scripts/benchmark_selfplay_dependencies.py','scripts/check_selfplay_logging_horizon.py',
 'scripts/selfplay_logging_horizon.js','scripts/check_selfplay_dependencies_witnesses.py','scripts/audit_selfplay_dependencies.py',
 'tests/selfplay/test_dependencies_logging.py','docs/selfplay/P3S_DEPENDENCIES_LOGGING.md'}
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
    previous=verify_manifest(ROOT/'tmp/selfplay-p3r-release-01/run-manifest.json')
    prior=[]
    for row in previous['preservation']['prior_releases']+[bound(ROOT/'tmp/selfplay-p3r-release-01/run-manifest.json')]:
        p=Path(row['path']);m=verify_manifest(p)
        if file_hash(p)!=row['sha256']:raise ValueError('Prior release changed')
        prior.append({**bound(p),'manifest_sha256':m['manifest_sha256']})
    if len(prior)!=25:raise ValueError('Missing previous releases')
    old_runs=list(previous['preservation']['prior_campaigns'])
    old_runs +=[bound(ROOT/f'tmp/selfplay-p3r-{label}-final-01/run-manifest.json') for label in PRIOR_LABELS]
    for row in old_runs:
        p=Path(row['path']);m=verify_manifest(p)
        if file_hash(p)!=row['sha256'] or m['errors'] or m['native_training_teams_admitted']:raise ValueError('Prior campaign changed')
    if len(old_runs)!=36:raise ValueError('Missing prior campaigns')
    build=verify_manifest(BUILD);base=verify_manifest(FOUNDATION);history=verify_manifest(Path(base['history_certificate']['path']));contract=read(ROOT/'config/selfplay/dependencies_contract.json')
    if build['dependencies_foundation']['sha256']!=file_hash(FOUNDATION) or file_hash(FOUNDATION)!=contract['foundation_sha256'] or build['native_training_teams_admitted'] or build['complete_supported_domain_contract'] or build['dependencies_extension']!='native-dependencies-logging-v1':raise ValueError('Dependency foundation changed')
    native_names=lambda m:{n for n in m['artifacts'] if '/' not in n and n.endswith('.rs')}
    if native_names(build)!=native_names(base)|{'dependencies.rs','logging.rs','dependencies_data.rs'}:raise ValueError('Unexpected native source file')
    for name,row in base['artifacts'].items():
        if '/' not in name and name.endswith('.json') and name!='reference-decisions.json' and not name.endswith('-command.json') and row['sha256']!=build['artifacts'][name]['sha256']:raise ValueError('Native static metadata changed: '+name)
        if '/' in name or not name.endswith('.rs'):continue
        if name not in transforms() and name!='combined.rs' and row['sha256']!=build['artifacts'][name]['sha256']:raise ValueError('Native source bytes changed')
        expected=Path(row['path']).read_text(encoding='utf-8-sig')
        for old,new in transforms().get(name,[]):expected=replace_once(expected,old,new)
        if name=='combined.rs':expected+='\ninclude!("dependencies.rs");\ninclude!("logging.rs");\n'
        if expected!=Path(build['artifacts'][name]['path']).read_text(encoding='utf-8-sig'):raise ValueError('Unexpected native edit: '+name)
    for name in ('dependencies.rs','logging.rs'):
        if Path(build['artifacts'][name]['path']).read_bytes()!=(ROOT/'tools/selfplay_general'/name).read_bytes():raise ValueError('New native module changed')
    domain=read(Path(build['artifacts']['dependencies-domain.json']['path']))
    if Path(build['artifacts']['dependencies_data.rs']['path']).read_text(encoding='utf-8')!=generated(domain):raise ValueError('Generated complete static/log metadata changed')
    retained=read(ROOT/'config/selfplay/retention_contract.json');row=retained['types']['PreviewEnv'];row['declaration']+=',logging_entry_cursor:usize'
    row['fields']['logging_entry_cursor']={'comparison':'independent_complete_raw_log_and_native_owned_snapshot','evidence':'Read-only original entry/core journal boundary; selected once, cloned/restored with PreviewEnv, bounded against complete native raw log. Explicit corruption and ownership tests.'}
    if retained!=read(Path(build['artifacts']['dependencies-retention-contract.json']['path'])):raise ValueError('Retained extension changed')
    inv=audit_contract(build,retained)
    if (inv['types'],inv['fields'])!=(17,132) or inv!=read(Path(build['artifacts']['dependencies-retention-inventory.json']['path'])):raise ValueError('New retained inventory changed')
    sites=core_read_sites(Path(build['engine_root']),contract['reviewed_core_methods']);overlay=read(Path(base['artifacts']['reference-decisions.json']['path']))
    decision=validate_dependencies_arguments(domain,contract,sites,read(Path(base['artifacts']['queue-domain.json']['path'])),overlay)
    if decision['reference_decisions']!=5 or decision!=build['dependencies_decisions'] or decision!=read(Path(build['artifacts']['dependencies-decisions.json']['path'])) or sites!=read(Path(build['artifacts']['dependencies-read-paths.json']['path'])):raise ValueError('Queue decisions changed')
    expected=copy.deepcopy(overlay)
    for proof in contract['proofs']:
        for field in proof['fields']:
            group,key=field.split('.');expected['keys'][group][key]=proof['kind']+':'+proof['id']
    expected['remaining_unresolved']=2
    if expected!=read(Path(build['artifacts']['reference-decisions.json']['path'])):raise ValueError('Previous decisions lost or unexpected overlay')
    edits=read(START/'diagnostic-fork-edits.json')
    for key,old,new in [('oracle','scripts/selfplay_queue_oracle.js','scripts/selfplay_dependencies_oracle.js'),('checker','scripts/check_selfplay_queue.py','scripts/check_selfplay_dependencies.py'),('benchmark','scripts/benchmark_selfplay_queue.py','scripts/benchmark_selfplay_dependencies.py')]:
        expected=(ROOT/old).read_text(encoding='utf-8')
        for a,b in edits[key]:expected=replace_once(expected,a,b)
        if expected!=(ROOT/new).read_text(encoding='utf-8'):raise ValueError('Unrecorded diagnostic fork change')
    paths={k:ROOT/f'tmp/selfplay-p3s-{k}-final-03/run-manifest.json' for k in LABELS};runs={k:verify_manifest(p) for k,p in paths.items()}
    for m in (base,build,history,*runs.values()):verify_sources(m)
    for k,m in runs.items():
        if m['errors'] or m['build']['sha256']!=file_hash(BUILD) or m['certificate']['sha256']!=file_hash(Path(base['history_certificate']['path'])) or any(m[f] for f in ('native_training_teams_admitted','admission_games','admission_boundaries','legal_prefixes','dependency_witness_rejections','logging_witness_rejections','timestamp_witness_mutations','queue_witness_rejections','forward_witness_rejections','payload_witness_mutations','constructor_witness_mutations','transport_witness_mutations','control_witness_mutations','witness_mutations')):raise ValueError('Unclean main campaign')
        if any(m['dependencies_'+suffix]!=m['queue_'+suffix] or m['logging_'+suffix]!=m['queue_'+suffix] for suffix in ('previews','entries','boundaries')) or m['logging_max_backlog']>950 or m['logging_max_submission_lines']>450:raise ValueError('Missing static/logging comparisons or exceeded bound')
        if (m['queue_previews'],m['queue_entries'],m['queue_boundaries'])!=(m['forward_previews'],m['forward_entries'],m['forward_boundaries']) or m['queue_start_actions']!=m['queue_previews'] or m['queue_actions']!=sum(m['queue_'+k+'_actions'] for k in ('start','move','residual')):raise ValueError('Missing independent queue comparisons')
        if (m['forward_previews'],m['forward_entries'],m['forward_boundaries'])!=(m['payload_previews'],m['payload_entries'],m['payload_boundaries']) or m['forward_table_values']!=37*(m['forward_previews']+m['forward_entries']+m['forward_boundaries']):raise ValueError('Missing independent forward comparisons')
        if m['payload_preview_mons']!=12*m['payload_previews'] or m['payload_retained_mons']!=8*(m['payload_entries']+m['payload_boundaries']) or m['payload_previews']!=m['transport_previews'] or m['payload_entries']!=m['transport_entries'] or m['payload_boundaries']!=m['transport_boundaries']:raise ValueError('Missing payload/reference coverage')
        if m['payload_team_sets']!=12*(m['payload_previews']+m['payload_entries']+m['payload_boundaries']) or m['payload_previews']!=m['constructor_previews'] or m['payload_entries']!=m['constructor_entries'] or m['payload_boundaries']!=m['constructor_boundaries']:raise ValueError('Missing complete source payload checks')
        if m['payload_previews']!=m['payload_entries'] or m['payload_entries']!=m['control_entries'] or m['payload_boundaries']!=m['control_boundaries'] or m['control_boundaries']!=m['omission_boundaries']:raise ValueError('Missing raw requests/control/omission checks')
        for f in ('future_boundaries','ordered_chance_boundaries','raw_snapshot_states','snapshots'):
            if m[f]!=m['projected_boundaries']:raise ValueError('Missing inherited comparison')
        if m['full_actor_sides']!=m['full_dto_sides'] or m['full_actor_sides']!=m['snapshot_actor_sides']:raise ValueError('Missing actors')
        if not k.startswith('fresh-'):
            if k=='reviewfresh':old=verify_manifest(ROOT/'tmp/p3ir-independent-review/fresh-campaign/run-manifest.json')
            else:
                label='fresh' if k=='priorfresh' else k;old=verify_manifest(ROOT/f'tmp/selfplay-p3r-{label}-final-01/run-manifest.json')
            if m['native_sequence_sha256']!=old['native_sequence_sha256'] or m['projected_boundaries']!=old['projected_boundaries']:raise ValueError('Regression sequence changed')
        elif m['complete_diagnostic_games']!=256:raise ValueError('Incomplete fresh half')
    combined=sum([read(Path(runs[k]['artifacts']['schedule.json']['path']))['games'] for k in ('fresh-a','fresh-b')],[])
    if combined!=read(START/'fresh-schedule.json')['games'] or file_hash(START/'fresh-schedule.json')!='bbb2e618080723b1ea062e232e6a7bf6c4bc2d565e7eaa597bef8b40142a8fb3':raise ValueError('Prospective 512-game schedule changed')
    if runs['curated']['dependencies_rejections']!=594 or runs['curated']['logging_rejections']!=594 or runs['curated']['queue_rejections']!=594 or runs['curated']['forward_rejections']!=594 or runs['curated']['payload_rejections']!=594 or runs['curated']['control_rejections']!=594 or runs['curated']['late_actor_rejections']!=2296 or runs['curated']['patched_journal_rejections']!=1188:raise ValueError('Patched domain changed')
    wp=ROOT/'tmp/selfplay-p3s-witnesses-final-03/run-manifest.json';w=verify_manifest(wp);verify_sources(w)
    if w['errors'] or w['build']['sha256']!=file_hash(BUILD) or any(w[f] for f in ('native_training_teams_admitted','admission_games','admission_boundaries')) or (w['complete_diagnostic_games'],w['legal_prefixes'])!=(72,56) or len(w['profiles'])!=7 or any(not p['reference_equal'] or not p['native_equal'] or (p['profile']=='timestamp' and (p['mutations'] or not p['timestamp_mutations'])) or (p['profile']!='timestamp' and not p['mutations']) for p in w['profiles']):raise ValueError('Incomplete queue witnesses')
    for label in ('basis','mutants'):
        nested=verify_manifest(wp.parent/label/'run-manifest.json');verify_sources(nested)
        if nested['errors'] or any(nested['dependencies_'+suffix]!=nested['queue_'+suffix] or nested['logging_'+suffix]!=nested['queue_'+suffix] for suffix in ('previews','entries','boundaries')) or nested['queue_previews']!=nested['queue_entries'] or nested['queue_boundaries']!=nested['projected_boundaries'] or nested['queue_boundaries']!=nested['forward_boundaries'] or nested['forward_previews']!=nested['forward_entries'] or nested['forward_boundaries']!=nested['projected_boundaries'] or nested['forward_boundaries']!=nested['payload_boundaries']:raise ValueError('Missing witness comparisons')
    for field in ('queue_move_actions','queue_residual_actions','queue_struggle_actions','queue_mega_choices','queue_modified_priorities','control_pivot_states','control_replacement_states','control_wait_sides','control_fainted_reserve_states','control_terminal_states','move_cursor_writes','move_cursor_attribute_reads'):
        if sum(m[field] for m in runs.values())<=0:raise ValueError('Missing coverage '+field)
    bp=ROOT/'tmp/selfplay-p3s-benchmark-01/run-manifest.json';bench=verify_manifest(bp)
    if bench['campaign']['sha256']!=file_hash(paths['original']) or bench['games_per_repetition']!=64 or bench['boundaries_per_repetition']!=911 or len(bench['results'])!=3 or len({r['sequence_sha256'] for r in bench['results']})!=1:raise ValueError('Benchmark mismatch')
    if file_hash(ROOT/'scripts/benchmark_selfplay_dependencies.py')!=bench['artifacts']['source']['sha256']:raise ValueError('Benchmark source changed')
    counts=[]
    for name in ('selfplay-tests-final-04.xml','adjacent-tests-01.xml'):
        cases=ET.parse(START/name).getroot().findall('.//testcase')
        if any(c.find(t) is not None for c in cases for t in ('failure','error','skipped')):raise ValueError('Test failure/skip')
        counts.append(len(cases))
    if counts!=[988,83]:raise ValueError('Unexpected test count '+str(counts))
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
    for label,exe,count in [('P3s dependencies/logging',BUILD.parent/'native-tests.exe',73),('unchanged dispatcher',ROOT/'tmp/selfplay-p3b-dispatch-build-07/native-tests.exe',10),('unchanged P3a',ROOT/'tmp/selfplay-p3-build-12/native-tests.exe',2)]:
        r=subprocess.run([str(exe)],capture_output=True,text=True,timeout=60)
        if r.returncode or f'{count} passed' not in r.stdout:raise RuntimeError(r.stdout+r.stderr)
        rust.append({'label':label,'args':[str(exe)],'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'passed':count})
    write_json(out/'rust-tests.json',rust)
    hp=ROOT/'tmp/selfplay-p3s-horizon-final-04/run-manifest.json';h=verify_manifest(hp);verify_sources(h)
    if h['errors'] or h['build']['sha256']!=file_hash(BUILD) or (h['complete_diagnostic_games'],h['projected_boundaries'],h['snapshots'])!=(2,2000,2000) or not h['flushes'] or h['maximum_backlog_observed']>950 or h['maximum_submission_lines_observed']>450:raise ValueError('Incomplete full horizon proof')
    hc=ROOT/'tmp/selfplay-p3s-horizon-reference-01/run-manifest.json';verify_manifest(hc)
    review=[ROOT/'tmp/p3ir-independent-review/fresh-campaign/run-manifest.json',ROOT/'tmp/p3ir-independent-review/repairs/run-manifest.json']
    for path in review:verify_manifest(path)
    preservation={'starting_files':len(before),'unaffected_files_verified':len(before)-2,'modified':sorted(MODIFIED),'added':sorted(ADDED),'prior_releases':prior,'prior_campaigns':old_runs,'engines':engines,'runtime_files_preserved':len(build['reference_release']['runtime']),'previous_extra_evidence':list({r['path']:r for r in previous.get('first_pass_evidence',[])+previous['preservation'].get('previous_extra_evidence',[])}.values()),'review_evidence':[bound(p) for p in review]}
    write_json(out/'preservation.json',preservation)
    for name in sorted(ADDED|MODIFIED):
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    external=[START/n for n in ('source.json','prior-documents.json','previous-release.json','fresh-schedule.json','dev-schedule.json','horizon-schedule.json','fresh-a-schedule.json','fresh-b-schedule.json','validation-invocations.json','prepare-validation.py','prepare-current-validation.py','prepare-final-validation.py','prepare-publication.py','finish-validation.py','run-validation.py','campaigns.py','campaigns-current.py','campaigns-final.py','write-report.py','author-contract.py','author-forks.py','author-witnesses.py','author-audit.py','diagnostic-fork-edits.json','data-link-review-before.json','format-callback-review-before.json','development-stops.json','seal-horizon-reference.py',
      'selfplay-tests-final-01.xml','selfplay-tests-final-02.xml','selfplay-tests-final-03.xml','selfplay-tests-final-04.xml','adjacent-tests-01.xml','dependencies-tests-dev-01.xml','dependencies-tests-dev-02.xml','selfplay_tests-command.json','selfplay_tests_final-command.json','selfplay_tests_current-command.json','adjacent_tests-command.json','build-command.json','build-current-command.json','build-verified-command.json','selfplay_tests_verified-command.json','benchmark_verified-command.json','horizon-verified-command.json','horizon-callback-mismatch.json','terminal-probe.json','probe-horizon-terminal.py')]+[FOUNDATION,Path(base['history_certificate']['path']),BUILD,bp,wp,hp,hc,*paths.values(),*review]
    external += [START/(name+'-command.json') for name in ('campaign_original','campaign_curated','campaign_priorfresh','campaign_reviewfresh','campaign_fresh','witnesses','horizon','final_original','final_curated','final_priorfresh','final_reviewfresh','final_fresh_a','final_fresh_b','witnesses_current','verified_original','verified_curated','verified_priorfresh','verified_reviewfresh','verified_fresh_a','verified_fresh_b','witnesses_verified')]
    development=[ROOT/f'tmp/selfplay-p3s-dev-check-{n}/run-manifest.json' for n in ('06','07')]+[ROOT/'tmp/selfplay-p3s-dev-witnesses-01/run-manifest.json',ROOT/'tmp/selfplay-p3s-dev-witnesses-01/basis/run-manifest.json',ROOT/'tmp/selfplay-p3s-dev-witnesses-01/mutants/run-manifest.json']
    development += [ROOT/f'tmp/selfplay-p3s-build-dev-{i:02d}/build-manifest.json' for i in range(2,9)]+[ROOT/'tmp/selfplay-p3s-build-final-01/build-manifest.json']
    development += [ROOT/f'tmp/selfplay-p3s-{label}-final-01/run-manifest.json' for label in ('original','curated','priorfresh','reviewfresh')]+[ROOT/'tmp/selfplay-p3s-witnesses-final-01/run-manifest.json']
    development += [ROOT/'tmp/selfplay-p3s-build-final-02/build-manifest.json']+[ROOT/f'tmp/selfplay-p3s-{label}-final-02/run-manifest.json' for label in LABELS]+[ROOT/'tmp/selfplay-p3s-witnesses-final-02/run-manifest.json']
    for path in development:
        m=verify_manifest(path)
        if m.get('errors',0) or m['native_training_teams_admitted']:raise ValueError('Unclean preserved completed development evidence')
    external+=development
    partial_names=('build-dev-01','dev-check-01','dev-check-02','dev-check-03','dev-check-05','dev-horizon-01','dev-horizon-02','dev-horizon-03','fresh-final-01','horizon-final-01','horizon-final-02','horizon-final-03')
    partial_files=[p for name in partial_names for p in sorted((ROOT/('tmp/selfplay-p3s-'+name)).rglob('*')) if p.is_file()]
    write_json(out/'partial-development.json',{'scope':'Preserved failed/interrupted candidate bytes; excluded from all passed/admission totals','directories':list(partial_names),'files':[bound(p) for p in partial_files]})
    external+=partial_files
    for label,m in runs.items():
        rp=Path(m['artifacts'].get('reference-reuse.json',{}).get('path',''))
        if rp.is_file():
            row=read(rp);prior_reference=Path(row['path']);verify_manifest(prior_reference)
            if file_hash(prior_reference)!=row['sha256']:raise ValueError('Reused reference evidence changed')
            external.append(prior_reference)
    for row in preservation['previous_extra_evidence']:
        p=Path(row['path'])
        if file_hash(p)!=row['sha256']:raise ValueError('Prior first-pass evidence changed')
        if p.name in ('run-manifest.json','build-manifest.json'):verify_manifest(p)
        external.append(p)
    fields=('dependencies_previews','dependencies_entries','dependencies_boundaries','dependencies_rejections','logging_previews','logging_entries','logging_boundaries','logging_rejections','logging_prefix_lines','logging_event_calls','logging_submissions','logging_flushes','queue_previews','queue_entries','queue_boundaries','queue_rejections','queue_actions','queue_move_actions','queue_residual_actions','queue_start_actions','queue_struggle_actions','queue_mega_choices','queue_modified_priorities','forward_previews','forward_entries','forward_boundaries','forward_rejections','forward_table_values','complete_diagnostic_games','projected_boundaries','payload_previews','payload_entries','payload_boundaries','payload_rejections','payload_preview_mons','payload_retained_mons','payload_team_sets','move_cursor_writes','move_cursor_attribute_reads','move_cursor_retarget_reads','transport_event_calls','control_pivot_states','control_replacement_states','control_wait_sides','control_fainted_reserve_states','control_terminal_states','unique_post_entry_words','chance_words','full_actor_sides')
    payload={'schema':'native-dependencies-logging-release-v1',**{k:sum(m[k] for m in runs.values()) for k in fields},'transport_max_backlog':max(m['transport_max_backlog'] for m in runs.values()),'logging_max_backlog_observed':max(m['logging_max_backlog'] for m in runs.values()),'logging_max_submission_lines_observed':max(m['logging_max_submission_lines'] for m in runs.values()),'proved_atomic_line_bound':450,'proved_backlog_bound':950,'horizon_games':2,'horizon_boundaries':2000,
      'witness_complete_games':w['complete_diagnostic_games'],'witness_legal_prefixes':w['legal_prefixes'],'witness_boundaries':w['boundaries'],
      'python_tests':sum(counts),'selfplay_tests':counts[0],'adjacent_tests':counts[1],'rust_test_executions':85,'distinct_rust_tests':77,
      'new_dependency_logging_decisions':5,'remaining_unresolved_reference_keys':2,'complete_supported_domain_contract':False,'preservation':preservation,'p2_replay':replay,
      'native_training_teams_admitted':0,'native_training_families_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured','remaining':contract['remaining'],
      'artifacts':{**{p.relative_to(out).as_posix():bound(p) for p in out.rglob('*') if p.is_file()},**{'evidence/'+str(i):bound(p) for i,p in enumerate(external)}}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k not in ('artifacts','preservation','p2_replay')}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.out)
