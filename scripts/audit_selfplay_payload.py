"""Seal the partial supported payload milestone with admission still closed."""
from __future__ import annotations
import argparse,copy,json,shutil,subprocess,sys,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.settings import SHOWDOWN_DIR
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from scripts.build_selfplay_payload import transforms,FOUNDATION
from src.doubles.selfplay.payload_contract import core_read_sites,validate_payload_arguments
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest,file_hash,git_inventory,write_json
START=ROOT/'tmp/selfplay-p3p-start-01';BUILD=ROOT/'tmp/selfplay-p3p-build-final-02/build-manifest.json'
LABELS=('original','curated','priorfresh','fresh')
ADDED={'config/selfplay/payload_contract.json','tools/selfplay_general/payload.rs','src/doubles/selfplay/payload.py','src/doubles/selfplay/payload_contract.py',
 'scripts/build_selfplay_payload.py','scripts/selfplay_payload_state.js','scripts/selfplay_payload_oracle.js','scripts/check_selfplay_payload.py',
 'scripts/check_selfplay_payload_witnesses.py','scripts/benchmark_selfplay_payload.py','scripts/audit_selfplay_payload.py','tests/selfplay/test_payload_contract.py','docs/selfplay/P3P_PAYLOAD_STATE.md'}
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
    previous=verify_manifest(ROOT/'tmp/selfplay-p3o-release-01/run-manifest.json')
    prior=[]
    for row in previous['preservation']['prior_releases']+[bound(ROOT/'tmp/selfplay-p3o-release-01/run-manifest.json')]:
        p=Path(row['path']);m=verify_manifest(p)
        if file_hash(p)!=row['sha256']:raise ValueError('Prior release changed')
        prior.append({**bound(p),'manifest_sha256':m['manifest_sha256']})
    if len(prior)!=22:raise ValueError('Missing previous releases')
    old_runs=list(previous['preservation']['prior_campaigns'])
    old_runs +=[bound(ROOT/f'tmp/selfplay-p3o-{label}-final-01/run-manifest.json') for label in LABELS]
    for row in old_runs:
        p=Path(row['path']);m=verify_manifest(p)
        if file_hash(p)!=row['sha256'] or m['errors'] or m['native_training_teams_admitted']:raise ValueError('Prior campaign changed')
    if len(old_runs)!=24:raise ValueError('Missing prior campaigns')
    build=verify_manifest(BUILD);base=verify_manifest(FOUNDATION);history=verify_manifest(Path(base['history_certificate']['path']));contract=read(ROOT/'config/selfplay/payload_contract.json')
    if build['payload_foundation']['sha256']!=file_hash(FOUNDATION) or file_hash(FOUNDATION)!=contract['foundation_sha256'] or build['native_training_teams_admitted'] or build['complete_supported_domain_contract'] or build['payload_extension']!='native-payload-v1':raise ValueError('Payload foundation changed')
    native_names=lambda m:{n for n in m['artifacts'] if '/' not in n and n.endswith('.rs')}
    if native_names(build)!=native_names(base)|{'payload.rs','payload_dex.rs'}:raise ValueError('Unexpected native source file')
    for name,row in base['artifacts'].items():
        if '/' not in name and name.endswith('.json') and name!='reference-decisions.json' and not name.endswith('-command.json') and row['sha256']!=build['artifacts'][name]['sha256']:raise ValueError('Native static metadata changed: '+name)
        if '/' in name or not name.endswith('.rs'):continue
        if name not in transforms() and name!='combined.rs' and row['sha256']!=build['artifacts'][name]['sha256']:raise ValueError('Native source bytes changed')
        expected=Path(row['path']).read_text(encoding='utf-8-sig')
        for old,new in transforms().get(name,[]):expected=replace_once(expected,old,new)
        if name=='combined.rs':expected+='\ninclude!("payload.rs");\n'
        if expected!=Path(build['artifacts'][name]['path']).read_text(encoding='utf-8-sig'):raise ValueError('Unexpected native edit: '+name)
    if Path(build['artifacts']['payload.rs']['path']).read_bytes()!=(ROOT/'tools/selfplay_general/payload.rs').read_bytes():raise ValueError('Payload module changed')
    if Path(build['artifacts']['payload_dex.rs']['path']).read_text()!='const PAYLOAD_FORMAT_ID:&str='+json.dumps(REGULATION.doubles_format)+';\n':raise ValueError('Payload regulation metadata changed')
    sites=core_read_sites(Path(build['engine_root']),contract['reviewed_core_methods']);overlay=read(Path(base['artifacts']['reference-decisions.json']['path']))
    decision=validate_payload_arguments(read(Path(build['artifacts']['payload-domain.json']['path'])),contract,sites,read(Path(base['artifacts']['constructor-domain.json']['path'])),overlay)
    if decision['reference_decisions']!=24 or decision!=build['payload_decisions'] or decision!=read(Path(build['artifacts']['payload-decisions.json']['path'])) or sites!=read(Path(build['artifacts']['payload-read-paths.json']['path'])):raise ValueError('Payload decisions changed')
    expected=copy.deepcopy(overlay)
    for proof in contract['proofs']:
        for field in proof['fields']:
            group,key=field.split('.');expected['keys'][group][key]=proof['kind']+':'+proof['id']
    expected['remaining_unresolved']=14
    if expected!=read(Path(build['artifacts']['reference-decisions.json']['path'])):raise ValueError('Previous decisions lost or unexpected overlay')
    edits=read(START/'diagnostic-fork-edits.json')
    for key,old,new in [('oracle','scripts/selfplay_constructor_oracle.js','scripts/selfplay_payload_oracle.js'),('checker','scripts/check_selfplay_constructor.py','scripts/check_selfplay_payload.py'),('benchmark','scripts/benchmark_selfplay_constructor.py','scripts/benchmark_selfplay_payload.py')]:
        expected=(ROOT/old).read_text(encoding='utf-8')
        for a,b in edits[key]:expected=replace_once(expected,a,b)
        if expected!=(ROOT/new).read_text(encoding='utf-8'):raise ValueError('Unrecorded diagnostic fork change')
    paths={k:ROOT/f'tmp/selfplay-p3p-{k}-final-02/run-manifest.json' for k in LABELS};runs={k:verify_manifest(p) for k,p in paths.items()}
    for m in (base,build,history,*runs.values()):verify_sources(m)
    for k,m in runs.items():
        if m['errors'] or m['build']['sha256']!=file_hash(BUILD) or m['certificate']['sha256']!=file_hash(Path(base['history_certificate']['path'])) or any(m[f] for f in ('native_training_teams_admitted','admission_games','admission_boundaries','legal_prefixes','payload_witness_mutations','constructor_witness_mutations','transport_witness_mutations','control_witness_mutations','witness_mutations')):raise ValueError('Unclean main campaign')
        if m['payload_preview_mons']!=12*m['payload_previews'] or m['payload_retained_mons']!=8*(m['payload_entries']+m['payload_boundaries']) or m['payload_previews']!=m['transport_previews'] or m['payload_entries']!=m['transport_entries'] or m['payload_boundaries']!=m['transport_boundaries']:raise ValueError('Missing payload/reference coverage')
        if m['payload_team_sets']!=12*(m['payload_previews']+m['payload_entries']+m['payload_boundaries']) or m['payload_previews']!=m['constructor_previews'] or m['payload_entries']!=m['constructor_entries'] or m['payload_boundaries']!=m['constructor_boundaries']:raise ValueError('Missing complete source payload checks')
        if m['payload_previews']!=m['payload_entries'] or m['payload_entries']!=m['control_entries'] or m['payload_boundaries']!=m['control_boundaries'] or m['control_boundaries']!=m['omission_boundaries']:raise ValueError('Missing raw requests/control/omission checks')
        for f in ('future_boundaries','ordered_chance_boundaries','raw_snapshot_states','snapshots'):
            if m[f]!=m['projected_boundaries']:raise ValueError('Missing inherited comparison')
        if m['full_actor_sides']!=m['full_dto_sides'] or m['full_actor_sides']!=m['snapshot_actor_sides']:raise ValueError('Missing actors')
        if k!='fresh':
            label='fresh' if k=='priorfresh' else k;old=verify_manifest(ROOT/f'tmp/selfplay-p3o-{label}-final-01/run-manifest.json')
            if m['native_sequence_sha256']!=old['native_sequence_sha256'] or m['projected_boundaries']!=old['projected_boundaries']:raise ValueError('Regression sequence changed')
        elif m['complete_diagnostic_games']!=256 or read(Path(m['artifacts']['schedule.json']['path']))['games']!=read(START/'fresh-schedule.json')['games']:raise ValueError('Fresh schedule changed')
    if file_hash(START/'fresh-schedule.json')!='0ddb595dcc6ce82ba5ad0385a90a2dcfb109f092352ec6baba8f3e54fe873fb6':raise ValueError('Prospective schedule changed')
    if runs['curated']['payload_rejections']!=594 or runs['curated']['control_rejections']!=594 or runs['curated']['late_actor_rejections']!=2296 or runs['curated']['patched_journal_rejections']!=1188:raise ValueError('Patched domain changed')
    wp=ROOT/'tmp/selfplay-p3p-witnesses-final-02/run-manifest.json';w=verify_manifest(wp);verify_sources(w)
    if w['errors'] or w['build']['sha256']!=file_hash(BUILD) or any(w[f] for f in ('native_training_teams_admitted','admission_games','admission_boundaries')) or (w['complete_diagnostic_games'],w['legal_prefixes'])!=(45,35) or len(w['profiles'])!=4 or any(not p['reference_equal'] or not p['native_equal'] or p['mutations']<=0 for p in w['profiles']):raise ValueError('Incomplete payload witnesses')
    for label in ('basis','mutants'):
        nested=verify_manifest(wp.parent/label/'run-manifest.json');verify_sources(nested)
        if nested['errors'] or nested['payload_previews']!=nested['payload_entries'] or nested['payload_boundaries']!=nested['projected_boundaries']:raise ValueError('Missing witness comparisons')
    for field in ('control_pivot_states','control_replacement_states','control_wait_sides','control_fainted_reserve_states','control_terminal_states','move_cursor_writes','move_cursor_attribute_reads'):
        if sum(m[field] for m in runs.values())<=0:raise ValueError('Missing coverage '+field)
    bp=ROOT/'tmp/selfplay-p3p-benchmark-01/run-manifest.json';bench=verify_manifest(bp)
    if bench['campaign']['sha256']!=file_hash(paths['original']) or bench['games_per_repetition']!=64 or bench['boundaries_per_repetition']!=911 or len(bench['results'])!=3 or len({r['sequence_sha256'] for r in bench['results']})!=1:raise ValueError('Benchmark mismatch')
    if file_hash(ROOT/'scripts/benchmark_selfplay_payload.py')!=bench['artifacts']['source']['sha256']:raise ValueError('Benchmark source changed')
    counts=[]
    for name in ('selfplay-tests-final-02.xml','adjacent-tests-01.xml'):
        cases=ET.parse(START/name).getroot().findall('.//testcase')
        if any(c.find(t) is not None for c in cases for t in ('failure','error','skipped')):raise ValueError('Test failure/skip')
        counts.append(len(cases))
    if counts!=[754,83]:raise ValueError('Unexpected test count '+str(counts))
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
    for label,exe,count in [('P3p payload',BUILD.parent/'native-tests.exe',62),('unchanged dispatcher',ROOT/'tmp/selfplay-p3b-dispatch-build-07/native-tests.exe',10),('unchanged P3a',ROOT/'tmp/selfplay-p3-build-12/native-tests.exe',2)]:
        r=subprocess.run([str(exe)],capture_output=True,text=True,timeout=60)
        if r.returncode or f'{count} passed' not in r.stdout:raise RuntimeError(r.stdout+r.stderr)
        rust.append({'label':label,'args':[str(exe)],'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'passed':count})
    write_json(out/'rust-tests.json',rust)
    preservation={'starting_files':len(before),'unaffected_files_verified':len(before)-2,'modified':sorted(MODIFIED),'added':sorted(ADDED),'prior_releases':prior,'prior_campaigns':old_runs,'engines':engines,'runtime_files_preserved':len(build['reference_release']['runtime'])}
    write_json(out/'preservation.json',preservation)
    for name in sorted(ADDED|MODIFIED):
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    external=[START/n for n in ('source.json','prior-documents.json','previous-release.json','fresh-schedule.json','validation-invocations.json','prepare-validation.py','run-validation.py','campaigns.py','write-report.py','config-authoring.py','author-forks.py','author-witnesses.py','author-audit.py','diagnostic-fork-edits.json',
      'selfplay-tests-final-02.xml','adjacent-tests-01.xml','selfplay_tests-command.json','adjacent_tests-command.json','benchmark-command.json')]+[FOUNDATION,Path(base['history_certificate']['path']),BUILD,bp,wp,*paths.values()]
    first_pass=read(START/'first-pass-evidence.json')
    for row in first_pass:
        p=Path(row['path'])
        if file_hash(p)!=row['sha256']:raise ValueError('First-pass evidence changed')
        if p.name in ('run-manifest.json','build-manifest.json'):
            old=verify_manifest(p)
            if old.get('errors',0) or old['native_training_teams_admitted']:raise ValueError('Unclean first-pass evidence')
            if p.name=='build-manifest.json' and any(old['artifacts'][name]['sha256']!=build['artifacts'][name]['sha256'] for name in native_names(build)):
                raise ValueError('Native source changed during final guard hardening')
    external +=[START/'first-pass-evidence.json',START/'guard-hardening.py',START/'guard-review.py',START/'capture-guard-review.py',START/'guard-review-before-command.json']+[Path(row['path']) for row in first_pass]
    fields=('complete_diagnostic_games','projected_boundaries','payload_previews','payload_entries','payload_boundaries','payload_rejections','payload_preview_mons','payload_retained_mons','payload_team_sets','move_cursor_writes','move_cursor_attribute_reads','move_cursor_retarget_reads','transport_event_calls','control_pivot_states','control_replacement_states','control_wait_sides','control_fainted_reserve_states','control_terminal_states','unique_post_entry_words','chance_words','full_actor_sides')
    payload={'schema':'native-payload-release-v1',**{k:sum(m[k] for m in runs.values()) for k in fields},'transport_max_backlog':max(m['transport_max_backlog'] for m in runs.values()),
      'witness_complete_games':w['complete_diagnostic_games'],'witness_legal_prefixes':w['legal_prefixes'],'witness_boundaries':w['boundaries'],
      'python_tests':sum(counts),'selfplay_tests':counts[0],'adjacent_tests':counts[1],'rust_test_executions':74,'distinct_rust_tests':66,
      'new_payload_decisions':24,'remaining_unresolved_reference_keys':14,'complete_supported_domain_contract':False,'preservation':preservation,'first_pass_evidence':first_pass,'p2_replay':replay,
      'native_training_teams_admitted':0,'native_training_families_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured','remaining':contract['remaining'],
      'artifacts':{**{p.relative_to(out).as_posix():bound(p) for p in out.rglob('*') if p.is_file()},**{'evidence/'+str(i):bound(p) for i,p in enumerate(external)}}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k not in ('artifacts','preservation','p2_replay')}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.out)
