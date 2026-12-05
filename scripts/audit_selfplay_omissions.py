"""Seal exact-cohort history omission arguments without opening admission."""
from __future__ import annotations
import argparse,json,shutil,subprocess,sys,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.settings import SHOWDOWN_DIR
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from scripts.build_selfplay_history import transforms
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.omissions import read_certificate,core_read_sites,validate_arguments
from src.doubles.selfplay.provenance import digest,file_hash,git_inventory,write_json
START=ROOT/'tmp/selfplay-p3l-start-01';BUILD=ROOT/'tmp/selfplay-p3l-build-final-01/build-manifest.json'
FOUNDATION=ROOT/'tmp/selfplay-p3k-build-final-01/build-manifest.json'
CERT=ROOT/'tmp/selfplay-p3l-proof-final-02/run-manifest.json'
LABELS=('original','curated','reviewgk','fresh')
ADDED={'config/selfplay/history_omissions.json','src/doubles/selfplay/omissions.py','scripts/build_selfplay_omission_proofs.py','scripts/selfplay_omission_state.js',
 'scripts/selfplay_omission_oracle.js','scripts/check_selfplay_omissions.py','scripts/check_selfplay_omission_witnesses.py','scripts/benchmark_selfplay_omissions.py',
 'scripts/audit_selfplay_omissions.py','tests/selfplay/test_history_omissions.py','docs/selfplay/P3L_HISTORY_OMISSIONS.md','scripts/build_selfplay_history.py','tools/selfplay_general/history_repairs.rs','tests/fixtures/selfplay_journal/intimidate_cap.json'}
MODIFIED={'docs/AGENT_HANDOFF.md','docs/selfplay/CONTINUATION.md'}
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def bound(p):return {'path':str(p),'sha256':file_hash(p)}
def audit(out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    before={r['path']:r['sha256'] for r in read(START/'source.json')['source_tree']['files']};after={r['path']:r['sha256'] for r in git_inventory(ROOT)['source_tree']['files']}
    if {p for p in before if before[p]!=after.get(p)}!=MODIFIED or set(after)-set(before)!=ADDED:raise ValueError('Unexpected workspace changes')
    for row in read(START/'prior-documents.json'):
        p=Path(row['frozen_path'])
        if file_hash(p)!=row['sha256'] or not (ROOT/row['path']).read_bytes().endswith(p.read_bytes()):raise ValueError('Earlier continuation changed')
    prior=[]
    for name in ('selfplay-p0-audit-04','selfplay-p1-build-04','selfplay-p1b-build-05','selfplay-p2-reference-04','selfplay-p2-reference-08',
      'selfplay-p3-release-02','selfplay-p3b-release-01','selfplay-p3b-mechanics-release-01','selfplay-p3b-dispatch-release-01','selfplay-p3c-release-01',
      'selfplay-p3d-release-01','selfplay-p3e-release-01','selfplay-p3f-release-01','selfplay-p3g-release-01','selfplay-p3h-release-01','selfplay-p3i-release-01','selfplay-p3j-release-01','selfplay-p3k-release-01'):
        p=ROOT/'tmp'/name/'run-manifest.json';m=verify_manifest(p);prior.append({**bound(p),'manifest_sha256':m['manifest_sha256']})
    build=verify_manifest(BUILD);contract=read(ROOT/'config/selfplay/history_omissions.json');certificate=read_certificate(CERT,BUILD,ROOT/'config/selfplay/history_omissions.json')
    if file_hash(BUILD)!=contract['foundation_sha256'] or build['native_training_teams_admitted']:raise ValueError('Native foundation changed')
    foundation=verify_manifest(FOUNDATION)
    if build['foundation']['sha256']!=file_hash(FOUNDATION):raise ValueError('Repair foundation changed')
    native_names=lambda m:{n for n in m['artifacts'] if '/' not in n and n.endswith('.rs')}
    if native_names(build)!=native_names(foundation)|{'history_repairs.rs'}:raise ValueError('Unexpected native source file')
    for name,row in foundation['artifacts'].items():
        if '/' not in name and name.endswith('.json') and not name.endswith('-command.json') and row['sha256']!=build['artifacts'][name]['sha256']:raise ValueError('Native static metadata changed')
        if '/' in name or not name.endswith('.rs'):continue
        if name not in transforms() and name!='combined.rs' and row['sha256']!=build['artifacts'][name]['sha256']:raise ValueError('Unchanged native source bytes changed')
        expected=Path(row['path']).read_text(encoding='utf-8-sig')
        for old,new in transforms().get(name,[]):expected=replace_once(expected,old,new)
        if name=='combined.rs':expected+='\ninclude!("history_repairs.rs");\n'
        if expected!=Path(build['artifacts'][name]['path']).read_text(encoding='utf-8-sig'):raise ValueError('Unexpected native edit: '+name)
    if Path(build['artifacts']['history_repairs.rs']['path']).read_bytes()!=(ROOT/'tools/selfplay_general/history_repairs.rs').read_bytes():raise ValueError('Native regression tests changed')
    sites=core_read_sites(Path(build['engine_root']),contract['reviewed_core_methods']);summary=validate_arguments(certificate['closure'],contract,sites)
    if summary['resolved_reference_decisions']!=19 or sites!=read(Path(certificate['artifacts']['read-paths.json']['path'])):raise ValueError('Omission arguments changed')
    overlay=read(Path(certificate['artifacts']['reference-decisions.json']['path']))
    if overlay['remaining_unresolved']!=176 or overlay['admission']:raise ValueError('Unexpected remaining contract scope')
    oracle=(ROOT/'scripts/selfplay_retention_oracle.js').read_text(encoding='utf-8')
    oracle=replace_once(oracle,'const {retentionState}=', 'const {loadDomain,guardOmissions,perturbOmissions}=require("./selfplay_omission_state");\nconst {retentionState}=')
    oracle=replace_once(oracle,'function run(row){','const certificate=JSON.parse(fs.readFileSync(process.argv[7],"utf8"));\nfunction run(row){')
    hook='''  const domain=row.patches?.length?null:loadDomain(e,cohort,certificate);let omissionOrdinal=0;
  function checkedOmissions(){
    if(!domain)return null;guardOmissions(e,all,domain);
    const changed=row.omission_profile?perturbOmissions(e,all,row.omission_profile,omissionOrdinal):0;
    guardOmissions(e,all,domain);omissionOrdinal++;
    return {schema:'history-omission-check-v1',profile:row.omission_profile||null,changed,ordinal:omissionOrdinal};
  }
  attachCallbackAudit(e);'''
    oracle=replace_once(oracle,'  attachCallbackAudit(e);',hook)
    oracle=replace_once(oracle,'const initial={retention:', 'const initial={omissions:checkedOmissions(),retention:')
    oracle=replace_once(oracle,'boundaries.push({retention:', 'boundaries.push({omissions:checkedOmissions(),retention:')
    if oracle!=(ROOT/'scripts/selfplay_omission_oracle.js').read_text(encoding='utf-8'):raise ValueError('Reference mechanics/coupling fork changed')
    # Check every old campaign artifact; selected schedules rerun in the new fork.
    old_runs=[]
    for label in ('original','review','heldout','curated','priorfresh','priori','priorj','fresh'):
        p=ROOT/f'tmp/selfplay-p3k-{label}-final-01/run-manifest.json';m=verify_manifest(p);old_runs.append(bound(p))
        if m['errors'] or m['build']['sha256']!=file_hash(FOUNDATION):raise ValueError('Earlier campaign changed')
    paths={k:ROOT/f'tmp/selfplay-p3l-{k}-final-03/run-manifest.json' for k in LABELS};runs={k:verify_manifest(p) for k,p in paths.items()}
    for m in (build,certificate,*runs.values()):
        for name,row in m['artifacts'].items():
            if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('Current source binding changed: '+name)
    for k,m in runs.items():
        if m['errors'] or m['build']['sha256']!=file_hash(BUILD) or m['certificate']['sha256']!=file_hash(CERT) or m['native_training_teams_admitted'] or m['admission_games'] or m['admission_boundaries'] or m['legal_prefixes'] or m['witness_mutations']:raise ValueError('Unclean main campaign')
        if m['omission_entries']!=m['callback_entries'] or m['omission_boundaries']!=m['callback_boundaries']:raise ValueError('Missing omission guards')
        for field in ('future_boundaries','ordered_chance_boundaries','raw_snapshot_states','snapshots'):
            if m[field]!=m['projected_boundaries']:raise ValueError('Missing inherited comparison')
        if m['full_actor_sides']!=m['full_dto_sides'] or m['full_actor_sides']!=m['snapshot_actor_sides']:raise ValueError('Missing actor comparison')
        if k in ('original','curated'):
            old=verify_manifest(ROOT/f'tmp/selfplay-p3k-{k}-final-01/run-manifest.json')
            if m['native_sequence_sha256']!=old['native_sequence_sha256'] or m['projected_boundaries']!=old['projected_boundaries']:raise ValueError('Regression sequence changed')
        if k=='reviewgk':
            old=verify_manifest(ROOT/'tmp/p3gk-independent-review/fresh-campaign/run-manifest.json')
            if m['native_sequence_sha256']!=old['native_sequence_sha256'] or m['projected_boundaries']!=3486:raise ValueError('Independent review sequence changed')
        if k=='fresh' and (m['complete_diagnostic_games']!=256 or read(Path(m['artifacts']['schedule.json']['path']))['games']!=read(START/'fresh-schedule.json')['games']):raise ValueError('Prospective schedule changed')
    if file_hash(START/'fresh-schedule.json')!='4b17c6aebef17f24e02dcc9d4303dfc83106df67ef1284da6c342da0d14c4307':raise ValueError('Preimplementation schedule binding changed')
    if runs['curated']['retention_rejections']!=594 or runs['curated']['late_actor_rejections']!=2296 or runs['curated']['patched_journal_rejections']!=1188:raise ValueError('Patched domain changed')
    wp=ROOT/'tmp/selfplay-p3l-witnesses-final-03/run-manifest.json';w=verify_manifest(wp)
    if w['errors'] or w['build']['sha256']!=file_hash(BUILD) or w['certificate']['sha256']!=file_hash(CERT) or w['native_training_teams_admitted'] or w['admission_games'] or w['admission_boundaries'] or (w['complete_diagnostic_games'],w['legal_prefixes'])!=(80,70) or len(w['profiles'])!=9 or any(not r['reference_equal'] or not r['native_equal'] or r['mutations']<=0 for r in w['profiles']):raise ValueError('Incomplete continuation witnesses')
    for name,row in w['artifacts'].items():
        if '/source/' in '/'+name:
            relative=name.split('source/',1)[1]
            if file_hash(ROOT/relative)!=row['sha256']:raise ValueError('Witness source changed')
    bp=ROOT/'tmp/selfplay-p3l-benchmark-01/run-manifest.json';bench=verify_manifest(bp)
    if bench['campaign']['sha256']!=file_hash(paths['original']) or len(bench['results'])!=3 or len({r['sequence_sha256'] for r in bench['results']})!=1:raise ValueError('Benchmark mismatch')
    old_bench=verify_manifest(ROOT/'tmp/selfplay-p3k-benchmark-01/run-manifest.json')
    if bench['games_per_repetition']!=64 or bench['boundaries_per_repetition']!=911 or bench['results'][0]['sequence_sha256']!=old_bench['results'][0]['sequence_sha256']:raise ValueError('Benchmark workload sequence changed')
    if file_hash(ROOT/'scripts/benchmark_selfplay_omissions.py')!=bench['artifacts']['source']['sha256']:raise ValueError('Benchmark source changed')
    counts=[]
    for name in ('selfplay-tests-final-03.xml','adjacent-tests-03.xml'):
        cases=ET.parse(START/name).getroot().findall('.//testcase')
        if any(c.find(t) is not None for c in cases for t in ('failure','error','skipped')):raise ValueError('Test failure/skip')
        counts.append(len(cases))
    if counts!=[496,83]:raise ValueError('Unexpected tests: '+str(counts))
    runtime=build['reference_release']['runtime']
    for row in runtime:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('P2 runtime changed')
    engines=[verify_engine_manifest(p,r) for p,r in ((ROOT/'tmp/selfplay-p0-verification-06/engine.json',Path(build['engine_root'])),(ROOT/'tmp/selfplay-p0-audit-04/engine.json',SHOWDOWN_DIR))]
    out.mkdir(parents=True)
    args=[sys.executable,'-u',str(ROOT/'scripts/check_selfplay_reference.py'),'--replay',str(ROOT/'tmp/selfplay-p2-reference-08')]
    r=subprocess.run(args,capture_output=True,text=True,timeout=120);write_json(out/'p2-replay-command.json',{'args':args,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
    if r.returncode:raise RuntimeError(r.stdout+r.stderr)
    replay=json.loads(r.stdout)
    if (replay['verified_transitions'],replay['verified_final_states'])!=(240,16):raise ValueError('P2 replay mismatch')
    rust=[]
    for label,exe,count in [('repaired P3l',BUILD.parent/'native-tests.exe',50),('unchanged dispatcher',ROOT/'tmp/selfplay-p3b-dispatch-build-07/native-tests.exe',10),('unchanged P3a',ROOT/'tmp/selfplay-p3-build-12/native-tests.exe',2)]:
        r=subprocess.run([str(exe)],capture_output=True,text=True,timeout=60)
        if r.returncode or f'{count} passed' not in r.stdout:raise RuntimeError(r.stdout+r.stderr)
        rust.append({'label':label,'args':[str(exe)],'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'passed':count})
    write_json(out/'rust-tests.json',rust)
    preservation={'starting_files':len(before),'unaffected_files_verified':len(before)-2,'modified':sorted(MODIFIED),'added':sorted(ADDED),'prior_releases':prior,'prior_campaigns':old_runs,'engines':engines,'runtime_files_preserved':len(runtime)}
    write_json(out/'preservation.json',preservation)
    for name in sorted(ADDED|MODIFIED):
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    external=[START/n for n in ('source.json','prior-documents.json','previous-release.json','fresh-schedule.json','validation-invocations.json','run-validation.py','campaigns.py','write-report.py',
      'selfplay-tests-final-03.xml','adjacent-tests-03.xml','selfplay_tests-command.json','adjacent_tests-command.json','benchmark-command.json')]+[FOUNDATION,BUILD,CERT,bp,wp,*paths.values()]
    sums={k:sum(m[k] for m in runs.values()) for k in ('complete_diagnostic_games','projected_boundaries','omission_entries','omission_boundaries','unique_post_entry_words','chance_words','full_actor_sides')}
    payload={'schema':'history-omission-release-v1',**sums,'witness_complete_games':80,'witness_legal_prefixes':70,'witness_boundaries':w['boundaries'],
      'python_tests':sum(counts),'selfplay_tests':counts[0],'adjacent_tests':counts[1],'rust_test_executions':62,'distinct_rust_tests':54,
      'resolved_reference_decisions':19,'remaining_unresolved_reference_keys':176,'complete_supported_domain_contract':False,'preservation':preservation,'p2_replay':replay,
      'native_training_teams_admitted':0,'native_training_families_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured',
      'remaining':contract['remaining'],'artifacts':{**{p.relative_to(out).as_posix():bound(p) for p in out.rglob('*') if p.is_file()},**{'evidence/'+str(i):bound(p) for i,p in enumerate(external)}}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k not in ('artifacts','preservation','p2_replay')}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.out)
