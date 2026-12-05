"""Seal the partial switch/request control milestone without opening admission."""
from __future__ import annotations
import argparse,json,shutil,subprocess,sys,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.settings import SHOWDOWN_DIR
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from scripts.build_selfplay_control import transforms,FOUNDATION,HISTORY
from src.doubles.selfplay.control_contract import core_read_sites,validate_control_arguments
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest,file_hash,git_inventory,write_json
START=ROOT/'tmp/selfplay-p3m-start-01';BUILD=ROOT/'tmp/selfplay-p3m-build-final-01/build-manifest.json'
LABELS=('original','curated','priorfresh','fresh')
ADDED={'config/selfplay/control_contract.json','tools/selfplay_general/control.rs','src/doubles/selfplay/control.py','src/doubles/selfplay/control_contract.py',
 'scripts/build_selfplay_control.py','scripts/selfplay_control_state.js','scripts/selfplay_control_oracle.js','scripts/check_selfplay_control.py',
 'scripts/check_selfplay_control_witnesses.py','scripts/benchmark_selfplay_control.py','scripts/audit_selfplay_control.py',
 'tests/selfplay/test_control_contract.py','tests/fixtures/selfplay_control/pivot.json','docs/selfplay/P3M_CONTROL_STATE.md'}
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
        if file_hash(p)!=row['sha256'] or not (ROOT/row['path']).read_bytes().endswith(p.read_bytes()):raise ValueError('Prior continuation changed')
    prior=[]
    for name in ('selfplay-p0-audit-04','selfplay-p1-build-04','selfplay-p1b-build-05','selfplay-p2-reference-04','selfplay-p2-reference-08',
      'selfplay-p3-release-02','selfplay-p3b-release-01','selfplay-p3b-mechanics-release-01','selfplay-p3b-dispatch-release-01','selfplay-p3c-release-01',
      'selfplay-p3d-release-01','selfplay-p3e-release-01','selfplay-p3f-release-01','selfplay-p3g-release-01','selfplay-p3h-release-01','selfplay-p3i-release-01','selfplay-p3j-release-01','selfplay-p3k-release-01','selfplay-p3l-release-01'):
        p=ROOT/'tmp'/name/'run-manifest.json';m=verify_manifest(p);prior.append({**bound(p),'manifest_sha256':m['manifest_sha256']})
    build=verify_manifest(BUILD);base=verify_manifest(FOUNDATION);history=verify_manifest(HISTORY);contract=read(ROOT/'config/selfplay/control_contract.json')
    if build['foundation']['sha256']!=file_hash(FOUNDATION) or build['history_certificate']['sha256']!=file_hash(HISTORY) or file_hash(FOUNDATION)!=contract['foundation_sha256'] or build['native_training_teams_admitted'] or build['complete_supported_domain_contract']:raise ValueError('Control foundation changed')
    native_names=lambda m:{n for n in m['artifacts'] if '/' not in n and n.endswith('.rs')}
    if native_names(build)!=native_names(base)|{'control.rs'}:raise ValueError('Unexpected native source file')
    for name,row in base['artifacts'].items():
        if '/' not in name and name.endswith('.json') and not name.endswith('-command.json') and row['sha256']!=build['artifacts'][name]['sha256']:raise ValueError('Native static metadata changed')
        if '/' in name or not name.endswith('.rs'):continue
        if name not in transforms() and name!='combined.rs' and row['sha256']!=build['artifacts'][name]['sha256']:raise ValueError('Native source bytes changed')
        expected=Path(row['path']).read_text(encoding='utf-8-sig')
        for old,new in transforms().get(name,[]):expected=replace_once(expected,old,new)
        if name=='combined.rs':expected+='\ninclude!("control.rs");\n'
        if expected!=Path(build['artifacts'][name]['path']).read_text(encoding='utf-8-sig'):raise ValueError('Unexpected native edit: '+name)
    if Path(build['artifacts']['control.rs']['path']).read_bytes()!=(ROOT/'tools/selfplay_general/control.rs').read_bytes():raise ValueError('Control module changed')
    sites=core_read_sites(Path(build['engine_root']),contract['reviewed_core_methods'])
    decision=validate_control_arguments(read(Path(build['artifacts']['control-domain.json']['path'])),contract,sites,history,read(Path(history['artifacts']['reference-decisions.json']['path'])))
    if decision['reference_decisions']!=40 or decision!=build['control_decisions'] or decision!=read(Path(build['artifacts']['control-decisions.json']['path'])) or sites!=read(Path(build['artifacts']['control-read-paths.json']['path'])) or read(Path(build['artifacts']['reference-decisions.json']['path']))['remaining_unresolved']!=136:raise ValueError('Control decisions changed')
    # Reconstruct the complete fork, including unchanged inherited comparisons.
    edits=read(START/'diagnostic-fork-edits.json')
    if len(edits['oracle'])!=5 or len(edits['checker'])!=14:raise ValueError('Unexpected diagnostic fork shape')
    for key,old,new in [('oracle','scripts/selfplay_omission_oracle.js','scripts/selfplay_control_oracle.js'),('checker','scripts/check_selfplay_omissions.py','scripts/check_selfplay_control.py')]:
        expected=(ROOT/old).read_text(encoding='utf-8')
        for a,b in edits[key]:expected=replace_once(expected,a,b)
        if expected!=(ROOT/new).read_text(encoding='utf-8'):raise ValueError('Unrecorded diagnostic fork change')
    old_runs=[]
    for version,labels,suffix in [('p3k',('original','review','heldout','curated','priorfresh','priori','priorj','fresh'),'01'),('p3l',('original','curated','reviewgk','fresh'),'03')]:
        for label in labels:
            p=ROOT/f'tmp/selfplay-{version}-{label}-final-{suffix}/run-manifest.json';m=verify_manifest(p);old_runs.append(bound(p))
            if m['errors'] or m['native_training_teams_admitted']:raise ValueError('Prior campaign changed')
    paths={k:ROOT/f'tmp/selfplay-p3m-{k}-final-01/run-manifest.json' for k in LABELS};runs={k:verify_manifest(p) for k,p in paths.items()}
    for m in (build,history,*runs.values()):
        for name,row in m['artifacts'].items():
            if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('Current source binding changed: '+name)
    for k,m in runs.items():
        if m['errors'] or m['build']['sha256']!=file_hash(BUILD) or m['certificate']['sha256']!=file_hash(HISTORY) or m['native_training_teams_admitted'] or m['admission_games'] or m['admission_boundaries'] or m['legal_prefixes'] or m['control_witness_mutations'] or m['witness_mutations']:raise ValueError('Unclean main campaign')
        if m['control_entries']!=m['omission_entries'] or m['control_boundaries']!=m['omission_boundaries']:raise ValueError('Missing controls')
        for field in ('future_boundaries','ordered_chance_boundaries','raw_snapshot_states','snapshots'):
            if m[field]!=m['projected_boundaries']:raise ValueError('Missing inherited comparison')
        if m['full_actor_sides']!=m['full_dto_sides'] or m['full_actor_sides']!=m['snapshot_actor_sides']:raise ValueError('Missing actor comparison')
        if k!='fresh':
            label='fresh' if k=='priorfresh' else k;old=verify_manifest(ROOT/f'tmp/selfplay-p3l-{label}-final-03/run-manifest.json')
            if m['native_sequence_sha256']!=old['native_sequence_sha256'] or m['projected_boundaries']!=old['projected_boundaries']:raise ValueError('Regression sequence changed')
        elif m['complete_diagnostic_games']!=256 or read(Path(m['artifacts']['schedule.json']['path']))['games']!=read(START/'fresh-schedule.json')['games']:raise ValueError('Fresh schedule changed')
    if file_hash(START/'fresh-schedule.json')!='c177e9833dc9f79cf2dfc456bb672c132d3f1c93e96488a63f0cf851bf362c45':raise ValueError('Prospective schedule changed')
    if runs['curated']['control_rejections']!=594 or runs['curated']['retention_rejections']!=594 or runs['curated']['late_actor_rejections']!=2296 or runs['curated']['patched_journal_rejections']!=1188:raise ValueError('Patched domain changed')
    wp=ROOT/'tmp/selfplay-p3m-witnesses-final-01/run-manifest.json';w=verify_manifest(wp)
    if w['errors'] or w['build']['sha256']!=file_hash(BUILD) or w['native_training_teams_admitted'] or w['admission_games'] or w['admission_boundaries'] or (w['complete_diagnostic_games'],w['legal_prefixes'],w['boundaries'])!=(54,42,1032) or len(w['profiles'])!=5 or any(not p['reference_equal'] or not p['native_equal'] or p['mutations']<=0 for p in w['profiles']):raise ValueError('Incomplete control witnesses')
    for name,row in w['artifacts'].items():
        if '/source/' in '/'+name and file_hash(ROOT/name.split('source/',1)[1])!=row['sha256']:raise ValueError('Witness source changed')
    for field in ('control_pivot_states','control_replacement_states','control_wait_sides','control_fainted_reserve_states','control_terminal_states'):
        if sum(m[field] for m in runs.values())<=0:raise ValueError('Missing control coverage '+field)
    bp=ROOT/'tmp/selfplay-p3m-benchmark-01/run-manifest.json';bench=verify_manifest(bp)
    if bench['campaign']['sha256']!=file_hash(paths['original']) or bench['games_per_repetition']!=64 or bench['boundaries_per_repetition']!=911 or len(bench['results'])!=3 or len({r['sequence_sha256'] for r in bench['results']})!=1:raise ValueError('Benchmark mismatch')
    if file_hash(ROOT/'scripts/benchmark_selfplay_control.py')!=bench['artifacts']['source']['sha256']:raise ValueError('Benchmark source changed')
    counts=[]
    for name in ('selfplay-tests-final-01.xml','adjacent-tests-01.xml'):
        cases=ET.parse(START/name).getroot().findall('.//testcase')
        if any(c.find(t) is not None for c in cases for t in ('failure','error','skipped')):raise ValueError('Test failure/skip')
        counts.append(len(cases))
    if counts!=[541,83]:raise ValueError('Unexpected tests: '+str(counts))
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
    for label,exe,count in [('P3m control',BUILD.parent/'native-tests.exe',53),('unchanged dispatcher',ROOT/'tmp/selfplay-p3b-dispatch-build-07/native-tests.exe',10),('unchanged P3a',ROOT/'tmp/selfplay-p3-build-12/native-tests.exe',2)]:
        r=subprocess.run([str(exe)],capture_output=True,text=True,timeout=60)
        if r.returncode or f'{count} passed' not in r.stdout:raise RuntimeError(r.stdout+r.stderr)
        rust.append({'label':label,'args':[str(exe)],'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'passed':count})
    write_json(out/'rust-tests.json',rust)
    preservation={'starting_files':len(before),'unaffected_files_verified':len(before)-2,'modified':sorted(MODIFIED),'added':sorted(ADDED),'prior_releases':prior,'prior_campaigns':old_runs,'engines':engines,'runtime_files_preserved':len(build['reference_release']['runtime'])}
    write_json(out/'preservation.json',preservation)
    for name in sorted(ADDED|MODIFIED):
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    external=[START/n for n in ('source.json','prior-documents.json','previous-release.json','fresh-schedule.json','validation-invocations.json','run-validation.py','campaigns.py','write-report.py','config-authoring.py','author-forks.py','diagnostic-fork-edits.json',
      'selfplay-tests-final-01.xml','adjacent-tests-01.xml','selfplay_tests-command.json','adjacent_tests-command.json','benchmark-command.json')]+[FOUNDATION,HISTORY,BUILD,bp,wp,*paths.values()]
    fields=('complete_diagnostic_games','projected_boundaries','control_entries','control_boundaries','control_pivot_states','control_replacement_states','control_wait_sides','control_fainted_reserve_states','control_terminal_states','unique_post_entry_words','chance_words','full_actor_sides')
    payload={'schema':'native-control-release-v1',**{k:sum(m[k] for m in runs.values()) for k in fields},'witness_complete_games':54,'witness_legal_prefixes':42,'witness_boundaries':1032,
      'python_tests':sum(counts),'selfplay_tests':counts[0],'adjacent_tests':counts[1],'rust_test_executions':65,'distinct_rust_tests':57,
      'new_control_decisions':40,'remaining_unresolved_reference_keys':136,'complete_supported_domain_contract':False,'preservation':preservation,'p2_replay':replay,
      'native_training_teams_admitted':0,'native_training_families_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured','remaining':contract['remaining'],
      'artifacts':{**{p.relative_to(out).as_posix():bound(p) for p in out.rglob('*') if p.is_file()},**{'evidence/'+str(i):bound(p) for i,p in enumerate(external)}}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k not in ('artifacts','preservation','p2_replay')}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.out)
