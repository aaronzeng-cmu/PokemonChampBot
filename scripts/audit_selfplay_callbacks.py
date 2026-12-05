"""Seal the partial callback-state extension; keep every admission gate closed."""
from __future__ import annotations
import argparse,json,shutil,subprocess,sys,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.settings import SHOWDOWN_DIR
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from scripts.build_selfplay_callbacks import transforms
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest,file_hash,git_inventory,write_json
START=ROOT/'tmp/selfplay-p3j-start-01'
BUILD=ROOT/'tmp/selfplay-p3j-build-final-03/build-manifest.json'
LABELS=('original','review','heldout','curated','priorfresh','priori','fresh')
MODIFIED={'docs/AGENT_HANDOFF.md','docs/selfplay/CONTINUATION.md'}
ADDED={'scripts/build_selfplay_callbacks.py','scripts/check_selfplay_callbacks.py','scripts/selfplay_callback_oracle.js','scripts/selfplay_callback_state.js',
 'scripts/benchmark_selfplay_callbacks.py','scripts/audit_selfplay_callbacks.py','src/doubles/selfplay/callbacks.py','tools/selfplay_general/callbacks.rs',
 'tests/selfplay/test_native_callbacks.py','config/selfplay/callback_contract.json','docs/selfplay/P3J_CALLBACK_STATE.md'}
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def bound(p):return {'path':str(p),'sha256':file_hash(p)}
def audit(out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    before={r['path']:r['sha256'] for r in read(START/'source.json')['source_tree']['files']}
    after={r['path']:r['sha256'] for r in git_inventory(ROOT)['source_tree']['files']}
    changed={p for p in before if before[p]!=after.get(p)};added=set(after)-set(before)
    if changed!=MODIFIED or added!=ADDED:raise ValueError(f'Unexpected source changes: {sorted(changed)} / {sorted(added)}')
    for row in read(START/'prior-documents.json'):
        p=Path(row['frozen_path'])
        if file_hash(p)!=row['sha256'] or before[row['path']]!=row['sha256'] or not (ROOT/row['path']).read_bytes().endswith(p.read_bytes()):raise ValueError('Earlier continuation changed')
    prior=[]
    for name in ('selfplay-p0-audit-04','selfplay-p1-build-04','selfplay-p1b-build-05','selfplay-p2-reference-04','selfplay-p2-reference-08',
        'selfplay-p3-release-02','selfplay-p3b-release-01','selfplay-p3b-mechanics-release-01','selfplay-p3b-dispatch-release-01',
        'selfplay-p3c-release-01','selfplay-p3d-release-01','selfplay-p3e-release-01','selfplay-p3f-release-01','selfplay-p3g-release-01','selfplay-p3h-release-01','selfplay-p3i-release-01'):
        p=ROOT/'tmp'/name/'run-manifest.json';m=verify_manifest(p);prior.append({**bound(p),'manifest_sha256':m['manifest_sha256'],'artifacts':len(m['artifacts'])})
    previous=read(START/'previous-release.json')
    if file_hash(Path(previous['path']))!=previous['sha256']:raise ValueError('Prior release changed')
    build=verify_manifest(BUILD);fp=Path(build['foundation']['path']);foundation=verify_manifest(fp)
    if file_hash(fp)!=build['foundation']['sha256']:raise ValueError('Foundation binding changed')
    edits=read(Path(build['artifacts']['callback-source-edits.json']['path']))
    if edits!=json.loads(json.dumps(transforms())):raise ValueError('Transforms changed')
    for name,rows in edits.items():
        s=Path(foundation['artifacts'][name]['path']).read_text(encoding='utf-8')
        for a,b in rows:s=replace_once(s,a,b)
        if s!=Path(build['artifacts'][name]['path']).read_text(encoding='utf-8'):raise ValueError('Unexpected generated source: '+name)
    for name,row in foundation['artifacts'].items():
        if '/' not in name and Path(name).suffix in ('.rs','.json') and name not in edits and name not in ('combined.rs','frozen-source-edits.json') and not name.endswith('-command.json'):
            if row['sha256']!=build['artifacts'][name]['sha256']:raise ValueError('Foundation copy changed: '+name)
    combined=Path(foundation['artifacts']['combined.rs']['path']).read_text(encoding='utf-8')+'\ninclude!("callbacks.rs");\n'
    if combined!=Path(build['artifacts']['combined.rs']['path']).read_text(encoding='utf-8'):raise ValueError('Compilation root changed')
    if file_hash(ROOT/'tools/selfplay_general/callbacks.rs')!=build['artifacts']['callbacks.rs']['sha256']:raise ValueError('Extension changed')
    oracle=(ROOT/'scripts/selfplay_future_oracle.js').read_text(encoding='utf-8')
    oracle=replace_once(oracle,'const {futureExtension}=', 'const {callbackMetadata,attachCallbackAudit}=require("./selfplay_callback_state");\nconst {futureExtension}=')
    oracle=replace_once(oracle,'  const initial={future:', '  attachCallbackAudit(e);\n  const initial={callbacks:row.patches?.length?null:callbackMetadata(e,all),future:')
    oracle=replace_once(oracle,'if(b.requestState==="move"){counters=', 'if(b.requestState==="move"){e.__auditResidualCompleted=false;counters=')
    oracle=replace_once(oracle,'boundaries.push({future:', 'boundaries.push({callbacks:row.patches?.length?null:callbackMetadata(e,all),future:')
    if oracle!=(ROOT/'scripts/selfplay_callback_oracle.js').read_text(encoding='utf-8'):raise ValueError('Reference coupling or mechanics changed')
    paths={k:ROOT/f'tmp/selfplay-p3j-{k}-final-03/run-manifest.json' for k in LABELS};runs={k:verify_manifest(p) for k,p in paths.items()}
    for m in (build,*runs.values()):
        for name,row in m['artifacts'].items():
            if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('Current source changed: '+name)
    for k,m in runs.items():
        if m['errors'] or m['build']['sha256']!=file_hash(BUILD) or m['native_training_teams_admitted'] or m['admission_games'] or m['admission_boundaries']:raise ValueError('Unclean/unbound campaign')
        if m['future_entries']!=m['preview_actor_sides']//2:raise ValueError('Missing entry future state')
        for field in ('future_boundaries','raw_snapshot_states','ordered_chance_boundaries','callback_draw_boundaries','snapshots'):
            if m[field]!=m['projected_boundaries']:raise ValueError('Missing contract check: '+field)
        if m['full_dto_sides']!=m['full_actor_sides'] or m['snapshot_actor_sides']!=m['full_actor_sides']:raise ValueError('Missing actor checks')
        if k!='curated' and m['full_actor_sides']!=2*m['projected_boundaries']:raise ValueError('Missing full actors')
        if k!='fresh':
            oldlabel='fresh' if k=='priori' else k
            old=verify_manifest(ROOT/f'tmp/selfplay-p3i-{oldlabel}-final-01/run-manifest.json')
            if (m['native_sequence_sha256'],m['complete_diagnostic_games'],m['projected_boundaries'])!=(old['native_sequence_sha256'],old['complete_diagnostic_games'],old['projected_boundaries']):raise ValueError('Regression sequence changed')
        else:
            if m['complete_diagnostic_games']!=256 or read(Path(m['artifacts']['schedule.json']['path']))['games']!=read(START/'fresh-schedule.json')['games']:raise ValueError('Prospective schedule changed')
    if (runs['curated']['full_actor_sides'],runs['curated']['late_actor_rejections'],runs['curated']['patched_journal_rejections'])!=(802,2296,1188):raise ValueError('Patched/public domain changed')
    for k,m in runs.items():
        if m['callback_entries']!=m['future_entries']-(20 if k=='curated' else 0) or m['callback_boundaries']!=m['projected_boundaries']-(287 if k=='curated' else 0):raise ValueError('Callback audit missing')
        if m['callback_metadata_rejections']!=(594 if k=='curated' else 0):raise ValueError('Callback supported/patch domain changed')
    test_counts=[]
    for name in ('selfplay-tests-final.xml','adjacent-tests-01.xml'):
        cases=ET.parse(START/name).getroot().findall('.//testcase')
        if any(c.find(t) is not None for c in cases for t in ('failure','error','skipped')):raise ValueError('Test failure/skip')
        test_counts.append(len(cases))
    if test_counts!=[431,83]:raise ValueError('Unexpected test counts: '+str(test_counts))
    if read(ROOT/'tmp/selfplay-p3j-regression-01/permutations.json')!={'games':64,'boundaries':1906,'mismatches':0,'domain_exits':0,'prefixes':0}:raise ValueError('P3a regression changed')
    runtime=build['reference_release']['runtime']
    for row in runtime:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('P2 runtime changed')
    engines=[verify_engine_manifest(p,r) for p,r in ((ROOT/'tmp/selfplay-p0-verification-06/engine.json',ROOT/'tmp/selfplay-p0-verification-06/engine'),(ROOT/'tmp/selfplay-p0-audit-04/engine.json',SHOWDOWN_DIR))]
    bp=ROOT/'tmp/selfplay-p3j-benchmark-01/run-manifest.json';bench=verify_manifest(bp)
    if bench['campaign']['sha256']!=file_hash(paths['original']) or bench['native_training_teams_admitted'] or len(bench['results'])!=3 or len({r['sequence_sha256'] for r in bench['results']})!=1:raise ValueError('Benchmark binding mismatch')
    if file_hash(ROOT/'scripts/benchmark_selfplay_callbacks.py')!=bench['artifacts']['source']['sha256']:raise ValueError('Benchmark source changed')
    out.mkdir(parents=True)
    args=[sys.executable,'-u',str(ROOT/'scripts/check_selfplay_reference.py'),'--replay',str(ROOT/'tmp/selfplay-p2-reference-08')]
    p=subprocess.run(args,capture_output=True,text=True,timeout=120);write_json(out/'p2-replay-command.json',{'args':args,'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr})
    if p.returncode:raise RuntimeError(p.stdout+p.stderr)
    replay=json.loads(p.stdout)
    if (replay['verified_transitions'],replay['verified_final_states'])!=(240,16):raise ValueError('P2 replay mismatch')
    rust=[]
    for label,exe,count in [('callbacks + frozen foundations',BUILD.parent/'native-tests.exe',44),('unchanged dispatcher',ROOT/'tmp/selfplay-p3b-dispatch-build-07/native-tests.exe',10),('unchanged P3a',ROOT/'tmp/selfplay-p3-build-12/native-tests.exe',2)]:
        p=subprocess.run([str(exe)],capture_output=True,text=True,timeout=60)
        if p.returncode or f'{count} passed' not in p.stdout:raise RuntimeError(p.stdout+p.stderr)
        rust.append({'label':label,'args':[str(exe)],'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr,'passed':count})
    write_json(out/'rust-tests.json',rust)
    preservation={'starting_files':len(before),'unaffected_files_verified':len(before)-len(changed),'modified':sorted(changed),'added':sorted(added),'prior_releases':prior,'engines':engines,'runtime_files_preserved':len(runtime)}
    write_json(out/'preservation.json',preservation)
    for name in sorted(ADDED|MODIFIED):
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    external=[START/n for n in ('source.json','prior-documents.json','previous-release.json','fresh-schedule.json','validation-invocations.json','run-validation.py',
        'selfplay-tests-final.xml','adjacent-tests-01.xml','selfplay_tests-command.json','adjacent_tests-command.json','p3a_regression-command.json','p3a-regression.py','write-report.py','benchmark-command.json')]
    external+=[ROOT/'tmp/selfplay-p3j-regression-01/permutations.json',BUILD,bp,*paths.values()]
    sums={key:sum(m[key] for m in runs.values()) for key in ('complete_diagnostic_games','projected_boundaries','callback_entries','callback_boundaries','callback_metadata_rejections','future_entries','future_boundaries','raw_snapshot_states','ordered_chance_boundaries','unique_post_entry_words','chance_words','full_actor_sides','snapshot_actor_sides')}
    payload={'schema':'native-callback-release-v1','build':bound(BUILD),'campaigns':{k:bound(p) for k,p in paths.items()},**sums,
        'python_tests':sum(test_counts),'selfplay_tests':test_counts[0],'adjacent_tests':test_counts[1],'rust_test_executions':56,'distinct_rust_tests':48,
        'preservation':preservation,'p2_replay':replay,'native_training_teams_admitted':0,'native_training_families_admitted':0,'admission_games':0,'admission_boundaries':0,
        'strength':'unmeasured','remaining':'Partial callback-state extension: remaining native/engine future-read classification, constructor/entry and semantic chance/distribution contracts, then unchanged admission gates',
        'artifacts':{**{p.relative_to(out).as_posix():bound(p) for p in out.rglob('*') if p.is_file()},**{'evidence/'+str(i):bound(p) for i,p in enumerate(external)}}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json')
    print(json.dumps({k:v for k,v in payload.items() if k not in ('artifacts','preservation','p2_replay')}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.out)
