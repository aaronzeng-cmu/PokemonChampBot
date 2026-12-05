"""Seal the reviewed journal repairs and their diagnostic evidence; no admission."""
from __future__ import annotations
import argparse,json,shutil,subprocess,sys,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.settings import SHOWDOWN_DIR
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from scripts.build_selfplay_journal_repairs import transforms
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest,file_hash,git_inventory,write_json

START=ROOT/'tmp/selfplay-p3g-start-01'
BUILD=ROOT/'tmp/selfplay-p3g-repairs-build-final-04/build-manifest.json'
LABELS=('original','review','heldout','curated')
MODIFIED={'docs/AGENT_HANDOFF.md','docs/selfplay/CONTINUATION.md'}
ADDED={'scripts/build_selfplay_journal_repairs.py','scripts/check_selfplay_journal_repairs.py',
    'scripts/check_selfplay_journal_callbacks.py','scripts/audit_selfplay_journal_repairs.py',
    'tools/selfplay_general/journal_repairs.rs','tools/selfplay_general/journal_order.rs',
    'tests/selfplay/test_journal_repairs.py','tests/fixtures/selfplay_journal/repairs.json',
    'docs/selfplay/P3G_JOURNAL_REPAIRS.md'}
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def bound(path):return {'path':str(path),'sha256':file_hash(path)}

def audit(out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    before={r['path']:r['sha256'] for r in read(START/'source.json')['source_tree']['files']}
    after={r['path']:r['sha256'] for r in git_inventory(ROOT)['source_tree']['files']}
    changed={p for p in before if before[p]!=after.get(p)};added=set(after)-set(before)
    if changed!=MODIFIED or added!=ADDED:raise ValueError(f'Unexpected source changes: {sorted(changed)} / {sorted(added)}')
    documents=read(START/'prior-documents.json')
    for row in documents:
        path=Path(row['frozen_path'])
        if file_hash(path)!=row['sha256'] or row['sha256']!=before[row['path']]:raise ValueError('Prior document binding changed')
        if path.read_text(encoding='utf-8').split('\n',1)[1] not in (ROOT/row['path']).read_text(encoding='utf-8'):raise ValueError('Earlier continuation removed')
    prior=[]
    for name in ('selfplay-p0-audit-04','selfplay-p1-build-04','selfplay-p1b-build-05','selfplay-p2-reference-04','selfplay-p2-reference-08',
        'selfplay-p3-release-02','selfplay-p3b-release-01','selfplay-p3b-mechanics-release-01','selfplay-p3b-dispatch-release-01',
        'selfplay-p3c-release-01','selfplay-p3d-release-01','selfplay-p3e-release-01','selfplay-p3f-release-01'):
        path=ROOT/'tmp'/name/'run-manifest.json';m=verify_manifest(path);prior.append({**bound(path),'manifest_sha256':m['manifest_sha256'],'artifacts':len(m['artifacts'])})
    old=read(START/'previous-release.json')
    if file_hash(Path(old['path']))!=old['sha256']:raise ValueError('Previous release binding changed')
    build=verify_manifest(BUILD);foundation_path=Path(build['foundation']['path']);foundation=verify_manifest(foundation_path)
    if file_hash(foundation_path)!=build['foundation']['sha256']:raise ValueError('Foundation changed')
    changes=read(Path(build['artifacts']['repair-source-edits.json']['path']))
    expected=transforms(Path(foundation['artifacts']['battle_core.rs']['path']).read_text())
    if changes!=json.loads(json.dumps(expected)):raise ValueError('Repair transforms changed')
    for name,rows in changes.items():
        text=Path(foundation['artifacts'][name]['path']).read_text()
        for old_text,new_text in rows:text=replace_once(text,old_text,new_text)
        if text!=Path(build['artifacts'][name]['path']).read_text():raise ValueError('Unexpected generated source: '+name)
    for name,row in foundation['artifacts'].items():
        if '/' not in name and Path(name).suffix in ('.rs','.json') and name not in changes and name not in ('combined.rs','frozen-source-edits.json') and not name.endswith('-command.json'):
            if row['sha256']!=build['artifacts'][name]['sha256']:raise ValueError('Frozen foundation copy changed: '+name)
    combined=Path(foundation['artifacts']['combined.rs']['path']).read_text()+'\ninclude!("journal_repairs.rs");\ninclude!("journal_order.rs");\n'
    if combined!=Path(build['artifacts']['combined.rs']['path']).read_text():raise ValueError('Compilation root changed')
    for name in ('journal_repairs.rs','journal_order.rs'):
        if file_hash(ROOT/'tools/selfplay_general'/name)!=build['artifacts'][name]['sha256']:raise ValueError('Repair implementation changed')
    paths={label:ROOT/f'tmp/selfplay-p3g-{label}-final-02/run-manifest.json' for label in LABELS}
    runs={label:verify_manifest(path) for label,path in paths.items()}
    callbacks={label:verify_manifest(ROOT/f'tmp/selfplay-p3g-callbacks-{label}-02/run-manifest.json') for label in LABELS}
    prefix_path=ROOT/'tmp/selfplay-p3g-prefixes-final-02/run-manifest.json';prefix=verify_manifest(prefix_path)
    bench_path=ROOT/'tmp/selfplay-p3g-benchmark-02/run-manifest.json';bench=verify_manifest(bench_path)
    for m in (build,*runs.values(),prefix):
        for name,row in m['artifacts'].items():
            if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('Current source binding changed: '+name)
    for label,run in runs.items():
        if run['errors'] or run['build']['sha256']!=file_hash(BUILD):raise ValueError('Unclean/unbound journal campaign')
        cb=callbacks[label]
        if cb['errors'] or cb['campaign']['sha256']!=file_hash(paths[label]) or cb['build']['sha256']!=file_hash(BUILD) or cb['boundaries']!=run['projected_boundaries']:raise ValueError('Callback counter evidence mismatch')
        if file_hash(ROOT/'scripts/check_selfplay_journal_callbacks.py')!=cb['artifacts']['checker.py']['sha256']:raise ValueError('Callback checker changed')
    if [(runs[k]['complete_diagnostic_games'],runs[k]['projected_boundaries']) for k in LABELS]!=[(64,911),(256,3552),(256,3720),(50,688)]:raise ValueError('Incomplete complete-game evidence')
    if prefix['errors'] or (prefix['legal_prefixes'],prefix['boundaries'],prefix['journal_sides'])!=(7,52,104) or prefix['build']['sha256']!=file_hash(BUILD):raise ValueError('Incomplete legal prefix evidence')
    heldout_rows=read(Path(runs['heldout']['artifacts']['schedule.json']['path']))['games']
    if heldout_rows!=read(START/'heldout-schedule.json')['games']:raise ValueError('Prospective held-out schedule changed')
    if {(tuple(r['teams']),r['mode']) for r in heldout_rows}!={(t,m) for t in ((0,0),(0,1),(1,0),(1,1)) for m in ('cts','ots')}:raise ValueError('Missing pairing/mode')
    if any(m['native_training_teams_admitted'] for m in (build,*runs.values(),*callbacks.values(),prefix,bench)):raise ValueError('Premature training admission')
    if any(m['admission_games'] or m['admission_boundaries'] for m in (*runs.values(),*callbacks.values(),prefix)):raise ValueError('Diagnostic evidence mislabeled as admission')
    if file_hash(paths['original'])!=bench['campaign']['sha256'] or file_hash(ROOT/'scripts/benchmark_selfplay_journal.py')!=bench['artifacts']['source']['sha256']:raise ValueError('Benchmark binding mismatch')
    if len(bench['results'])!=3 or len({r['sequence_sha256'] for r in bench['results']})!=1 or (bench['games_per_repetition'],bench['boundaries_per_repetition'])!=(64,911):raise ValueError('Benchmark repeat mismatch')
    runtime=build['reference_release']['runtime']
    for row in runtime:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('P2 runtime changed')
    engines=[verify_engine_manifest(path,root) for path,root in (
        (ROOT/'tmp/selfplay-p0-verification-06/engine.json',ROOT/'tmp/selfplay-p0-verification-06/engine'),
        (ROOT/'tmp/selfplay-p0-audit-04/engine.json',SHOWDOWN_DIR))]
    counts=[]
    for name in ('selfplay-tests-02.xml','adjacent-tests-01.xml'):
        cases=ET.parse(START/name).getroot().findall('.//testcase')
        if any(c.find(t) is not None for c in cases for t in ('failure','error','skipped')):raise ValueError('Test failure/skip')
        counts.append(len(cases))
    if counts!=[358,83]:raise ValueError('Unexpected test counts: '+str(counts))
    regression=ROOT/'tmp/selfplay-p3g-regression-01/permutations.json'
    if read(regression)!={'games':64,'boundaries':1906,'mismatches':0,'domain_exits':0,'prefixes':0}:raise ValueError('P3a regression mismatch')
    out.mkdir(parents=True)
    args=[sys.executable,'-u',str(ROOT/'scripts/check_selfplay_reference.py'),'--replay',str(ROOT/'tmp/selfplay-p2-reference-08')]
    p=subprocess.run(args,capture_output=True,text=True,timeout=120);write_json(out/'p2-replay-command.json',{'args':args,'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr})
    if p.returncode:raise RuntimeError(p.stdout+p.stderr)
    replay=json.loads(p.stdout)
    if (replay['verified_transitions'],replay['verified_final_states'])!=(240,16):raise ValueError('P2 replay mismatch')
    rust=[]
    for label,exe,count in [('repairs + frozen journal/boundary/preview/lifecycle/roster/prepared',BUILD.parent/'native-tests.exe',33),
        ('unchanged dispatcher',ROOT/'tmp/selfplay-p3b-dispatch-build-07/native-tests.exe',10),('unchanged P3a',ROOT/'tmp/selfplay-p3-build-12/native-tests.exe',2)]:
        p=subprocess.run([str(exe)],capture_output=True,text=True,timeout=60)
        if p.returncode or f'{count} passed' not in p.stdout:raise RuntimeError(p.stdout+p.stderr)
        rust.append({'label':label,'args':[str(exe)],'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr,'passed':count})
    write_json(out/'rust-tests.json',rust)
    preservation={'starting_files':len(before),'unaffected_files_verified':len(before)-len(changed),'modified':sorted(changed),'added':sorted(added),
        'prior_releases':prior,'engines':engines,'runtime_files_preserved':len(runtime),'prior_documents':documents,
        'scope':'Unrelated starting bytes, source teams, split seals/donors, helper/live, older backends and admission code preserved'}
    write_json(out/'preservation.json',preservation)
    artifacts={}
    def freeze(path,target):
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
        artifacts[target.relative_to(out).as_posix()]={**bound(target),'origin':str(path)}
    for name in ADDED|MODIFIED|{'AGENTS.md','config/regulation.py','config/selfplay/p3b.json','docs/SELF_PLAY_REPLICATION.md','docs/SELF_PLAY_REPLICATION_IMPLEMENTATION_PLAN.md','docs/selfplay/P3CF_REVIEW.md'}:
        freeze(ROOT/name,out/'source'/name)
    directories=[(BUILD.parent,'build'),(bench_path.parent,'benchmark'),(prefix_path.parent,'prefixes')]
    directories += [(path.parent,label) for label,path in paths.items()]
    directories += [(ROOT/f'tmp/selfplay-p3g-callbacks-{label}-02','callbacks/'+label) for label in LABELS]
    for directory,label in directories:
        for path in directory.rglob('*'):
            if path.is_file():freeze(path,out/label/path.relative_to(directory))
    for path in START.iterdir():
        if path.is_file() and path.suffix in ('.json','.xml','.py','.md'):freeze(path,out/'start'/path.name)
    freeze(regression,out/'regression/permutations.json')
    for name in ('p2-replay-command.json','rust-tests.json','preservation.json'):artifacts[name]=bound(out/name)
    keys=('complete_diagnostic_games','entry_actor_sides','preview_actor_sides','boundary_component_sides','projected_boundaries','snapshots','late_actor_rejections','journal_sides','journal_events','patched_journal_rejections','errors')
    completion={key:sum(m[key] for m in runs.values()) for key in keys}
    completion.update({'unpatched_complete_journal_games':606,'unpatched_journal_boundaries':8584,'callback_counter_boundaries':sum(m['boundaries'] for m in callbacks.values()),'legal_prefixes':7,'legal_prefix_boundaries':52,
        'native_training_teams_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured'})
    payload={'schema':'native-journal-repairs-release-v1','build':bound(BUILD),'campaigns':{k:bound(v) for k,v in paths.items()},'benchmark':bound(bench_path),'prefixes':bound(prefix_path),
        'preservation':preservation,'verification':{'pytest':sum(counts),'selfplay_pytest':counts[0],'adjacent_pytest':counts[1],'skipped':0,
        'rust_test_executions':45,'distinct_rust_tests':37,'rust':rust,'p3a_regression':read(regression),'p2_replay':replay},'completion':completion,
        'limitations':'Diagnostic named coupling, unchanged selected teams. Later persistent knowledge/full actors remain rejected. Boundary inert counters are not a complete canonical state or within-boundary RNG/distribution certificate. No training admission, paid compute, live play or performance replication.',
        'artifacts':artifacts}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json')
    print(json.dumps({'release':str(out/'run-manifest.json'),'manifest_sha256':digest(payload),'frozen_artifacts':len(artifacts),'unaffected_files_verified':preservation['unaffected_files_verified'],'pytest':sum(counts),'completion':completion}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.out)
