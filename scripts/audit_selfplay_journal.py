"""Seal native callback journal evidence without admitting training."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from config.settings import SHOWDOWN_DIR
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from scripts.build_selfplay_journal import edits
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest,file_hash,git_inventory,write_json

START=ROOT/'tmp/selfplay-p3f-start-01'
BUILD=ROOT/'tmp/selfplay-p3f-build-final-02/build-manifest.json'
RUN=ROOT/'tmp/selfplay-p3f-check-final-02/run-manifest.json'
CURATED=ROOT/'tmp/selfplay-p3f-curated-final-02/run-manifest.json'
BENCH=ROOT/'tmp/selfplay-p3f-benchmark-01/run-manifest.json'
MODIFIED={'docs/AGENT_HANDOFF.md','docs/selfplay/CONTINUATION.md'}
ADDED={'tools/selfplay_general/journal.rs','src/doubles/selfplay/journal.py',
    'scripts/build_selfplay_journal.py','scripts/check_selfplay_journal.py','scripts/selfplay_journal_oracle.js','scripts/selfplay_journal_names.js',
    'scripts/benchmark_selfplay_journal.py','scripts/audit_selfplay_journal.py',
    'tests/selfplay/test_native_journal.py','docs/selfplay/P3F_NATIVE_JOURNAL.md'}


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def audit(out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    before={r['path']:r['sha256'] for r in read(START/'source.json')['source_tree']['files']}
    after={r['path']:r['sha256'] for r in git_inventory(ROOT)['source_tree']['files']}
    changed={p for p in before if before[p]!=after.get(p)};added=set(after)-set(before)
    if changed!=MODIFIED or added!=ADDED:raise ValueError(f'Unexpected source changes: {sorted(changed)} / {sorted(added)}')
    documents=read(START/'prior-documents.json')
    for row in documents:
        if file_hash(Path(row['frozen_path']))!=row['sha256'] or row['sha256']!=before[row['path']]:raise ValueError('Prior document binding changed')
        old=Path(row['frozen_path']).read_text(encoding='utf-8').split('\n',1)[1]
        if old not in (ROOT/row['path']).read_text(encoding='utf-8'):raise ValueError('Earlier continuation removed')
    prior=[]
    for name in ('selfplay-p0-audit-04','selfplay-p1-build-04','selfplay-p1b-build-05','selfplay-p2-reference-04','selfplay-p2-reference-08',
        'selfplay-p3-release-02','selfplay-p3b-release-01','selfplay-p3b-mechanics-release-01','selfplay-p3b-dispatch-release-01','selfplay-p3c-release-01','selfplay-p3d-release-01','selfplay-p3e-release-01'):
        path=ROOT/'tmp'/name/'run-manifest.json';m=verify_manifest(path)
        prior.append({'path':str(path),'sha256':file_hash(path),'manifest_sha256':m['manifest_sha256'],'artifacts':len(m['artifacts'])})
    old=read(START/'previous-release.json')
    if file_hash(Path(old['path']))!=old['sha256']:raise ValueError('Previous release binding changed')
    build,run,curated,bench=[verify_manifest(p) for p in (BUILD,RUN,CURATED,BENCH)]
    for m in (build,run,curated):
        for name,row in m['artifacts'].items():
            if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('Current source binding changed: '+name)
    if file_hash(ROOT/'scripts/benchmark_selfplay_journal.py')!=bench['artifacts']['source']['sha256']:raise ValueError('Benchmark source changed')
    foundation=verify_manifest(Path(build['foundation']['path']))
    if file_hash(Path(build['foundation']['path']))!=build['foundation']['sha256']:raise ValueError('Foundation binding changed')
    for name in ('mechanics.rs','mechanics_dex.rs','dex.rs','dex.json','cohort.json','dispatch_dex.rs','dispatch-data.json','battle_dex.rs','preview_dex.rs','preview-metadata.json','boundary_dex.rs'):
        if build['artifacts'][name]['sha256']!=foundation['artifacts'][name]['sha256']:raise ValueError('Frozen foundation copy changed: '+name)
    if Path(build['artifacts']['combined.rs']['path']).read_text()!=Path(foundation['artifacts']['combined.rs']['path']).read_text()+'\ninclude!("journal.rs");\ninclude!("journal_dex.rs");\n':raise ValueError('Compilation root changed')
    transforms=read(Path(build['artifacts']['frozen-source-edits.json']['path']))
    if transforms!=json.loads(json.dumps(edits())):raise ValueError('Source transforms changed')
    for name,changes in transforms.items():
        text=Path(foundation['artifacts'][name]['path']).read_text()
        for old,new in changes:text=replace_once(text,old,new)
        if text!=Path(build['artifacts'][name]['path']).read_text():raise ValueError('Unexpected frozen source edit: '+name)
    if file_hash(ROOT/'tools/selfplay_general/journal.rs')!=build['artifacts']['journal.rs']['sha256']:raise ValueError('Journal callback source changed')
    if file_hash(BUILD)!=run['build']['sha256'] or file_hash(BUILD)!=curated['build']['sha256'] or file_hash(RUN)!=bench['campaign']['sha256']:raise ValueError('Campaign/benchmark binding mismatch')
    if run['errors'] or run['entry_actor_sides']!=512 or run['complete_diagnostic_games']!=64 or run['projected_boundaries']!=911:raise ValueError('Incomplete prospective evidence')
    if curated['errors'] or curated['complete_diagnostic_games']!=50 or curated['projected_boundaries']!=688 or curated['entry_actor_sides']!=60:raise ValueError('Incomplete curated evidence')
    if run['journal_sides']!=2334 or run['journal_events']!=28120 or curated['journal_sides']!=862 or curated['journal_events']!=8568 or curated['patched_journal_rejections']!=1188:raise ValueError('Incomplete journal evidence')
    if any(m['native_training_teams_admitted']!=0 for m in (build,run,curated,bench)) or any(m['admission_games'] or m['admission_boundaries'] for m in (run,curated)):raise ValueError('Premature admission')
    rows=read(Path(run['artifacts']['schedule.json']['path']))['games']
    if {(tuple(r['teams']),r['mode']) for r in rows}!={(t,m) for t in ((0,1),(1,0),(0,0),(1,1)) for m in ('cts','ots')}:raise ValueError('Missing pairing/mode')
    if len(bench['results'])!=3 or len({r['sequence_sha256'] for r in bench['results']})!=1 or bench['games_per_repetition']!=64 or bench['boundaries_per_repetition']!=911:raise ValueError('Benchmark repeat mismatch')
    runtime=build['reference_release']['runtime']
    for row in runtime:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('Current P2 runtime changed')
    engines=[verify_engine_manifest(path,root) for path,root in (
        (ROOT/'tmp/selfplay-p0-verification-06/engine.json',ROOT/'tmp/selfplay-p0-verification-06/engine'),
        (ROOT/'tmp/selfplay-p0-audit-04/engine.json',SHOWDOWN_DIR))]
    counts=[]
    for name in ('selfplay-tests-02.xml','adjacent-tests-01.xml'):
        cases=ET.parse(START/name).getroot().findall('.//testcase')
        if any(c.find(t) is not None for c in cases for t in ('failure','error','skipped')):raise ValueError('Test failure/skip')
        counts.append(len(cases))
    if counts!=[351,83]:raise ValueError('Unexpected test counts: '+str(counts))
    regression=ROOT/'tmp/selfplay-p3f-regression-01/permutations.json'
    if read(regression)!={'games':64,'boundaries':1906,'mismatches':0,'domain_exits':0,'prefixes':0}:raise ValueError('P3a regression mismatch')
    out.mkdir(parents=True)
    args=[sys.executable,'-u',str(ROOT/'scripts/check_selfplay_reference.py'),'--replay',str(ROOT/'tmp/selfplay-p2-reference-08')]
    p=subprocess.run(args,capture_output=True,text=True,timeout=120)
    write_json(out/'p2-replay-command.json',{'args':args,'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr})
    if p.returncode:raise RuntimeError(p.stderr)
    replay=json.loads(p.stdout)
    if replay['verified_transitions']!=240 or replay['verified_final_states']!=16:raise ValueError('P2 replay mismatch')
    rust=[]
    for label,exe,count in [('journal + frozen boundary/preview/lifecycle/roster/prepared',BUILD.parent/'native-tests.exe',18),
        ('unchanged diagnostic dispatcher',ROOT/'tmp/selfplay-p3b-dispatch-build-07/native-tests.exe',10),('unchanged P3a',ROOT/'tmp/selfplay-p3-build-12/native-tests.exe',2)]:
        p=subprocess.run([str(exe)],capture_output=True,text=True,timeout=60)
        if p.returncode or f'{count} passed' not in p.stdout:raise RuntimeError(p.stdout+p.stderr)
        rust.append({'label':label,'args':[str(exe)],'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr,'passed':count})
    write_json(out/'rust-tests.json',rust)
    preservation={'starting_files':len(before),'unaffected_files_verified':len(before)-len(changed),'modified':sorted(changed),'added':sorted(added),
        'prior_releases':prior,'engines':engines,'runtime_files_preserved':len(runtime),'prior_documents':documents,
        'scope':'Unrelated starting bytes, source teams, split seals/donors, helper/live, older backends and admission code preserved'}
    write_json(out/'preservation.json',preservation)
    write_json(out/'invocations.json',read(START/'final-invocations.json'))
    artifacts={}
    def freeze(path,target):
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
        artifacts[target.relative_to(out).as_posix()]={'path':str(target),'sha256':file_hash(target),'origin':str(path)}
    for name in ADDED|MODIFIED|{'AGENTS.md','config/regulation.py','config/selfplay/p3b.json','docs/SELF_PLAY_REPLICATION.md',
        'docs/SELF_PLAY_REPLICATION_IMPLEMENTATION_PLAN.md','docs/selfplay/P3D_NATIVE_PREVIEW.md','docs/selfplay/P3_TRAINING_ADMISSION_PLAN.md'}:
        freeze(ROOT/name,out/'source'/name)
    for directory,label in ((BUILD.parent,'build'),(RUN.parent,'campaign'),(CURATED.parent,'curated'),(BENCH.parent,'benchmark')):
        for path in directory.rglob('*'):
            if path.is_file():freeze(path,out/label/path.relative_to(directory))
    for name in ('source.json','AGENT_HANDOFF.md','CONTINUATION.md','prior-documents.json','previous-release.json','selfplay-tests-02.xml','adjacent-tests-01.xml','p3a-regression.py','final-invocations.json'):
        freeze(START/name,out/'start'/name)
    freeze(regression,out/'regression/permutations.json')
    for name in ('p2-replay-command.json','rust-tests.json','preservation.json','invocations.json'):
        path=out/name;artifacts[name]={'path':str(path),'sha256':file_hash(path)}
    completion={key:run[key]+curated[key] for key in ('complete_diagnostic_games','entry_actor_sides','preview_actor_sides','boundary_component_sides','projected_boundaries','snapshots','late_actor_rejections','journal_sides','journal_events','patched_journal_rejections','errors')}
    payload={'schema':'native-journal-release-v1','build':{'path':str(BUILD),'sha256':file_hash(BUILD)},'campaign':{'path':str(RUN),'sha256':file_hash(RUN)},
        'curated':{'path':str(CURATED),'sha256':file_hash(CURATED)},'benchmark':{'path':str(BENCH),'sha256':file_hash(BENCH)},'preservation':preservation,
        'verification':{'pytest':sum(counts),'selfplay_pytest':counts[0],'adjacent_pytest':counts[1],'skipped':0,'rust_test_executions':30,'distinct_rust_tests':22,'rust':rust,'p3a_regression':read(regression),'p2_replay':replay},
        'completion':{**completion,'native_training_teams_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured'},
        'limitations':'Ordered public events do not yet implement persistent player knowledge or full actors after entry, canonical state or the admission chance contract. No training certificate or performance replication.',
        'artifacts':artifacts}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json')
    print(json.dumps({'release':str(out/'run-manifest.json'),'manifest_sha256':digest(payload),'frozen_artifacts':len(artifacts),'unaffected_files_verified':preservation['unaffected_files_verified'],'pytest':sum(counts),'completion':completion}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.out)
