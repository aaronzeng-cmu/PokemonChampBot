"""Seal preview evidence and preservation; never issue training admission."""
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
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest,file_hash,git_inventory,write_json

START=ROOT/'tmp/selfplay-p3d-start-01'
BUILD=ROOT/'tmp/selfplay-p3d-build-02/build-manifest.json'
RUN=ROOT/'tmp/selfplay-p3d-check-02/run-manifest.json'
BENCH=ROOT/'tmp/selfplay-p3d-benchmark-01/run-manifest.json'
MODIFIED={'docs/AGENT_HANDOFF.md','docs/selfplay/CONTINUATION.md'}
ADDED={'tools/selfplay_general/preview.rs','src/doubles/selfplay/preview.py',
    'scripts/build_selfplay_preview.py','scripts/selfplay_preview_metadata.js',
    'scripts/check_selfplay_preview.py','scripts/selfplay_preview_oracle.js',
    'scripts/benchmark_selfplay_preview.py','scripts/audit_selfplay_preview.py',
    'tests/selfplay/test_native_preview.py','docs/selfplay/P3D_NATIVE_PREVIEW.md'}


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def audit(out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    before={r['path']:r['sha256'] for r in read(START/'source.json')['source_tree']['files']}
    after={r['path']:r['sha256'] for r in git_inventory(ROOT)['source_tree']['files']}
    changed={p for p in before if before[p]!=after.get(p)};added=set(after)-set(before)
    if changed!=MODIFIED or added!=ADDED:raise ValueError(f'Unexpected source changes: {sorted(changed)}, added {sorted(added)}')
    documents=read(START/'prior-documents.json')
    for row in documents:
        if file_hash(Path(row['frozen_path']))!=row['sha256'] or row['sha256']!=before[row['path']]:raise ValueError('Prior document changed')
        # Preserve each earlier checkpoint in full below the new current one.
        old=Path(row['frozen_path']).read_text(encoding='utf-8').split('\n',1)[1]
        if old not in (ROOT/row['path']).read_text(encoding='utf-8'):raise ValueError('Earlier continuation content removed')
    prior=[]
    for name in ('selfplay-p0-audit-04','selfplay-p1-build-04','selfplay-p1b-build-05','selfplay-p2-reference-04','selfplay-p2-reference-08',
                 'selfplay-p3-release-02','selfplay-p3b-release-01','selfplay-p3b-mechanics-release-01','selfplay-p3b-dispatch-release-01','selfplay-p3c-release-01'):
        path=ROOT/'tmp'/name/'run-manifest.json';m=verify_manifest(path)
        prior.append({'path':str(path),'sha256':file_hash(path),'manifest_sha256':m['manifest_sha256'],'artifacts':len(m['artifacts'])})
    old=read(START/'previous-release.json')
    if file_hash(Path(old['path']))!=old['sha256']:raise ValueError('Previous release binding changed')
    manifests={str(p):verify_manifest(p) for p in (BUILD,RUN,BENCH)}
    build,run,bench=[manifests[str(p)] for p in (BUILD,RUN,BENCH)]
    for m in (build,run):
        for name,row in m['artifacts'].items():
            if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('Current source binding changed: '+name)
    if file_hash(ROOT/'scripts/benchmark_selfplay_preview.py')!=bench['artifacts']['source']['sha256']:raise ValueError('Benchmark source changed')
    foundation=verify_manifest(Path(build['foundation']['path']))
    if file_hash(Path(build['foundation']['path']))!=build['foundation']['sha256']:raise ValueError('Foundation binding changed')
    for name in ('mechanics.rs','mechanics_dex.rs','dex.rs','dex.json','cohort.json','dispatch_dex.rs','dispatch-data.json','battle_dex.rs','battle_core.rs','battle_loop.rs'):
        if build['artifacts'][name]['sha256']!=foundation['artifacts'][name]['sha256']:raise ValueError('Frozen lifecycle copy changed: '+name)
    if Path(build['artifacts']['combined.rs']['path']).read_text()!=Path(foundation['artifacts']['combined.rs']['path']).read_text()+'\ninclude!("preview.rs");\n':raise ValueError('Foundation compilation root changed')
    if file_hash(BUILD)!=run['build']['sha256'] or file_hash(RUN)!=bench['campaign']['sha256']:raise ValueError('Run/benchmark binding mismatch')
    if run['errors'] or run['preview_actor_sides']!=144 or run['constructor_checks']!=72 or run['preview_selections']!=2944 or run['complete_diagnostic_games']!=64 or run['projected_battle_boundaries']!=911:raise ValueError('Incomplete preview evidence')
    if any(m['native_training_teams_admitted']!=0 for m in (build,run,bench)) or run['admission_games']!=0 or run['admission_boundaries']!=0:raise ValueError('Premature admission')
    schedule=read(Path(run['artifacts']['schedule.json']['path']))
    exhaustive=[r for r in schedule['previews'] if r.get('exhaustive')]
    if len(exhaustive)!=8:raise ValueError('Missing orientation/mode coverage')
    if {(tuple(r['teams']),r['mode']) for r in exhaustive}!={(t,m) for t in ((0,1),(1,0),(0,0),(1,1)) for m in ('cts','ots')}:raise ValueError('Missing pairing')
    for row in exhaustive:
        for s in range(2):
            orders=[tuple(xs[s]) for xs in row['selections']]
            if len(orders)!=360 or len(set(orders))!=360 or any(len(set(o))!=4 or any(v not in range(6) for v in o) for o in orders):raise ValueError('Incomplete legal preview orders')
    if len(bench['results'])!=3 or len({r['sequence_sha256'] for r in bench['results']})!=1 or bench['previews_per_repetition']!=72:raise ValueError('Benchmark repeat mismatch')
    runtime=foundation['reference_release']['runtime']
    for row in runtime:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('Current P2 runtime changed')
    engines=[]
    for path,root in ((ROOT/'tmp/selfplay-p0-verification-06/engine.json',ROOT/'tmp/selfplay-p0-verification-06/engine'),
                      (ROOT/'tmp/selfplay-p0-audit-04/engine.json',SHOWDOWN_DIR)):
        engines.append(verify_engine_manifest(path,root))
    counts=[]
    for name in ('selfplay-tests-01.xml','adjacent-tests-01.xml'):
        cases=ET.parse(START/name).getroot().findall('.//testcase')
        if any(c.find(t) is not None for c in cases for t in ('failure','error','skipped')):raise ValueError('Test failure/skip')
        counts.append(len(cases))
    if counts!=[299,83]:raise ValueError('Unexpected test counts')
    regression=ROOT/'tmp/selfplay-p3d-regression-01/permutations.json'
    if read(regression)!={'games':64,'boundaries':1906,'mismatches':0,'domain_exits':0,'prefixes':0}:raise ValueError('P3a regression mismatch')
    out.mkdir(parents=True)
    args=[sys.executable,'-u',str(ROOT/'scripts/check_selfplay_reference.py'),'--replay',str(ROOT/'tmp/selfplay-p2-reference-08')]
    p=subprocess.run(args,capture_output=True,text=True,timeout=120)
    write_json(out/'p2-replay-command.json',{'args':args,'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr})
    if p.returncode:raise RuntimeError(p.stderr)
    replay=json.loads(p.stdout)
    if replay['verified_transitions']!=240 or replay['verified_final_states']!=16:raise ValueError('P2 replay mismatch')
    rust=[]
    for label,exe,count in [('preview + frozen lifecycle/roster/prepared',BUILD.parent/'native-tests.exe',14),
        ('unchanged diagnostic dispatcher',ROOT/'tmp/selfplay-p3b-dispatch-build-07/native-tests.exe',10),
        ('unchanged P3a',ROOT/'tmp/selfplay-p3-build-12/native-tests.exe',2)]:
        p=subprocess.run([str(exe)],capture_output=True,text=True,timeout=60)
        if p.returncode or f'{count} passed' not in p.stdout:raise RuntimeError(p.stdout+p.stderr)
        rust.append({'label':label,'args':[str(exe)],'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr,'passed':count})
    write_json(out/'rust-tests.json',rust)
    preservation={'starting_files':len(before),'unaffected_files_verified':len(before)-len(changed),'modified':sorted(changed),'added':sorted(added),
        'prior_releases':prior,'engines':engines,'runtime_files_preserved':len(runtime),'prior_documents':documents,
        'scope':'All unrelated starting bytes, source teams, split seals/donors, helper/live, all older backends and admission code preserved'}
    write_json(out/'preservation.json',preservation)
    env={'SELFPLAY_FAST_BUILD':'tmp/selfplay-p3-build-12/build-manifest.json','SELFPLAY_GENERAL_BUILD':'tmp/selfplay-p3b-build-07/build-manifest.json',
        'SELFPLAY_MECHANICS_BUILD':'tmp/selfplay-p3b-mechanics-build-05/build-manifest.json','SELFPLAY_DISPATCH_BUILD':'tmp/selfplay-p3b-dispatch-build-07/build-manifest.json',
        'SELFPLAY_BATTLE_BUILD':'tmp/selfplay-p3c-build-12/build-manifest.json','SELFPLAY_PREVIEW_BUILD':str(BUILD.relative_to(ROOT))}
    invocation={'working_directory':str(ROOT),'python':sys.executable,
        'build':[sys.executable,'scripts/build_selfplay_preview.py','--out',str(BUILD.parent.relative_to(ROOT))],
        'campaign':[sys.executable,'scripts/check_selfplay_preview.py','--out',str(RUN.parent.relative_to(ROOT)),'--build',str(BUILD.relative_to(ROOT)),'--games','64'],
        'benchmark':[sys.executable,'scripts/benchmark_selfplay_preview.py','--run',str(RUN.relative_to(ROOT)),'--out',str(BENCH.parent.relative_to(ROOT))],
        'selfplay_tests':{'args':[sys.executable,'-u','-m','pytest','tests/selfplay','-q','-p','no:cacheprovider','--basetemp',str((START/'pytest-selfplay-01').relative_to(ROOT)),'--junitxml',str((START/'selfplay-tests-01.xml').relative_to(ROOT))],'environment':env},
        'adjacent_tests':{'args':[sys.executable,'-u','-m','pytest','tests/test_team_corpus.py','tests/test_team_scheduler.py','tests/test_simultaneous_search.py','tests/test_joint_action_scorer.py','tests/test_joint_slot_mask.py','tests/test_state_fork_collector.py','-q','-p','no:cacheprovider','--basetemp',str((START/'pytest-adjacent-01').relative_to(ROOT)),'--junitxml',str((START/'adjacent-tests-01.xml').relative_to(ROOT))],'execution':'Established offline outside-sandbox route'},
        'p3a_regression':[sys.executable,'tmp/selfplay-p3d-start-01/p3a-regression.py'],
        'audit':[sys.executable,'scripts/audit_selfplay_preview.py','--out',str(out.relative_to(ROOT))]}
    write_json(out/'invocations.json',invocation)
    artifacts={}
    def freeze(path,target):
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
        artifacts[target.relative_to(out).as_posix()]={'path':str(target),'sha256':file_hash(target),'origin':str(path)}
    for name in ADDED|MODIFIED|{'AGENTS.md','config/regulation.py','config/selfplay/p3b.json','docs/SELF_PLAY_REPLICATION.md',
        'docs/SELF_PLAY_REPLICATION_IMPLEMENTATION_PLAN.md','docs/selfplay/P3B_REVIEW.md','docs/selfplay/P3C_NATIVE_LIFECYCLE.md','docs/selfplay/P3_TRAINING_ADMISSION_PLAN.md'}:
        freeze(ROOT/name,out/'source'/name)
    for directory,label in ((BUILD.parent,'build'),(RUN.parent,'campaign'),(BENCH.parent,'benchmark'),(START,'start')):
        for path in directory.rglob('*'):
            if path.is_file() and not any(part.startswith('pytest-') for part in path.relative_to(directory).parts):freeze(path,out/label/path.relative_to(directory))
    freeze(regression,out/'regression/permutations.json')
    for name in ('p2-replay-command.json','rust-tests.json','preservation.json','invocations.json'):
        path=out/name;artifacts[name]={'path':str(path),'sha256':file_hash(path)}
    payload={'schema':'native-preview-release-v1','build':{'path':str(BUILD),'sha256':file_hash(BUILD)},
        'campaign':{'path':str(RUN),'sha256':file_hash(RUN)},'benchmark':{'path':str(BENCH),'sha256':file_hash(BENCH)},'preservation':preservation,
        'verification':{'pytest':sum(counts),'selfplay_pytest':counts[0],'adjacent_pytest':counts[1],'skipped':0,'rust_test_executions':26,'distinct_rust_tests':18,'rust':rust,'p3a_regression':read(regression),'p2_replay':replay},
        'completion':{k:run[k] for k in ('preview_actor_sides','preview_selections','constructor_checks','projected_battle_boundaries','complete_diagnostic_games','errors','native_training_teams_admitted','admission_games','admission_boundaries','strength')},
        'limitations':'Complete native preview actors only. Battle public journal/actor and complete canonical/chance contract remain incomplete; no training certificate or performance replication.',
        'artifacts':artifacts}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json')
    print(json.dumps({'release':str(out/'run-manifest.json'),'manifest_sha256':digest(payload),'frozen_artifacts':len(artifacts),'unaffected_files_verified':preservation['unaffected_files_verified'],'pytest':sum(counts)}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path);a=p.parse_args();audit(a.out)
