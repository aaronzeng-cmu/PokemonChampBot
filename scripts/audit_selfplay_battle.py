"""Seal native lifecycle evidence without issuing a training capability certificate."""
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

START=ROOT/'tmp/selfplay-p3c-start-01'
BUILD=ROOT/'tmp/selfplay-p3c-build-12/build-manifest.json'
RUN=ROOT/'tmp/selfplay-p3c-check-13/run-manifest.json'
CURATED=ROOT/'tmp/selfplay-p3c-curated-13/run-manifest.json'
BENCH=ROOT/'tmp/selfplay-p3c-benchmark-01/run-manifest.json'
MODIFIED={'docs/AGENT_HANDOFF.md','docs/selfplay/CONTINUATION.md'}
ADDED={'tools/selfplay_general/battle_core.rs','tools/selfplay_general/battle_loop.rs','src/doubles/selfplay/battle.py',
       'scripts/build_selfplay_battle.py','scripts/check_selfplay_battle.py','scripts/selfplay_battle_oracle.js',
       'scripts/selfplay_battle_metadata.js','scripts/benchmark_selfplay_battle.py','scripts/audit_selfplay_battle.py',
       'tests/selfplay/test_native_battle.py','docs/selfplay/P3C_NATIVE_LIFECYCLE.md'}


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def audit(out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'): raise ValueError('Fresh workspace tmp output required')
    before={r['path']:r['sha256'] for r in read(START/'source.json')['source_tree']['files']}
    after={r['path']:r['sha256'] for r in git_inventory(ROOT)['source_tree']['files']}
    changed={p for p in before if before[p]!=after.get(p)};added=set(after)-set(before)
    if changed!=MODIFIED or added!=ADDED: raise ValueError(f'Unexpected changes: {sorted(changed)}, added {sorted(added)}')
    documents=read(START/'prior-documents.json')
    for row in documents:
        if file_hash(Path(row['frozen_path']))!=row['sha256'] or row['sha256']!=before[row['path']]: raise ValueError('Prior document copy changed')
    previous=[]
    for name in ('selfplay-p0-audit-04','selfplay-p1-build-04','selfplay-p1b-build-05','selfplay-p2-reference-04',
                 'selfplay-p2-reference-08','selfplay-p3-release-02','selfplay-p3b-release-01','selfplay-p3b-mechanics-release-01','selfplay-p3b-dispatch-release-01'):
        path=ROOT/'tmp'/name/'run-manifest.json';m=verify_manifest(path)
        previous.append({'path':str(path),'sha256':file_hash(path),'manifest_sha256':m['manifest_sha256'],'artifacts':len(m['artifacts'])})
    old=read(START/'previous-release.json')
    if file_hash(Path(old['path']))!=old['sha256']: raise ValueError('Previous release changed')
    manifests={str(path):verify_manifest(path) for path in (BUILD,RUN,CURATED,BENCH)}
    build=manifests[str(BUILD)];runs=[manifests[str(p)] for p in (RUN,CURATED)];bench=manifests[str(BENCH)]
    for path,m in manifests.items():
        for name,row in m['artifacts'].items():
            if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']: raise ValueError('Current source binding changed: '+name)
    if file_hash(ROOT/'scripts/benchmark_selfplay_battle.py')!=bench['artifacts']['source']['sha256']: raise ValueError('Benchmark source changed')
    for run,expected in zip(runs,[(256,3575),(50,688)]):
        if run['build']['sha256']!=file_hash(BUILD) or (run['games_scheduled'],run['checked_boundaries'])!=expected: raise ValueError('Campaign binding/count changed')
        if run['mismatches'] or run['domain_exits'] or run['native_compared_complete_games']!=run['games_scheduled'] or run['reference_complete_games']!=run['games_scheduled']: raise ValueError('Incomplete/failed campaign')
        if run['native_training_teams_admitted']!=0 or run['full_actor_and_canonical_gate']!='incomplete': raise ValueError('Admission boundary changed')
    if bench['campaign']['sha256']!=file_hash(RUN) or len(bench['results'])!=3 or any(r['sequence_sha256']!=runs[0]['native_sequence_sha256'] for r in bench['results']): raise ValueError('Benchmark sequence changed')
    runtime=build['reference_release']['runtime']
    for row in runtime:
        if file_hash(ROOT/row['path'])!=row['sha256']: raise ValueError('Reference runtime changed')
    engines=[verify_engine_manifest(ROOT/'tmp/selfplay-p0-verification-06/engine.json',ROOT/'tmp/selfplay-p0-verification-06/engine'),
             verify_engine_manifest(ROOT/'tmp/selfplay-p0-audit-04/engine.json',SHOWDOWN_DIR)]
    counts=[]
    for name in ('selfplay-tests-02.xml','adjacent-tests-01.xml'):
        cases=ET.parse(START/name).getroot().findall('.//testcase')
        if any(c.find(t) is not None for c in cases for t in ('failure','error','skipped')): raise ValueError('Tests did not pass')
        counts.append(len(cases))
    if counts!=[265,83]: raise ValueError('Unexpected test counts: '+str(counts))
    regression=ROOT/'tmp/selfplay-p3c-regression-01/permutations.json'
    if read(regression)!={'games':64,'boundaries':1906,'mismatches':0,'domain_exits':0,'prefixes':0}: raise ValueError('P3a regression differs')
    out.mkdir(parents=True)
    args=[sys.executable,'-u',str(ROOT/'scripts/check_selfplay_reference.py'),'--replay',str(ROOT/'tmp/selfplay-p2-reference-08')]
    p=subprocess.run(args,capture_output=True,text=True,timeout=120)
    write_json(out/'p2-replay-command.json',{'args':args,'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr})
    if p.returncode: raise RuntimeError(p.stderr)
    replay=json.loads(p.stdout)
    if replay['verified_transitions']!=240 or replay['verified_final_states']!=16: raise ValueError('P2 replay differs')
    rust=[]
    for label,exe,count in [('lifecycle plus frozen roster/prepared',BUILD.parent/'native-tests.exe',11),
                            ('unchanged diagnostic dispatcher',ROOT/'tmp/selfplay-p3b-dispatch-build-07/native-tests.exe',10),
                            ('unchanged P3a',ROOT/'tmp/selfplay-p3-build-12/native-tests.exe',2)]:
        p=subprocess.run([str(exe)],capture_output=True,text=True,timeout=60)
        if p.returncode or f'{count} passed' not in p.stdout: raise RuntimeError(p.stdout+p.stderr)
        rust.append({'label':label,'args':[str(exe)],'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr,'passed':count})
    write_json(out/'rust-tests.json',rust)
    preservation={'starting_files':len(before),'unaffected_files_verified':len(before)-len(changed),'modified':sorted(changed),'added':sorted(added),
                  'prior_releases':previous,'engines':engines,'runtime_files_preserved':len(runtime),'prior_documents':documents,
                  'scope':'Every unrelated starting nonignored source byte preserved; source teams, split seals/donors, helper/live, P2/P3a and admission code unchanged'}
    write_json(out/'preservation.json',preservation)
    invocations={'working_directory':str(ROOT),'python':sys.executable,
        'build':[sys.executable,'scripts/build_selfplay_battle.py','--out',str(BUILD.parent.relative_to(ROOT))],
        'campaigns':[[sys.executable,'scripts/check_selfplay_battle.py','--out',str(path.parent.relative_to(ROOT)),'--build',str(BUILD.relative_to(ROOT)),'--games',str(count)]+(['--curated'] if count==50 else []) for path,count in ((RUN,256),(CURATED,50))],
        'benchmark':[sys.executable,'scripts/benchmark_selfplay_battle.py','--run',str(RUN.relative_to(ROOT)),'--out',str(BENCH.parent.relative_to(ROOT))],
        'selfplay_tests':{'args':[sys.executable,'-u','-m','pytest','tests/selfplay','-q','-p','no:cacheprovider','--basetemp',str((START/'pytest-selfplay-02').relative_to(ROOT)),'--junitxml',str((START/'selfplay-tests-02.xml').relative_to(ROOT))],
                         'environment':{'SELFPLAY_FAST_BUILD':'tmp/selfplay-p3-build-12/build-manifest.json','SELFPLAY_GENERAL_BUILD':'tmp/selfplay-p3b-build-07/build-manifest.json','SELFPLAY_MECHANICS_BUILD':'tmp/selfplay-p3b-mechanics-build-05/build-manifest.json','SELFPLAY_DISPATCH_BUILD':'tmp/selfplay-p3b-dispatch-build-07/build-manifest.json','SELFPLAY_BATTLE_BUILD':str(BUILD.relative_to(ROOT))}},
        'adjacent_tests':{'args':[sys.executable,'-u','-m','pytest','tests/test_team_corpus.py','tests/test_team_scheduler.py','tests/test_simultaneous_search.py','tests/test_joint_action_scorer.py','tests/test_joint_slot_mask.py','tests/test_state_fork_collector.py','-q','-p','no:cacheprovider','--basetemp',str((START/'pytest-adjacent-01').relative_to(ROOT)),'--junitxml',str((START/'adjacent-tests-01.xml').relative_to(ROOT))],'execution':'Established offline outside-sandbox route'},
        'p3a_regression':[sys.executable,'tmp/selfplay-p3c-start-01/p3a-regression.py'],
        'audit':[sys.executable,'scripts/audit_selfplay_battle.py','--out',str(out.relative_to(ROOT))]}
    write_json(out/'invocations.json',invocations)
    artifacts={}
    def freeze(path,target):
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
        artifacts[target.relative_to(out).as_posix()]={'path':str(target),'sha256':file_hash(target),'origin':str(path)}
    for name in ADDED|MODIFIED|{'AGENTS.md','config/regulation.py','config/selfplay/p3b.json','docs/SELF_PLAY_REPLICATION.md',
                              'docs/SELF_PLAY_REPLICATION_IMPLEMENTATION_PLAN.md','docs/selfplay/P3B_REVIEW.md','docs/selfplay/P3_TRAINING_ADMISSION_PLAN.md'}:
        freeze(ROOT/name,out/'source'/name)
    for directory,label in ((BUILD.parent,'build'),(RUN.parent,'games'),(CURATED.parent,'curated'),(BENCH.parent,'benchmark'),(START,'start')):
        for p in directory.rglob('*'):
            if p.is_file() and not any(part.startswith('pytest-') for part in p.relative_to(directory).parts): freeze(p,out/label/p.relative_to(directory))
    freeze(regression,out/'regression/permutations.json')
    freeze(ROOT/'tmp/selfplay-p3-start-01/hardware-detail.json',out/'historical-host/hardware-detail.json')
    # Preserve failures without treating their unsealed/invalid envelopes as certificates.
    for label in ('01','02','04','07','12'):
        directory=ROOT/f'tmp/selfplay-p3c-check-{label}'
        for name in ('schedule.json','mismatches.json','domain-exits.json','run-manifest.json','oracle-command.json'):
            if (directory/name).exists(): freeze(directory/name,out/'development'/label/name)
    for name in ('p2-replay-command.json','rust-tests.json','preservation.json','invocations.json'):
        p=out/name;artifacts[name]={'path':str(p),'sha256':file_hash(p)}
    payload={'schema':'native-lifecycle-release-v1','build':{'path':str(BUILD),'sha256':file_hash(BUILD)},
        'campaigns':[{'path':str(p),'sha256':file_hash(p)} for p in (RUN,CURATED)],'benchmark':{'path':str(BENCH),'sha256':file_hash(BENCH)},
        'preservation':preservation,'verification':{'pytest':sum(counts),'selfplay_pytest':counts[0],'adjacent_pytest':counts[1],'skipped':0,
            'rust_test_executions':sum(r['passed'] for r in rust),'distinct_rust_tests':15,'rust':rust,'p3a_regression':read(regression),'p2_replay':replay},
        'completion':{'post_preview_diagnostic_games':306,'checked_boundaries':4263,'native_training_teams_admitted':0,
            'full_actor_and_canonical_gate':'incomplete','admission_games':0,'admission_boundaries':0,'strength':'unmeasured'},
        'limitations':'Trusted native lifecycle only. Public actor/journal, preview, complete canonical and stochastic admission gates remain incomplete; project chance coupling is not author-disclosed RNG.',
        'artifacts':artifacts}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)})
    verify_manifest(out/'run-manifest.json')
    print(json.dumps({'release':str(out/'run-manifest.json'),'manifest_sha256':digest(payload),'frozen_artifacts':len(artifacts),'unaffected_files_verified':preservation['unaffected_files_verified'],'pytest_passed':sum(counts),'rust_test_executions':sum(r['passed'] for r in rust)}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.out)
