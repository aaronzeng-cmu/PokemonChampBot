"""Preserve historical seals and close the bounded P3v diagnostic package."""
from __future__ import annotations
import argparse,json,shutil,subprocess,sys,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.settings import SHOWDOWN_DIR
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import write_json,file_hash,digest,git_inventory

START=ROOT/'tmp/selfplay-p3v-start-01'
BUILD=ROOT/'tmp/selfplay-p3u-build-final-02/build-manifest.json'
MODIFIED={'docs/AGENT_HANDOFF.md','docs/selfplay/CONTINUATION.md'}
ADDED={'config/selfplay/chance_reachability.json','config/selfplay/mechanics_statistics.json',
 'src/doubles/selfplay/chance_reachability.py','src/doubles/selfplay/mechanics_statistics.py',
 'scripts/check_selfplay_chance_reachability.py','scripts/check_selfplay_mechanics_statistics.py',
 'scripts/check_selfplay_stochastic_mechanics.py','scripts/selfplay_stochastic_oracle.js','scripts/selfplay_stochastic_state.js',
 'scripts/check_selfplay_stochastic_reference.js','scripts/audit_selfplay_stochastic.py',
 'tests/selfplay/test_mechanics_statistics.py','docs/selfplay/P3V_MECHANIC_CHANCE_GATES.md'}
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def bound(p):return {'path':str(p.resolve()),'sha256':file_hash(p)}
def source_check(m):
    for name,r in m['artifacts'].items():
        if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=r['sha256']:raise ValueError('Current evidence source drift: '+name)
def tests(path):
    cases=ET.parse(path).getroot().findall('.//testcase')
    if any(c.find(k) is not None for c in cases for k in ('error','failure','skipped')):raise ValueError('Unclean tests: '+str(path))
    return len(cases)

def audit(out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    before={r['path']:r['sha256'] for r in read(START/'source.json')['source_tree']['files']}
    after={r['path']:r['sha256'] for r in git_inventory(ROOT)['source_tree']['files']}
    if {p for p in before if before[p]!=after.get(p)}!=MODIFIED or set(after)-set(before)!=ADDED:raise ValueError('Unexpected root source changes')
    for r in read(START/'prior-documents.json'):
        if not (ROOT/r['path']).read_bytes().endswith(Path(r['frozen_path']).read_bytes()):raise ValueError('Old handoff bytes lost')
    old_path=ROOT/'tmp/selfplay-p3u-release-01/run-manifest.json';old=verify_manifest(old_path);b=verify_manifest(BUILD)
    for r in read(START/'prior-manifests.json'):
        if file_hash(Path(r['path']))!=r['sha256']:raise ValueError('Earlier manifest rewritten')
        verify_manifest(Path(r['path']))
    historical=[]
    for r in old['preservation']['prior_releases']+old['preservation']['prior_campaigns']:
        p=Path(r['path']);m=verify_manifest(p)
        if file_hash(p)!=r['sha256']:raise ValueError('Historical evidence changed')
        historical.append({**bound(p),'manifest_sha256':m['manifest_sha256']})
    for row in b['reference_release']['runtime']:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('P2 runtime changed')
    engines=[verify_engine_manifest(p,r) for p,r in [(ROOT/'tmp/selfplay-p0-verification-06/engine.json',Path(b['engine_root'])),(ROOT/'tmp/selfplay-p0-audit-04/engine.json',SHOWDOWN_DIR)]]
    paths=[ROOT/f'tmp/selfplay-p3v-{policy}-final-02/run-manifest.json' for policy in ('uniform','ice','protect','focus')]
    runs=[verify_manifest(p) for p in paths]
    for m in runs:
        source_check(m)
        if m['build']['sha256']!=file_hash(BUILD) or m['errors'] or m['complete_diagnostic_games']!=256 or m['native_training_teams_admitted'] or m['admission_games'] or m['admission_boundaries']:raise ValueError('Unclean mechanic campaign')
        n=m['projected_boundaries']
        if any(m[k]!=n for k in ('gen5_boundaries','gen5_restored_boundaries','future_boundaries','ordered_chance_boundaries','raw_snapshot_states','snapshots')) or m['full_actor_sides']!=2*n or m['snapshot_actor_sides']!=2*n:raise ValueError('Inherited comparison omitted')
    stats_path=ROOT/'tmp/selfplay-p3v-statistics-01/run-manifest.json';stats=verify_manifest(stats_path);source_check(stats)
    if stats['games']!=1024 or stats['complete_games']!=1024 or stats['test_count']!=40 or stats['distribution_rejections'] or stats['native_training_teams_admitted'] or stats['complete_supported_domain_contract']:raise ValueError('Statistics incomplete or rejected')
    if stats['boundaries']!=sum(m['projected_boundaries'] for m in runs) or stats['unique_actual_events']!=sum(m['unique_post_entry_words'] for m in runs):raise ValueError('Statistical denominator binding changed')
    freeze=read(START/'design-freeze.json')
    if freeze['design_sha256']!=file_hash(ROOT/'config/selfplay/mechanics_statistics.json') or freeze['schedule_sha256']!=file_hash(START/'schedule.json'):raise ValueError('Prospective design changed')
    argument_path=ROOT/'tmp/selfplay-p3v-argument-02/run-manifest.json';argument=verify_manifest(argument_path);source_check(argument)
    if argument['reader_locations']!=103 or argument['selected_rng_callers']!=5 or argument['valid_schedule_rows']!=1024 or argument['historical_build_unresolved_keys']!=2 or argument['historical_overlay_rewritten']:raise ValueError('Argument premise changed')
    counts=[tests(START/'selfplay-tests-final.xml'),tests(START/'adjacent-tests-01.xml')]
    if counts!=[1133,83] or tests(START/'targeted-tests-03.xml')!=35:raise ValueError('Expected final regressions missing')
    rust=[]
    for label,count in [('rust_gen5',83),('rust_dispatch',10),('rust_fast',2)]:
        command=read(START/f'{label}-command.json')
        if command['exit_code'] or f'{count} passed' not in command['stdout']:raise ValueError('Rust regression failed')
        rust.append({'executions':count,'command':bound(START/f'{label}-command.json')})
    cross=[read(START/f'uninstrumented-{policy}-final.json') for policy in ('uniform','ice','protect','focus')]
    if any(r['errors'] or r['games']!=8 for r in cross):raise ValueError('Uninstrumented comparison failed')
    bench_path=ROOT/'tmp/selfplay-p3v-benchmark-01/run-manifest.json';bench=verify_manifest(bench_path)
    if bench['campaign']['sha256']!=file_hash(paths[0]) or bench['games_per_repetition']!=64 or len(bench['results'])!=3 or len({r['sequence_sha256'] for r in bench['results']})!=1:raise ValueError('Benchmark missing or inconsistent')
    out.mkdir(parents=True)
    args=[sys.executable,'-u','scripts/check_selfplay_reference.py','--replay','tmp/selfplay-p2-reference-08'];r=subprocess.run(args,capture_output=True,text=True,timeout=120)
    write_json(out/'p2-replay-command.json',{'args':args,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
    if r.returncode:raise RuntimeError(r.stderr)
    replay=json.loads(r.stdout)
    if (replay['verified_transitions'],replay['verified_final_states'])!=(240,16):raise ValueError('P2 replay incomplete')
    preservation={'starting_files':len(before),'unaffected_files_verified':len(before)-2,'modified':sorted(MODIFIED),'added':sorted(ADDED),'prior_release':bound(old_path),'historical_manifests_verified':historical,'engines':engines,'p2_runtime_files_preserved':len(b['reference_release']['runtime']),'restored_helpers':read(START/'interrupted-attempt-01/record.json')['restored']}
    write_json(out/'preservation.json',preservation)
    for name in sorted(MODIFIED|ADDED):
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    external=[old_path,BUILD,argument_path,stats_path,bench_path,*paths]
    external += [p for p in START.rglob('*') if p.is_file() and not any(part.startswith('pytest-') for part in p.relative_to(START).parts)]
    external += sorted((ROOT/'tmp').glob('p3v-*.py'))
    for listing in START.glob('*-files.json'):
        for row in read(listing):
            if file_hash(Path(row['path']))!=row['sha256']:raise ValueError('Development attempt changed')
            external.append(Path(row['path']))
    payload={'schema':'selfplay-mechanic-chance-release-v1','games':1024,'boundaries':stats['boundaries'],'unique_actual_events':stats['unique_actual_events'],'statistical_tests':40,'coverage_missing':stats['coverage_missing'],'opportunity_gate_pass':stats['opportunity_gate_pass'],'python_tests':sum(counts),'selfplay_tests':counts[0],'adjacent_tests':counts[1],'rust_test_executions':95,'distinct_rust_tests':87,'uninstrumented_games':32,'uninstrumented_boundaries':sum(r['boundaries'] for r in cross),'preservation':preservation,'p2_replay':replay,'historical_build_unresolved_keys':2,'argument_status':'review required; no historical overlay changed','complete_supported_domain_contract':False,'native_training_teams_admitted':0,'native_training_families_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured','remaining':['Review the complete Gen5 driver/future-state argument and enforce it in the final admission facade','Close actual applied-effect stochastic gates with prospective power/precision requirements and any missing conditional coverage','Freeze complete contract; run exact-team/opponent-pool admission >=1000 full games and >=100000 boundaries','Then measure collection throughput and expand admitted diversity'],
      'artifacts':{**{p.relative_to(out).as_posix():bound(p) for p in out.rglob('*') if p.is_file()},**{'evidence/'+str(i):bound(p) for i,p in enumerate(external)}}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k not in ('artifacts','preservation','p2_replay')}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.out)
