"""Seal continuous Gen5 diagnostics, preserved legacy evidence and zero admission."""
from __future__ import annotations
import argparse,json,shutil,subprocess,sys,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.settings import SHOWDOWN_DIR
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from scripts.build_selfplay_gen5 import FOUNDATION,transforms,retained_contract,validate_contract
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.retention import audit_contract
from src.doubles.selfplay.provenance import digest,file_hash,git_inventory,write_json
START=ROOT/'tmp/selfplay-p3u-start-01';BUILD=ROOT/'tmp/selfplay-p3u-build-final-02/build-manifest.json'
LABELS=('original','curated','priorfresh','reviewfresh','fresh-a','fresh-b','fresh')
ADDED={'config/selfplay/gen5_contract.json','tools/selfplay_general/gen5.rs','src/doubles/selfplay/gen5.py','scripts/build_selfplay_gen5.py','scripts/selfplay_gen5_state.js','scripts/selfplay_gen5_oracle.js','scripts/check_selfplay_gen5.py','scripts/benchmark_selfplay_gen5.py','scripts/check_selfplay_gen5_witnesses.py','scripts/selfplay_gen5_horizon.js','scripts/check_selfplay_gen5_horizon.py','tests/selfplay/test_gen5_stream.py','scripts/audit_selfplay_gen5.py','docs/selfplay/P3U_CONTINUOUS_GEN5.md'}
MODIFIED={'docs/AGENT_HANDOFF.md','docs/selfplay/CONTINUATION.md'}
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def bound(p):return {'path':str(p),'sha256':file_hash(p)}
def sources(m):
    for name,row in m['artifacts'].items():
        if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('Current source changed: '+name)

def audit(out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh tmp output required')
    before={r['path']:r['sha256'] for r in read(START/'source.json')['source_tree']['files']};after={r['path']:r['sha256'] for r in git_inventory(ROOT)['source_tree']['files']}
    if {p for p in before if before[p]!=after.get(p)}!=MODIFIED or set(after)-set(before)!=ADDED:raise ValueError('Unexpected workspace changes')
    for row in read(START/'prior-documents.json'):
        frozen=Path(row['frozen_path'])
        if file_hash(frozen)!=row['sha256'] or not (ROOT/row['path']).read_bytes().endswith(frozen.read_bytes()):raise ValueError('Old continuation modified')
    previous_path=ROOT/'tmp/selfplay-p3t-release-02/run-manifest.json';previous=verify_manifest(previous_path)
    prior=previous['preservation']['prior_releases']+[bound(previous_path)]
    for row in prior:
        m=verify_manifest(Path(row['path']))
        if file_hash(Path(row['path']))!=row['sha256']:raise ValueError('Prior seal changed')
    if len(prior)!=27:raise ValueError('Prior releases missing')
    doc_first=ROOT/'tmp/selfplay-p3t-release-01/run-manifest.json';verify_manifest(doc_first)
    old_runs=previous['preservation']['prior_campaigns']+[bound(ROOT/f'tmp/selfplay-p3t-{k}-final-03/run-manifest.json') for k in LABELS]
    for row in old_runs:
        m=verify_manifest(Path(row['path']))
        if file_hash(Path(row['path']))!=row['sha256'] or m['errors'] or m['native_training_teams_admitted']:raise ValueError('Prior campaign changed')
    if len(old_runs)!=49:raise ValueError('Prior main campaigns missing')
    b=verify_manifest(BUILD);base=verify_manifest(FOUNDATION);sources(b);sources(base);c=read(ROOT/'config/selfplay/gen5_contract.json');validate_contract(c)
    if b['gen5_foundation']['sha256']!=file_hash(FOUNDATION) or b['remaining_unresolved_reference_keys']!=2 or b['native_training_teams_admitted'] or b['complete_supported_domain_contract']:raise ValueError('Unadmitted foundation changed')
    native=lambda m:{n for n in m['artifacts'] if '/' not in n and n.endswith('.rs')}
    if native(b)!=native(base)|{'gen5.rs'}:raise ValueError('Native include set drift')
    for name,row in base['artifacts'].items():
        if '/' not in name and name.endswith('.json') and not name.endswith('-command.json') and b['artifacts'][name]['sha256']!=row['sha256']:raise ValueError('Parent metadata changed: '+name)
        if '/' in name or not name.endswith('.rs'):continue
        expected=Path(row['path']).read_text(encoding='utf-8-sig')
        for a,z in transforms().get(name,[]):expected=replace_once(expected,a,z)
        if name=='combined.rs':expected+='\ninclude!("gen5.rs");\n'
        if expected!=Path(b['artifacts'][name]['path']).read_text(encoding='utf-8-sig'):raise ValueError('Unrecorded native edit: '+name)
    if (ROOT/'tools/selfplay_general/gen5.rs').read_bytes()!=Path(b['artifacts']['gen5.rs']['path']).read_bytes():raise ValueError('Native module drift')
    retained=retained_contract(base);inv=audit_contract(b,retained)
    if retained!=read(Path(b['artifacts']['gen5-retention-contract.json']['path'])) or (inv['types'],inv['fields'])!=(18,140) or inv!=read(Path(b['artifacts']['gen5-retention-inventory.json']['path'])):raise ValueError('Retention classification incomplete')
    for key,old,new in [('oracle','scripts/selfplay_chance_oracle.js','scripts/selfplay_gen5_oracle.js'),('checker','scripts/check_selfplay_chance.py','scripts/check_selfplay_gen5.py'),('benchmark','scripts/benchmark_selfplay_chance.py','scripts/benchmark_selfplay_gen5.py')]:
        expected=(ROOT/old).read_text(encoding='utf-8')
        for a,z in read(START/'diagnostic-fork-edits.json')[key]:
            if key=='benchmark' and a.startswith('                chance='):a='\n'+a;z='\n'+z
            expected=replace_once(expected,a,z)
        if expected!=(ROOT/new).read_text(encoding='utf-8'):raise ValueError('Primary diagnostic fork drift: '+key)
    for key,old,new in [('witnesses','scripts/check_selfplay_chance_witnesses.py','scripts/check_selfplay_gen5_witnesses.py'),('horizon_oracle','scripts/selfplay_logging_horizon.js','scripts/selfplay_gen5_horizon.js'),('horizon_checker','scripts/check_selfplay_logging_horizon.py','scripts/check_selfplay_gen5_horizon.py')]:
        expected=(ROOT/old).read_text(encoding='utf-8')
        for a,z in read(START/'extra-fork-edits.json')[key]:
            if a not in expected:raise ValueError('Extra diagnostic anchor drift')
            expected=expected.replace(a,z,1) if key=='horizon_oracle' and a=='transportAudit.reset();\\n  e.step(' else expected.replace(a,z)
        if expected!=(ROOT/new).read_text(encoding='utf-8'):raise ValueError('Extra fork drift: '+key)
    paths={k:ROOT/f'tmp/selfplay-p3u-legacy-{k}-final-01/run-manifest.json' for k in LABELS};paths['gen5']=ROOT/'tmp/selfplay-p3u-gen5-final-01/run-manifest.json'
    runs={k:verify_manifest(p) for k,p in paths.items()}
    for k,m in runs.items():
        sources(m)
        if m['errors'] or m['build']['sha256']!=file_hash(BUILD) or any(m[f] for f in ('native_training_teams_admitted','admission_games','admission_boundaries','legal_prefixes','chance_witness_rejections','dependency_witness_rejections','logging_witness_rejections','timestamp_witness_mutations')):raise ValueError('Unclean main campaign')
        for field in ('future_boundaries','ordered_chance_boundaries','raw_snapshot_states','snapshots'):
            if m[field]!=m['projected_boundaries']:raise ValueError('Missing inherited boundary check')
        if m['full_actor_sides']!=m['full_dto_sides'] or m['full_actor_sides']!=m['snapshot_actor_sides']:raise ValueError('Actor checks missing')
        if any(m['chance_'+s]!=m['dependencies_'+s] or m['chance_'+s]!=m['queue_'+s] or m['chance_'+s]!=m['logging_'+s] for s in ('previews','entries','boundaries')):raise ValueError('Incomplete independent comparison')
        if k!='gen5':
            old=verify_manifest(ROOT/f'tmp/selfplay-p3t-{k}-final-03/run-manifest.json')
            if m['native_sequence_sha256']!=old['native_sequence_sha256'] or m['projected_boundaries']!=old['projected_boundaries'] or any(m[f] for f in ('gen5_previews','gen5_entries','gen5_boundaries','gen5_restored_boundaries')) or not m['legacy_stream_checks']:raise ValueError('Legacy behavior changed')
            if read(Path(m['artifacts']['schedule.json']['path']))['games']!=read(Path(old['artifacts']['schedule.json']['path']))['games'] or 'reference-reuse.json' not in m['artifacts']:raise ValueError('Legacy source binding changed')
        else:
            if m['complete_diagnostic_games']!=256 or (m['gen5_previews'],m['gen5_entries'],m['gen5_boundaries'],m['gen5_restored_boundaries'])!=(256,256,m['projected_boundaries'],m['projected_boundaries']) or 'reference-reuse.json' in m['artifacts']:raise ValueError('Continuous campaign incomplete')
            if read(Path(m['artifacts']['schedule.json']['path']))['games']!=read(START/'fresh-schedule.json')['games']:raise ValueError('Continuous schedule changed')
    if file_hash(START/'fresh-schedule.json')!='3dce0b9600d3fdbac289e592424fa2f9e9dffc12f57026eb24a8f1b4c564a87a':raise ValueError('Prospective schedule changed')
    if runs['curated']['chance_rejections']!=1188 or runs['curated']['late_actor_rejections']!=2296 or runs['curated']['patched_journal_rejections']!=1188:raise ValueError('Patched scope changed')
    wp=ROOT/'tmp/selfplay-p3u-witnesses-final-02/run-manifest.json';w=verify_manifest(wp);sources(w)
    if w['errors'] or w['build']['sha256']!=file_hash(BUILD) or (w['complete_diagnostic_games'],w['legal_prefixes'])!=(234,182) or len(w['profiles'])!=12:raise ValueError('Witness coverage incomplete')
    for r in w['profiles']:
        if not r['reference_equal'] or not r['native_equal'] or (r['profile']=='domain-timestamp' and (r['mutations'] or not r['timestamp_mutations'])) or (r['profile']!='domain-timestamp' and not r['mutations']):raise ValueError('Vacuous witness')
    for name in ('basis','mutants'):
        m=verify_manifest(wp.parent/name/'run-manifest.json');sources(m)
        if m['errors'] or not m['gen5_boundaries'] or not m['legacy_stream_checks'] or m['gen5_boundaries']!=m['gen5_restored_boundaries']:raise ValueError('Missing paired-mode continuation')
    hp=ROOT/'tmp/selfplay-p3u-horizon-final-01/run-manifest.json';h=verify_manifest(hp);sources(h)
    if h['errors'] or h['build']['sha256']!=file_hash(BUILD) or (h['complete_diagnostic_games'],h['projected_boundaries'],h['actor_perspectives'],h['snapshots'])!=(2,2000,8008,2000):raise ValueError('Full continuous horizon incomplete')
    counts=[]
    for name in ('selfplay-tests-final-03.xml','adjacent-tests-01.xml'):
        cases=ET.parse(START/name).getroot().findall('.//testcase')
        if any(c.find(t) is not None for c in cases for t in ('error','failure','skipped')):raise ValueError('Test failure/skip')
        counts.append(len(cases))
    if counts!=[1098,83]:raise ValueError('Unexpected Python test count '+str(counts))
    bp=ROOT/'tmp/selfplay-p3u-benchmark-01/run-manifest.json';bench=verify_manifest(bp)
    if bench['campaign']['sha256']!=file_hash(paths['gen5']) or bench['games_per_repetition']!=64 or len(bench['results'])!=3 or len({r['sequence_sha256'] for r in bench['results']})!=1 or bench['artifacts']['source']['sha256']!=file_hash(ROOT/'scripts/benchmark_selfplay_gen5.py'):raise ValueError('Benchmark incomplete')
    for row in b['reference_release']['runtime']:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('P2 runtime changed')
    engines=[verify_engine_manifest(p,r) for p,r in ((ROOT/'tmp/selfplay-p0-verification-06/engine.json',Path(b['engine_root'])),(ROOT/'tmp/selfplay-p0-audit-04/engine.json',SHOWDOWN_DIR))]
    out.mkdir(parents=True)
    args=[sys.executable,'-u','scripts/check_selfplay_reference.py','--replay','tmp/selfplay-p2-reference-08'];r=subprocess.run(args,capture_output=True,text=True,timeout=120);write_json(out/'p2-replay-command.json',{'args':args,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
    if r.returncode:raise RuntimeError(r.stderr)
    replay=json.loads(r.stdout)
    if (replay['verified_transitions'],replay['verified_final_states'])!=(240,16):raise ValueError('Replay changed')
    rust=[]
    for exe,count in [(BUILD.parent/'native-tests.exe',83),(ROOT/'tmp/selfplay-p3b-dispatch-build-07/native-tests.exe',10),(ROOT/'tmp/selfplay-p3-build-12/native-tests.exe',2)]:
        r=subprocess.run([str(exe)],capture_output=True,text=True,timeout=60)
        if r.returncode or f'{count} passed' not in r.stdout:raise RuntimeError(r.stdout+r.stderr)
        rust.append({'args':[str(exe)],'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'passed':count})
    write_json(out/'rust-tests.json',rust)
    preservation={'starting_files':len(before),'unaffected_files_verified':len(before)-2,'modified':sorted(MODIFIED),'added':sorted(ADDED),'prior_releases':prior,'prior_campaigns':old_runs,'engines':engines,'runtime_files_preserved':len(b['reference_release']['runtime']),'previous_extra_evidence':previous['preservation'].get('previous_extra_evidence',[])}
    write_json(out/'preservation.json',preservation)
    for name in sorted(ADDED|MODIFIED):
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    external=[FOUNDATION,BUILD,previous_path,doc_first,wp,hp,bp,*paths.values()]+[START/n for n in ('source.json','prior-documents.json','previous-release.json','fresh-schedule.json','dev-schedule.json','horizon-schedule.json','prefix-design.json','prefix-amendment.json','validation-invocations.json','first-invocations.json','prepare-validation.py','run-validation.py','campaigns.py','author-forks.py','author-extra.py','amend-prefixes.py','diagnostic-fork-edits.json','extra-fork-edits.json','development-stops.json','write-report.py','gen5-tests-gate-01.xml','gen5-tests-gate-02.xml','selfplay-tests-final-03.xml','adjacent-tests-01.xml','build-command.json','witnesses-first-command.json')]
    external += [START/(name+'-command.json') for name in (*('legacy-'+k for k in LABELS),'gen5','witnesses','horizon','selfplay_tests','adjacent_tests','benchmark')]
    development=[ROOT/'tmp/selfplay-p3u-build-dev-01/build-manifest.json',ROOT/'tmp/selfplay-p3u-build-final-01/build-manifest.json',ROOT/'tmp/selfplay-p3u-dev-check-01/run-manifest.json']
    for path in development:verify_manifest(path)
    external+=development
    external += [ROOT/'tmp/p3u-start.py',START/'read-paths.py',START/'open-reader-paths.json',START/'record-gates.py',START/'development-commands.json']
    partial=[p for p in sorted((ROOT/'tmp/selfplay-p3u-witnesses-final-01').rglob('*')) if p.is_file()]
    write_json(out/'failed-prefix-attempt.json',{'scope':'Source rejected a historical coupled script under continuous RNG; excluded from passed totals','files':[bound(p) for p in partial]});external+=partial
    fields=('complete_diagnostic_games','projected_boundaries','chance_previews','chance_entries','chance_boundaries','gen5_previews','gen5_entries','gen5_boundaries','gen5_restored_boundaries','legacy_stream_checks','chance_words','unique_post_entry_words','full_actor_sides','logging_prefix_lines','logging_event_calls')
    payload={'schema':'native-continuous-gen5-release-v1',**{k:sum(m[k] for m in runs.values()) for k in fields},'legacy_games':sum(runs[k]['complete_diagnostic_games'] for k in LABELS),'legacy_boundaries':sum(runs[k]['projected_boundaries'] for k in LABELS),'continuous_games':runs['gen5']['complete_diagnostic_games'],'continuous_boundaries':runs['gen5']['projected_boundaries'],'witness_complete_games':w['complete_diagnostic_games'],'witness_legal_prefixes':w['legal_prefixes'],'witness_boundaries':w['boundaries'],'horizon_games':2,'horizon_boundaries':2000,'python_tests':sum(counts),'selfplay_tests':counts[0],'adjacent_tests':counts[1],'rust_test_executions':95,'distinct_rust_tests':87,'preservation':preservation,'p2_replay':replay,'remaining_unresolved_reference_keys':2,'complete_supported_domain_contract':False,'native_training_teams_admitted':0,'native_training_families_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured','remaining':c['remaining'],'artifacts':{**{p.relative_to(out).as_posix():bound(p) for p in out.rglob('*') if p.is_file()},**{'evidence/'+str(i):bound(p) for i,p in enumerate(external)}}}
    payload.update(maximum_continuous_position=runs['gen5']['gen5_words'],continuous_post_entry_words=runs['gen5']['unique_post_entry_words'])
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k not in ('artifacts','preservation','p2_replay')}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.out)
