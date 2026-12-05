"""Seal original/native normal flinch evidence and zero-admission continuation."""
from pathlib import Path
import argparse,sys,json,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.settings import SHOWDOWN_DIR
from scripts.audit_selfplay_admission import verify_manifest
from scripts.audit_selfplay_transitions import bound,read,tests,source_check
from scripts.build_selfplay_flinch_audit import FOUNDATION,EDITS
from src.doubles.selfplay.flinch_audit import validate_schedule
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import file_hash,git_inventory,write_json,digest
START=ROOT/'tmp/selfplay-p3aa-start-01';BUILD=ROOT/'tmp/selfplay-p3aa-build-02/build-manifest.json';NAMES=('contact','mixed')
MODIFIED={'docs/AGENT_HANDOFF.md','docs/selfplay/CONTINUATION.md'}
ADDED={'tools/selfplay_general/flinch_audit.rs','scripts/build_selfplay_flinch_audit.py','src/doubles/selfplay/flinch_audit.py',
 'scripts/selfplay_flinch_state.js','scripts/selfplay_flinch_inspector.js','scripts/selfplay_flinch_oracle.js','scripts/selfplay_flinch_driver.js',
 'scripts/check_selfplay_flinch_audit.py','scripts/check_selfplay_flinch_evidence.py','config/selfplay/flinch_driver.json','config/selfplay/flinch_audit.json',
 'tests/selfplay/test_flinch_audit.py','scripts/audit_selfplay_flinch_audit.py','scripts/benchmark_selfplay_flinch_audit.py','docs/selfplay/P3AA_NATIVE_FLINCH_BOUNDARIES.md'}
FIELDS=('gen5_boundaries','gen5_restored_boundaries','chance_boundaries','future_boundaries','ordered_chance_boundaries','raw_snapshot_states','snapshots','logging_boundaries','dependencies_boundaries','queue_boundaries','forward_boundaries','payload_boundaries','constructor_boundaries','transport_boundaries','control_boundaries','omission_boundaries','retention_boundaries','callback_boundaries','callback_draw_boundaries')
def complete(m,count,flinch=False):
    source_check(m);n=m['projected_boundaries']
    if m['errors'] or m['complete_diagnostic_games']!=count or m['gen5_previews']!=count or m['build']['sha256']!=file_hash(BUILD):raise ValueError('Unclean exact-build campaign')
    if any(m[k]!=n for k in FIELDS) or any(m[k]!=2*n for k in ('full_actor_sides','full_dto_sides','snapshot_actor_sides')):raise ValueError('Missing full comparison')
    if flinch and (m['flinch_boundary']!=n or m['flinch_restored_boundaries']!=n or m['flinch_entry']!=count):raise ValueError('Missing transient trace comparison')
    return n
def audit(out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp required')
    before={r['path']:r['sha256'] for r in read(START/'source.json')['source_tree']['files']};after={r['path']:r['sha256'] for r in git_inventory(ROOT)['source_tree']['files']}
    if {n for n in before if before[n]!=after.get(n)}!=MODIFIED or set(after)-set(before)!=ADDED:raise ValueError('Unexpected workspace edits')
    for row in read(START/'prior-documents.json'):
        q=Path(row['frozen_path'])
        if file_hash(q)!=row['sha256'] or not (ROOT/row['path']).read_bytes().endswith(q.read_bytes()):raise ValueError('Old continuation lost')
    old_path=ROOT/'tmp/selfplay-p3z-release-01/run-manifest.json';old=verify_manifest(old_path);base=verify_manifest(FOUNDATION);b=verify_manifest(BUILD);source_check(b)
    for row in read(START/'prior-manifests.json'):
        if file_hash(Path(row['path']))!=row['sha256']:raise ValueError('Prior seal changed')
    history={};rows=old['preservation']['historical_manifests_verified']+[old['preservation']['prior_release']]+[r for r in old['artifacts'].values() if Path(r['path']).name in ('run-manifest.json','build-manifest.json')]
    for row in rows:
        q=Path(row['path']);key=str(q.resolve())
        if file_hash(q)!=row['sha256']:raise ValueError('Historical manifest changed')
        if key not in history:history[key]={**bound(q),'manifest_sha256':verify_manifest(q)['manifest_sha256']}
    for name,row in base['artifacts'].items():
        if '/' in name or not name.endswith('.rs'):continue
        q=BUILD.parent/name
        if name in EDITS:
            text=Path(row['path']).read_text(encoding='utf-8-sig')
            for a,z in EDITS[name]:
                if text.count(a)!=1:raise ValueError('Expected audit edit drift')
                text=text.replace(a,z)
            if q.read_text(encoding='utf-8')!=text:raise ValueError('Unexpected native edit')
        elif name=='combined.rs':
            if q.read_text(encoding='utf-8')!=Path(row['path']).read_text(encoding='utf-8')+'\ninclude!("flinch_audit.rs");\n':raise ValueError('Unexpected include')
        elif file_hash(q)!=row['sha256']:raise ValueError('Unrelated copied native source changed')
    inventory=read(BUILD.parent/'flinch-retention-inventory.json')
    if inventory['types']!=18 or inventory['fields']!=141:raise ValueError('Retained field inventory drift')
    for row in base['reference_release']['runtime']:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('P2 runtime changed')
    engines=[verify_engine_manifest(q,r) for q,r in [(ROOT/'tmp/selfplay-p0-verification-06/engine.json',Path(b['engine_root'])),(ROOT/'tmp/selfplay-p0-audit-04/engine.json',SHOWDOWN_DIR)]]
    frozen=read(START/'design-freeze-02.json')
    for key,q in [('design_sha256',ROOT/'config/selfplay/flinch_audit.json'),('contract_sha256',ROOT/'config/selfplay/flinch_driver.json'),('schedule_sha256',START/'schedule.json'),('build_sha256',BUILD)]:
        if file_hash(q)!=frozen[key]:raise ValueError('Frozen design changed')
    if len(validate_schedule(read(START/'schedule.json'))['games'])!=512:raise ValueError('Missing fixed schedule')
    for n,sha in frozen['previous_designs'].items():
        if file_hash(ROOT/n)!=sha:raise ValueError('Prior statistical family changed')
    for row in read(START/'runtime-freeze.json')['files']:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('Main runtime changed')
    mains_p=[ROOT/f'tmp/selfplay-p3aa-{n}-01/run-manifest.json' for n in NAMES];mains=[verify_manifest(q) for q in mains_p];n=sum(complete(m,256,True) for m in mains)
    disabled_p=[ROOT/f'tmp/selfplay-p3aa-disabled-{n}-01/run-manifest.json' for n in NAMES];disabled=[verify_manifest(q) for q in disabled_p]
    for m,off,q in zip(mains,disabled,disabled_p,strict=True):
        complete(off,256)
        if m['native_sequence_sha256']!=off['native_sequence_sha256'] or m['per_game_sequence_sha256']!=off['per_game_sequence_sha256'] or read(q.parent/'reference-reuse.json')['sha256']!=file_hash(mains_p[disabled_p.index(q)]):raise ValueError('Enabled/disabled native mismatch')
    ev_p=ROOT/'tmp/selfplay-p3aa-evidence-01/run-manifest.json';ev=verify_manifest(ev_p);source_check(ev)
    if ev['errors'] or ev['games']!=512 or ev['boundaries']!=n or ev['statistical_frequency_claim']:raise ValueError('Wrong normal trace evidence')
    for kind in ('apply','block','expire'):
        if ev['events'].get(kind,0)<=0 or ev['events'][kind]!=sum(m.get('flinch_events_'+kind,0) for m in mains):raise ValueError('Transient cardinality mismatch')
    cross=[read(START/(name+'-uninstrumented.json')) for name in NAMES]
    if any(c['errors'] or c['games']!=16 for c in cross):raise ValueError('Original uninstrumented cross-check failed')
    reg_p=ROOT/'tmp/selfplay-p3aa-effects-regressions-01/run-manifest.json';reg=verify_manifest(reg_p);complete(reg,65)
    legacy_p=ROOT/'tmp/selfplay-p3aa-legacy-repairs-01/run-manifest.json';legacy=verify_manifest(legacy_p);source_check(legacy)
    if legacy['errors'] or legacy['complete_diagnostic_games']!=1 or legacy['legal_prefixes']!=7 or legacy['projected_boundaries']!=74:raise ValueError('Legacy journal repairs failed')
    counts=[tests(START/'selfplay-tests-01.xml'),tests(START/'adjacent-tests-01.xml')];targeted=tests(START/'targeted-tests-02.xml')
    if counts!=[1372,83] or targeted!=35:raise ValueError('Incomplete Python tests')
    for q,count in [(BUILD.parent/'native-test-command.json',90),(START/'rust_dispatch-command.json',10),(START/'rust_fast-command.json',2)]:
        c=read(q)
        if c['exit_code'] or f'{count} passed' not in c['stdout']:raise ValueError('Rust tests failed')
    for label in (*NAMES,*('disabled-'+x for x in NAMES),*('uninstrumented-'+x for x in NAMES),'selfplay_tests','adjacent_tests','effects-regressions','legacy-repairs','evidence','benchmark','p2-replay','dev-02'):
        if read(START/(label+'-command.json'))['exit_code']:raise ValueError('Failed final command '+label)
    if read(START/'parting-cap-command.json')['exit_code']!=1 or 'Reference source changed: source/config/selfplay/closed_driver.json' not in read(START/'parting-cap-command.json')['stderr']:raise ValueError('Historical input rejection record lost')
    replay=json.loads(read(START/'p2-replay-command.json')['stdout'])
    if (replay['verified_transitions'],replay['verified_final_states'])!=(240,16):raise ValueError('P2 replay failed')
    bench_p=ROOT/'tmp/selfplay-p3aa-benchmark-01/run-manifest.json';bench=verify_manifest(bench_p)
    if bench['campaign']['sha256']!=file_hash(mains_p[0]) or bench['games_per_repetition']!=64 or len(bench['results'])!=3 or len({r['sequence_sha256'] for r in bench['results']})!=1:raise ValueError('Diagnostic benchmark failed')
    dev_p=ROOT/'tmp/selfplay-p3aa-dev-02/run-manifest.json';dev=verify_manifest(dev_p);complete(dev,4,True)
    for m in (b,*mains,*disabled,ev,reg,legacy,bench,dev):
        if m.get('native_training_teams_admitted',0) or m.get('admission_games',0) or m.get('admission_boundaries',0) or m.get('complete_supported_domain_contract',False):raise ValueError('Unexpected admission promotion')
    out.mkdir(parents=True);preservation={'starting_files':len(before),'unaffected_files_verified':len(before)-2,'modified':sorted(MODIFIED),'added':sorted(ADDED),'prior_release':bound(old_path),'historical_manifests_verified':list(history.values()),'engines':engines,'p2_runtime_files_preserved':len(base['reference_release']['runtime'])};write_json(out/'preservation.json',preservation)
    for name in sorted(ADDED|MODIFIED):
        q=out/'source'/name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,q)
    external=[old_path,FOUNDATION,BUILD,*mains_p,*disabled_p,ev_p,reg_p,legacy_p,bench_p,dev_p,ROOT/'tmp/selfplay-p3aa-dev-01/run-manifest.json',ROOT/'tmp/selfplay-p3aa-dev-evidence-02/run-manifest.json']
    external += [q for q in START.rglob('*') if q.is_file() and not any(x.startswith('pytest-') for x in q.relative_to(START).parts)]
    external += sorted((ROOT/'tmp').glob('p3aa-*.py'))+sorted((ROOT/'tmp').glob('p3aa-*.js'))+[q for q in (ROOT/'tmp/selfplay-p3aa-build-01').glob('*') if q.is_file()]+[ROOT/'scripts/benchmark_selfplay_gen5.py']
    payload={'schema':'native-flinch-audit-release-v1','games':512,'boundaries':n,'unique_actual_words':sum(m['unique_post_entry_words'] for m in mains),'flinch_events':ev['events'],'flinch_contexts':ev['contexts'],'disabled_replay_games':512,'disabled_replay_new_samples':0,'uninstrumented_games':32,'uninstrumented_boundaries':sum(c['boundaries'] for c in cross),'regression_complete_games':66,'regression_prefixes':7,'regression_boundaries':reg['projected_boundaries']+legacy['projected_boundaries'],'python_tests':sum(counts),'selfplay_tests':counts[0],'adjacent_tests':counts[1],'targeted_tests':targeted,'rust_test_executions':102,'distinct_rust_tests':94,'preservation':preservation,'p2_replay':replay,'complete_supported_domain_contract':False,'native_training_teams_admitted':0,'native_training_families_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured','remaining':['Independent review of source-point coverage and flinch lifetime/faint/switch removal argument; reached normal observations do not prove all contexts','Complete connected conditional startup/PRNG/future-state argument','Rare Protect 243/729 supported-driver reachability or reviewed prospective replacement proof gate; old statistical families remain unchanged','Freeze complete contract before new >=1000-game/>=100000-boundary admission; only then collection throughput, diversity and training'],'artifacts':{**{q.relative_to(out).as_posix():bound(q) for q in out.rglob('*') if q.is_file()},**{'evidence/'+str(i):bound(q) for i,q in enumerate(external)}}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k not in ('artifacts','preservation','p2_replay')}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.out)
