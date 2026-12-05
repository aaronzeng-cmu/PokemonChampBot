"""Seal diagnostic execution/resume evidence and preserve every prior milestone."""
import argparse,json,shutil,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.settings import SHOWDOWN_DIR
from scripts.audit_selfplay_admission import verify_manifest
from scripts.audit_selfplay_transitions import read,bound,source_check,tests
from scripts.check_selfplay_campaign_statistics import validate_run
from src.doubles.selfplay.campaign_execution import status,read_header,read_events,audit_attempts
from src.doubles.selfplay.campaign_preparation import fresh_output,read_preparation
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import write_json,file_hash,digest,git_inventory

START=ROOT/'tmp/selfplay-p3ae-start-01';BUILD=ROOT/'tmp/selfplay-p3aa-build-02/build-manifest.json'
MODIFIED={'docs/AGENT_HANDOFF.md','docs/selfplay/CONTINUATION.md'}
ADDED={'config/selfplay/campaign_execution.json','src/doubles/selfplay/campaign_execution.py',
       'scripts/run_selfplay_campaign.py','tests/selfplay/test_campaign_execution.py',
       'scripts/benchmark_selfplay_campaign_execution.py',
       'scripts/audit_selfplay_campaign_execution.py','docs/selfplay/P3AE_RESUMABLE_EXECUTION.md'}

def audit(out):
    out=fresh_output(out)
    before={r['path']:r['sha256'] for r in read(START/'source.json')['source_tree']['files']}
    after={r['path']:r['sha256'] for r in git_inventory(ROOT)['source_tree']['files']}
    if {n for n in before if before[n]!=after.get(n)}!=MODIFIED or set(after)-set(before)!=ADDED:
        raise ValueError('Unexpected workspace edits')
    for row in read(START/'prior-documents.json'):
        p=Path(row['frozen_path'])
        if file_hash(p)!=row['sha256'] or not (ROOT/row['path']).read_bytes().endswith(p.read_bytes()):raise ValueError('Old handoff suffix changed')
    for row in read(START/'prior-manifests.json'):
        if file_hash(Path(row['path']))!=row['sha256']:raise ValueError('Prior seal changed')
    old_path=ROOT/'tmp/selfplay-p3ad-release-01/run-manifest.json';old=verify_manifest(old_path)
    b=verify_manifest(BUILD);source_check(b)
    history={};prior_seeds=set()
    rows=old['preservation']['historical_manifests_verified']+[old['preservation']['prior_release'],bound(old_path)]
    rows += [r for r in old['artifacts'].values() if Path(r['path']).name in ('run-manifest.json','build-manifest.json')]
    for row in rows:
        p=Path(row['path']);key=str(p.resolve())
        if file_hash(p)!=row['sha256']:raise ValueError('Historical seal changed')
        if key not in history:
            m=verify_manifest(p);history[key]={**bound(p),'manifest_sha256':m['manifest_sha256']}
            if 'schedule.json' in m.get('artifacts',{}):
                schedule=read(Path(m['artifacts']['schedule.json']['path']))
                if isinstance(schedule,dict) and isinstance(schedule.get('games'),list):
                    for r in schedule['games']:
                        seed=r.get('construction_seed') if isinstance(r,dict) else None
                        if isinstance(seed,list) and len(seed)==4 and all(type(x) is int for x in seed):prior_seeds.add(tuple(seed))
    for row in b['reference_release']['runtime']:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('P2 runtime changed')
    engines=[verify_engine_manifest(p,r) for p,r in (
        (ROOT/'tmp/selfplay-p0-verification-06/engine.json',Path(b['engine_root'])),
        (ROOT/'tmp/selfplay-p0-audit-04/engine.json',SHOWDOWN_DIR))]
    paths={n:ROOT/f'tmp/selfplay-p3ae-{n}-01/run-manifest.json' for n in ('preparation','session','status','statistics','benchmark')}
    paths['benchmark']=ROOT/'tmp/selfplay-p3ae-benchmark-02/run-manifest.json'
    ms={n:verify_manifest(p) for n,p in paths.items()}
    prepared,schedule=read_preparation(paths['preparation']);header,catalog=read_header(paths['session'])
    s=status(paths['session']);sealed={k:v for k,v in ms['status'].items() if k!='manifest_sha256'}
    if s!=sealed or not s['all_shards_complete'] or not s['clean_execution'] or s['events']!=4 or s['failed_attempts'] or s['recovered_attempts'] or s['unfinished_attempt'] is not None:
        raise ValueError('Incomplete or tainted final diagnostic execution')
    if (s['diagnostic_games'],s['diagnostic_boundaries'],s['unique_words'])!=(8,229,4142):raise ValueError('Controller counts changed')
    events=read_events(paths['session'].parent/'events.jsonl',header['manifest_sha256'])
    attempts,running=audit_attempts(paths['session'].parent,header,catalog,events)
    if running or any(len(v)!=1 for v in attempts.values()):raise ValueError('Unexpected actual attempt history')
    components=[]
    for item in s['completed_shards']:
        p=Path(item['result']['path']);m=verify_manifest(p);source_check(m)
        rows=read(Path(catalog[item['shard']]['schedule']['path']))['games'];validate_run(m,rows,prepared['build'])
        components.append(p)
    freeze=read(START/'diagnostic-freeze.json')
    if not freeze['before_outcomes'] or freeze['cases']!=8 or freeze['schedule_sha256']!=file_hash(START/'schedule.json') or schedule!=read(START/'schedule.json'):raise ValueError('Prospective pilot freeze changed')
    if file_hash(Path(freeze['template']['path']))!=freeze['template']['sha256']:raise ValueError('Roster templates changed')
    if {tuple(r['construction_seed']) for r in schedule['games']} & prior_seeds:raise ValueError('Pilot reused a recorded historical seed')
    resumed=read(START/'resume-check.json')
    if resumed['before']!=resumed['after'] or resumed['additional_child_runs'] or resumed['additional_diagnostic_games'] or resumed['admission_games']:raise ValueError('Resume duplicated work')
    for name,sha in resumed['before'].items():
        if file_hash(paths['session'].parent/name)!=sha:raise ValueError('Execution changed after resume verification')
    for name in ('reuse','shard1'):
        r=read(START/(name+'-command.json'));body=json.loads(r['stdout'])
        if r['exit_code'] or not body['reused'] or body['new_game_credit']:raise ValueError('Idempotent CLI resume failed')
    raced=read(START/'blocked-writer-command.json')
    if raced['exit_code'] or raced['expected_exit_code']!=1 or json.loads(raced['stdout']).get('reused') is not False:
        raise ValueError('Original concurrency-probe race was not preserved accurately')
    blocked=read(START/'blocked-writer-02-command.json')
    if blocked['exit_code']!=1 or 'Another writer owns' not in blocked['stderr']:raise ValueError('Actual writer exclusion missing')
    inspected=json.loads(read(START/'inspect-command.json')['stdout'])
    if inspected['deep_evidence_verified'] or inspected['unfinished_attempt']!=[0,1]:raise ValueError('Live inspection misclassified')
    stats=ms['statistics']
    if stats['games']!=8 or stats['boundaries']!=229 or stats['unique_words']!=4142 or stats['ordinary_family_pass'] or stats['prior_families_pooled'] or stats['post_review_sample_credit']:
        raise ValueError('Integration statistics earned false credit')
    crosses=[read(START/f'uninstrumented-{i}.json') for i in (0,1)]
    if any(r['errors'] or r['games']!=4 for r in crosses) or sum(r['boundaries'] for r in crosses)!=229:raise ValueError('Uninstrumented replay failed')
    counts=[tests(START/'selfplay-tests-01.xml'),tests(START/'adjacent-tests-01.xml')]
    if counts!=[1556,83] or tests(START/'targeted-tests-02.xml')!=44:raise ValueError('Final Python verification incomplete')
    for n,c in [('rust_current',90),('rust_dispatch',10),('rust_fast',2)]:
        row=read(START/(n+'-command.json'))
        if row['exit_code'] or f'{c} passed' not in row['stdout']:raise ValueError('Native tests failed')
    for name in ('targeted','prepare','create','shard0','reuse','shard1','inspect','status','statistics','cross0','cross1','selfplay_tests','adjacent_tests','rust_current','rust_dispatch','rust_fast','p2-replay','benchmark-final'):
        if read(START/(name+'-command.json'))['exit_code']:raise ValueError('Final command failed: '+name)
    rejected=read(START/'admission-reject-command.json')
    if rejected['exit_code']!=1 or 'never authorizes admission' not in rejected['stderr']:raise ValueError('Admission rejection missing')
    replay=json.loads(read(START/'p2-replay-command.json')['stdout'])
    if (replay['verified_transitions'],replay['verified_final_states'])!=(240,16):raise ValueError('P2 replay failed')
    bench=ms['benchmark']
    joined_path=Path(bench['joined_input']['path']);joined=verify_manifest(joined_path)
    joined_rows=read(Path(joined['artifacts']['schedule.json']['path']))
    if (joined['schema']!='joined-diagnostic-benchmark-input-v1' or joined['new_comparison_games'] or joined['complete_diagnostic_games']!=8
            or joined_rows!=schedule or [r['sha256'] for r in joined['runs']]!=[file_hash(p) for p in components]):raise ValueError('Benchmark join misclassified')
    stream_hash=hashlib.sha256()
    for p in components:
        with Path(verify_manifest(p)['artifacts']['reference.jsonl']['path']).open('rb') as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b''):stream_hash.update(chunk)
    if stream_hash.hexdigest()!=file_hash(Path(joined['artifacts']['reference.jsonl']['path'])):raise ValueError('Benchmark join changed reference bytes')
    rejected_bench=read(START/'benchmark-command.json')
    if rejected_bench['exit_code']!=1 or 'Clean boundary campaign required' not in rejected_bench['stderr']:raise ValueError('Rejected four-game timing attempt lost')
    if bench['campaign']['sha256']!=file_hash(joined_path) or bench['games_per_repetition']!=8 or bench['boundaries_per_repetition']!=229 or len(bench['results'])!=3 or len({r['sequence_sha256'] for r in bench['results']})!=1:
        raise ValueError('Diagnostic benchmark failed')
    for m in ms.values():
        if any(m.get(k,0) for k in ('native_training_teams_admitted','admission_games','admission_boundaries','admission_campaign_allowed','post_review_sample_credit','complete_supported_domain_contract')):raise ValueError('Unexpected admission promotion')
    out.mkdir()
    preservation={'starting_files':len(before),'unaffected_files_verified':len(before)-2,
        'added':sorted(ADDED),'modified':sorted(MODIFIED),'prior_release':bound(old_path),
        'historical_manifests_verified':list(history.values()),'historical_initial_seeds_checked':len(prior_seeds),
        'pilot_seed_overlap':0,'engines':engines,'p2_runtime_files_preserved':len(b['reference_release']['runtime'])}
    write_json(out/'preservation.json',preservation)
    for name in sorted(ADDED|MODIFIED):
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    external=[old_path,BUILD,*paths.values(),*components,paths['session'].parent/'events.jsonl',ROOT/'docs/selfplay/P3YAB_REVIEW.md']
    external += [p for p in START.rglob('*') if p.is_file() and not any(part.startswith('pytest-') for part in p.relative_to(START).parts)]
    external += [p for p in (paths['session'].parent/'attempts').rglob('*') if p.is_file() and 'result' not in p.relative_to(paths['session'].parent/'attempts').parts]
    external += sorted((ROOT/'tmp').glob('p3ae-*.py'))
    payload={'schema':'diagnostic-campaign-execution-release-v1','diagnostic_complete_games':8,'boundaries':229,'unique_actual_words':4142,
        'durable_events':4,'completed_shards':2,'clean_child_execution':True,'failed_child_attempts':0,'recovered_child_attempts':0,
        'reused_shard_calls':2,'additional_runs_from_resume':0,'retained_probe_expectation_mismatches':1,
        'python_tests':sum(counts),'selfplay_tests':counts[0],'adjacent_tests':counts[1],'new_targeted_tests':44,
        'rust_test_executions':102,'distinct_declared_rust_tests':94,'uninstrumented_games':8,'uninstrumented_boundaries':229,
        'diagnostic_games_per_second':bench['median_diagnostic_games_per_second'],'review_status':'pending_independent_review',
        'rare_gate_accepted':False,'admission_campaign_allowed':False,'prior_families_pooled':False,'post_review_sample_credit':0,
        'complete_supported_domain_contract':False,'native_training_teams_admitted':0,'native_training_families_admitted':0,
        'admission_games':0,'admission_boundaries':0,'strength':'unmeasured','p2_replay':replay,'preservation':preservation,
        'remaining':['Independent P3ac source/R3/rare-gate review and ordinary-family interpretation remain pending',
            'Separate accepted contract/review binding before fresh frozen full admission; no pilot/historical credit',
            'At least 1000 full games and 100000 boundaries, required mechanics/statistics/actor/journal/state/snapshot gates; zero mismatches/unexplained exits',
            'Collection throughput, certified diversity and policy training only after admission'],
        'artifacts':{**{p.relative_to(out).as_posix():bound(p) for p in out.rglob('*') if p.is_file()},**{'evidence/'+str(i):bound(p) for i,p in enumerate(external)}}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json')
    print(json.dumps({k:v for k,v in payload.items() if k not in ('artifacts','preservation','p2_replay')}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);audit(p.parse_args().out)
