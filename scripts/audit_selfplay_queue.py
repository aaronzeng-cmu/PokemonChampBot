"""Seal the partial complete pending queue milestone with admission still closed."""
from __future__ import annotations
import argparse,copy,json,shutil,subprocess,sys,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.settings import SHOWDOWN_DIR
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from scripts.build_selfplay_queue import transforms,FOUNDATION
from src.doubles.selfplay.queue_contract import core_read_sites,validate_queue_arguments
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest,file_hash,git_inventory,write_json
START=ROOT/'tmp/selfplay-p3r-start-01';BUILD=ROOT/'tmp/selfplay-p3r-build-final-02/build-manifest.json'
LABELS=('original','curated','priorfresh','fresh')
ADDED={'config/selfplay/queue_contract.json','tools/selfplay_general/queue.rs','src/doubles/selfplay/queue.py','src/doubles/selfplay/queue_contract.py',
 'scripts/build_selfplay_queue.py','scripts/selfplay_queue_state.js','scripts/selfplay_queue_oracle.js','scripts/check_selfplay_queue.py',
 'scripts/check_selfplay_queue_witnesses.py','scripts/benchmark_selfplay_queue.py','scripts/audit_selfplay_queue.py','tests/selfplay/test_queue_contract.py','docs/selfplay/P3R_QUEUE_STATE.md'}
MODIFIED={'docs/AGENT_HANDOFF.md','docs/selfplay/CONTINUATION.md'}
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def bound(p):return {'path':str(p),'sha256':file_hash(p)}
def verify_sources(m):
    for name,row in m['artifacts'].items():
        if 'source/' in name and file_hash(ROOT/name.split('source/',1)[1])!=row['sha256']:raise ValueError('Current source binding changed: '+name)
def audit(out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    before={r['path']:r['sha256'] for r in read(START/'source.json')['source_tree']['files']};after={r['path']:r['sha256'] for r in git_inventory(ROOT)['source_tree']['files']}
    if {p for p in before if before[p]!=after.get(p)}!=MODIFIED or set(after)-set(before)!=ADDED:raise ValueError('Unexpected workspace changes')
    for row in read(START/'prior-documents.json'):
        p=Path(row['frozen_path'])
        if file_hash(p)!=row['sha256'] or not (ROOT/row['path']).read_bytes().endswith(p.read_bytes()):raise ValueError('Prior continuation changed')
    previous=verify_manifest(ROOT/'tmp/selfplay-p3q-release-01/run-manifest.json')
    prior=[]
    for row in previous['preservation']['prior_releases']+[bound(ROOT/'tmp/selfplay-p3q-release-01/run-manifest.json')]:
        p=Path(row['path']);m=verify_manifest(p)
        if file_hash(p)!=row['sha256']:raise ValueError('Prior release changed')
        prior.append({**bound(p),'manifest_sha256':m['manifest_sha256']})
    if len(prior)!=24:raise ValueError('Missing previous releases')
    old_runs=list(previous['preservation']['prior_campaigns'])
    old_runs +=[bound(ROOT/f'tmp/selfplay-p3q-{label}-final-01/run-manifest.json') for label in LABELS]
    for row in old_runs:
        p=Path(row['path']);m=verify_manifest(p)
        if file_hash(p)!=row['sha256'] or m['errors'] or m['native_training_teams_admitted']:raise ValueError('Prior campaign changed')
    if len(old_runs)!=32:raise ValueError('Missing prior campaigns')
    build=verify_manifest(BUILD);base=verify_manifest(FOUNDATION);history=verify_manifest(Path(base['history_certificate']['path']));contract=read(ROOT/'config/selfplay/queue_contract.json')
    if build['queue_foundation']['sha256']!=file_hash(FOUNDATION) or file_hash(FOUNDATION)!=contract['foundation_sha256'] or build['native_training_teams_admitted'] or build['complete_supported_domain_contract'] or build['queue_extension']!='native-queue-v1':raise ValueError('Queue foundation changed')
    native_names=lambda m:{n for n in m['artifacts'] if '/' not in n and n.endswith('.rs')}
    if native_names(build)!=native_names(base)|{'queue.rs','queue_dex.rs'}:raise ValueError('Unexpected native source file')
    for name,row in base['artifacts'].items():
        if '/' not in name and name.endswith('.json') and name!='reference-decisions.json' and not name.endswith('-command.json') and row['sha256']!=build['artifacts'][name]['sha256']:raise ValueError('Native static metadata changed: '+name)
        if '/' in name or not name.endswith('.rs'):continue
        if name not in transforms() and name!='combined.rs' and row['sha256']!=build['artifacts'][name]['sha256']:raise ValueError('Native source bytes changed')
        expected=Path(row['path']).read_text(encoding='utf-8-sig')
        for old,new in transforms().get(name,[]):expected=replace_once(expected,old,new)
        if name=='combined.rs':expected+='\ninclude!("queue.rs");\n'
        if expected!=Path(build['artifacts'][name]['path']).read_text(encoding='utf-8-sig'):raise ValueError('Unexpected native edit: '+name)
    if Path(build['artifacts']['queue.rs']['path']).read_bytes()!=(ROOT/'tools/selfplay_general/queue.rs').read_bytes():raise ValueError('Queue module changed')
    domain=read(Path(build['artifacts']['queue-domain.json']['path']))
    dex=read(Path(base['artifacts']['dex.json']['path']));ids={r['id']:r['numeric_id'] for r in dex['moves']}
    def rust(v):
        if v is None:return 'J::Null'
        if isinstance(v,bool):return 'J::Bool('+str(v).lower()+')'
        if isinstance(v,str):return 'js('+json.dumps(v,ensure_ascii=False)+')'
        if isinstance(v,int):return 'ji('+str(v)+')'
        if isinstance(v,list):return 'ja(['+','.join(rust(x) for x in v)+'])'
        if isinstance(v,dict):return 'jo(['+','.join('('+json.dumps(k)+','+rust(x)+')' for k,x in v.items())+'])'
        raise ValueError('Unexpected queue metadata type')
    rows=[str(ids[k])+'=>Ok('+rust(v)+')' for k,v in domain['moves'].items()]
    expected='fn q_move(id:u32)->Result<J,u32>{match id{'+','.join(rows)+',_=>Err(3)}}\n'
    if Path(build['artifacts']['queue_dex.rs']['path']).read_text()!=expected:raise ValueError('Generated complete queued Move metadata changed')
    sites=core_read_sites(Path(build['engine_root']),contract['reviewed_core_methods']);overlay=read(Path(base['artifacts']['reference-decisions.json']['path']))
    decision=validate_queue_arguments(domain,contract,sites,read(Path(base['artifacts']['forward-domain.json']['path'])),overlay)
    if decision['reference_decisions']!=1 or decision!=build['queue_decisions'] or decision!=read(Path(build['artifacts']['queue-decisions.json']['path'])) or sites!=read(Path(build['artifacts']['queue-read-paths.json']['path'])):raise ValueError('Queue decisions changed')
    expected=copy.deepcopy(overlay)
    for proof in contract['proofs']:
        for field in proof['fields']:
            group,key=field.split('.');expected['keys'][group][key]=proof['kind']+':'+proof['id']
    expected['remaining_unresolved']=7
    if expected!=read(Path(build['artifacts']['reference-decisions.json']['path'])):raise ValueError('Previous decisions lost or unexpected overlay')
    edits=read(START/'diagnostic-fork-edits.json')
    for key,old,new in [('oracle','scripts/selfplay_forward_oracle.js','scripts/selfplay_queue_oracle.js'),('checker','scripts/check_selfplay_forward.py','scripts/check_selfplay_queue.py'),('benchmark','scripts/benchmark_selfplay_forward.py','scripts/benchmark_selfplay_queue.py')]:
        expected=(ROOT/old).read_text(encoding='utf-8')
        for a,b in edits[key]:expected=replace_once(expected,a,b)
        if expected!=(ROOT/new).read_text(encoding='utf-8'):raise ValueError('Unrecorded diagnostic fork change')
    paths={k:ROOT/f'tmp/selfplay-p3r-{k}-final-01/run-manifest.json' for k in LABELS};runs={k:verify_manifest(p) for k,p in paths.items()}
    for m in (base,build,history,*runs.values()):verify_sources(m)
    for k,m in runs.items():
        if m['errors'] or m['build']['sha256']!=file_hash(BUILD) or m['certificate']['sha256']!=file_hash(Path(base['history_certificate']['path'])) or any(m[f] for f in ('native_training_teams_admitted','admission_games','admission_boundaries','legal_prefixes','queue_witness_rejections','forward_witness_rejections','payload_witness_mutations','constructor_witness_mutations','transport_witness_mutations','control_witness_mutations','witness_mutations')):raise ValueError('Unclean main campaign')
        if (m['queue_previews'],m['queue_entries'],m['queue_boundaries'])!=(m['forward_previews'],m['forward_entries'],m['forward_boundaries']) or m['queue_start_actions']!=m['queue_previews'] or m['queue_actions']!=sum(m['queue_'+k+'_actions'] for k in ('start','move','residual')):raise ValueError('Missing independent queue comparisons')
        if (m['forward_previews'],m['forward_entries'],m['forward_boundaries'])!=(m['payload_previews'],m['payload_entries'],m['payload_boundaries']) or m['forward_table_values']!=37*(m['forward_previews']+m['forward_entries']+m['forward_boundaries']):raise ValueError('Missing independent forward comparisons')
        if m['payload_preview_mons']!=12*m['payload_previews'] or m['payload_retained_mons']!=8*(m['payload_entries']+m['payload_boundaries']) or m['payload_previews']!=m['transport_previews'] or m['payload_entries']!=m['transport_entries'] or m['payload_boundaries']!=m['transport_boundaries']:raise ValueError('Missing payload/reference coverage')
        if m['payload_team_sets']!=12*(m['payload_previews']+m['payload_entries']+m['payload_boundaries']) or m['payload_previews']!=m['constructor_previews'] or m['payload_entries']!=m['constructor_entries'] or m['payload_boundaries']!=m['constructor_boundaries']:raise ValueError('Missing complete source payload checks')
        if m['payload_previews']!=m['payload_entries'] or m['payload_entries']!=m['control_entries'] or m['payload_boundaries']!=m['control_boundaries'] or m['control_boundaries']!=m['omission_boundaries']:raise ValueError('Missing raw requests/control/omission checks')
        for f in ('future_boundaries','ordered_chance_boundaries','raw_snapshot_states','snapshots'):
            if m[f]!=m['projected_boundaries']:raise ValueError('Missing inherited comparison')
        if m['full_actor_sides']!=m['full_dto_sides'] or m['full_actor_sides']!=m['snapshot_actor_sides']:raise ValueError('Missing actors')
        if k!='fresh':
            label='fresh' if k=='priorfresh' else k;old=verify_manifest(ROOT/f'tmp/selfplay-p3q-{label}-final-01/run-manifest.json')
            if m['native_sequence_sha256']!=old['native_sequence_sha256'] or m['projected_boundaries']!=old['projected_boundaries']:raise ValueError('Regression sequence changed')
        elif m['complete_diagnostic_games']!=256 or read(Path(m['artifacts']['schedule.json']['path']))['games']!=read(START/'fresh-schedule.json')['games']:raise ValueError('Fresh schedule changed')
    if file_hash(START/'fresh-schedule.json')!='968962dbc4230abce75a8d90f83349b6552bbe41ad82fe0ac7e055d6283ea786':raise ValueError('Prospective schedule changed')
    if runs['curated']['queue_rejections']!=594 or runs['curated']['forward_rejections']!=594 or runs['curated']['payload_rejections']!=594 or runs['curated']['control_rejections']!=594 or runs['curated']['late_actor_rejections']!=2296 or runs['curated']['patched_journal_rejections']!=1188:raise ValueError('Patched domain changed')
    wp=ROOT/'tmp/selfplay-p3r-witnesses-final-01/run-manifest.json';w=verify_manifest(wp);verify_sources(w)
    if w['errors'] or w['build']['sha256']!=file_hash(BUILD) or any(w[f] for f in ('native_training_teams_admitted','admission_games','admission_boundaries')) or (w['complete_diagnostic_games'],w['legal_prefixes'])!=(54,42) or len(w['profiles'])!=5 or any(not p['reference_equal'] or not p['native_equal'] or p['mutations']<=0 for p in w['profiles']):raise ValueError('Incomplete queue witnesses')
    for label in ('basis','mutants'):
        nested=verify_manifest(wp.parent/label/'run-manifest.json');verify_sources(nested)
        if nested['errors'] or nested['queue_previews']!=nested['queue_entries'] or nested['queue_boundaries']!=nested['projected_boundaries'] or nested['queue_boundaries']!=nested['forward_boundaries'] or nested['forward_previews']!=nested['forward_entries'] or nested['forward_boundaries']!=nested['projected_boundaries'] or nested['forward_boundaries']!=nested['payload_boundaries']:raise ValueError('Missing witness comparisons')
    for field in ('queue_move_actions','queue_residual_actions','queue_struggle_actions','queue_mega_choices','queue_modified_priorities','control_pivot_states','control_replacement_states','control_wait_sides','control_fainted_reserve_states','control_terminal_states','move_cursor_writes','move_cursor_attribute_reads'):
        if sum(m[field] for m in runs.values())<=0:raise ValueError('Missing coverage '+field)
    bp=ROOT/'tmp/selfplay-p3r-benchmark-01/run-manifest.json';bench=verify_manifest(bp)
    if bench['campaign']['sha256']!=file_hash(paths['original']) or bench['games_per_repetition']!=64 or bench['boundaries_per_repetition']!=911 or len(bench['results'])!=3 or len({r['sequence_sha256'] for r in bench['results']})!=1:raise ValueError('Benchmark mismatch')
    if file_hash(ROOT/'scripts/benchmark_selfplay_queue.py')!=bench['artifacts']['source']['sha256']:raise ValueError('Benchmark source changed')
    counts=[]
    for name in ('selfplay-tests-final-01.xml','adjacent-tests-01.xml'):
        cases=ET.parse(START/name).getroot().findall('.//testcase')
        if any(c.find(t) is not None for c in cases for t in ('failure','error','skipped')):raise ValueError('Test failure/skip')
        counts.append(len(cases))
    if counts!=[923,83]:raise ValueError('Unexpected test count '+str(counts))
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
    for label,exe,count in [('P3r queue',BUILD.parent/'native-tests.exe',68),('unchanged dispatcher',ROOT/'tmp/selfplay-p3b-dispatch-build-07/native-tests.exe',10),('unchanged P3a',ROOT/'tmp/selfplay-p3-build-12/native-tests.exe',2)]:
        r=subprocess.run([str(exe)],capture_output=True,text=True,timeout=60)
        if r.returncode or f'{count} passed' not in r.stdout:raise RuntimeError(r.stdout+r.stderr)
        rust.append({'label':label,'args':[str(exe)],'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'passed':count})
    write_json(out/'rust-tests.json',rust)
    preservation={'starting_files':len(before),'unaffected_files_verified':len(before)-2,'modified':sorted(MODIFIED),'added':sorted(ADDED),'prior_releases':prior,'prior_campaigns':old_runs,'engines':engines,'runtime_files_preserved':len(build['reference_release']['runtime']),'previous_extra_evidence':list({r['path']:r for r in previous.get('first_pass_evidence',[])+previous['preservation'].get('previous_extra_evidence',[])}.values())}
    write_json(out/'preservation.json',preservation)
    for name in sorted(ADDED|MODIFIED):
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    external=[START/n for n in ('source.json','prior-documents.json','previous-release.json','fresh-schedule.json','dev-schedule.json','validation-invocations.json','prepare-validation.py','run-validation.py','campaigns.py','write-report.py','author-state.py','author-contract.py','author-forks.py','author-witnesses.py','author-tests.py','author-audit.py','diagnostic-fork-edits.json','proxy-review-before.json',
      'selfplay-tests-final-01.xml','adjacent-tests-01.xml','queue-tests-dev-01.xml','selfplay_tests-command.json','adjacent_tests-command.json','build-command.json','benchmark-command.json','campaign_original-command.json','campaign_curated-command.json','campaign_priorfresh-command.json','campaign_fresh-command.json','witnesses-command.json')]+[FOUNDATION,Path(base['history_certificate']['path']),BUILD,bp,wp,*paths.values()]
    development=[ROOT/'tmp/selfplay-p3r-dev-check-01/run-manifest.json',ROOT/'tmp/selfplay-p3r-dev-witnesses-01/run-manifest.json',ROOT/'tmp/selfplay-p3r-dev-witnesses-01/basis/run-manifest.json',ROOT/'tmp/selfplay-p3r-dev-witnesses-01/mutants/run-manifest.json',ROOT/'tmp/selfplay-p3r-build-dev-01/build-manifest.json',ROOT/'tmp/selfplay-p3r-build-dev-02/build-manifest.json',ROOT/'tmp/selfplay-p3r-build-final-01/build-manifest.json']
    for path in development:
        m=verify_manifest(path)
        if m.get('errors',0) or m['native_training_teams_admitted']:raise ValueError('Unclean development evidence')
    external+=development
    for row in preservation['previous_extra_evidence']:
        p=Path(row['path'])
        if file_hash(p)!=row['sha256']:raise ValueError('Prior first-pass evidence changed')
        if p.name in ('run-manifest.json','build-manifest.json'):verify_manifest(p)
        external.append(p)
    fields=('queue_previews','queue_entries','queue_boundaries','queue_rejections','queue_actions','queue_move_actions','queue_residual_actions','queue_start_actions','queue_struggle_actions','queue_mega_choices','queue_modified_priorities','forward_previews','forward_entries','forward_boundaries','forward_rejections','forward_table_values','complete_diagnostic_games','projected_boundaries','payload_previews','payload_entries','payload_boundaries','payload_rejections','payload_preview_mons','payload_retained_mons','payload_team_sets','move_cursor_writes','move_cursor_attribute_reads','move_cursor_retarget_reads','transport_event_calls','control_pivot_states','control_replacement_states','control_wait_sides','control_fainted_reserve_states','control_terminal_states','unique_post_entry_words','chance_words','full_actor_sides')
    payload={'schema':'native-queue-release-v1',**{k:sum(m[k] for m in runs.values()) for k in fields},'transport_max_backlog':max(m['transport_max_backlog'] for m in runs.values()),
      'witness_complete_games':w['complete_diagnostic_games'],'witness_legal_prefixes':w['legal_prefixes'],'witness_boundaries':w['boundaries'],
      'python_tests':sum(counts),'selfplay_tests':counts[0],'adjacent_tests':counts[1],'rust_test_executions':80,'distinct_rust_tests':72,
      'new_queue_decisions':1,'remaining_unresolved_reference_keys':7,'complete_supported_domain_contract':False,'preservation':preservation,'p2_replay':replay,
      'native_training_teams_admitted':0,'native_training_families_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured','remaining':contract['remaining'],
      'artifacts':{**{p.relative_to(out).as_posix():bound(p) for p in out.rglob('*') if p.is_file()},**{'evidence/'+str(i):bound(p) for i,p in enumerate(external)}}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k not in ('artifacts','preservation','p2_replay')}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.out)
