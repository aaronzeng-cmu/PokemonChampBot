"""Compare native future-state extension, ordered post-entry chance and full actors."""
from __future__ import annotations
import base64
import ctypes as C
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_battle import compare_state,difference,projection
from scripts.check_selfplay_preview import prospective
from src.doubles.selfplay.gen5 import reset
from src.doubles.selfplay.retention import audit_contract
from src.doubles.selfplay.gen5 import NativeGen5Pool
from src.doubles.selfplay.general_observation import project_actor
from src.doubles.selfplay.omissions import read_certificate
from src.doubles.selfplay.provenance import digest,file_hash,write_json

SOURCES=('scripts/check_selfplay_gen5.py','scripts/selfplay_gen5_oracle.js','scripts/selfplay_gen5_state.js','src/doubles/selfplay/gen5.py','scripts/check_selfplay_chance.py','scripts/selfplay_chance_oracle.js','scripts/selfplay_chance_state.js','src/doubles/selfplay/chance.py','config/selfplay/chance_contract.json','scripts/check_selfplay_dependencies.py','scripts/selfplay_dependencies_oracle.js','scripts/selfplay_dependencies_state.js','scripts/selfplay_logging_state.js','src/doubles/selfplay/dependencies.py','src/doubles/selfplay/dependencies_contract.py','config/selfplay/dependencies_contract.json','scripts/check_selfplay_queue.py','scripts/selfplay_queue_oracle.js','scripts/selfplay_queue_state.js','src/doubles/selfplay/queue.py','src/doubles/selfplay/queue_contract.py','config/selfplay/queue_contract.json','scripts/check_selfplay_forward.py','scripts/selfplay_forward_oracle.js','scripts/selfplay_forward_state.js','src/doubles/selfplay/forward.py','src/doubles/selfplay/forward_contract.py','config/selfplay/forward_contract.json','scripts/check_selfplay_payload.py','scripts/selfplay_payload_oracle.js','scripts/selfplay_payload_state.js','src/doubles/selfplay/payload.py','src/doubles/selfplay/payload_contract.py','config/selfplay/payload_contract.json','scripts/check_selfplay_constructor.py','scripts/selfplay_constructor_oracle.js','scripts/selfplay_constructor_state.js','src/doubles/selfplay/constructor.py','src/doubles/selfplay/constructor_contract.py','config/selfplay/constructor_contract.json','scripts/check_selfplay_transport.py','scripts/selfplay_transport_oracle.js','scripts/selfplay_transport_state.js','src/doubles/selfplay/transport.py','src/doubles/selfplay/transport_contract.py','config/selfplay/transport_contract.json','scripts/check_selfplay_control.py','scripts/selfplay_control_oracle.js','scripts/selfplay_control_state.js','src/doubles/selfplay/control.py','src/doubles/selfplay/control_contract.py','config/selfplay/control_contract.json','scripts/check_selfplay_omissions.py','scripts/selfplay_omission_oracle.js',
    'scripts/selfplay_omission_state.js','src/doubles/selfplay/omissions.py','config/selfplay/history_omissions.json','scripts/selfplay_retention_state.js','scripts/selfplay_callback_state.js','scripts/selfplay_future_state.js','scripts/selfplay_general_observation.js','src/doubles/selfplay/general_observation.py',
    'scripts/check_selfplay_battle.py','scripts/check_selfplay_preview.py','src/doubles/selfplay/retention.py','config/selfplay/retention_contract.json')


def reference_actor(a):
    # Lossless storage encoding only; no native/P2 observation transformation.
    return {**a,'observation':{**a['observation'],'context':list(base64.b64decode(a['observation']['context'],validate=True))}}


def references(path):
    """Bound reference memory to one complete game; JSONL changes storage only."""
    with path.open(encoding='utf-8') as f:
        for line in f:yield json.loads(line)


def run_oracle(out,build,schedule,result,certificate,build_path):
    args=['node',str(ROOT/'scripts/selfplay_gen5_oracle.js'),build['engine_root'],build['artifacts']['cohort.json']['path'],build['artifacts']['dex.json']['path'],str(schedule),str(result),str(certificate),str(build_path)]
    start=time.perf_counter();r=subprocess.run(args,capture_output=True,text=True,encoding='utf-8',timeout=1800)
    write_json(out/'reference-command.json',{'args':args,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'seconds':time.perf_counter()-start})
    if r.returncode:raise RuntimeError(r.stderr)
    return references(result)


def verify_reference_inputs(build,old):
    for k in ('engine_root','format_id','history_certificate'):
        if build[k]!=old[k]:raise ValueError('Reference input changed: '+k)
    names={k for k in old['artifacts'] if k.endswith('-domain.json')}|{'cohort.json','dex.json','dispatch-data.json'}
    if any(build['artifacts'][k]['sha256']!=old['artifacts'][k]['sha256'] for k in names):raise ValueError('Reference metadata changed')
    return sorted(names)

def check(out,build_path,games=64,entry_cases=256,schedule_path=None,certificate_path=ROOT/'tmp/selfplay-p3l-proof-final-02/run-manifest.json',reference_run=None):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    build=verify_manifest(build_path);certificate=read_certificate(certificate_path,Path(build['foundation']['path']),ROOT/'config/selfplay/history_omissions.json');out.mkdir(parents=True)
    queue_templates=json.loads(Path(build['artifacts']['queue-domain.json']['path']).read_text())['moves']
    source_hashes={name:file_hash(ROOT/name) for name in SOURCES}
    write_json(out/'field-inventory.json',audit_contract(build,json.loads(Path(build['artifacts']['gen5-retention-contract.json']['path']).read_text(encoding='utf-8'))))
    schedule=prospective(max(games,entry_cases))
    schedule={'schema':'native-future-schedule-v1','origin':'Prospective project offline defaults, not author settings',
        'games':[{**r,'cap':r['cap'] if i<games else 0} for i,r in enumerate(schedule['games'])],
        'complete_game_cases':games,'entry_cases':max(games,entry_cases),'admission':False}
    if schedule_path:
        schedule=json.loads(schedule_path.read_text());schedule['admission']=False
        for row in schedule['games']:row.setdefault('construction_seed',[row['seed'],12,13,14])
        games=sum(bool(r['cap']) and not r.get('diagnostic_prefix') for r in schedule['games'])
    write_json(out/'schedule.json',schedule)
    if reference_run:
        prior=verify_manifest(reference_run)
        if prior['schema'] not in ('native-chance-lifecycle-run-v1','native-continuous-gen5-run-v1') or prior['errors'] or prior['native_training_teams_admitted']:raise ValueError('Clean reference run required')
        if prior['schema']=='native-chance-lifecycle-run-v1' and any(r.get('chance_mode','legacy')!='legacy' for r in schedule['games']):raise ValueError('Legacy references cannot certify continuous RNG')
        old=verify_manifest(Path(prior['build']['path']));names=verify_reference_inputs(build,old)
        previous_schedule=json.loads(Path(prior['artifacts']['schedule.json']['path']).read_text(encoding='utf-8'))
        if previous_schedule['games']!=schedule['games']:raise ValueError('Reference schedule changed')
        for name,row in prior['artifacts'].items():
            if name.startswith('source/') and name!='source/scripts/check_selfplay_dependencies.py' and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('Reference source changed: '+name)
        shutil.copyfile(prior['artifacts']['reference.jsonl']['path'],out/'reference.jsonl')
        write_json(out/'reference-reuse.json',{'path':str(reference_run.resolve()),'sha256':file_hash(reference_run),'equal_reference_metadata':names,'comparison_only_revision':'scripts/check_selfplay_dependencies.py; source engine/oracle and data unchanged'})
        refs=references(out/'reference.jsonl')
    else:refs=run_oracle(out,build,out/'schedule.json',out/'reference.jsonl',certificate_path,build_path)
    logging_audits={};startup_roles={};semantic_roles={}
    counts={'gen5_previews':0,'gen5_entries':0,'gen5_boundaries':0,'gen5_restored_boundaries':0,'gen5_words':0,'legacy_stream_checks':0,'chance_previews':0,'chance_entries':0,'chance_boundaries':0,'chance_rejections':0,'chance_witness_rejections':0,'startup_constructor_words':0,'startup_omitted_words':0,'startup_entry_words':0,'startup_max_words':0,'semantic_prefix_words':0,'dependency_witness_rejections':0,'logging_witness_rejections':0,'timestamp_witness_mutations':0,'dependencies_previews':0,'dependencies_entries':0,'dependencies_boundaries':0,'dependencies_rejections':0,'logging_previews':0,'logging_entries':0,'logging_boundaries':0,'logging_rejections':0,'logging_prefix_lines':0,'logging_event_calls':0,'logging_submissions':0,'logging_flushes':0,'logging_max_backlog':0,'logging_max_submission_lines':0,'queue_previews':0,'queue_entries':0,'queue_boundaries':0,'queue_rejections':0,'queue_witness_rejections':0,'queue_actions':0,'queue_move_actions':0,'queue_residual_actions':0,'queue_start_actions':0,'queue_struggle_actions':0,'queue_mega_choices':0,'queue_modified_priorities':0,'forward_previews':0,'forward_entries':0,'forward_boundaries':0,'forward_rejections':0,'forward_witness_rejections':0,'forward_table_values':0,'payload_previews':0,'payload_entries':0,'payload_boundaries':0,'payload_rejections':0,'payload_witness_mutations':0,'payload_preview_mons':0,'payload_retained_mons':0,'payload_team_sets':0,'constructor_previews':0,'constructor_entries':0,'constructor_boundaries':0,'constructor_rejections':0,'constructor_witness_mutations':0,'constructor_preview_mons':0,'constructor_retained_mons':0,'transport_previews':0,'transport_entries':0,'transport_boundaries':0,'transport_rejections':0,'transport_witness_mutations':0,'move_cursor_writes':0,'move_cursor_attribute_reads':0,'move_cursor_retarget_reads':0,'transport_event_calls':0,'transport_max_backlog':0,'control_entries':0,'control_boundaries':0,'control_rejections':0,'control_witness_mutations':0,'control_pivot_states':0,'control_replacement_states':0,'control_wait_sides':0,'control_fainted_reserve_states':0,'control_terminal_states':0,'legal_prefixes':0,'omission_entries':0,'omission_boundaries':0,'witness_mutations':0,'retention_entries':0,'retention_boundaries':0,'retention_rejections':0,'callback_entries':0,'callback_boundaries':0,'callback_metadata_rejections':0,'future_entries':0,'future_boundaries':0,'raw_snapshot_states':0,'ordered_chance_boundaries':0,'chance_words':0,'unique_post_entry_words':0,'complete_diagnostic_games':0,'entry_actor_sides':0,'preview_actor_sides':0,'boundary_component_sides':0,
        'full_actor_sides':0,'full_dto_sides':0,'snapshot_actor_sides':0,'callback_draw_boundaries':0,'projected_boundaries':0,'snapshots':0,'late_actor_rejections':0,'journal_sides':0,'journal_events':0,'patched_journal_rejections':0}
    errors=[];hashes=[];start=time.perf_counter()
    with NativeGen5Pool(build_path,2) as pool:
        counter=pool.lib.pjr_inert_draws;counter.argtypes=[C.c_void_p,C.c_size_t];counter.restype=C.c_uint32
        def compare(a,b,where):
            if d:=difference(a,b):raise ValueError(json.dumps({'where':where,'difference':d}))
        def omissions(ref,row):
            if row.get('patches'):
                compare(ref,None,'patched-omission-domain')
            else:
                if not ref or ref['schema']!='history-omission-check-v1' or ref['profile']!=row.get('omission_profile'):raise ValueError('Missing/wrong omission guard')
                counts['witness_mutations']+=ref['changed']
        def controls(ref,row,index=0):
            if row.get('patches'):
                compare(ref,None,'patched-control-domain')
                try:pool.control_trusted(index)
                except ValueError:counts['control_rejections']+=1
                else:raise ValueError('Patched control metadata unexpectedly available')
            else:
                native=pool.control_trusted(index);compare(native,ref['state'],'independent-control')
                if index==0:
                    if ref['witness']['profile']!=row.get('control_profile'):raise ValueError('Wrong control witness profile')
                    counts['control_witness_mutations']+=ref['witness']['changed']
                    flags=[m['switch_flag'] for m in native['mons'] if m]
                    counts['control_pivot_states']+=int(2 in flags)
                    counts['control_replacement_states']+=int(native['request_state']=='switch' and 1 in flags)
                    counts['control_wait_sides']+=sum(not s['requires_action'] for s in native['sides']) if not native['ended'] else 0
                    counts['control_fainted_reserve_states']+=int(any(m and m['fainted'] and m['switch_flag'] is None for m in native['mons']))
                    counts['control_terminal_states']+=int(native['ended'])
        def transport(ref,row,index=0,preview=False):
            if row.get('patches'):
                compare(ref,None,'patched-transport-domain')
                if preview:return
                try:pool.transport_trusted(index)
                except ValueError:counts['transport_rejections']+=1
                else:raise ValueError('Patched raw transport unexpectedly available')
            else:
                native=pool.transport_trusted(index)
                try:compare(native,ref['state'],'complete-raw-requests-and-identities')
                except ValueError:
                    write_json(out/f"transport-mismatch-{row['id']}-{index}.json",{'native':native,'reference':ref['state']});raise
                if index==0:
                    if ref['witness']['profile']!=row.get('transport_profile'):raise ValueError('Wrong transport witness profile')
                    counts['transport_witness_mutations']+=ref['witness']['changed']
                    audit=ref['audit'];counts['move_cursor_writes']+=audit['move_writes'];counts['move_cursor_attribute_reads']+=audit['attribute_reads'];counts['move_cursor_retarget_reads']+=audit['retarget_reads']
                    counts['transport_event_calls']+=audit['event_calls'];counts['transport_max_backlog']=max(counts['transport_max_backlog'],audit['max_backlog'])
        def constructor(ref,row,index=0,preview=False):
            if row.get('patches'):
                compare(ref,None,'patched-constructor-domain')
                if preview:return
                try:pool.constructor_trusted(index)
                except ValueError:counts['constructor_rejections']+=1
                else:raise ValueError('Patched constructor export unexpectedly available')
            else:
                native=pool.constructor_trusted(index)
                try:compare(native,ref['state'],'independent-constructor-primitives')
                except ValueError:
                    write_json(out/f"constructor-mismatch-{row['id']}-{index}.json",{'native':native,'reference':ref['state']});raise
                if index==0:
                    if ref['witness']['profile']!=row.get('constructor_profile'):raise ValueError('Wrong constructor witness profile')
                    counts['constructor_witness_mutations']+=ref['witness']['changed']
                    counts['constructor_preview_mons' if preview else 'constructor_retained_mons']+=sum(p is not None for p in native['mons'])
        def payload(ref,row,index=0,preview=False):
            if row.get('patches'):
                compare(ref,None,'patched-payload-domain')
                if preview:return
                try:pool.payload_trusted(index)
                except ValueError:counts['payload_rejections']+=1
                else:raise ValueError('Patched payload export unexpectedly available')
            else:
                native=pool.payload_trusted(index)
                try:compare(native,ref['state'],'independent-supported-payloads')
                except ValueError:
                    write_json(out/f"payload-mismatch-{row['id']}-{index}.json",{'native':native,'reference':ref['state']});raise
                if index==0:
                    if ref['witness']['profile']!=row.get('payload_profile'):raise ValueError('Wrong payload witness profile')
                    counts['payload_witness_mutations']+=ref['witness']['changed']
                    counts['payload_preview_mons' if preview else 'payload_retained_mons']+=sum(p is not None for p in native['mons'])
                    counts['payload_team_sets']+=sum(len(t) for t in native['teams'])
        def forward(ref,row,index=0,preview=False):
            if row.get('patches'):
                compare(ref,None,'patched-forward-domain')
                if preview:return
                try:pool.forward_trusted(index)
                except ValueError:counts['forward_rejections']+=1
                else:raise ValueError('Patched forward export unexpectedly available')
            else:
                native=pool.forward_trusted(index);compare(native,ref['state'],'independent-forward-owners-tables-stage')
                if index==0:
                    if ref['witness']['profile']!=row.get('forward_profile'):raise ValueError('Wrong forward witness profile')
                    counts['forward_witness_rejections']+=ref['witness']['changed']
                    counts['forward_table_values']+=sum(len(t) for t in native['actions']['tables'].values())
        def stream(ref,row,index=0,stage='boundary'):
            expected=ref.get('gen5')
            if expected is None:
                if row.get('chance_mode','legacy')!='legacy':raise ValueError('Missing continuous RNG state')
                expected={'schema':'native-gen5-stream-v1','enabled':False}
            native=pool.stream_trusted(index);compare(native,expected,'complete-continuous-gen5-stream')
            if expected['enabled']:
                if index:counts['gen5_restored_boundaries']+=1
                else:
                    counts['gen5_'+('previews' if stage=='preview' else 'entries' if stage=='entry' else 'boundaries')]+=1
                    if stage=='boundary':counts['gen5_words']=max(counts['gen5_words'],native['position'])
            else:counts['legacy_stream_checks']+=1
        def chance(ref,row,index=0,stage='boundary',skip=0):
            if row.get('patches'):
                compare(ref,None,'patched-chance-domain')
                if stage=='preview':return
                for export in (pool.startup_chance_trusted,pool.semantic_chance_trusted):
                    try:export(index)
                    except ValueError:counts['chance_rejections']+=1
                    else:raise ValueError('Patched complete chance export available')
                return
            native={'startup':pool.startup_chance_trusted(index),'semantic':None if stage=='preview' else pool.semantic_chance_trusted(index)}
            try:compare(native,ref['state'],'independent-startup-and-semantic-chance')
            except ValueError:
                write_json(out/f"chance-mismatch-{row['id']}-{index}.json",{'native':native,'reference':ref});raise
            if index==0:
                counts['chance_'+('previews' if stage=='preview' else 'entries' if stage=='entry' else 'boundaries')]+=1
                counts['chance_witness_rejections']+=ref['witness']['rejected']
                if ref['witness']['profile']!=row.get('chance_profile'):raise ValueError('Wrong chance witness')
                draws=native['startup']['draws']
                if stage=='preview':counts['startup_constructor_words']+=len(draws)
                if stage=='entry':
                    omitted=set(range(12))-{s*6+x for s in range(2) for x in row['bring'][s*4:s*4+4]}
                    counts['startup_omitted_words']+=sum(t['phase']=='constructor' and t['uid'] in omitted for t in draws)
                    counts['startup_entry_words']+=sum(t['phase']=='entry' for t in draws)
                    counts['startup_max_words']=max(counts['startup_max_words'],len(draws))
                    for t in draws:startup_roles[t['role']]=startup_roles.get(t['role'],0)+1
                if stage=='boundary':
                    counts['semantic_prefix_words']+=len(native['semantic'])
                    for t in native['semantic'][skip:]:semantic_roles[t['role']]=semantic_roles.get(t['role'],0)+1
        def dependencies(ref,row,index=0,preview=False):
            if row.get('patches'):
                compare(ref,None,'patched-dependencies-domain')
                if preview:return
                try:pool.dependencies_trusted(index)
                except ValueError:counts['dependencies_rejections']+=1
                else:raise ValueError('Patched dependencies unexpectedly available')
            else:
                compare(pool.dependencies_trusted(index),ref['state'],'complete-static-dependencies')
                if index==0:counts['dependency_witness_rejections']+=ref['witness']['changed']
        def logging(ref,row,index=0,preview=False):
            if row.get('patches'):
                compare(ref,None,'patched-logging-domain')
                if preview:return
                try:pool.logging_trusted(index)
                except ValueError:counts['logging_rejections']+=1
                else:raise ValueError('Patched logging unexpectedly available')
            else:
                native=pool.logging_trusted(index)
                try:compare(native,ref['state'],'complete-raw-protocol-and-cursor')
                except ValueError:
                    write_json(out/f"logging-mismatch-{row['id']}-{index}.json",{'native':native,'reference':ref['state']});raise
                if index==0:
                    counts['logging_witness_rejections']+=ref['witness']['rejected'];counts['timestamp_witness_mutations']+=ref['witness']['timestamps']
                    counts['logging_prefix_lines']+=len(native['lines']);old=logging_audits.get(row['id'],{})
                    for k in ('event_calls','submissions','flushes'):counts['logging_'+k]+=ref['audit'][k]-old.get(k,0)
                    for k in ('max_backlog','max_submission_lines'):counts['logging_'+k]=max(counts['logging_'+k],ref['audit'][k])
                    logging_audits[row['id']]=ref['audit']
        def queue(ref,row,index=0,preview=False):
            if row.get('patches'):
                compare(ref,None,'patched-queue-domain')
                if preview:return
                try:pool.queue_trusted(index)
                except ValueError:counts['queue_rejections']+=1
                else:raise ValueError('Patched complete queue unexpectedly available')
            else:
                native=pool.queue_trusted(index)
                try:compare(native,ref['state'],'independent-complete-typed-queue')
                except ValueError:
                    write_json(out/f"queue-mismatch-{row['id']}-{index}.json",{'native':native,'reference':ref['state']});raise
                if index==0:
                    if ref['witness']['profile']!=row.get('queue_profile'):raise ValueError('Wrong queue witness profile')
                    counts['queue_witness_rejections']+=ref['witness']['changed']
                    counts['queue_actions']+=len(native['actions'])
                    for action in native['actions']:
                        v=action['v'];kind=v['choice']['v']
                        counts['queue_'+kind+'_actions']+=1
                        if kind=='move':
                            counts['queue_struggle_actions']+=int(v['moveid']['v']=='struggle')
                            counts['queue_mega_choices']+=int(v.get('mega',{}).get('v') is True)
                            template=queue_templates[v['moveid']['v']]
                            counts['queue_modified_priorities']+=int(v['move']['v']['priority']!=template['v']['priority'])
        def callbacks(ref,row,index=0):
            if row.get('patches'):
                try:pool.callbacks_trusted(index)
                except ValueError:counts['callback_metadata_rejections']+=1
                else:raise ValueError('Patched callback metadata unexpectedly available')
            else:
                native=pool.callbacks_trusted(index)
                try:compare(native,ref,'callback-metadata')
                except ValueError:
                    write_json(out/f"callback-mismatch-{row['id']}-{index}.json",{'native':native,'reference':ref});raise
        def retention(ref,row,index=0):
            if row.get('patches'):
                try:pool.retention_trusted(index)
                except ValueError:counts['retention_rejections']+=1
                else:raise ValueError('Patched retention unexpectedly available')
            else:compare(pool.retention_trusted(index),ref,'retention')
        def components(ref,index=0):
            for side in range(2):compare(pool.side_components(index,side),ref[side],'side-components')
        def journals(ref,row,index=0):
            for side in range(2):
                if row.get('patches'):
                    try:pool.public_journal(index,side)
                    except ValueError:counts['patched_journal_rejections']+=1
                    else:raise ValueError('Patched journal unexpectedly available')
                else:
                    native=pool.public_journal(index,side)
                    try:compare(native,ref[side],'public-journal')
                    except ValueError:
                        write_json(out/f"journal-mismatch-{row['id']}-{index}-{side}.json",{'native':native,'reference':ref[side]});raise
                    if index==0:counts['journal_sides']+=1
        for row,ref in zip(schedule['games'],refs,strict=True):
            try:
                reset(pool,row)
                stream(ref['preview'],row,stage='preview');chance(ref['preview']['chance'],row,stage='preview')
                dependencies(ref['preview']['dependencies'],row,preview=True);logging(ref['preview']['logging'],row,preview=True)
                if not row.get('patches'):counts['dependencies_previews']+=1;counts['logging_previews']+=1
                queue(ref['preview']['queue'],row,preview=True)
                if not row.get('patches'):counts['queue_previews']+=1
                forward(ref['preview']['forward'],row,preview=True)
                if not row.get('patches'):counts['forward_previews']+=1
                payload(ref['preview']['payload'],row,preview=True)
                if not row.get('patches'):counts['payload_previews']+=1
                constructor(ref['preview']['constructor'],row,preview=True)
                if not row.get('patches'):counts['constructor_previews']+=1
                transport(ref['preview']['transport'],row,preview=True)
                if not row.get('patches'):counts['transport_previews']+=1
                for side in range(2):
                    compare(pool.preview_view(0,side),ref['preview']['views'][side],'preview-dto')
                    compare(pool.preview_actor(0,side).as_json(),reference_actor(ref['preview']['actors'][side]),'preview-actor')
                    compare(pool.preview_actor(0,side).as_json(),project_actor(ref['preview']['views'][side],pool.dex).as_json(),'independent-python-preview-actor')
                    counts['preview_actor_sides']+=1
                state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
                for patch in row.get('patches',[]):pool.patch_trusted(0,patch)
                state=pool.state_trusted(0)
                for side in range(2) if not row.get('patches') else ():
                    native=pool.preview_actor(0,side).as_json()
                    compare(pool.preview_view(0,side),ref['initial']['views'][side],'entry-dto')
                    compare(native,reference_actor(ref['initial']['actors'][side]),'independent-js-entry-actor')
                    compare(native,project_actor(ref['initial']['views'][side],pool.dex).as_json(),'independent-python-entry-actor')
                    counts['entry_actor_sides']+=1
                omissions(ref['initial']['omissions'],row)
                if not row.get('patches'):counts['omission_entries']+=1
                stream(ref['initial'],row,stage='entry');chance(ref['initial']['chance'],row,stage='entry')
                dependencies(ref['initial']['dependencies'],row);logging(ref['initial']['logging'],row)
                if not row.get('patches'):counts['dependencies_entries']+=1;counts['logging_entries']+=1
                queue(ref['initial']['queue'],row)
                if not row.get('patches'):counts['queue_entries']+=1
                forward(ref['initial']['forward'],row)
                if not row.get('patches'):counts['forward_entries']+=1
                payload(ref['initial']['payload'],row)
                if not row.get('patches'):counts['payload_entries']+=1
                constructor(ref['initial']['constructor'],row)
                if not row.get('patches'):counts['constructor_entries']+=1
                transport(ref['initial']['transport'],row)
                if not row.get('patches'):counts['transport_entries']+=1
                controls(ref['initial']['control'],row)
                if not row.get('patches'):counts['control_entries']+=1
                retention(ref['initial']['retention'],row)
                if not row.get('patches'):counts['retention_entries']+=1
                callbacks(ref['initial']['callbacks'],row)
                if not row.get('patches'):counts['callback_entries']+=1
                compare(pool.future_trusted(0),ref['initial']['future'],'future-entry');counts['future_entries']+=1
                components(ref['initial']['components']);counts['boundary_component_sides']+=2
                journals(ref['initial']['journals'],row)
                for n,step in enumerate(ref['boundaries']):
                    snap=pool.snapshot_trusted(0);pool.restore_trusted(1,snap);pool.free_snapshot(snap)
                    compare(pool.future_trusted(0,1),pool.future_trusted(1,1),'complete-raw-snapshot-before');
                    state_before_phase=state['core']['roster']['phase'];prior_trace_length=len(pool.future_trusted(0,2))
                    revision=state['core']['roster']['revision'];state=pool.step_diagnostic(0,step['choices'],revision)
                    clone=pool.step_diagnostic(1,step['choices'],revision)
                    expected=max((t['occurrence']+1 for t in step['trace'] if t.get('channel')==10),default=0)
                    compare(counter(pool.handle,0),expected,'callback-draw-count');compare(counter(pool.handle,1),expected,'snapshot-callback-draw-count');counts['callback_draw_boundaries']+=1
                    compare(state,clone,'snapshot-state');compare(pool.history_trusted(0),pool.history_trusted(1),'snapshot-history')
                    compare(compare_state(projection(state,pool.ids['moves']['struggle']),step['state']),None,'trusted-projection')
                    components(step['components']);components(step['components'],1)
                    journals(step['journals'],row);journals(step['journals'],row,1)
                    compare(pool.rewards_diagnostic(0),step['rewards'],'rewards');compare(pool.rewards_diagnostic(1),step['rewards'],'snapshot-rewards')
                    compare(pool.rewards_diagnostic(0),[0,0],'duplicate-reward')
                    future=pool.future_trusted(0)
                    compare(future,step['future'],'canonical-future-extension')
                    compare(pool.future_trusted(1),future,'snapshot-future-extension');counts['future_boundaries']+=1
                    compare(pool.future_trusted(0,1),pool.future_trusted(1,1),'complete-raw-snapshot-after');counts['raw_snapshot_states']+=1
                    omissions(step['omissions'],row)
                    if not row.get('patches'):counts['omission_boundaries']+=1
                    stream(step,row);stream(step,row,1)
                    chance(step['chance'],row,skip=prior_trace_length if state_before_phase!=1 else 0);chance(step['chance'],row,1)
                    dependencies(step['dependencies'],row);dependencies(step['dependencies'],row,1);logging(step['logging'],row);logging(step['logging'],row,1)
                    if not row.get('patches'):counts['dependencies_boundaries']+=1;counts['logging_boundaries']+=1
                    queue(step['queue'],row);queue(step['queue'],row,1)
                    if not row.get('patches'):counts['queue_boundaries']+=1
                    forward(step['forward'],row);forward(step['forward'],row,1)
                    if not row.get('patches'):counts['forward_boundaries']+=1
                    payload(step['payload'],row);payload(step['payload'],row,1)
                    if not row.get('patches'):counts['payload_boundaries']+=1
                    constructor(step['constructor'],row);constructor(step['constructor'],row,1)
                    if not row.get('patches'):counts['constructor_boundaries']+=1
                    transport(step['transport'],row);transport(step['transport'],row,1)
                    if not row.get('patches'):counts['transport_boundaries']+=1
                    controls(step['control'],row);controls(step['control'],row,1)
                    if not row.get('patches'):counts['control_boundaries']+=1
                    retention(step['retention'],row);retention(step['retention'],row,1)
                    if not row.get('patches'):counts['retention_boundaries']+=1
                    callbacks(step['callbacks'],row);callbacks(step['callbacks'],row,1)
                    if not row.get('patches'):counts['callback_boundaries']+=1
                    continued=state_before_phase!=1
                    trace=[{k:t[k] for k in ('channel','occurrence','word')} for t in step['trace'] if 'channel' in t]
                    compare(pool.future_trusted(0,2),trace,'ordered-post-entry-chance')
                    compare(pool.future_trusted(1,2),trace,'snapshot-ordered-post-entry-chance')
                    counts['ordered_chance_boundaries']+=1;counts['chance_words']+=len(trace);counts['unique_post_entry_words']+=len(trace)-(prior_trace_length if continued else 0)
                    for side in range(2):
                        if row.get('patches'):
                            for index in (0,1):
                                for export in (pool.preview_actor,pool.preview_view):
                                    try:export(index,side)
                                    except ValueError:counts['late_actor_rejections']+=1
                                    else:raise ValueError('Patched full actor unexpectedly available')
                        else:
                            view=pool.preview_view(0,side);native=pool.preview_actor(0,side).as_json()
                            try:
                                compare(view,step['views'][side],'full-dto')
                                compare(native,reference_actor(step['actors'][side]),'independent-js-actor')
                                compare(native,project_actor(step['views'][side],pool.dex).as_json(),'independent-python-actor')
                                compare(pool.preview_view(1,side),view,'snapshot-dto')
                                compare(pool.preview_actor(1,side).as_json(),native,'snapshot-actor')
                            except ValueError:
                                write_json(out/f"actor-mismatch-{row['id']}-{n}-{side}.json",{'native_view':view,'reference_view':step['views'][side],'native_actor':native,'reference_actor':step['actors'][side]});raise
                            counts['full_dto_sides']+=1;counts['full_actor_sides']+=1;counts['snapshot_actor_sides']+=1
                    counts['projected_boundaries']+=1;counts['boundary_component_sides']+=2;counts['snapshots']+=1
                if row['cap']:
                    if row.get('diagnostic_prefix'):
                        if bool(ref['complete'])!=(state['core']['roster']['phase']==4):raise ValueError('Prefix terminal mismatch')
                        counts['legal_prefixes']+=1
                    else:
                        if not ref['complete'] or state['core']['roster']['phase']!=4:raise ValueError('Incomplete diagnostic game')
                        counts['complete_diagnostic_games']+=1
                if not row.get('patches'):counts['journal_events']+=sum(len(pool.public_journal(0,s)['events']) for s in range(2))
                hashes.append(digest({'entry':ref['initial']['views'],'components':pool.side_components(0,0),'state':state,'history':pool.history_trusted(0)}))
            except ValueError as exc:errors.append({'case':row['id'],'error':str(exc)})
    seconds=time.perf_counter()-start;write_json(out/'errors.json',errors)
    for name in SOURCES:
        if file_hash(ROOT/name)!=source_hashes[name]:raise ValueError('Source changed during campaign: '+name)
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    payload={'schema':'native-continuous-gen5-run-v1','startup_roles':startup_roles,'semantic_roles':semantic_roles,'build':{'path':str(build_path.resolve()),'sha256':file_hash(build_path)},
        'certificate':{'path':str(certificate_path.resolve()),'sha256':file_hash(certificate_path)},'per_game_sequence_sha256':hashes,**counts,'errors':len(errors),'native_check_seconds':seconds,'native_sequence_sha256':digest(hashes),
        'native_training_teams_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured',
        'comparison_scope':'Opt-in original continuous Gen5 cursor/position/complete word sequence and restored continuation, with legacy mode still available; Independent complete constructor/entry Gen5 transitions including omitted preview samples, original half-open semantic ranges/results and roles, RNG ownership guards; Complete selected static graph fingerprint and guarded values/cache/callable identities, exact raw protocol with wall-clock normalization only and independently reconstructed sentLogPos; Complete typed action/Move values and property presence, captured queue/Move/Array methods and callbacks, owned data/refs and explicit accepted-boundary kinds; Captured forward owners/effective methods, complete action tables, source-bound installed dispatcher identities and restored private context; Complete source sets/slots and supported canonical effects at preview/entry/later/restored boundaries, exact key/type/alias guards, source-bound normal forms and faint-history witnesses; Independent constructor/dynamic primitives at all previews/retained/restored boundaries, exact intrinsic/back-reference/inactive-cache guards and typed witnesses; Complete raw requests and static identities at preview/entry/every later and restored boundary, guarded constructor/output context and step-local move-cursor read-before-overwrite audit; Independent native switch/request control plus source-bound constants/reset/overwrite arguments and counterfactual witnesses; Concrete history/cache omission guards and optional counterfactual perturbations; Independent retained base stats/types/PP, Mega capability and roster counts, native consistency and key/type drift guards; Native callback/effect sources/order/startup, original queue targets and residual progress; canonical extension (partial future contract), complete raw native snapshot equality, ordered post-entry chance; complete P2 DTOs and independent native/JS/Python actors through terminal, full journals/components/trusted projection and snapshot actors; patched full exports reject',
        'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json')
    print(json.dumps({k:v for k,v in payload.items() if k not in ('artifacts','per_game_sequence_sha256')}))
    if errors:print(json.dumps(errors[:3]))
    if errors or counts['complete_diagnostic_games']!=games:raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True)
    p.add_argument('--games',type=int,default=64);p.add_argument('--entry-cases',type=int,default=256)
    p.add_argument('--schedule',type=Path)
    p.add_argument('--certificate',type=Path,default=ROOT/'tmp/selfplay-p3l-proof-final-02/run-manifest.json')
    p.add_argument('--reference-run',type=Path)
    a=p.parse_args();check(a.out,a.build,a.games,a.entry_cases,a.schedule,a.certificate,a.reference_run)
