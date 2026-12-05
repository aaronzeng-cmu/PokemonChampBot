"""Compose source-bound arguments; readiness is distinct from independent review."""
from pathlib import Path
import copy,re
from .closed_driver import strict_json
from .provenance import digest,file_hash
from .omissions import core_read_sites
from .retention import audit_contract
from .prng_closure import limb_argument,range_argument,conditional_pushforward
from .flinch_flow import check_flow
ROOT=Path(__file__).resolve().parents[3]
PROOFS=[f'F{i}' for i in range(8)]+[f'R{i}' for i in range(5)]

def validate_capture(capture,contract,build):
    if contract['schema']!='connected-source-argument-v1' or contract['review_status']!='pending_independent_review' or contract['conditional_iid_claim'] is not False or contract['admission'] is not False or contract['complete_supported_domain_contract'] is not False:raise ValueError('Source argument cannot self-approve admission/IID')
    if contract['engine_manifest_sha256']!=build['engine']['manifest_sha256'] or contract['cohort_sha256']!=build['artifacts']['cohort.json']['sha256'] or digest(capture['closure'])!=contract['closure_sha256']:raise ValueError('Exact source domain changed')
    if {k:digest(v) for k,v in capture['functions'].items()}!=contract['functions_sha256'] or capture['moves']!=contract['moves']:raise ValueError('Original source functions/moves changed')
    resolved={k:{n:v for n,v in row.items() if n!='beforeMove'} for k,row in capture['conditions'].items()}
    if resolved!=contract['conditions'] or [resolved[k]['priority'] for k in ('frz','flinch','par')]!=[10,8,1] or resolved['flinch']['duration']!=1:raise ValueError('BeforeMove/residual order changed')
    moves=capture['moves']
    if {k:row['secondaryFlinch'] for k,row in moves.items() if row['secondaryFlinch']}!={'fakeout':[100]} or [k for k,row in moves.items() if row['selfSwitch']]!=['partingshot'] or {k for k,row in moves.items() if row['defrost']}!={'scald','flareblitz'}:raise ValueError('New flinch/pivot/defrost mechanic')
    if any(row['forceSwitch'] or row['beforeTurn'] or row['beforeMove'] or row['multihit']!=1 or row['multiaccuracy'] or row['ohko'] for row in moves.values()):raise ValueError('Unclassified indirect/conditional move path')
    functions=capture['closure']['functions']
    consumers=[(f['kind'],f['effect'],f['path']) for f in functions if any(x in f['body'] for x in ('random(', 'randomChance(', '.sample(', '.shuffle(', '.prng'))]
    if consumers!=[('abilities','static','onDamagingHit'),('conditions','frz','onBeforeMove'),('conditions','par','onBeforeMove'),('conditions','stall','onStallMove'),('scripts','current','actions.hitStepMoveHitLoop')]:raise ValueError('Unclassified selected callback chance consumer')
    if any(re.search(r'on\w*Flinch$',f['path']) for f in functions):raise ValueError('Unclassified Flinch callback')
    proofs=contract['proofs']
    if [p['id'] for p in proofs]!=PROOFS:raise ValueError('Incomplete connected proof cases')
    reached=set()
    for proof in proofs:
        if not proof['cases'] or not proof['topic'] or not set(proof['requires'])<=reached or not all(k in capture['functions'] for k in proof['original_functions']):raise ValueError('Unconnected source argument')
        reached.add(proof['id'])
    for name,sha in contract['sources'].items():
        if file_hash(ROOT/name)!=sha:raise ValueError('Proof premise source changed: '+name)
    sites=core_read_sites(Path(build['engine_root']),['prng','prngSeed']);actual={}
    for row in sites:actual.setdefault(Path(row['file']).name+':'+row['method'],[]).append(row)
    expected={Path(rows[0]['file']).name+':'+rows[0]['method']:rows for rows in contract['prng_read_sites']}
    if actual!=expected or set(actual)!=set(contract['prng_read_methods']):raise ValueError('Unclassified PRNG/seed reader')
    return {'source_proofs':len(proofs),'selected_callback_functions':len(functions),'original_core_functions':len(capture['functions']),'prng_core_sites':len(sites),'conditional_iid_claim':False,'read_methods':contract['prng_read_methods']}

def audit_erasure(build):
    from scripts.build_selfplay_flinch_audit import FOUNDATION,EDITS
    from scripts.audit_selfplay_admission import verify_manifest
    base=verify_manifest(FOUNDATION);runtime=[];all_occurrences=[]
    for n,r in base['artifacts'].items():
        if '/' in n or not n.endswith('.rs'):continue
        source=Path(r['path']).read_text(encoding='utf-8-sig');actual=Path(build['artifacts'][n]['path']).read_text(encoding='utf-8-sig')
        if n in EDITS:
            for old,new in EDITS[n]:
                if source.count(old)!=1:raise ValueError('P3aa erase transform drift')
                source=source.replace(old,new)
        elif n=='combined.rs':source+='\ninclude!("flinch_audit.rs");\n'
        if source!=actual:raise ValueError('Unexpected P3aa runtime change: '+n)
        runtime.append(n)
    for n,r in build['artifacts'].items():
        if '/' in n or not n.endswith('.rs'):continue
        # Inventory ALL lines, including tests and includes; never truncate a
        # runtime file at its first test module or miss later includes/readers.
        for i,line in enumerate(Path(r['path']).read_text(encoding='utf-8-sig').splitlines(),1):
            if any(x in line for x in ('flinch_audit','.fa_event(','.fa_mon(')):
                kind='test' if '#[test]' in line else 'include' if 'include!' in line else 'declaration' if 'struct Dispatch' in line else 'audit_output'
                all_occurrences.append({'file':n,'line':i,'kind':kind,'text':line.strip()})
    # Existing same-typed implementation is bound, not interpreted by a novel
    # general Rust parser. The human argument in R4 covers every runtime line.
    if {r['file'] for r in all_occurrences if r['kind']=='audit_output'}!={'battle_core.rs','battle_loop.rs','flinch_audit.rs'}:raise ValueError('Unclassified native audit reader')
    field=Path(build['artifacts']['flinch_audit.rs']['path'])
    if field.read_bytes()!=(ROOT/'tools/selfplay_general/flinch_audit.rs').read_bytes():raise ValueError('Audit implementation drift')
    return {'erasure_to':{'path':str(FOUNDATION),'sha256':file_hash(FOUNDATION)},'unchanged_or_exactly_transformed_native_files':len(runtime),'all_audit_occurrences':all_occurrences,'maximum_events_per_valid_atomic_step':12,'output_only_source_argument':'R4','implicit_readers':['owned Clone','diagnostic Debug','diagnostic PartialEq'],'formal_rust_noninterference_proof':False,'resource_exhaustion_equivalence_claim':False}

def candidate_decisions(build):
    original=copy.deepcopy(strict_json(Path(build['artifacts']['reference-decisions.json']['path'])))
    unresolved=[(g,k) for g,keys in original['keys'].items() for k,v in keys.items() if 'unresolved' in v]
    if unresolved!=[('battle','prng'),('battle','prngSeed')]:raise ValueError('Unexpected prior reference decisions')
    original['keys']['battle']['prng']='candidate_connected_exact_constructor_entry_and_continuous_seed_law:R0-R3'
    original['keys']['battle']['prngSeed']='candidate_immutable_starting_seed_metadata_and_closed_driver:R0-R3'
    original['remaining_unresolved']=0;original['review_status']='pending_independent_review';original['admission']=False;original['complete_supported_domain_contract']=False
    inventory=audit_contract(build,strict_json(Path(build['artifacts']['gen5-retention-contract.json']['path'])))
    if (inventory['types'],inventory['fields'])!=(18,141):raise ValueError('Current native retained closure changed')
    rows=[]
    for row in inventory['rows']:
        key=row['type']+'.'+row['field'];argument='prior compared causal state / source-bound omission decisions and owned clone:R3'
        if key in ('PreviewState.seed','PreviewState.construction_rng','PreviewState.gender_draws','Dispatch.gen5','PreviewEnv.continuous') or row['type']=='Gen5Stream':argument='exact constructor/entry and continuous owned seed/word law:R0-R3'
        if key=='Dispatch.flinch_audit':argument='output-only field erases from mechanics and draws:R4'
        rows.append({'type':row['type'],'field':row['field'],'prior_comparison':row['comparison'],'connected_argument':argument,'review_status':'pending_independent_review'})
    return original,{'types':18,'fields':141,'rows':rows,'claim':'Composed source argument and exact lexical/type binding; independent review required, not a machine-checked relational simulator theorem','complete_supported_domain_contract':False,'admission':False}

def evaluate(capture,contract,build):
    checked=validate_capture(capture,contract,build);flow=check_flow()
    if not flow['conditional_model_pass']:raise ValueError('Connected flinch flow counterexample')
    controls={k:check_flow(**{k:False})['counterexample'] for k in ('switches_first','pivot_block','forced_slots_only','expire')}
    if any(v is None for v in controls.values()):raise ValueError('Flinch proof premise negative control is vacuous')
    original,native=candidate_decisions(build)
    return {'schema':'connected-source-argument-evidence-v1','validation':checked,'flinch_model':flow,'negative_controls':controls,'integer_generator':limb_argument(),'integer_ranges':range_argument(),'conditional_simulation_argument':conditional_pushforward(),'audit_erasure':audit_erasure(build),'original_candidate_decisions':original,'native_candidate_decisions':native,'source_argument_candidate_ready':True,'review_status':'pending_independent_review','complete_supported_domain_contract':False,'native_training_teams_admitted':0,'admission_games':0,'admission_boundaries':0}
