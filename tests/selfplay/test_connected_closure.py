"""Connected source premises, nonvacuous control model and original RNG arithmetic."""
import copy,ctypes as C,json,random,subprocess,shutil
from pathlib import Path
from functools import lru_cache
import pytest
from src.doubles.selfplay.flinch_flow import check_flow,before_move
from src.doubles.selfplay.connected_closure import validate_capture,candidate_decisions,audit_erasure
from src.doubles.selfplay.prng_closure import limb_argument,source_limb_next,range_argument
from src.doubles.selfplay.protect_transitions import words
from src.doubles.selfplay.gen5 import NativeGen5Pool
ROOT=Path(__file__).resolve().parents[2];BUILD=ROOT/'tmp/selfplay-p3aa-build-02/build-manifest.json'
@lru_cache(maxsize=1)
def data():return [json.loads(p.read_text()) for p in (ROOT/'tmp/selfplay-p3ac-closure-01/original-sources.json',ROOT/'config/selfplay/connected_contract.json',BUILD)]

@pytest.fixture
def archived_premises(tmp_path,monkeypatch):
    """Historical proof checks its exact source capsule, never the repaired tree."""
    from src.doubles.selfplay import connected_closure as closure
    from src.doubles.selfplay.provenance import file_hash
    for name,sha in data()[1]['sources'].items():
        candidates=[ROOT/'tmp/selfplay-p3ac-closure-01/source'/name,BUILD.parent/'source'/name,ROOT/name]
        source=next(p for p in candidates if p.is_file() and file_hash(p)==sha)
        target=tmp_path/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        assert file_hash(target)==sha
    monkeypatch.setattr(closure,'ROOT',tmp_path)

def test_exhaustive_abstract_turn_invariant():
    r=check_flow();assert r['conditional_model_pass'] and r['abstract_states']==23733 and r['templates']==256
    assert r['edges']['terminal_before_residual_with_live_flinch']>0 and r['edges']['pivot_interruption']>0 and r['edges']['application_existing']>0
@pytest.mark.parametrize('premise,kind',[('switches_first','living_flinched_voluntary_switch'),('pivot_block','living_flinched_pivot'),('forced_slots_only','living_flinched_forced_switch'),('expire','ordinary_request_retains_flinch')])
def test_each_essential_premise_has_counterexample(premise,kind):
    r=check_flow(**{premise:False});assert not r['conditional_model_pass'] and r['counterexample']['kind']==kind

@pytest.mark.parametrize('move',['scald','flareblitz'])
def test_flinch_preserves_frozen_self_defrost_state(move):
    r=before_move('frz',2,True,True,True,True);assert r=={'cant':'flinch','status':'frz','time':2,'draws':[],'pp_spent':False}
@pytest.mark.parametrize('success,cant,status,time',[(False,'frz','frz',1),(True,'flinch','',0)])
def test_ordinary_freeze_precedes_flinch(success,cant,status,time):
    r=before_move('frz',2,False,success,True,False);assert (r['cant'],r['status'],r['time'],r['draws'],r['pp_spent'])==(cant,status,time,['thaw'],False)
def test_forced_thaw_and_paralysis_zero_draw_cases():
    assert before_move('frz',1,False,False,True,False)['draws']==[]
    assert before_move('par',0,False,False,True,True)['draws']==[]

def test_exact_connected_source_premises(archived_premises):
    r=validate_capture(*data());assert (r['source_proofs'],r['selected_callback_functions'],r['original_core_functions'],r['prng_core_sites'])==(13,78,35,15)
@pytest.mark.parametrize('change',['missing_case','forward_dependency','function_body','move','priority','callback','reader','admission','iid'])
def test_source_argument_drift_rejects(change):
    cap,spec,b=copy.deepcopy(data())
    if change=='missing_case':spec['proofs'].pop(0)
    elif change=='forward_dependency':spec['proofs'][0]['requires']=['R4']
    elif change=='function_body':cap['functions']['Gen5.next']+=' '
    elif change=='move':cap['moves']['fakeout']['secondaryFlinch']=[30]
    elif change=='priority':cap['conditions']['flinch']['priority']=11
    elif change=='callback':cap['closure']['functions'].append({'kind':'abilities','effect':'steadfast','path':'onFlinch','body':'return 1;'})
    elif change=='reader':spec['prng_read_sites'].pop()
    elif change=='admission':spec['admission']=True
    elif change=='iid':spec['conditional_iid_claim']=True
    with pytest.raises(ValueError):validate_capture(cap,spec,b)

def test_prior_decisions_are_composed_in_new_overlay_only():
    old=json.loads((BUILD.parent/'reference-decisions.json').read_text());original,native=candidate_decisions(data()[2])
    assert old['remaining_unresolved']==2 and original['remaining_unresolved']==0 and native['fields']==141
    assert original['review_status']=='pending_independent_review' and not original['complete_supported_domain_contract']
def test_output_erasure_binds_all_runtime_occurrences(archived_premises):
    r=audit_erasure(data()[2]);assert r['maximum_events_per_valid_atomic_step']==12
    assert any(x['kind']=='include' for x in r['all_audit_occurrences']) and any(x['kind']=='test' for x in r['all_audit_occurrences'])
    assert not r['formal_rust_noninterference_proof']

def test_repaired_source_cannot_inherit_the_historical_proof():
    with pytest.raises(ValueError,match='Proof premise source changed: tools/selfplay_general/flinch_audit.rs'):
        validate_capture(*data())
    with pytest.raises(ValueError,match='Audit implementation drift'):
        audit_erasure(data()[2])

def test_repaired_export_still_erases_to_same_runtime_without_self_approval():
    build=json.loads((ROOT/'tmp/selfplay-p3ai-build-01/build-manifest.json').read_text())
    r=audit_erasure(build)
    assert r['maximum_events_per_valid_atomic_step']==12 and not r['formal_rust_noninterference_proof']
    assert r['output_only_source_argument']=='R4' and not build['native_training_teams_admitted']

def test_limb_bound_covers_original_unsigned_truncation():
    r=limb_argument();assert all(x['uint32_exact'] for x in r['limb_bounds'][:2])
    assert not r['limb_bounds'][2]['uint32_exact'] and r['limb_bounds'][2]['discard_safe']
    assert not r['conditional_iid_proved'] and int(r['entropy_obstruction']['seed_states'])<int(r['entropy_obstruction']['iid_three_word_tuples'])
def test_actual_original_native_and_independent_limb_words():
    rng=random.Random(2026101666);seeds=[[0]*4,[65535]*4]
    for limb in range(4):
        for v in (0,1,32767,32768,65534,65535):
            seed=[65535]*4;seed[limb]=v;seeds.append(seed)
    seeds += [[rng.randrange(65536) for _ in range(4)] for _ in range(64)]
    js="const {Gen5RNG}=require(process.argv[1]+'/dist/sim/prng');console.log(JSON.stringify(JSON.parse(process.argv[2]).map(s=>{const r=new Gen5RNG(s);return Array.from({length:32},()=>r.next());})));"
    proc=subprocess.run(['node','-e',js,data()[2]['engine_root'],json.dumps(seeds)],cwd=ROOT,capture_output=True,text=True);assert proc.returncode==0,proc.stderr
    original=json.loads(proc.stdout)
    with NativeGen5Pool(BUILD) as pool:
        for seed,source in zip(seeds,original,strict=True):
            state=(C.c_uint32*4)(*seed);out=(C.c_uint32*32)();assert pool.lib.pch_gen5(state,out,32)==0
            n=seed;copied=[]
            for _ in range(32):n,w=source_limb_next(n);copied.append(w)
            assert list(out)==source==copied==words(seed,32) and list(state)==n
@pytest.mark.parametrize('seed',[[True,0,0,0],[65536,0,0,0],[0,0,0]])
def test_limb_argument_rejects_non_seed_inputs(seed):
    with pytest.raises(ValueError):source_limb_next(seed)
def test_all_integer_ranges_cover_entire_word_domain():
    r=range_argument();assert len(r['widths'])==14 and set(r['partition_sizes'])=={1<<32} and not r['conditional_iid_proved']

def test_future_influence_supplement_has_concrete_live_reader_arguments():
    from src.doubles.selfplay.future_influence import evidence
    r=evidence(data()[2]);assert r['inherited_partial_fields']==27
    values={x['field']:x for x in r['rows']};assert values['NativeBattle.residual_done']['kind']=='causal_control'
    assert values['Dispatch.history']['kind']=='causal_history' and 'before BeforeMove' in values['CallbackState.move_source']['argument']
    assert not r['source_semantics_inferred_by_scanner'] and not r['complete_supported_domain_contract']
def test_future_influence_missing_field_cannot_hide_behind_zero_key_count():
    from src.doubles.selfplay.future_influence import evidence,ARGUMENTS
    missing=dict(ARGUMENTS);missing.pop('CallbackState.move_source')
    with pytest.raises(ValueError,match='Unclassified inherited'):evidence(data()[2],missing)

