"""Startup omissions, semantic bounds and tampering must not enter actors."""
import copy,ctypes as C,json,os,subprocess
from pathlib import Path
import pytest
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_preview import reset
from scripts.build_selfplay_chance import validate_contract
from src.doubles.selfplay.chance import NativeChancePool
from src.doubles.selfplay.retention import audit_contract
ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/os.environ.get('SELFPLAY_CHANCE_BUILD','tmp/selfplay-p3t-build-final-03/build-manifest.json')

@pytest.mark.parametrize('kind',['schema','roles','words','remaining','complete','admission','argument','paths','defaults','continuation'])
def test_incomplete_or_expanded_contract_rejects(kind):
    c=copy.deepcopy(json.loads((ROOT/'config/selfplay/chance_contract.json').read_text()))
    if kind=='schema':c['schema']='foreign'
    if kind=='roles':c['semantic_roles'].pop()
    if kind=='words':c['startup_max_words']=25
    if kind=='remaining':c['remaining_unresolved_reference_keys']=0
    if kind=='complete':c['complete_supported_domain_contract']=True
    if kind=='admission':c['admission']=True
    if kind=='argument':c['argument']=''
    if kind=='paths':c['source_paths']=[]
    if kind=='defaults':c['defaults']=''
    if kind=='continuation':c['remaining']=[]
    with pytest.raises(ValueError):validate_contract(c)

@pytest.fixture(scope='module')
def pool():
    with NativeChancePool(BUILD,2) as p:yield p

@pytest.fixture
def initial(pool):
    row=json.loads((ROOT/'tmp/selfplay-p3t-start-01/dev-schedule.json').read_text())['games'][0]
    reset(pool,row);return row

def test_owned_semantic_fields_are_classified(pool):
    b=verify_manifest(BUILD);contract=json.loads(Path(b['artifacts']['chance-retention-contract.json']['path']).read_text())
    inv=audit_contract(b,contract);assert (inv['types'],inv['fields'])==(17,135)
    assert {k for k,v in contract['types']['FutureDraw']['fields'].items() if v['comparison']=='independent_semantic_chance_trace'}=={'role','range_from','range_to'}
    assert b['remaining_unresolved_reference_keys']==2 and not b['complete_supported_domain_contract'] and b['native_training_teams_admitted']==0

def test_constructor_and_entry_are_readonly_with_full_original_seeds(pool,initial):
    before=pool.future_trusted(0,1);v=pool.startup_chance_trusted(0);assert before==pool.future_trusted(0,1)
    assert v['entry_seed'] is None and len(v['draws'])==pool.preview_state_trusted(0)['gender_draws']
    assert v['preview_seed']==pool.preview_state_trusted(0)['construction_rng']
    assert v['starting_seed']==','.join(map(str,initial['construction_seed']))
    pool.submit_preview_diagnostic(0,[initial['bring'][:4],initial['bring'][4:]],0)
    before=pool.future_trusted(0,1);entry=pool.startup_chance_trusted(0);assert before==pool.future_trusted(0,1)
    assert entry['draws'][:len(v['draws'])]==v['draws'] and entry['entry_seed'] is not None

def test_omitted_preview_words_change_cursor_if_skipped(pool,initial):
    v=pool.startup_chance_trusted(0);brought={s*6+x for s in range(2) for x in initial['bring'][s*4:s*4+4]}
    omitted=[t for t in v['draws'] if t['uid'] not in brought];assert omitted
    state=(C.c_uint32*4)(*initial['construction_seed']);words=(C.c_uint32*len(v['draws']))()
    assert pool.lib.pch_gen5(state,words,len(v['draws'])-1)==0
    assert list(state)!=v['preview_seed']
    # A valid original source mon can be omitted without deleting its draw.
    assert {t['uid'] for t in omitted}<=set(range(12))-brought

@pytest.mark.parametrize('index,expected',[(2,[22815,19980,30260,39474]),(4,[29963,1477,7808,27535])])
def test_terrain_change_consumption_matches_frozen_source_prefix(pool,index,expected):
    row=json.loads((ROOT/'tests/fixtures/selfplay_journal/repairs.json').read_text())['games'][index]
    reset(pool,row);pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
    actual=pool.startup_chance_trusted(0)
    assert actual['entry_seed']==expected
    assert any(t['role']=='entry-terrain' for t in actual['draws'])
    before=pool.future_trusted(0,1)
    assert pool.semantic_chance_trusted(0)==[]
    assert pool.future_trusted(0,2)  # Preserved synthetic entry bookkeeping.
    assert pool.future_trusted(0,1)==before

def test_chance_stays_outside_both_actor_boundaries(pool,initial):
    pool.submit_preview_diagnostic(0,[initial['bring'][:4],initial['bring'][4:]],0)
    def keys(value):
        if isinstance(value,dict):return set(value)|set().union(*(keys(v) for v in value.values()))
        if isinstance(value,list):return set().union(*(keys(v) for v in value)) if value else set()
        return set()
    for side in (0,1):
        actor=pool.preview_actor(0,side).as_json();context=json.loads(bytes(actor['observation']['context']))
        assert not ({'word','starting_seed','startup','semantic','construction_rng','prng'}&keys(pool.preview_view(0,side)))
        assert not ({'word','starting_seed','startup','semantic','construction_rng','prng'}&keys(context))

def test_preview_semantic_and_invalid_seed_calls_reject_without_mutation(pool,initial):
    before=pool.future_trusted(0,1)
    with pytest.raises(ValueError):pool.semantic_chance_trusted(0)
    bad=(C.c_uint32*4)(65536,0,0,0);out=(C.c_uint32*2)(3,4)
    assert pool.lib.pch_gen5(bad,out,2)==2 and list(bad)==[65536,0,0,0] and list(out)==[3,4]
    assert before==pool.future_trusted(0,1)

@pytest.mark.parametrize('word',[0,1,2147483647,2147483648,4294967294,4294967295])
@pytest.mark.parametrize('width',[1,2,3,4,8,16,24,100,729])
def test_range_boundaries_stay_in_original_half_open_interval(pool,word,width):
    value=C.c_uint32(999)
    assert pool.lib.pch_range(word,5,5+width,C.byref(value))==0
    assert 5<=value.value<5+width
    if word==0:assert value.value==5
    if word==4294967295:assert value.value==4+width

@pytest.mark.parametrize('a,z',[(0,0),(2,1),(0,2097153)])
def test_invalid_range_preserves_output(pool,a,z):
    value=C.c_uint32(999);assert pool.lib.pch_range(5,a,z,C.byref(value))==2 and value.value==999

HARNESS=r'''
const fs=require('fs'),{loadEngine,ReferenceBattle}=require('./scripts/selfplay_reference_env'),Q=require('./scripts/selfplay_chance_state');
const b=JSON.parse(fs.readFileSync(process.argv[1])),kind=process.argv[2],Sim=loadEngine(b.engine_root),cohort=JSON.parse(fs.readFileSync(b.artifacts['cohort.json'].path));
const capture=Q.beginStartup(Sim,b.engine_root),e=new ReferenceBattle(Sim,{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed:[1,2,3,4],information_mode:'ots'});capture.constructed(e);capture.enter(e);e.step(e.views().map(v=>({decision_id:v.request.decision_id,order:['r0','r1','r2','r3']})));const startup=capture.finish(e),p=e.battle.prng,r=p.rng;
let trace=[],calls=0;const next=()=>{const word=123456789;trace.push({channel:10,occurrence:calls++,word});return word;};r.next=next;Q.attachChance(e,startup,()=>trace,()=>10);
let o,k,v,getterCalls=0;
if(kind==='battle-owner'){o=e.battle;k='prng';v=Object.assign(Object.create(Object.getPrototypeOf(p)),p);}
if(kind==='rng-owner'){o=p;k='rng';v=new Proxy(r,{});}
if(kind==='seed-array'){o=r;k='seed';v=[...r.seed];}
if(kind==='seed-value'){o=r.seed;k='0';v=r.seed[0]^1;}
if(kind==='starting'){o=p;k='startingSeed';v='0,0,0,0';}
if(kind==='battle-seed'){o=e.battle;k='prngSeed';v='0,0,0,0';}
if(kind==='next'){o=r;k='next';v=new Proxy(next,{});}
if(kind==='random'){o=p;k='random';v=new Proxy(p.random,{});}
if(kind==='method'){o=p;k='getSeed';v=()=>r.seed.join(',');}
if(kind==='extra'){o=r;k='extra';v=undefined;}
if(kind==='battle-accessor'){o=e.battle;k='prng';}
if(kind==='rng-accessor'){o=p;k='rng';}
let rejected=false;
if(kind==='foreign'){try{p.random.call({rng:r},2);}catch(x){rejected=true;}if(calls)throw Error('Foreign receiver consumed');}
else if(kind==='direct-next'){r.next();try{Q.chanceState(e);}catch(x){rejected=true;}trace=[];calls=0;}
else{const old=Object.getOwnPropertyDescriptor(o,k);if(kind.endsWith('accessor'))Object.defineProperty(o,k,{configurable:true,enumerable:old.enumerable,get(){getterCalls++;return kind==='battle-accessor'?p:r;}});else Object.defineProperty(o,k,{value:v,writable:true,configurable:true,enumerable:old?.enumerable??true});
 try{Q.guardChance(e);}catch(x){if(!/^Unsupported (chance|dependencies) /.test(x.message))throw x;rejected=true;}finally{old?Object.defineProperty(o,k,old):delete o[k];}}
if(!rejected||getterCalls)throw Error('Tampering accepted or accessor executed');Q.guardChance(e);Q.closeChance(e);console.log(JSON.stringify({rejected,getterCalls,calls}));
'''
@pytest.mark.parametrize('kind',['battle-owner','rng-owner','seed-array','seed-value','starting','battle-seed','next','random','method','extra','battle-accessor','rng-accessor','foreign','direct-next'])
def test_rng_owner_descriptors_and_private_draws_reject_before_continuation(kind):
    r=subprocess.run(['node','-e',HARNESS,str(BUILD),kind],cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert r.returncode==0,r.stderr
    assert json.loads(r.stdout)['rejected'] is True
