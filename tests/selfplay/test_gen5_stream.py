"""Continuous generator isolation, cursor ownership and source guard regressions."""
import copy,ctypes as C,json,os,subprocess
from pathlib import Path
import pytest
from src.doubles.selfplay.gen5 import NativeGen5Pool,reset
from src.doubles.selfplay.retention import audit_contract
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_gen5 import validate_contract
ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/os.environ.get('SELFPLAY_GEN5_BUILD','tmp/selfplay-p3u-build-final-02/build-manifest.json')

@pytest.mark.parametrize('key,value',[('admission',True),('complete_supported_domain_contract',True),('modes',['gen5']),('source_argument','')])
def test_contract_cannot_expand_or_erase_arguments(key,value):
    c=json.loads((ROOT/'config/selfplay/gen5_contract.json').read_text());c[key]=value
    with pytest.raises(ValueError):validate_contract(c)

@pytest.fixture(scope='module')
def pool():
    with NativeGen5Pool(BUILD,2) as p:yield p

def row():return json.loads((ROOT/'tmp/selfplay-p3u-start-01/dev-schedule.json').read_text())['games'][0]
def select(p,index,r):return p.submit_preview_diagnostic(index,[r['bring'][:4],r['bring'][4:]],0)

def test_owned_layout_and_admission_stays_closed(pool):
    b=verify_manifest(BUILD);c=json.loads(Path(b['artifacts']['gen5-retention-contract.json']['path']).read_text());inv=audit_contract(b,c)
    assert (inv['types'],inv['fields'])==(18,140)
    assert b['remaining_unresolved_reference_keys']==2 and not b['complete_supported_domain_contract'] and b['native_training_teams_admitted']==0
    with pytest.raises(ValueError):pool.reset_training()

def test_opt_in_is_explicit_and_preview_only(pool):
    r=row();reset(pool,{**r,'chance_mode':'legacy'})
    assert pool.stream_trusted(0)=={'schema':'native-gen5-stream-v1','enabled':False}
    pool.enable_gen5_diagnostic(0);before=pool.future_trusted(0,1)
    with pytest.raises(ValueError):pool.enable_gen5_diagnostic(0)
    assert before==pool.future_trusted(0,1)
    select(pool,0,r);before=pool.future_trusted(0,1)
    with pytest.raises(ValueError):pool.enable_gen5_diagnostic(0)
    assert before==pool.future_trusted(0,1)

@pytest.mark.parametrize('r',[{'chance_mode':'unknown'},{'chance_mode':'gen5','patches':[{}]}])
def test_invalid_mode_rejects_before_native_reset(pool,r):
    reset(pool,row())
    before=pool.future_trusted(0,1)
    with pytest.raises(ValueError):reset(pool,r)
    assert before==pool.future_trusted(0,1)

def test_preview_and_entry_cursor_export_are_readonly(pool):
    r=row();reset(pool,r);s=pool.stream_trusted(0);p=pool.preview_state_trusted(0)
    assert s['cursor']==p['construction_rng'] and s['position']==p['gender_draws'] and s['entry_seed'] is None
    select(pool,0,r);before=pool.future_trusted(0,1);s=pool.stream_trusted(0)
    assert s['cursor']==s['entry_seed'] and not s['post_entry_words'] and pool.semantic_chance_trusted(0)==[]
    assert before==pool.future_trusted(0,1)

def test_continuous_rng_ignores_legacy_coupling_seed(pool):
    r=row()
    for index,coupled in enumerate((42,123456)):
        pool.reset_preview_diagnostic(index,r['construction_seed'],coupled,r['teams'],r['permutations'],r['mode']);pool.enable_gen5_diagnostic(index);select(pool,index,r)
    ref=json.loads((ROOT/'tmp/selfplay-p3u-dev-check-01/reference.jsonl').open().readline())
    for step in ref['boundaries'][:5]:
        for index in (0,1):pool.step_diagnostic(index,step['choices'],pool.state_trusted(index)['core']['roster']['revision'])
        assert pool.stream_trusted(0)==pool.stream_trusted(1)
        for side in (0,1):assert pool.preview_actor(0,side).as_json()==pool.preview_actor(1,side).as_json()
    assert pool.state_trusted(0)['core']['seed']!=pool.state_trusted(1)['core']['seed']

def test_snapshot_owns_cursor_and_word_history(pool):
    r=row();reset(pool,r);select(pool,0,r);snap=pool.snapshot_trusted(0);pool.restore_trusted(1,snap);pool.free_snapshot(snap)
    ref=json.loads((ROOT/'tmp/selfplay-p3u-dev-check-01/reference.jsonl').open().readline());initial=pool.stream_trusted(1)
    step=ref['boundaries'][0];revision=pool.state_trusted(0)['core']['roster']['revision'];pool.step_diagnostic(0,step['choices'],revision)
    assert pool.stream_trusted(1)==initial and pool.stream_trusted(0)!=initial
    pool.step_diagnostic(1,step['choices'],revision)
    assert pool.stream_trusted(0)==pool.stream_trusted(1)==step['gen5']
    assert pool.future_trusted(0,1)==pool.future_trusted(1,1)

def test_rng_data_excluded_from_actor(pool):
    r=row();reset(pool,r);select(pool,0,r)
    for side in (0,1):
        context=bytes(pool.preview_actor(0,side).as_json()['observation']['context']).decode()
        for key in ('post_entry_words','starting_seed','entry_seed','native-gen5-stream','construction_rng'):assert key not in context

def test_rejected_action_rolls_back_generator_and_history(pool):
    r=row();reset(pool,r);select(pool,0,r);before=pool.future_trusted(0,1)
    bad=[{'kind':1,'slot':999,'target':0,'mega':0}]*4
    with pytest.raises(ValueError):pool.step_diagnostic(0,bad,1)
    assert before==pool.future_trusted(0,1)

HARNESS=r'''
const fs=require('fs'),Q=require('./scripts/selfplay_gen5_state'),T=require('./scripts/selfplay_chance_state'),{loadEngine,ReferenceBattle}=require('./scripts/selfplay_reference_env');
const build=JSON.parse(fs.readFileSync(process.argv[1])),kind=process.argv[2],Sim=loadEngine(build.engine_root),cohort=JSON.parse(fs.readFileSync(build.artifacts['cohort.json'].path));
const cap=T.beginStartup(Sim,build.engine_root),e=new ReferenceBattle(Sim,{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed:[1,2,3,4],information_mode:'cts'});cap.constructed(e);cap.enter(e);e.step(e.views().map(v=>({decision_id:v.request.decision_id,order:['r0','r1','r2','r3']})));const startup=cap.finish(e);let trace=[],count=0;const p=e.battle.prng,r=p.rng,seed=r.seed;
Q.attachGen5(e,startup,()=>trace,()=>10,word=>trace.push({channel:10,occurrence:count++,word}));
let o,k,value,getters=0;
if(kind==='owner'){o=e.battle;k='prng';value=Object.assign(Object.create(Object.getPrototypeOf(p)),p);}
if(kind==='seed'){o=r;k='seed';value=[...r.seed];}
if(kind==='value'){o=r.seed;k='0';value=r.seed[0]^1;}
if(kind==='next'){o=r;k='next';value=new Proxy(r.next,{});}
if(kind==='frame'){o=Object.getPrototypeOf(r);k='nextFrame';value=new Proxy(r.nextFrame,{});}
if(kind==='math'){o=Math;k='floor';value=new Proxy(Math.floor,{});}
if(kind==='accessor'){o=r;k='seed';}
let rejected=false;
if(kind==='direct'){try{r.next();}catch(x){rejected=true;}}
else if(kind==='foreign'){try{p.random.call({rng:r},2);}catch(x){rejected=true;}}
else{const old=Object.getOwnPropertyDescriptor(o,k);Object.defineProperty(o,k,kind==='accessor'?{configurable:true,enumerable:old.enumerable,get(){getters++;return seed;}}:{value,writable:true,configurable:true,enumerable:old?.enumerable??true});try{Q.guard(e);}catch(x){rejected=true;}finally{old?Object.defineProperty(o,k,old):delete o[k];}}
if(!rejected||getters||count)throw Error('Accepted mutation, getter or consumed word');Q.guard(e);p.random(0,2);p.random(1,4);if(count!==2||Q.state(e).semantic.length!==2||Q.stream(e).post_entry_words.length!==2)throw Error('Normal continuation failed');Q.close(e);console.log(JSON.stringify({rejected,getters,count}));
'''
@pytest.mark.parametrize('kind',['owner','seed','value','next','frame','math','accessor','direct','foreign'])
def test_source_rejects_mutation_before_consumption_and_continues(kind):
    r=subprocess.run(['node','-e',HARNESS,str(BUILD),kind],cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert r.returncode==0,r.stderr
    assert json.loads(r.stdout)=={'rejected':True,'getters':0,'count':2}
