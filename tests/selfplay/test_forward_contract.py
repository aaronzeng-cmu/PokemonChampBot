"""Forward container child decisions, exact ownership and dispatcher lifecycle."""
import copy,json,os,subprocess
from pathlib import Path
import pytest
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_preview import reset
from src.doubles.selfplay.forward import NativeForwardPool
from src.doubles.selfplay.forward_contract import validate_forward_arguments
ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/os.environ.get('SELFPLAY_FORWARD_BUILD','tmp/selfplay-p3q-build-final-01/build-manifest.json')

@pytest.fixture(scope='module')
def evidence():
    b=verify_manifest(BUILD);base=verify_manifest(Path(b['forward_foundation']['path']))
    read=lambda name:json.loads(Path(b['artifacts'][name]['path']).read_text())
    return b,read('forward-domain.json'),json.loads((ROOT/'config/selfplay/forward_contract.json').read_text()),read('forward-read-paths.json'),read('payload-domain.json'),json.loads(Path(base['artifacts']['reference-decisions.json']['path']).read_text())

def test_six_container_dispatch_decisions_keep_eight_open(evidence):
    b,d,c,s,h,o=evidence;decision=validate_forward_arguments(d,c,s,h,o)
    assert decision['reference_decisions']==6 and decision['admission'] is False
    overlay=json.loads(Path(b['artifacts']['reference-decisions.json']['path']).read_text())
    assert overlay['remaining_unresolved']==8
    for k in ('log','sentLogPos','queue','prng','prngSeed','format','dex','ruleTable'):assert 'unresolved' in overlay['keys']['battle'][k]
    assert b['native_training_teams_admitted']==0 and b['complete_supported_domain_contract'] is False

def test_native_only_read_export_and_static_table_delta(evidence):
    from scripts.build_selfplay_forward import transforms
    from scripts.build_selfplay_boundary import replace_once
    from src.doubles.selfplay.retention import audit_contract
    b=evidence[0];base=verify_manifest(Path(b['forward_foundation']['path']))
    for name,row in base['artifacts'].items():
        if '/' in name or not name.endswith('.rs'):continue
        expected=Path(row['path']).read_text(encoding='utf-8-sig')
        for old,new in transforms().get(name,[]):expected=replace_once(expected,old,new)
        if name=='combined.rs':expected+='\ninclude!("forward.rs");\n'
        assert Path(b['artifacts'][name]['path']).read_text(encoding='utf-8-sig')==expected,name
    inv=audit_contract(b,json.loads((ROOT/'config/selfplay/retention_contract.json').read_text()))
    assert (inv['types'],inv['fields'])==(17,131)

@pytest.mark.parametrize('kind',['schema','closure','core','argument','duplicate','already_resolved','child','side','method','dispatcher','factory','tables','complete','admission'])
def test_source_child_or_admission_drift_rejects(evidence,kind):
    b,d,c,s,h,o=copy.deepcopy(evidence)
    if kind=='schema':c['schema']='unknown'
    if kind=='closure':d['payload']['constructor']['transport']['control']['trap_probes'][0]['callback']='unreviewed'
    if kind=='core':s.append({'file':'dist/sim/battle.js','method':'unreviewed','fields':['field']})
    if kind=='argument':c['proofs'][0]['argument']=''
    if kind=='duplicate':c['proofs'][1]['fields'].append(c['proofs'][0]['fields'][0])
    if kind=='already_resolved':c['proofs'][0]['fields'].append('pokemon.lastDamage')
    if kind=='child':o['keys']['field']['terrain']='unresolved'
    if kind=='side':d['sides'][1]['methods']=[]
    if kind=='method':d['actions']['methods'][0]['body']=''
    if kind=='dispatcher':d['dispatchers'].pop('speedSort')
    if kind=='factory':d['wrapper_factories']['ordering']=''
    if kind=='tables':d['action_tables']['MAX_MOVES']['Flying']=False
    if kind=='complete':c['complete_supported_domain_contract']=True
    if kind=='admission':c['admission']=True
    with pytest.raises(ValueError):validate_forward_arguments(d,c,s,h,o)

JS=r"""
const fs=require('node:fs'),{loadEngine,ReferenceBattle}=require('./scripts/selfplay_reference_env');
const {loadForwardDomain,guardForward,forwardState,installForwardOrdering,installForwardResidual,perturbForward}=require('./scripts/selfplay_forward_state');
const bld=JSON.parse(fs.readFileSync(process.argv[1])),cohort=JSON.parse(fs.readFileSync(bld.artifacts['cohort.json'].path));
const e=new ReferenceBattle(loadEngine(bld.engine_root),{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed:[1,2,3,4],information_mode:'cts'});
const d=loadForwardDomain(e,cohort,bld),preview=forwardState(e),b=e.battle,kind=process.argv[2];let channel=7,trace=[];
const rejected=fn=>{let caught=false;try{fn();}catch(x){if(!/^Unsupported forward /.test(x.message))throw x;caught=true;}if(!caught)throw Error('Forward guard accepted');return true;};
if(kind==='recapture'){console.log(JSON.stringify({rejected:rejected(()=>loadForwardDomain(e,cohort,bld))}));process.exit();}
e.step(e.views().map(v=>({decision_id:v.request.decision_id,order:['r0','r1','r2','r3']})));
if(kind==='missing_install'){console.log(JSON.stringify({rejected:rejected(()=>guardForward(e))}));process.exit();}
if(kind==='residual_before_ordering'){console.log(JSON.stringify({rejected:rejected(()=>installForwardResidual(e))}));process.exit();}
if(kind==='raw_rebind'){b.speedSort=new Proxy(b.speedSort,{});console.log(JSON.stringify({rejected:rejected(()=>installForwardOrdering(e,[],()=>trace,()=>channel,v=>{channel=v;}))}));process.exit();}
installForwardOrdering(e,[],()=>trace,()=>channel,v=>{channel=v;});installForwardResidual(e);const before=forwardState(e);
const guards={field:()=>b.field=Object.assign(Object.create(Object.getPrototypeOf(b.field)),b.field),field_owner:()=>b.field.battle={},field_extra:()=>b.field.unknown=undefined,
 field_hidden:()=>Object.defineProperty(b.field,'hidden',{value:1}),field_symbol:()=>b.field[Symbol('unknown')]=1,field_accessor:()=>Object.defineProperty(b.field,'id',{get(){return ''},configurable:true}),
 field_prototype:()=>Object.setPrototypeOf(b.field,Object.create(Object.getPrototypeOf(b.field))),field_constructor:()=>Object.getPrototypeOf(b.field).constructor=new Proxy(b.field.constructor,{}),side_constructor:()=>Object.getPrototypeOf(b.sides[0]).constructor=new Proxy(b.sides[0].constructor,{}),action_constructor:()=>Object.getPrototypeOf(b.actions).constructor=new Proxy(b.actions.constructor,{}),
 sides_array:()=>b.sides=[...b.sides],sides_sparse:()=>delete b.sides[1],sides_extra:()=>b.sides.extra=1,sides_hidden:()=>Object.defineProperty(b.sides,'hidden',{value:1}),
 sides_reorder:()=>b.sides.reverse(),side_clone:()=>b.sides[0]=Object.assign(Object.create(Object.getPrototypeOf(b.sides[0])),b.sides[0]),side_owner:()=>b.sides[0].battle={},side_foe:()=>b.sides[0].foe=b.sides[0],side_ally:()=>b.sides[0].allySide=b.sides[1],
 side_extra:()=>b.sides[0].unknown=undefined,side_prototype_method:()=>Object.getPrototypeOf(b.sides[0]).chooseMove=new Proxy(b.sides[0].chooseMove,{}),side_accessor:()=>Object.defineProperty(Object.getPrototypeOf(b.sides[0]),'requestState',{get(){return ''},configurable:true}),
 actions:()=>b.actions=Object.assign(Object.create(Object.getPrototypeOf(b.actions)),b.actions),action_owner:()=>b.actions.battle={},action_dex:()=>b.actions.dex={},dex_replace:()=>b.dex={},action_extra:()=>b.actions.unknown=undefined,
 action_method:()=>b.actions.canMegaEvo=new Proxy(b.actions.canMegaEvo,{}),action_same_body:()=>b.actions.canMegaEvo=eval('('+b.actions.canMegaEvo.toString().replace(/^canMegaEvo\(/,'function(')+')'),
 action_proto_method:()=>Object.getPrototypeOf(b.actions).switchIn=new Proxy(b.actions.switchIn,{}),
 table_alias:()=>b.actions.Z_MOVES=b.actions.MAX_MOVES,table_replace:()=>b.actions.MAX_MOVES={...b.actions.MAX_MOVES},table_unknown:()=>b.actions.MAX_MOVES.unknown=undefined,table_hidden:()=>Object.defineProperty(b.actions.MAX_MOVES,'unknown',{value:1}),
 table_type:()=>b.actions.MAX_MOVES.Flying={},table_accessor:()=>Object.defineProperty(b.actions.MAX_MOVES,'Flying',{get(){return 'Max Airstream'},configurable:true}),table_proto:()=>Object.setPrototypeOf(b.actions.MAX_MOVES,{}),
 fieldEvent:()=>b.fieldEvent=new Proxy(b.fieldEvent,{}),speedSort:()=>b.speedSort=new Proxy(b.speedSort,{}),runAction:()=>b.runAction=new Proxy(b.runAction,{}),channel:()=>channel=9};
if(kind==='ordering_twice')console.log(JSON.stringify({rejected:rejected(()=>installForwardOrdering(e,[],()=>trace,()=>channel,v=>{channel=v;}))}));
else if(kind==='residual_twice')console.log(JSON.stringify({rejected:rejected(()=>installForwardResidual(e))}));
else if(guards[kind]){guards[kind]();console.log(JSON.stringify({rejected:rejected(()=>guardForward(e))}));}
else if(kind==='table_value'){b.actions.MAX_MOVES.Flying='Different';console.log(JSON.stringify({state:forwardState(e)}));}
else if(kind==='normal')console.log(JSON.stringify({preview,state:before}));
else {const views=JSON.stringify(e.views()),changed=perturbForward(e,kind);if(!changed||JSON.stringify(before)!==JSON.stringify(forwardState(e))||JSON.stringify(e.views())!==views)throw Error('Bad rejected/restored witness');console.log(JSON.stringify({state:before,changed}));}
"""
GUARDS=['field','field_owner','field_extra','field_hidden','field_symbol','field_accessor','field_prototype','field_constructor','side_constructor','action_constructor','sides_array','sides_sparse','sides_extra','sides_hidden','sides_reorder','side_clone','side_owner','side_foe','side_ally','side_extra','side_prototype_method','side_accessor','actions','action_owner','action_dex','dex_replace','action_extra','action_method','action_same_body','action_proto_method','table_alias','table_replace','table_unknown','table_hidden','table_type','table_accessor','table_proto','fieldEvent','speedSort','runAction','channel','recapture','missing_install','residual_before_ordering','raw_rebind','ordering_twice','residual_twice']
@pytest.mark.parametrize('kind',GUARDS+['normal','table_value','roots','methods','dispatchers','tables','combined'])
def test_owner_descriptors_identity_and_install_protocol(evidence,kind):
    r=subprocess.run(['node','-e',JS,str(BUILD),kind],cwd=ROOT,capture_output=True,text=True,timeout=20)
    assert r.returncode==0,r.stderr
    result=json.loads(r.stdout)
    if kind in GUARDS:assert result['rejected'] is True
    else:
        with NativeForwardPool(BUILD) as pool:
            row={'seed':42,'construction_seed':[1,2,3,4],'teams':[0,1],'permutations':[list(range(6)),list(range(6))],'mode':'cts'}
            reset(pool,row);preview=pool.forward_trusted(0);pool.submit_preview_diagnostic(0,[[0,1,2,3],[0,1,2,3]],0);initial=pool.forward_trusted(0)
        if kind=='table_value':assert result['state']!=initial
        else:
            assert result['state']==initial
            if kind=='normal':assert result['preview']==preview

def test_requires_forward_extension(evidence):
    with pytest.raises(ValueError,match='forward extension'):NativeForwardPool(Path(evidence[0]['forward_foundation']['path']))

def test_witness_normalizer_retains_actual_forward_values():
    from scripts.check_selfplay_forward_witnesses import semantic_reference
    step={'omissions':{},**{k:{'witness':{},'state':{}} for k in ('control','transport','constructor','payload','forward')}}
    a={'id':'basis','preview':{k:copy.deepcopy(step[k]) for k in ('transport','constructor','payload','forward')},'initial':copy.deepcopy(step),'boundaries':[]};b=copy.deepcopy(a)
    b['initial']['forward']['witness']={'changed':7};assert semantic_reference(a)==semantic_reference(b)
    b['initial']['forward']['state']['dispatch_phase']='wrong';assert semantic_reference(a)!=semantic_reference(b)
