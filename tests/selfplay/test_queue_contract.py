"""Complete typed queue presence, callbacks, prototypes and ownership regressions."""
import copy,json,os,subprocess
from pathlib import Path
import pytest
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_preview import reset
from scripts.check_selfplay_queue import references
from src.doubles.selfplay.queue import NativeQueuePool
from src.doubles.selfplay.queue_contract import validate_queue_arguments
ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/os.environ.get('SELFPLAY_QUEUE_BUILD','tmp/selfplay-p3r-build-final-02/build-manifest.json')
START=ROOT/'tmp/selfplay-p3r-start-01'

@pytest.fixture(scope='module')
def evidence():
    b=verify_manifest(BUILD);base=verify_manifest(Path(b['queue_foundation']['path']))
    read=lambda name:json.loads(Path(b['artifacts'][name]['path']).read_text())
    return b,read('queue-domain.json'),json.loads((ROOT/'config/selfplay/queue_contract.json').read_text()),read('queue-read-paths.json'),read('forward-domain.json'),json.loads(Path(base['artifacts']['reference-decisions.json']['path']).read_text())

def test_complete_queue_decision_keeps_seven_open(evidence):
    b,d,c,s,h,o=evidence;decision=validate_queue_arguments(d,c,s,h,o)
    assert decision['reference_decisions']==1 and decision['admission'] is False
    overlay=json.loads(Path(b['artifacts']['reference-decisions.json']['path']).read_text())
    assert overlay['remaining_unresolved']==7
    for k in ('log','sentLogPos','prng','prngSeed','format','dex','ruleTable'):assert 'unresolved' in overlay['keys']['battle'][k]
    assert b['native_training_teams_admitted']==0 and b['complete_supported_domain_contract'] is False

def test_native_delta_preserves_layout_and_all_old_sources(evidence):
    from scripts.build_selfplay_queue import transforms
    from scripts.build_selfplay_boundary import replace_once
    from src.doubles.selfplay.retention import audit_contract
    b=evidence[0];base=verify_manifest(Path(b['queue_foundation']['path']))
    for name,row in base['artifacts'].items():
        if '/' in name or not name.endswith('.rs'):continue
        expected=Path(row['path']).read_text(encoding='utf-8-sig')
        for old,new in transforms().get(name,[]):expected=replace_once(expected,old,new)
        if name=='combined.rs':expected+='\ninclude!("queue.rs");\n'
        assert Path(b['artifacts'][name]['path']).read_text(encoding='utf-8-sig')==expected,name
    inv=audit_contract(b,json.loads((ROOT/'config/selfplay/retention_contract.json').read_text()))
    assert (inv['types'],inv['fields'])==(17,131)

@pytest.mark.parametrize('kind',['schema','closure','core','argument','duplicate','already_resolved','generation','move_missing','move_proto','hit','iterator','method','complete','admission'])
def test_queue_source_or_admission_drift_rejects(evidence,kind):
    b,d,c,s,h,o=copy.deepcopy(evidence)
    if kind=='schema':c['schema']='unknown'
    if kind=='closure':d['forward']['action_tables']['MAX_MOVES']['Flying']='unreviewed'
    if kind=='core':s.append({'file':'dist/sim/battle.js','method':'unreviewed','fields':['queue']})
    if kind=='argument':c['proofs'][0]['argument']=''
    if kind=='duplicate':c['proofs'][0]['fields'].append('battle.queue')
    if kind=='already_resolved':o['keys']['battle']['queue']='resolved'
    if kind=='generation':d['forward']['payload']['constructor']['transport']['control']['closure']['gen']=7;h['payload']['constructor']['transport']['control']['closure']['gen']=7
    if kind=='move_missing':d['moves'].pop('protect')
    if kind=='move_proto':d['moves']['protect']['p']='Object'
    if kind=='hit':d['moves']['protect']['v']['hit']={'t':'number','v':'1'}
    if kind=='iterator':d['queue']['prototype']['methods']=[r for r in d['queue']['prototype']['methods'] if r['key']!='@@iterator']
    if kind=='method':d['move_prototype']['methods'][0]['body']=''
    if kind=='complete':c['complete_supported_domain_contract']=True
    if kind=='admission':c['admission']=True
    with pytest.raises(ValueError):validate_queue_arguments(d,c,s,h,o)

@pytest.fixture(scope='module')
def native_states(evidence):
    # Select the first reachable pending Move/function in the predeclared first eight games.
    manifest=verify_manifest(ROOT/'tmp/selfplay-p3r-dev-check-01/run-manifest.json')
    schedule=json.loads(Path(manifest['artifacts']['schedule.json']['path']).read_text())['games'];result={}
    with NativeQueuePool(BUILD) as pool:
        for row,ref in zip(schedule,references(Path(manifest['artifacts']['reference.jsonl']['path'])),strict=True):
            reset(pool,row);result.setdefault('preview',pool.queue_trusted(0));state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
            for step in ref['boundaries']:
                state=pool.step_diagnostic(0,step['choices'],state['core']['roster']['revision']);value=pool.queue_trusted(0)
                moves=[a for a in value['actions'] if a['v']['choice']['v']=='move']
                if moves:result.setdefault('move',value)
                if any(v.get('t')=='function' for a in moves for v in a['v']['move']['v'].values()):result.setdefault('callback',value)
            if {'preview','move','callback'}<=result.keys():break
    assert {'preview','move','callback'}<=result.keys()
    return result

HARNESS=r"""
const fs=require('node:fs'),Module=require('node:module'),path=require('node:path'),buildPath=process.argv[1],kind=process.argv[2],build=JSON.parse(fs.readFileSync(buildPath));
process.argv=['node','scratch',build.engine_root,build.artifacts['cohort.json'].path,build.artifacts['dex.json'].path,'tmp/selfplay-p3r-start-01/dev-schedule.json','unused',build.history_certificate.path,buildPath,kind];
let source=fs.readFileSync('scripts/selfplay_queue_oracle.js','utf8');
source=source.replace('if(!queueDomain)return null;queueState(e);','if(!queueDomain)return null;queueState(e);testQueue(e);');
source=source.slice(0,source.indexOf('const output=fs.openSync'))+'for(const row of schedule.games)run(row);throw Error("No queue test trigger");';
source+=`\nfunction testQueue(e){
 const b=e.battle,q=b.queue,k=process.argv[9],callback=k.startsWith('callback_');
 let a=q.list.find(a=>a.choice==='move'&&(!callback||Object.values(a.move).some(v=>typeof v==='function')));
 if(k==='preview'){console.log(JSON.stringify({before:queueState(e)}));process.exit(0);}if(!a)return;
 const m=a.move,before=queueState(e),fnKey=Object.keys(m).find(k=>typeof m[k]==='function');
 const cloneFn=(fn,key)=>{const text=fn.toString();let value;try{value=eval('('+text+')');}catch{value=eval('({'+text+'})')[key];}if(value===fn||value.toString()!==text)throw Error('Nonidentical source fixture');return value;};
 const guards={list_proxy:()=>q.list=new Proxy(q.list,{}),action_proxy:()=>q.list[q.list.indexOf(a)]=new Proxy(a,{}),move_proxy:()=>a.move=new Proxy(m,{}),owner:()=>b.queue=Object.assign(Object.create(Object.getPrototypeOf(q)),q),battle:()=>q.battle={},root_extra:()=>q.unknown=undefined,root_hidden:()=>Object.defineProperty(q,'hidden',{value:1}),root_symbol:()=>q[Symbol('unknown')]=1,
 root_prototype:()=>Object.setPrototypeOf(q,Object.create(Object.getPrototypeOf(q))),method:()=>q.sort=new Proxy(q.sort,{}),method_same_source:()=>Object.getPrototypeOf(q).resolveAction=cloneFn(q.resolveAction,'resolveAction'),constructor:()=>Object.getPrototypeOf(q).constructor=new Proxy(q.constructor,{}),iterator:()=>q[Symbol.iterator]=new Proxy(q[Symbol.iterator],{}),
 list_sparse:()=>delete q.list[0],list_extra:()=>q.list.extra=1,list_hidden:()=>Object.defineProperty(q.list,'hidden',{value:1}),list_prototype:()=>Object.setPrototypeOf(q.list,{}),list_alias:()=>b.messageLog=q.list,choice_list_alias:()=>b.sides[0].choice.actions=q.list,
 action_alias:()=>q.list.push(a),action_outer_alias:()=>b.diagnosticAlias=a,action_symbol_alias:()=>b[Symbol('alias')]=a,action_prototype:()=>Object.setPrototypeOf(a,{}),action_accessor:()=>Object.defineProperty(a,'order',{get(){return 200},configurable:true,enumerable:true}),action_hidden:()=>Object.defineProperty(a,'speed',{value:a.speed,writable:true,configurable:true,enumerable:false}),action_symbol:()=>a[Symbol('unknown')]=1,
 foreign_pokemon:()=>a.pokemon={},pruned_pokemon:()=>a.pokemon={set:{name:'r5'}},foreign_side:()=>a.side={},foreign_target:()=>a.originalTarget={},kind:()=>a.choice='pass',
 move_prototype:()=>Object.setPrototypeOf(m,Object.create(Object.getPrototypeOf(m))),move_proto_method:()=>Object.getPrototypeOf(m).toString=new Proxy(m.toString,{}),move_hidden:()=>Object.defineProperty(m,'hidden',{value:1}),move_accessor:()=>Object.defineProperty(m,'basePower',{get(){return 0},configurable:true,enumerable:true}),move_symbol:()=>m[Symbol('unknown')]=1,move_unknown_id:()=>m.id='unknown',move_array_sparse:()=>m.secondaries=new Array(2),move_array_extra:()=>{m.secondaries=[];m.secondaries.x=1;},move_array_alias:()=>m.secondaries=[m.flags,m.flags],move_global_alias:()=>m.flags=b.field.pseudoWeather,move_definition_alias:()=>a.move=b.dex.moves.get(m.id),move_nan:()=>m.basePower=NaN,move_infinity:()=>m.basePower=Infinity,move_bigint:()=>m.basePower=1n,
 callback_rebind:()=>m[fnKey]=new Proxy(m[fnKey],{}),callback_same_source:()=>m[fnKey]=cloneFn(m[fnKey],fnKey),recapture:()=>loadQueueDomain(e,cohort,controlBuild)};
 const values={extra_undefined:()=>a.extra=undefined,missing_undefined:()=>delete a.zmove,false_undefined:()=>a.megax=undefined,false_absent:()=>delete a.megax,mega_string:()=>a.mega='done',mega_bool:()=>a.mega=!a.mega,
 order:()=>a.order++,speed:()=>a.speed++,slot:()=>a.moveSlot++,target_undefined:()=>a.targetLoc=undefined,target_null:()=>a.originalTarget=null,side_value:()=>a.side=b.sides[1-a.side.n],
 move_extra_undefined:()=>m.extra=undefined,move_missing:()=>delete m.basePower,move_number:()=>m.basePower++,move_number_string:()=>m.basePower=String(m.basePower),move_negative_zero:()=>m.hit=-0,move_boolean:()=>m.ignoreAbility=!m.ignoreAbility,
 move_null:()=>m.duration=null,tag_collision:()=>m.duration={t:'undefined'},nested_undefined:()=>m.flags.extra=undefined,move_priority:()=>m.priority++,callback_delete:()=>delete m[fnKey]};
 if(guards[k]){let rejected=false;try{guards[k]();queueState(e);}catch(x){if(!/^Unsupported queue /.test(x.message))throw x;rejected=true;}if(!rejected)throw Error('Queue guard accepted');console.log(JSON.stringify({before,rejected}));}
 else if(values[k]){values[k]();const after=queueState(e);if(JSON.stringify(before)===JSON.stringify(after))throw Error('Vacuous value fixture');console.log(JSON.stringify({before,after}));}
 else if(k==='normal'||k==='callback_normal')console.log(JSON.stringify({before}));
 else {const changed=perturbQueue(e,k);if(!changed||JSON.stringify(before)!==JSON.stringify(queueState(e)))throw Error('Bad restored queue');console.log(JSON.stringify({before,changed}));}
 process.exit(0);
}\n`;
const filename=path.resolve('scripts/queue_test_scratch.js'),mod=new Module(filename,module);mod.filename=filename;mod.paths=Module._nodeModulePaths(path.dirname(filename));mod._compile(source,filename);
"""
GUARDS=['list_proxy','action_proxy','move_proxy','owner','battle','root_extra','root_hidden','root_symbol','root_prototype','method','method_same_source','constructor','iterator','list_sparse','list_extra','list_hidden','list_prototype','list_alias','choice_list_alias','action_alias','action_outer_alias','action_symbol_alias','action_prototype','action_accessor','action_hidden','action_symbol','foreign_pokemon','pruned_pokemon','foreign_side','foreign_target','kind','move_prototype','move_proto_method','move_hidden','move_accessor','move_symbol','move_unknown_id','move_array_sparse','move_array_extra','move_array_alias','move_global_alias','move_definition_alias','move_nan','move_infinity','move_bigint','callback_rebind','callback_same_source','recapture']
VALUES=['extra_undefined','missing_undefined','false_undefined','false_absent','mega_string','mega_bool','order','speed','slot','target_undefined','target_null','side_value','move_extra_undefined','move_missing','move_number','move_number_string','move_negative_zero','move_boolean','move_null','tag_collision','nested_undefined','move_priority','callback_delete']
@pytest.mark.parametrize('kind',GUARDS+VALUES+['normal','callback_normal','preview','root','methods','actions','moves','combined'])
def test_complete_queue_guards_and_retained_typed_values(evidence,native_states,kind):
    r=subprocess.run(['node','-e',HARNESS,str(BUILD),kind],cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert r.returncode==0,r.stderr
    result=json.loads(r.stdout);category='callback' if kind.startswith('callback_') else 'preview' if kind=='preview' else 'move'
    assert result['before']==native_states[category]
    if kind in GUARDS:assert result['rejected'] is True
    elif kind in VALUES:assert result['after']!=native_states[category]

def test_requires_complete_queue_extension(evidence):
    with pytest.raises(ValueError,match='queue extension'):NativeQueuePool(Path(evidence[0]['queue_foundation']['path']))

def test_normalizer_keeps_actual_queue_presence_and_values():
    from scripts.check_selfplay_queue_witnesses import semantic_reference
    step={'omissions':{},**{k:{'witness':{},'state':{}} for k in ('control','transport','constructor','payload','forward','queue')}}
    a={'id':'basis','preview':{k:copy.deepcopy(step[k]) for k in ('transport','constructor','payload','forward','queue')},'initial':copy.deepcopy(step),'boundaries':[]};b=copy.deepcopy(a)
    b['initial']['queue']['witness']={'changed':9};assert semantic_reference(a)==semantic_reference(b)
    b['initial']['queue']['state']['actions']=[{'t':'undefined'}];assert semantic_reference(a)!=semantic_reference(b)
