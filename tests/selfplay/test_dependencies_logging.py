"""Runtime graph/callable tampering and independent raw-protocol regressions."""
import copy,json,os,subprocess
from pathlib import Path
import pytest
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_preview import reset
from scripts.check_selfplay_dependencies import references
from src.doubles.selfplay.dependencies import NativeDependenciesPool
from src.doubles.selfplay.dependencies_contract import validate_dependencies_arguments
from src.doubles.selfplay.provenance import digest
from src.doubles.selfplay.retention import audit_contract
ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/os.environ.get('SELFPLAY_DEPENDENCIES_BUILD','tmp/selfplay-p3s-build-final-03/build-manifest.json')

@pytest.fixture(scope='module')
def evidence():
    b=verify_manifest(BUILD);base=verify_manifest(Path(b['dependencies_foundation']['path']))
    read=lambda name:json.loads(Path(b['artifacts'][name]['path']).read_text(encoding='utf-8'))
    return b,read('dependencies-domain.json'),json.loads((ROOT/'config/selfplay/dependencies_contract.json').read_text(encoding='utf-8')),read('dependencies-read-paths.json'),read('queue-domain.json'),json.loads(Path(base['artifacts']['reference-decisions.json']['path']).read_text(encoding='utf-8'))

def test_five_decisions_leave_only_chance_unresolved(evidence):
    b,d,c,s,h,o=evidence;v=validate_dependencies_arguments(d,c,s,h,o)
    assert v['reference_decisions']==5 and v['maximum_backlog']==950 and not v['admission']
    overlay=json.loads(Path(b['artifacts']['reference-decisions.json']['path']).read_text(encoding='utf-8'))
    assert overlay['remaining_unresolved']==2
    assert {k for k,v in overlay['keys']['battle'].items() if 'unresolved' in v}=={'prng','prngSeed'}
    assert b['native_training_teams_admitted']==0 and b['complete_supported_domain_contract'] is False
    assert digest(d['graph'])==d['static']['fingerprint']

def test_new_cursor_has_explicit_retention_contract(evidence):
    b=evidence[0];contract=json.loads(Path(b['artifacts']['dependencies-retention-contract.json']['path']).read_text(encoding='utf-8'))
    inventory=audit_contract(b,contract)
    assert (inventory['types'],inventory['fields'])==(17,132)
    assert contract['types']['PreviewEnv']['fields']['logging_entry_cursor']['comparison']=='independent_complete_raw_log_and_native_owned_snapshot'

@pytest.mark.parametrize('kind',['graph','count','lookup','source','argument','duplicate','resolved','terms','budget','threshold','complete','admission'])
def test_source_or_bound_drift_rejects(evidence,kind):
    b,d,c,s,h,o=copy.deepcopy(evidence)
    if kind=='graph':d['graph']['nodes'][0]['kind']='foreign'
    if kind=='count':d['static']['graph_nodes']+=1
    if kind=='lookup':d['lookup_ids']['moves'].pop()
    if kind=='source':s.append({'file':'dist/sim/battle.js','method':'foreign','fields':['dex']})
    if kind=='argument':c['proofs'][0]['argument']=''
    if kind=='duplicate':c['proofs'][0]['fields'].append('battle.dex')
    if kind=='resolved':o['keys']['battle']['dex']='resolved'
    if kind=='terms':c['logging_bound']['submission_terms'][0]['multiplicity']=5
    if kind=='budget':c['logging_bound']['atomic_line_budget']=1001
    if kind=='threshold':c['logging_bound']['exception_threshold']=2000
    if kind=='complete':c['complete_supported_domain_contract']=True
    if kind=='admission':c['admission']=True
    with pytest.raises(ValueError):validate_dependencies_arguments(d,c,s,h,o)

HARNESS=r'''
const fs=require('fs'),{loadEngine,ReferenceBattle}=require('./scripts/selfplay_reference_env'),{loadDependencies,guardDependencies,closeDependencies}=require('./scripts/selfplay_dependencies_state'),{attachLogging,loggingState,closeLogging}=require('./scripts/selfplay_logging_state');
const build=JSON.parse(fs.readFileSync(process.argv[1])),cohort=JSON.parse(fs.readFileSync(build.artifacts['cohort.json'].path)),kind=process.argv[2];
const e=new ReferenceBattle(loadEngine(build.engine_root),{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed:[1,2,3,4],information_mode:'cts'}),b=e.battle,d=b.dex;
loadDependencies(e,cohort,build);attachLogging(e);const before={dependencies:guardDependencies(e),logging:loggingState(e)};
const cloneFn=(fn,k)=>{let v;try{v=eval('('+fn.toString()+')');}catch{v=eval('({'+fn.toString()+'})')[k];}if(v===fn||v.toString()!==fn.toString())throw Error('Bad equal-source fixture');return v;};
const mutations={
 dex_owner:()=>b.dex=Object.assign(Object.create(Object.getPrototypeOf(d)),d),format_owner:()=>b.format=Object.assign(Object.create(Object.getPrototypeOf(b.format)),b.format),rule_owner:()=>b.ruleTable=new Map(b.ruleTable),selector:()=>d.currentMod='foreign',
 cache_owner:()=>d.moves.moveCache=new Map(d.moves.moveCache),cache_entry:()=>d.moves.moveCache.set('protect',{...d.moves.moveCache.get('protect')}),cache_missing:()=>d.types.typeCache.delete('water'),cache_proxy:()=>d.moves.moveCache=new Proxy(d.moves.moveCache,{}),
 typechart_link:()=>d.data.TypeChart={},scripts_link:()=>d.data.Scripts={...d.data.Scripts},raw_rule_slot:()=>d.data.Rulesets.teampreview={...d.data.Rulesets.teampreview},
 format_value:()=>b.format.name='foreign',rule_entry:()=>b.ruleTable.set('foreign',''),rule_value:()=>b.ruleTable.valueRules.set('pickedteamsize','6'),rule_timer:()=>b.ruleTable.timer[0].starting++,
 helper:()=>d.deepClone=new Proxy(d.deepClone,{}),lookup:()=>d.moves.getByID=new Proxy(d.moves.getByID,{}),lookup_proto:()=>Object.getPrototypeOf(d.moves).get=cloneFn(d.moves.get,'get'),
 stats:()=>d.stats.names.atk='foreign',script_callback:()=>d.data.Scripts.pokemon.getActionSpeed=cloneFn(d.data.Scripts.pokemon.getActionSpeed,'getActionSpeed'),
 format_cache:()=>d.formats.rulesetCache.set('teampreview',d.formats.get('teampreview')),format_callback:()=>{const old=d.formats.get('teampreview'),x=Object.assign(Object.create(Object.getPrototypeOf(old)),old);x.onTeamPreview=cloneFn(old.onTeamPreview,'onTeamPreview');d.formats.rulesetCache.set('teampreview',x);d.formats.get('teampreview');},foreign_format:()=>d.formats.get({...b.format}),
 log_owner:()=>b.log=[...b.log],log_proxy:()=>b.log=new Proxy(b.log,{}),log_alias:()=>b.inputLog=b.log,log_proto:()=>Object.setPrototypeOf(b.log,{}),log_hidden:()=>Object.defineProperty(b.log,'hidden',{value:1}),log_sparse:()=>delete b.log[1],log_symbol:()=>b.log[Symbol('foreign')]=1,
 log_accessor:()=>Object.defineProperty(b.log,'1',{get(){throw Error('Accessor executed');},configurable:true,enumerable:true}),log_type:()=>b.log.push(null),timestamp_bad:()=>b.log[0]='|t:|foreign',cursor_negative:()=>b.sentLogPos=-1,cursor_range:()=>b.sentLogPos=b.log.length+1,
 logging_method:()=>b.add=new Proxy(b.add,{}),logging_wrapper:()=>b.commitChoices=new Proxy(b.commitChoices,{})
};
if(mutations[kind]){let rejected=false;try{mutations[kind]();guardDependencies(e);loggingState(e);}catch(x){if(!/^Unsupported (dependencies|logging) /.test(x.message))throw x;rejected=true;}if(!rejected)throw Error('Tamper accepted');console.log(JSON.stringify({rejected}));}
else if(kind==='unknown_lookup'){let rejected=false;try{d.moves.getByID('unboundmove');}catch(x){rejected=/^Unsupported dependencies unbound lookup/.test(x.message);}if(!rejected)throw Error('Lookup accepted');console.log(JSON.stringify({rejected}));}
else if(kind==='timestamp'){b.log[0]='|t:|123';console.log(JSON.stringify({before,after:{dependencies:guardDependencies(e),logging:loggingState(e)}}));}
else if(kind==='cursor_value'){b.sentLogPos=1;console.log(JSON.stringify({before,after:loggingState(e)}));}
else if(kind==='restore_wrappers'){const fn=d.moves.getByID;closeLogging(e);closeDependencies(e);if(Object.hasOwn(d.moves,'getByID')||d.moves.getByID===fn)throw Error('Wrapper not restored');console.log(JSON.stringify({restored:true}));}
else if(kind==='normal')console.log(JSON.stringify(before));else throw Error('Unknown case');
'''
def node_case(kind):
    r=subprocess.run(['node','-e',HARNESS,str(BUILD),kind],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=45)
    assert r.returncode==0,r.stderr
    return json.loads(r.stdout)

@pytest.mark.parametrize('kind',['dex_owner','format_owner','rule_owner','selector','cache_owner','cache_entry','cache_missing','cache_proxy','typechart_link','scripts_link','raw_rule_slot','format_value','rule_entry','rule_value','rule_timer','helper','lookup','lookup_proto','stats','script_callback','format_cache','format_callback','foreign_format','log_owner','log_proxy','log_alias','log_proto','log_hidden','log_sparse','log_symbol','log_accessor','log_type','timestamp_bad','cursor_negative','cursor_range','logging_method','logging_wrapper','unknown_lookup'])
def test_actual_runtime_tampering_rejects(kind):
    assert node_case(kind)['rejected']

def test_only_wall_clock_values_normalize():
    row=node_case('timestamp');assert row['before']==row['after']

def test_valid_cursor_change_is_retained_not_masked():
    row=node_case('cursor_value');assert row['before']['logging']['sent_log_pos']==0 and row['after']['sent_log_pos']==1

def test_scoped_wrappers_restore_exact_descriptor_ownership():
    assert node_case('restore_wrappers')['restored']

def test_native_preview_matches_actual_utf8_protocol(evidence):
    row=node_case('normal')
    with NativeDependenciesPool(BUILD) as pool:
        cases=json.loads(Path(pool.build['artifacts']['cohort.json']['path']).read_text(encoding='utf-8'))
        native_row={'teams':[0,1],'permutations':[list(range(6)),list(range(6))],'construction_seed':[1,2,3,4],'seed':42,'mode':'cts'}
        reset(pool,native_row)
        assert pool.dependencies_trusted(0)==row['dependencies']
        assert pool.logging_trusted(0)==row['logging']
        assert any('Pokémon' in s for s in row['logging']['lines'])

@pytest.mark.parametrize('kind',['cycle','alias','map','function','accessor','proxy','negative_zero'])
def test_static_seal_preserves_graph_and_does_not_invoke_accessors(kind):
    source=r'''
const {StaticSeal}=require('./scripts/selfplay_dependencies_state');const k=process.argv[1];let invoked=0;const child={x:1},o={child,again:child,map:new Map([['x',child]]),fn(){return 1;},zero:0};o.self=o;Object.defineProperty(o,'accessor',{get(){invoked++;return 1},configurable:true});
if(k==='proxy'){let rejected=false;try{new StaticSeal([['root',new Proxy(o,{})]]);}catch{rejected=true;}console.log(JSON.stringify({rejected,invoked}));process.exit(0);}
const c=new StaticSeal([['root',o]]);c.check();if(k==='accessor'){console.log(JSON.stringify({rejected:false,invoked}));process.exit(0);}
if(k==='cycle')o.self={...o};if(k==='alias')o.again={...child};if(k==='map')o.map.set('x',{...child});if(k==='function')o.fn=new Proxy(o.fn,{});if(k==='negative_zero')o.zero=-0;
let rejected=false;try{c.check();}catch{rejected=true;}console.log(JSON.stringify({rejected,invoked}));
'''
    r=subprocess.run(['node','-e',source,kind],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=20)
    assert r.returncode==0,r.stderr;row=json.loads(r.stdout)
    assert row['invoked']==0 and row['rejected']==(kind!='accessor')

@pytest.mark.parametrize('value',[
    {'request':{'conditional_second_actions':{'10':[2],'2':[4],'0':[1],'11':[3]}}},
    {'z':1.0,'2':{'10':0.0,'1':'Pokémon'},'01':False,'4294967295':None,'a':[-0.0,2.5]},
])
def test_streaming_validator_matches_javascript_numeric_property_order(value):
    from scripts.check_selfplay_logging_horizon import js_digest
    source="const {hash}=require('./scripts/selfplay_omission_state');console.log(hash(JSON.parse(process.argv[1])));"
    r=subprocess.run(['node','-e',source,json.dumps(value,ensure_ascii=False)],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=15)
    assert r.returncode==0,r.stderr
    assert js_digest(value)==r.stdout.strip()
