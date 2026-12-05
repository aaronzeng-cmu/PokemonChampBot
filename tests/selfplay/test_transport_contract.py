"""Exact raw requests, static identities, constructor guards and cursor dominance."""
import copy,json,os,subprocess
from pathlib import Path
import pytest
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_preview import reset
from src.doubles.selfplay.transport import NativeTransportPool
from src.doubles.selfplay.transport_contract import validate_transport_arguments
ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/os.environ.get('SELFPLAY_TRANSPORT_BUILD','tmp/selfplay-p3n-build-final-01/build-manifest.json')

@pytest.fixture(scope='module')
def evidence():
    b=verify_manifest(BUILD);base=verify_manifest(Path(b['transport_foundation']['path']))
    read=lambda name:json.loads(Path(b['artifacts'][name]['path']).read_text(encoding='utf-8'))
    return b,read('transport-domain.json'),json.loads((ROOT/'config/selfplay/transport_contract.json').read_text()),read('transport-read-paths.json'),read('control-domain.json'),json.loads(Path(base['artifacts']['reference-decisions.json']['path']).read_text())

def test_twenty_five_decisions_keep_log_backlog_and_admission_open(evidence):
    b,d,c,s,h,o=evidence;decision=validate_transport_arguments(d,c,s,h,o)
    assert decision['reference_decisions']==25 and decision['admission'] is False
    overlay=json.loads(Path(b['artifacts']['reference-decisions.json']['path']).read_text())
    assert overlay['remaining_unresolved']==111 and 'unresolved' in overlay['keys']['battle']['sentLogPos']
    assert 'unresolved' in overlay['keys']['battle']['log']
    assert b['native_training_teams_admitted']==0 and b['complete_supported_domain_contract'] is False

def test_native_delta_only_adds_read_export(evidence):
    from scripts.build_selfplay_transport import transforms
    from scripts.build_selfplay_boundary import replace_once
    from src.doubles.selfplay.retention import audit_contract
    b=evidence[0];base=verify_manifest(Path(b['transport_foundation']['path']))
    for name,row in base['artifacts'].items():
        if '/' in name or not name.endswith('.rs'):continue
        if name not in transforms() and name!='combined.rs':assert row['sha256']==b['artifacts'][name]['sha256']
        expected=Path(row['path']).read_text(encoding='utf-8-sig')
        for old,new in transforms().get(name,[]):expected=replace_once(expected,old,new)
        if name=='combined.rs':expected+='\ninclude!("transport.rs");\n'
        assert Path(b['artifacts'][name]['path']).read_text(encoding='utf-8-sig')==expected,name
    inv=audit_contract(b,json.loads((ROOT/'config/selfplay/retention_contract.json').read_text()))
    assert (inv['types'],inv['fields'])==(17,131)

@pytest.mark.parametrize('kind',['closure','noop','core','argument','duplicate','already_resolved','backlog','log','complete','admission'])
def test_transport_argument_drift_rejects(evidence,kind):
    b,d,c,s,h,o=copy.deepcopy(evidence)
    if kind=='closure':d['control']['trap_probes'][0]['callback']='new consumer'
    if kind=='noop':d['noop_send']=''
    if kind=='core':s.append({'file':'dist/sim/battle.js','method':'unreviewed','fields':['lastMoveLine']})
    if kind=='argument':c['proofs'][0]['argument']=''
    if kind=='duplicate':c['proofs'][1]['fields'].append(c['proofs'][0]['fields'][0])
    if kind=='already_resolved':c['proofs'][0]['fields'].append('pokemon.lastDamage')
    if kind=='backlog':c['proofs'][0]['fields'].append('battle.sentLogPos')
    if kind=='log':c['proofs'][0]['fields'].append('battle.log')
    if kind=='complete':c['complete_supported_domain_contract']=True
    if kind=='admission':c['admission']=True
    with pytest.raises(ValueError):validate_transport_arguments(d,c,s,h,o)

@pytest.fixture(scope='module')
def native(evidence):
    with NativeTransportPool(BUILD) as p:
        row={'seed':42,'construction_seed':[1,2,3,4],'teams':[0,1],'permutations':[list(range(6)),list(range(6))],'bring':[0,1,2,3,0,1,2,3],'mode':'cts'}
        reset(p,row);preview=p.transport_trusted(0)
        p.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
        yield preview,p.transport_trusted(0)

JS=r"""
const fs=require('node:fs'),{loadEngine,ReferenceBattle}=require('./scripts/selfplay_reference_env');
const {loadTransportDomain,guardTransport,transportState,perturbTransport,attachTransportAudit}=require('./scripts/selfplay_transport_state');
const bld=JSON.parse(fs.readFileSync(process.argv[1])),cohort=JSON.parse(fs.readFileSync(bld.artifacts['cohort.json'].path));
const e=new ReferenceBattle(loadEngine(bld.engine_root),{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed:[1,2,3,4],information_mode:'cts'});
const keys=Object.keys(e.battle).sort(),d=loadTransportDomain(e,cohort,bld),audit=attachTransportAudit(e);guardTransport(e,d);
if(JSON.stringify(keys)!==JSON.stringify(Object.keys(e.battle).sort()))throw Error('Instrumentation leaked retained keys');
const preview=transportState(e);
e.step(e.views().map(v=>({decision_id:v.request.decision_id,order:['r0','r1','r2','r3']})));
const b=e.battle,kind=process.argv[2],before=transportState(e),views=e.views();
const guards={debug:()=>b.debugMode=true,chance:()=>b.forceRandomChance=false,strict:()=>b.strictChoices=true,exact:()=>b.reportExactHP=true,percent:()=>b.reportPercentages=true,
 rated:()=>b.rated=true,id:()=>b.id='external',hints:()=>b.hints.add('hidden'),send:()=>b.send=()=>{return 1;},history:()=>b.inputLog=null,cursor_type:()=>b.lastMoveLine=1.5};
const values={no_cancel:()=>b.sides[0].activeRequest.noCancel=true,extra:()=>b.sides[0].activeRequest.unknown=true,
 pp:()=>b.sides[0].activeRequest.active[0].moves[0].pp--,item:()=>b.sides[0].activeRequest.side.pokemon[0].item='',
 details:()=>b.sides[0].pokemon[0].details+=' bogus',name:()=>b.sides[0].pokemon[0].name='other',level:()=>b.sides[0].pokemon[0].level++,
 gender:()=>b.sides[0].pokemon[0].gender='other',ball:()=>b.sides[0].pokemon[0].pokeball='other'};
if(guards[kind]){guards[kind]();let rejected=false;try{guardTransport(e,d);}catch(x){rejected=/Unsupported transport/.test(x.message);}if(!rejected)throw Error('Guard accepted');console.log(JSON.stringify({rejected}));}
else if(values[kind]){values[kind]();console.log(JSON.stringify({state:transportState(e)}));}
else if(kind==='cursor_guard'){
 audit.reset();let rejected=false;try{b.attrLastMove('[still]');}catch(x){rejected=/before overwrite/.test(x.message);}if(!rejected)throw Error('Stale annotation accepted');
 b.addMove('move',b.sides[0].active[0],'Protect','');b.attrLastMove('[still]');if(audit.state().attribute_reads!==1)throw Error('Read missing');console.log(JSON.stringify({rejected}));
}else if(kind==='backlog_guard'){
 b.sentLogPos=b.log.length-1001;let rejected=false;try{b.singleEvent('Update',{id:'test'},{});}catch(x){rejected=/Infinite loop/.test(x.message);}if(!rejected)throw Error('Lost backlog guard');console.log(JSON.stringify({rejected}));
}else if(kind==='normal')console.log(JSON.stringify({preview,state:before}));
else {const changed=perturbTransport(e,kind,0);guardTransport(e,d);if(JSON.stringify(transportState(e))!==JSON.stringify(before)||JSON.stringify(e.views())!==JSON.stringify(views)||changed<=0)throw Error('Bad transport witness');console.log(JSON.stringify({state:before,changed}));}
"""
GUARDS=['debug','chance','strict','exact','percent','rated','id','hints','send','history','cursor_type','cursor_guard','backlog_guard']
VALUES=['no_cancel','extra','pp','item','details','name','level','gender','ball']
@pytest.mark.parametrize('kind',GUARDS+VALUES+['normal','output_history','move_cursor','startup_flag','combined'])
def test_raw_values_guards_and_witnesses(evidence,native,kind):
    r=subprocess.run(['node','-e',JS,str(BUILD),kind],cwd=ROOT,capture_output=True,text=True,timeout=20)
    assert r.returncode==0,r.stderr
    result=json.loads(r.stdout)
    if kind in GUARDS:assert result['rejected'] is True
    elif kind in VALUES:assert result['state']!=native[1]
    else:
        assert result['state']==native[1]
        if kind=='normal':assert result['preview']==native[0]

def test_requires_transport_extension(evidence):
    with pytest.raises(ValueError,match='transport extension'):NativeTransportPool(Path(evidence[0]['transport_foundation']['path']))

def test_witness_comparison_preserves_raw_requests_and_annotation_audit():
    from scripts.check_selfplay_transport_witnesses import semantic_reference
    step={'omissions':{},'control':{'witness':{},'state':{}},'transport':{'witness':{},'state':{'requests':[None,None]},'audit':{'attribute_reads':1}}}
    a={'id':'basis','preview':{'transport':copy.deepcopy(step['transport'])},'initial':copy.deepcopy(step),'boundaries':[]}
    b=copy.deepcopy(a);b['id']='mutant';b['initial']['transport']['witness']={'changed':42}
    assert semantic_reference(a)==semantic_reference(b)
    b['initial']['transport']['state']['requests'][0]={'unknown':True}
    assert semantic_reference(a)!=semantic_reference(b)
    b=copy.deepcopy(a);b['initial']['transport']['audit']['attribute_reads']=0
    assert semantic_reference(a)!=semantic_reference(b)
