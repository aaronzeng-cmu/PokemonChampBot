"""Independent controls, concrete conditional arguments and rejected contexts."""
import copy,json,os,subprocess
from pathlib import Path
import pytest
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_preview import reset
from src.doubles.selfplay.control import NativeControlPool
from src.doubles.selfplay.control_contract import validate_control_arguments
ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/os.environ.get('SELFPLAY_CONTROL_BUILD','tmp/selfplay-p3m-build-final-01/build-manifest.json')

@pytest.fixture(scope='module')
def evidence():
    b=verify_manifest(BUILD);history=verify_manifest(Path(b['history_certificate']['path']))
    read=lambda name:json.loads(Path(b['artifacts'][name]['path']).read_text(encoding='utf-8'))
    previous=json.loads(Path(history['artifacts']['reference-decisions.json']['path']).read_text())
    return b,read('control-domain.json'),json.loads((ROOT/'config/selfplay/control_contract.json').read_text()),read('control-read-paths.json'),history,previous

def test_forty_conditional_decisions_preserve_partial_admission(evidence):
    b,d,c,s,h,o=evidence;decision=validate_control_arguments(d,c,s,h,o)
    assert decision['reference_decisions']==40 and decision['admission'] is False
    overlay=json.loads(Path(b['artifacts']['reference-decisions.json']['path']).read_text())
    assert overlay['remaining_unresolved']==136 and overlay['complete_supported_domain_contract'] is False
    assert b['native_training_teams_admitted']==0

def test_native_delta_only_extends_trusted_read_api(evidence):
    from scripts.build_selfplay_control import transforms
    from scripts.build_selfplay_boundary import replace_once
    from src.doubles.selfplay.retention import audit_contract
    b=evidence[0];base=verify_manifest(Path(b['foundation']['path']))
    for name,row in base['artifacts'].items():
        if '/' in name or not name.endswith('.rs'):continue
        if name not in transforms() and name!='combined.rs':assert row['sha256']==b['artifacts'][name]['sha256']
        expected=Path(row['path']).read_text(encoding='utf-8-sig')
        for old,new in transforms().get(name,[]):expected=replace_once(expected,old,new)
        if name=='combined.rs':expected+='\ninclude!("control.rs");\n'
        assert Path(b['artifacts'][name]['path']).read_text(encoding='utf-8-sig')==expected,name
    inv=audit_contract(b,json.loads((ROOT/'config/selfplay/retention_contract.json').read_text()))
    assert (inv['types'],inv['fields'])==(17,131)

@pytest.mark.parametrize('kind',['closure','trap_probe','core','argument','duplicate','already_resolved','complete','admission'])
def test_unreviewed_control_argument_or_dependency_rejects(evidence,kind):
    b,d,c,s,h,o=copy.deepcopy(evidence)
    if kind=='closure':d['closure']['functions'].append({'kind':'abilities','effect':'new','path':'onBeforeSwitchIn','body':'return target.newlySwitched;'})
    if kind=='trap_probe':d['trap_probes'][0]['callback']='function(p){p.maybeTrapped=true;}'
    if kind=='core':s.append({'file':'dist/sim/battle.js','method':'unreviewed','fields':['speedOrder']})
    if kind=='argument':c['proofs'][0]['argument']=''
    if kind=='duplicate':c['proofs'][1]['fields'].append(c['proofs'][0]['fields'][0])
    if kind=='already_resolved':c['proofs'][0]['fields'].append('pokemon.lastDamage')
    if kind=='complete':c['complete_supported_domain_contract']=True
    if kind=='admission':c['admission']=True
    with pytest.raises(ValueError):validate_control_arguments(d,c,s,h,o)

@pytest.fixture(scope='module')
def native(evidence):
    with NativeControlPool(BUILD) as p:
        row={'seed':42,'construction_seed':[1,2,3,4],'teams':[0,1],'permutations':[list(range(6)),list(range(6))],'bring':[0,1,2,3,0,1,2,3],'mode':'cts'}
        reset(p,row)
        with pytest.raises(ValueError):p.control_trusted(0)
        p.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
        yield p

JS=r"""
const fs=require('node:fs'),{loadEngine,ReferenceBattle}=require('./scripts/selfplay_reference_env');
const {guardControl,controlState,perturbControl}=require('./scripts/selfplay_control_state');
const bld=JSON.parse(fs.readFileSync(process.argv[1])),cohort=JSON.parse(fs.readFileSync(bld.artifacts['cohort.json'].path)),dex=JSON.parse(fs.readFileSync(bld.artifacts['dex.json'].path));
const ids=Object.fromEntries(['moves'].map(k=>[k,Object.fromEntries(dex[k].map(r=>[r.id,r.numeric_id]))]));
const e=new ReferenceBattle(loadEngine(bld.engine_root),{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed:[1,2,3,4],information_mode:'cts'});
e.step(e.views().map(v=>({decision_id:v.request.decision_id,order:['r0','r1','r2','r3']})));
const b=e.battle,all=e.rosters.flatMap((rs,s)=>rs.map(r=>b.sides[s].pokemon.find(p=>p.set.name===r.id)||null)),p=all[0],kind=process.argv[2];
const before=controlState(e,all,ids),views=e.views();
const guards={event:()=>b.event={id:'Update'},effect:()=>b.effect={id:'sitrusberry'},effect_state:()=>b.effectState.effectOrder=1,
 active_move:()=>b.activeMove=b.dex.getActiveMove('struggle'),active_pokemon:()=>b.activePokemon=p,active_target:()=>b.activeTarget=p,
 listener:()=>b.events={},undo:()=>b.sides[0].choice.cantUndo=true,waiting_actions:()=>{b.sides[1].activeRequest={wait:true};b.sides[1].choice.actions=[{choice:'pass'}];},
 trapped:()=>p.trapped=true,maybe_trapped:()=>p.maybeTrapped=true,maybe_disabled:()=>p.maybeDisabled=true,sub_fainted:()=>p.subFainted=true,
 forme:()=>p.formeRegression=true,illusion:()=>p.illusion=p,transform:()=>p.transformed=true,order:()=>b.speedOrder=[0,0,1,2],cancel:()=>b.supportCancel=false};
const values={skip:()=>p.skipBeforeSwitchOutEventFlag=true,switch:()=>p.switchFlag=true,faint_queue_flag:()=>p.faintQueued=true,
 active_turns:()=>p.activeTurns++,active_actions:()=>p.activeMoveActions++,last_move:()=>p.lastMove=b.dex.getActiveMove('struggle'),
 active:()=>p.isActive=false,started:()=>p.isStarted=false,fainted:()=>p.fainted=true};
if(guards[kind]){guards[kind]();let failed=false;try{guardControl(e,all);}catch(x){failed=/Unsupported control/.test(x.message);}if(!failed)throw Error('Guard accepted');console.log(JSON.stringify({rejected:true}));}
else if(values[kind]){values[kind]();console.log(JSON.stringify({state:controlState(e,all,ids)}));}
else if(kind==='normal')console.log(JSON.stringify({state:before}));
else {const changed=perturbControl(e,all,kind,0);guardControl(e,all);if(JSON.stringify(controlState(e,all,ids))!==JSON.stringify(before)||JSON.stringify(e.views())!==JSON.stringify(views)||changed<=0)throw Error('Bad current witness');console.log(JSON.stringify({state:before,changed}));}
"""
GUARDS=['event','effect','effect_state','active_move','active_pokemon','active_target','listener','undo','waiting_actions','trapped','maybe_trapped','maybe_disabled','sub_fainted','forme','illusion','transform','order','cancel']
VALUES=['skip','switch','faint_queue_flag','active_turns','active_actions','last_move','active','started','fainted']
@pytest.mark.parametrize('kind',GUARDS+VALUES+['normal','switch_history','global_history','entry_order','choice_reset','combined'])
def test_independent_value_changes_reject_contexts_or_change_controls(evidence,native,kind):
    r=subprocess.run(['node','-e',JS,str(BUILD),kind],cwd=ROOT,capture_output=True,text=True,timeout=20)
    assert r.returncode==0,r.stderr
    result=json.loads(r.stdout)
    if kind in GUARDS:assert result['rejected'] is True
    elif kind in VALUES:assert result['state']!=native.control_trusted(0)
    else:assert result['state']==native.control_trusted(0)

def test_control_witness_comparison_keeps_actual_control_values():
    from scripts.check_selfplay_control_witnesses import semantic_reference
    a={'id':'basis','initial':{'omissions':{},'control':{'state':{'switch_flag':0},'witness':{}}},'boundaries':[]}
    b=copy.deepcopy(a);b['id']='mutant';b['initial']['control']['witness']={'changed':42}
    assert semantic_reference(a)==semantic_reference(b)
    b['initial']['control']['state']['switch_flag']=2
    assert semantic_reference(a)!=semantic_reference(b)

def test_control_api_requires_the_new_extension(evidence):
    with pytest.raises(ValueError,match='control extension'):NativeControlPool(Path(evidence[0]['foundation']['path']))
