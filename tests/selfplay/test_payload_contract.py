"""Complete set/slot keys, effect ownership, retained values and normal forms."""
import copy,json,os,subprocess
from pathlib import Path
import pytest
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_preview import reset
from src.doubles.selfplay.payload import NativePayloadPool
from src.doubles.selfplay.payload_contract import validate_payload_arguments
ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/os.environ.get('SELFPLAY_PAYLOAD_BUILD','tmp/selfplay-p3p-build-final-02/build-manifest.json')

@pytest.fixture(scope='module')
def evidence():
    b=verify_manifest(BUILD);base=verify_manifest(Path(b['payload_foundation']['path']))
    read=lambda name:json.loads(Path(b['artifacts'][name]['path']).read_text(encoding='utf-8'))
    return b,read('payload-domain.json'),json.loads((ROOT/'config/selfplay/payload_contract.json').read_text()),read('payload-read-paths.json'),read('constructor-domain.json'),json.loads(Path(base['artifacts']['reference-decisions.json']['path']).read_text())

def test_twenty_four_decisions_preserve_remaining_engine_log_and_chance(evidence):
    b,d,c,s,h,o=evidence;decision=validate_payload_arguments(d,c,s,h,o)
    assert decision['reference_decisions']==24 and decision['admission'] is False
    overlay=json.loads(Path(b['artifacts']['reference-decisions.json']['path']).read_text())
    assert overlay['remaining_unresolved']==14
    for k in ('log','sentLogPos','queue','actions','prng','prngSeed','format','dex','ruleTable'):assert 'unresolved' in overlay['keys']['battle'][k]
    assert b['native_training_teams_admitted']==0 and b['complete_supported_domain_contract'] is False

def test_native_delta_only_extends_read_export_and_binds_regulation(evidence):
    from config.regulation import REGULATION
    from scripts.build_selfplay_payload import transforms
    from scripts.build_selfplay_boundary import replace_once
    from src.doubles.selfplay.retention import audit_contract
    b=evidence[0];base=verify_manifest(Path(b['payload_foundation']['path']))
    for name,row in base['artifacts'].items():
        if '/' in name or not name.endswith('.rs'):continue
        if name not in transforms() and name!='combined.rs':assert row['sha256']==b['artifacts'][name]['sha256']
        expected=Path(row['path']).read_text(encoding='utf-8-sig')
        for old,new in transforms().get(name,[]):expected=replace_once(expected,old,new)
        if name=='combined.rs':expected+='\ninclude!("payload.rs");\n'
        assert Path(b['artifacts'][name]['path']).read_text(encoding='utf-8-sig')==expected,name
    assert Path(b['artifacts']['payload_dex.rs']['path']).read_text()=='const PAYLOAD_FORMAT_ID:&str='+json.dumps(REGULATION.doubles_format)+';\n'
    inv=audit_contract(b,json.loads((ROOT/'config/selfplay/retention_contract.json').read_text()))
    assert (inv['types'],inv['fields'])==(17,131)

@pytest.mark.parametrize('kind',['schema','closure','reader_inventory','core','argument','duplicate','already_resolved','faint_reader','source_reader','optional_source_reader','complete','admission'])
def test_payload_argument_drift_rejects(evidence,kind):
    b,d,c,s,h,o=copy.deepcopy(evidence)
    if kind=='schema':c['schema']='unknown'
    if kind=='closure':d['constructor']['transport']['control']['trap_probes'][0]['callback']='new consumer'
    if kind=='reader_inventory':d['effect_readers']=[]
    if kind=='core':s.append({'file':'dist/sim/battle.js','method':'unreviewed','fields':['formatData']})
    if kind=='argument':c['proofs'][0]['argument']=''
    if kind=='duplicate':c['proofs'][1]['fields'].append(c['proofs'][0]['fields'][0])
    if kind=='already_resolved':c['proofs'][0]['fields'].append('pokemon.lastDamage')
    if kind in ('faint_reader','source_reader','optional_source_reader'):
        body={'faint_reader':'return target.side.faintedLastTurn;','source_reader':'return this.effectState.sourceEffect.pp;','optional_source_reader':'return this.effectState?.sourceEffect.pp;'}[kind]
        f={'kind':'moves','effect':'unreviewed','path':'onHit','body':body}
        d['constructor']['transport']['control']['closure']['functions'].append(f);h['transport']['control']['closure']['functions'].append(copy.deepcopy(f));d['effect_readers'].append(copy.deepcopy(f))
    if kind=='complete':c['complete_supported_domain_contract']=True
    if kind=='admission':c['admission']=True
    with pytest.raises(ValueError):validate_payload_arguments(d,c,s,h,o)

@pytest.fixture(scope='module')
def native(evidence):
    with NativePayloadPool(BUILD) as p:
        row={'seed':42,'construction_seed':[1,2,3,4],'teams':[0,1],'permutations':[list(range(6)),list(range(6))],'bring':[0,1,2,3,0,1,2,3],'mode':'cts'}
        reset(p,row);preview=p.payload_trusted(0)
        p.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
        yield preview,p.payload_trusted(0)

JS=r"""
const fs=require('node:fs'),{loadEngine,ReferenceBattle}=require('./scripts/selfplay_reference_env');
const {loadPayloadDomain,payloadState,perturbPayload}=require('./scripts/selfplay_payload_state');
const bld=JSON.parse(fs.readFileSync(process.argv[1])),cohort=JSON.parse(fs.readFileSync(bld.artifacts['cohort.json'].path));
const e=new ReferenceBattle(loadEngine(bld.engine_root),{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed:[1,2,3,4],information_mode:'cts'});
const original=e.battle.sides.flatMap(s=>[...s.pokemon]),d=loadPayloadDomain(e,cohort,bld),preview=payloadState(e,{},d);
e.step(e.views().map(v=>({decision_id:v.request.decision_id,order:['r0','r1','r2','r3']})));
const b=e.battle,s=b.sides[0],p=s.pokemon[0],slot=p.moveSlots[0],kind=process.argv[2],before=payloadState(e,{},d),views=e.views();
const guards={set_extra:()=>p.set.unknown=1,set_undefined:()=>p.set.unknown=undefined,set_missing:()=>delete p.set.nature,
 allocation_extra:()=>p.set.evs.unknown=0,allocation_missing:()=>delete p.set.ivs.hp,allocation_type:()=>p.set.evs.hp='32',set_moves_extra:()=>p.set.moves.x=1,set_moves_sparse:()=>delete p.set.moves[1],
 team_alias:()=>s.team[1]=s.team[0],set_alias:()=>p.set={...p.set},slot_extra:()=>slot.unknown=1,slot_undefined:()=>slot.unknown=undefined,slot_missing:()=>delete slot.target,
 slot_alias:()=>{p.moveSlots[1]=slot;p.baseMoveSlots[1]=slot;},array_alias:()=>p.moveSlots=p.baseMoveSlots,slot_sparse:()=>delete p.moveSlots[1],slot_array_extra:()=>p.moveSlots.x=1,
 slot_used_type:()=>slot.used='false',slot_disabled_type:()=>slot.disabled=0,slot_disabled_source:()=>slot.disabledSource={},slot_negative_pp:()=>slot.pp=-1,
 effect_extra:()=>p.abilityState.unknown=1,effect_missing:()=>delete p.abilityState.effectOrder,effect_nan:()=>p.abilityState.effectOrder=NaN,effect_negative_order:()=>p.abilityState.effectOrder=-1,
 effect_object:()=>p.abilityState.id={},effect_alias:()=>p.itemState=p.abilityState,foreign_target:()=>p.abilityState.target={},pruned_target:()=>p.abilityState.target=original[4],
 volatiles_unknown:()=>p.volatiles.unknown={},volatiles_alias:()=>s.pokemon[1].volatiles=p.volatiles,
 format_extra:()=>b.formatData.unknown=1,format_order:()=>b.formatData.effectOrder=1,weather:()=>b.field.weather='rain',weather_extra:()=>b.field.weatherState.unknown=1,
 weather_undefined:()=>b.field.weatherState.unknown=undefined,weather_missing:()=>delete b.field.weatherState.effectOrder,weather_prototype:()=>Object.setPrototypeOf(b.field.weatherState,{diagnostic:true}),
 pseudo:()=>b.field.pseudoWeather.unknown={},pseudo_undefined:()=>b.field.pseudoWeather.unknown=undefined,pseudo_prototype:()=>Object.setPrototypeOf(b.field.pseudoWeather,{diagnostic:true}),
 pseudo_alias:()=>b.field.pseudoWeather=s.sideConditions,pseudo_slot_alias:()=>b.field.pseudoWeather=s.slotConditions[0],side_condition:()=>s.sideConditions.reflect={},slot_condition:()=>s.slotConditions[0].reflect={},
 slot_condition_alias:()=>s.slotConditions[1]=s.slotConditions[0],side_condition_alias:()=>s.sideConditions=b.sides[1].sideConditions,terrain_bad_holder:()=>b.field.terrainState.target=p,
 source_type:()=>b.field.terrainState.source=null};
const values={set_level:()=>p.set.level++,set_nature:()=>p.set.nature='Modest',set_gender:()=>p.set.gender='M',set_ev:()=>p.set.evs.hp++,set_iv:()=>p.set.ivs.hp--,
 pp:()=>slot.pp--,maxpp:()=>slot.maxpp++,move_name:()=>slot.move='Other',move_id:()=>slot.id='other',target:()=>slot.target='self',
 effect_order:()=>b.effectOrder++,ability_order:()=>p.abilityState.effectOrder++,species_id:()=>p.speciesState.id='other',terrain_duration:()=>b.field.terrainState.duration++,terrain_source:()=>b.field.terrainState.source=p};
if(guards[kind]){guards[kind]();let rejected=false;try{payloadState(e,{},d);}catch(x){rejected=/Unsupported payload/.test(x.message);}if(!rejected)throw Error('Guard accepted');console.log(JSON.stringify({rejected}));}
else if(values[kind]){values[kind]();console.log(JSON.stringify({state:payloadState(e,{},d)}));}
else if(kind==='source_metadata'){
 p.volatiles.stall={id:'stall',name:'stall',target:p,source:p,sourceSlot:'p1a',sourceEffect:b.dex.getActiveMove('protect'),duration:2,counter:3,effectOrder:17};
 const old=payloadState(e,{},d),move=p.volatiles.stall.sourceEffect,changed=perturbPayload(e,kind,2);
 if(changed!==1||move===p.volatiles.stall.sourceEffect||p.volatiles.stall.sourceEffect.diagnosticPayloadOrdinal!==2)throw Error('Vacuous source metadata');
 console.log(JSON.stringify({invariant:JSON.stringify(old)===JSON.stringify(payloadState(e,{},d))}));
}else if(kind==='normal')console.log(JSON.stringify({preview,state:before}));
else {const changed=perturbPayload(e,kind,1);if(JSON.stringify(payloadState(e,{},d))!==JSON.stringify(before)||JSON.stringify(e.views())!==JSON.stringify(views)||changed<=0)throw Error('Bad payload witness');console.log(JSON.stringify({state:before,changed}));}
"""
GUARDS=['set_extra','set_undefined','set_missing','allocation_extra','allocation_missing','allocation_type','set_moves_extra','set_moves_sparse','team_alias','set_alias',
 'slot_extra','slot_undefined','slot_missing','slot_alias','array_alias','slot_sparse','slot_array_extra','slot_used_type','slot_disabled_type','slot_disabled_source','slot_negative_pp',
 'effect_extra','effect_missing','effect_nan','effect_negative_order','effect_object','effect_alias','foreign_target','pruned_target','volatiles_unknown','volatiles_alias',
 'format_extra','format_order','weather','weather_extra','weather_undefined','weather_missing','weather_prototype','pseudo','pseudo_undefined','pseudo_prototype','pseudo_alias','pseudo_slot_alias','side_condition','slot_condition','slot_condition_alias','side_condition_alias','terrain_bad_holder','source_type']
VALUES=['set_level','set_nature','set_gender','set_ev','set_iv','pp','maxpp','move_name','move_id','target','effect_order','ability_order','species_id','terrain_duration','terrain_source']
@pytest.mark.parametrize('kind',GUARDS+VALUES+['normal','terrain_holder','source_metadata','faint_history','combined'])
def test_complete_payload_values_shapes_aliases_and_normal_forms(evidence,native,kind):
    r=subprocess.run(['node','-e',JS,str(BUILD),kind],cwd=ROOT,capture_output=True,text=True,timeout=20)
    assert r.returncode==0,r.stderr
    result=json.loads(r.stdout)
    if kind in GUARDS:assert result['rejected'] is True
    elif kind in VALUES:assert result['state']!=native[1]
    elif kind=='source_metadata':assert result['invariant'] is True
    else:
        assert result['state']==native[1]
        if kind=='normal':assert result['preview']==native[0]

def test_requires_payload_extension(evidence):
    with pytest.raises(ValueError,match='payload extension'):NativePayloadPool(Path(evidence[0]['payload_foundation']['path']))

def test_witness_normalizer_keeps_actual_payload_values():
    from scripts.check_selfplay_payload_witnesses import semantic_reference
    step={'omissions':{},'control':{'witness':{},'state':{}},'transport':{'witness':{},'state':{}},'constructor':{'witness':{},'state':{}},'payload':{'witness':{},'state':{'effect_order':12}}}
    a={'id':'basis','preview':{k:copy.deepcopy(step[k]) for k in ('transport','constructor','payload')},'initial':copy.deepcopy(step),'boundaries':[]}
    b=copy.deepcopy(a);b['initial']['payload']['witness']={'changed':42}
    assert semantic_reference(a)==semantic_reference(b)
    b['initial']['payload']['state']['effect_order']=11
    assert semantic_reference(a)!=semantic_reference(b)
