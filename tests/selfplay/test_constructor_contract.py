"""Constructor primitives, exact guards, excluded caches and pruned objects."""
import copy,json,os,subprocess
from pathlib import Path
import pytest
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_preview import reset
from src.doubles.selfplay.constructor import NativeConstructorPool
from src.doubles.selfplay.constructor_contract import validate_constructor_arguments
ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/os.environ.get('SELFPLAY_CONSTRUCTOR_BUILD','tmp/selfplay-p3o-build-final-01/build-manifest.json')

@pytest.fixture(scope='module')
def evidence():
    b=verify_manifest(BUILD);base=verify_manifest(Path(b['constructor_foundation']['path']))
    read=lambda name:json.loads(Path(b['artifacts'][name]['path']).read_text(encoding='utf-8'))
    return b,read('constructor-domain.json'),json.loads((ROOT/'config/selfplay/constructor_contract.json').read_text()),read('constructor-read-paths.json'),read('transport-domain.json'),json.loads(Path(base['artifacts']['reference-decisions.json']['path']).read_text())

def test_seventy_three_decisions_keep_child_payloads_and_admission_unresolved(evidence):
    b,d,c,s,h,o=evidence;decision=validate_constructor_arguments(d,c,s,h,o)
    assert decision['reference_decisions']==73 and decision['admission'] is False
    overlay=json.loads(Path(b['artifacts']['reference-decisions.json']['path']).read_text())
    assert overlay['remaining_unresolved']==38
    for group,key in [('battle','sentLogPos'),('battle','queue'),('battle','format'),('pokemon','set'),('pokemon','abilityState'),('pokemon','statusState')]:assert 'unresolved' in overlay['keys'][group][key]
    assert b['native_training_teams_admitted']==0 and b['complete_supported_domain_contract'] is False

def test_native_delta_only_adds_read_export(evidence):
    from scripts.build_selfplay_constructor import transforms
    from scripts.build_selfplay_boundary import replace_once
    from src.doubles.selfplay.retention import audit_contract
    b=evidence[0];base=verify_manifest(Path(b['constructor_foundation']['path']))
    for name,row in base['artifacts'].items():
        if '/' in name or not name.endswith('.rs'):continue
        if name not in transforms() and name!='combined.rs':assert row['sha256']==b['artifacts'][name]['sha256']
        expected=Path(row['path']).read_text(encoding='utf-8-sig')
        for old,new in transforms().get(name,[]):expected=replace_once(expected,old,new)
        if name=='combined.rs':expected+='\ninclude!("constructor.rs");\n'
        assert Path(b['artifacts'][name]['path']).read_text(encoding='utf-8-sig')==expected,name
    inv=audit_contract(b,json.loads((ROOT/'config/selfplay/retention_contract.json').read_text()))
    assert (inv['types'],inv['fields'])==(17,131)

@pytest.mark.parametrize('kind',['schema','closure','intrinsic_inventory','intrinsic_body','core','argument','duplicate','already_resolved','cache_reader','species_handler','complete','admission'])
def test_constructor_argument_drift_rejects(evidence,kind):
    b,d,c,s,h,o=copy.deepcopy(evidence)
    if kind=='schema':c['schema']='unknown'
    if kind=='closure':d['transport']['control']['trap_probes'][0]['callback']='new consumer'
    if kind=='intrinsic_inventory':d['battle_functions']['new']='function(){}'
    if kind=='intrinsic_body':d['pokemon_functions']['getHealth']=''
    if kind=='core':s.append({'file':'dist/sim/battle.js','method':'unreviewed','fields':['gen']})
    if kind=='argument':c['proofs'][0]['argument']=''
    if kind=='duplicate':c['proofs'][1]['fields'].append(c['proofs'][0]['fields'][0])
    if kind=='already_resolved':c['proofs'][0]['fields'].append('pokemon.lastDamage')
    if kind in ('cache_reader','species_handler'):
        fn={'kind':'moves','effect':'unreviewed','path':'onModifySpecies' if kind=='species_handler' else 'onHit','body':'return target.hpPower;'}
        d['transport']['control']['closure']['functions'].append(fn);h['control']['closure']['functions'].append(copy.deepcopy(fn))
    if kind=='complete':c['complete_supported_domain_contract']=True
    if kind=='admission':c['admission']=True
    with pytest.raises(ValueError):validate_constructor_arguments(d,c,s,h,o)

@pytest.fixture(scope='module')
def native(evidence):
    with NativeConstructorPool(BUILD) as p:
        row={'seed':42,'construction_seed':[1,2,3,4],'teams':[0,1],'permutations':[list(range(6)),list(range(6))],'bring':[0,1,2,3,0,1,2,3],'mode':'cts'}
        reset(p,row);preview=p.constructor_trusted(0)
        p.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
        yield preview,p.constructor_trusted(0)

JS=r"""
const fs=require('node:fs'),{loadEngine,ReferenceBattle}=require('./scripts/selfplay_reference_env');
const {loadConstructorDomain,guardConstructor,constructorState,perturbConstructor,battleFunctions,pokemonFunctions}=require('./scripts/selfplay_constructor_state');
const bld=JSON.parse(fs.readFileSync(process.argv[1])),cohort=JSON.parse(fs.readFileSync(bld.artifacts['cohort.json'].path)),dex=JSON.parse(fs.readFileSync(bld.artifacts['dex.json'].path));
const ids=Object.fromEntries(['species','abilities','items','types'].map(k=>[k,Object.fromEntries(dex[k].map(r=>[r.id,r.numeric_id]))]));
const e=new ReferenceBattle(loadEngine(bld.engine_root),{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed:[1,2,3,4],information_mode:'cts'});
const original=e.battle.sides.flatMap(s=>[...s.pokemon]),d=loadConstructorDomain(e,cohort,bld);guardConstructor(e,d);const preview=constructorState(e,ids);
e.step(e.views().map(v=>({decision_id:v.request.decision_id,order:['r0','r1','r2','r3']})));
const b=e.battle,p=b.sides[0].pokemon[0],kind=process.argv[2],before=constructorState(e,ids),views=e.views();guardConstructor(e,d);
const guards={gen:()=>b.gen=1,geometry:()=>b.activePerHalf=1,team_generator:()=>b.teamGenerator={},not_fail:()=>b.NOT_FAIL=true,substitute:()=>b.HIT_SUBSTITUTE=1,fail:()=>b.FAIL=null,silent:()=>b.SILENT_FAIL=false,
 field_id:()=>b.field.id='x',avatar:()=>b.sides[0].avatar='x',z_move:()=>b.sides[0].zMoveUsed=true,dynamax:()=>b.sides[0].dynamaxUsed=false,
 foe:()=>b.sides[0].foe=b.sides[0],ally:()=>b.sides[0].allySide=b.sides[1],side_battle:()=>b.sides[0].battle={},pokemon_side:()=>p.side=b.sides[1],pokemon_battle:()=>p.battle={},field_battle:()=>b.field.battle={},
 species_definition:()=>p.species={...p.species},borrowed_health:()=>p.getHealth=b.sides[0].pokemon[1].getHealth,borrowed_details:()=>p.getFullDetails=b.sides[0].pokemon[1].getFullDetails,
 happiness:()=>p.happiness=0,dynamax_level:()=>p.dynamaxLevel=0,gigantamax:()=>p.gigantamax=true,pp_ups:()=>p.ppUps[0]=0,show_cure:()=>p.showCure=null,
 scratch:()=>p.m.x=1,truant:()=>p.truantTurn=true,bond:()=>p.bondTriggered=true,hero:()=>p.heroMessageDisplayed=true,sword:()=>p.swordBoost=true,shield:()=>p.shieldBoost=true,syrup:()=>p.syrupTriggered=true,
 stellar:()=>p.stellarBoostedTypes.push('Fire'),mega_x:()=>p.canMegaEvoX=null,mega_y:()=>p.canMegaEvoY=null,ultra:()=>p.canUltraBurst=true,can_giga:()=>b.sides[0].pokemon[1].canGigantamax=null,tera:()=>p.canTerastallize=false,
 volatile_stale:()=>p.volatileStaleness='external',pending_stale:()=>p.pendingStaleness='internal',tera_preview:()=>b.ruleTable.set('teratypepreview','')};
const values={hp:()=>p.hp--,max_hp:()=>p.maxhp++,stats:()=>p.storedStats.atk++,boost:()=>p.boosts.atk++,ability:()=>p.ability='intimidate',base_ability:()=>p.baseAbility='intimidate',item:()=>p.item='',status:()=>p.status='frz',
 types:()=>p.types=['Fire'],apparent_type:()=>p.apparentType='Fire',weight:()=>p.weighthg++,speed:()=>p.speed++,order:()=>b.sides[0].pokemon.reverse(),active:()=>b.sides[0].active.reverse()};
if(kind.startsWith('battle_function_'))guards[kind]=()=>b[kind.slice(16)]=function(){return 0;};
if(kind.startsWith('pokemon_function_'))guards[kind]=()=>p[kind.slice(17)]=function(){return 0;};
if(guards[kind]){guards[kind]();let rejected=false;try{guardConstructor(e,d);}catch(x){rejected=/Unsupported constructor/.test(x.message);}if(!rejected)throw Error('Guard accepted');console.log(JSON.stringify({rejected}));}
else if(values[kind]){values[kind]();console.log(JSON.stringify({state:constructorState(e,ids)}));}
else if(kind==='normal')console.log(JSON.stringify({preview,state:before}));
else {const changed=perturbConstructor(e,kind,0,original);guardConstructor(e,d);if(JSON.stringify(constructorState(e,ids))!==JSON.stringify(before)||JSON.stringify(e.views())!==JSON.stringify(views)||changed<=0)throw Error('Bad constructor witness');console.log(JSON.stringify({state:before,changed}));}
"""
GUARDS=['gen','geometry','team_generator','not_fail','substitute','fail','silent','field_id','avatar','z_move','dynamax','foe','ally','side_battle','pokemon_side','pokemon_battle','field_battle','species_definition',
 'borrowed_health','borrowed_details','happiness','dynamax_level','gigantamax','pp_ups','show_cure','scratch','truant','bond','hero','sword','shield','syrup','stellar','mega_x','mega_y','ultra','can_giga','tera','volatile_stale','pending_stale','tera_preview']
FUNCTIONS=['battle_function_'+k for k in ('toID','trunc','clampIntRange','init','statModify','calculatePP')]+['pokemon_function_'+k for k in ('getFullDetails','getHealth','getActionSpeed','formeChange','clearVolatile')]
VALUES=['hp','max_hp','stats','boost','ability','base_ability','item','status','types','apparent_type','weight','speed','order','active']
@pytest.mark.parametrize('kind',GUARDS+FUNCTIONS+VALUES+['normal','hidden_power','legacy_choices','pruned_objects','combined'])
def test_independent_values_exact_guards_and_witnesses(evidence,native,kind):
    r=subprocess.run(['node','-e',JS,str(BUILD),kind],cwd=ROOT,capture_output=True,text=True,timeout=20)
    assert r.returncode==0,r.stderr
    result=json.loads(r.stdout)
    if kind in GUARDS+FUNCTIONS:assert result['rejected'] is True
    elif kind in VALUES:assert result['state']!=native[1]
    else:
        assert result['state']==native[1]
        if kind=='normal':assert result['preview']==native[0]

def test_requires_constructor_extension(evidence):
    with pytest.raises(ValueError,match='constructor extension'):NativeConstructorPool(Path(evidence[0]['constructor_foundation']['path']))

def test_witness_comparison_keeps_actual_primitives():
    from scripts.check_selfplay_constructor_witnesses import semantic_reference
    step={'omissions':{},'control':{'witness':{},'state':{}},'transport':{'witness':{},'state':{}},'constructor':{'witness':{},'state':{'hp':12}}}
    a={'id':'basis','preview':{'transport':copy.deepcopy(step['transport']),'constructor':copy.deepcopy(step['constructor'])},'initial':copy.deepcopy(step),'boundaries':[]}
    b=copy.deepcopy(a);b['initial']['constructor']['witness']={'changed':42}
    assert semantic_reference(a)==semantic_reference(b)
    b['initial']['constructor']['state']['hp']=11
    assert semantic_reference(a)!=semantic_reference(b)
