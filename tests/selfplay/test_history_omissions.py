"""Concrete source arguments, guards and counterfactual continuation witnesses."""
import copy,json,os,subprocess
from pathlib import Path
import pytest
from src.doubles.selfplay.omissions import read_certificate,validate_arguments
from scripts.audit_selfplay_admission import verify_manifest

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/'tmp/selfplay-p3l-build-final-01/build-manifest.json'
CERT=ROOT/os.environ.get('SELFPLAY_OMISSION_CERTIFICATE','tmp/selfplay-p3l-proof-final-02/run-manifest.json')

@pytest.fixture(scope='module')
def proof():
    c=read_certificate(CERT,BUILD,ROOT/'config/selfplay/history_omissions.json')
    return c,json.loads((ROOT/'config/selfplay/history_omissions.json').read_text()),json.loads(Path(c['artifacts']['read-paths.json']['path']).read_text())

def test_source_bound_arguments_are_partial_and_exact(proof):
    c,contract,sites=proof;summary=validate_arguments(c['closure'],contract,sites)
    assert summary['resolved_reference_decisions']==19 and summary['proofs']==9
    assert summary['admission'] is False and summary['complete_supported_domain_contract'] is False
    assert c['native_training_teams_admitted']==0
    overlay=json.loads(Path(c['artifacts']['reference-decisions.json']['path']).read_text())
    assert overlay['remaining_unresolved']==176

@pytest.mark.parametrize('change',['reader','helper','emergency','lock','disable','core','argument','duplicate'])
def test_unreviewed_dependency_or_missing_argument_rejects(proof,change):
    c,contract,sites=copy.deepcopy(proof);functions=c['closure']['functions']
    if change in ('reader','helper','emergency','lock','disable'):
        path,body={'reader':('onTry','return pokemon.lastItem;'),'helper':('onTry','return pokemon.getLastDamagedBy();'),
                   'emergency':('onAnyEmergencyExit','return true;'),'lock':('onLockMove','return "struggle";'),
                   'disable':('onDisableMove','return false;')}[change]
        functions.append({'kind':'abilities','effect':'static','path':path,'body':body})
    if change=='core':sites.append({'file':'dist/sim/pokemon.js','method':'newReader','fields':['lastItem']})
    if change=='argument':contract['proofs'][0]['argument']=''
    if change=='duplicate':contract['proofs'][1]['fields'].append(contract['proofs'][0]['fields'][0])
    with pytest.raises(ValueError):validate_arguments(c['closure'],contract,sites)

JS=r"""
const fs=require('node:fs'),assert=require('node:assert/strict');
const {loadEngine,ReferenceBattle}=require('./scripts/selfplay_reference_env');
const {loadDomain,guardOmissions,perturbOmissions}=require('./scripts/selfplay_omission_state');
const certificate=JSON.parse(fs.readFileSync(process.argv[1])),engine=process.argv[2],cohort=JSON.parse(fs.readFileSync(process.argv[3]));
const e=new ReferenceBattle(loadEngine(engine),{format_id:cohort.format_id,teams:cohort.teams.map(t=>t.runtime),seed:[1,2,3,4],information_mode:'cts'});
e.step(e.views().map(v=>({decision_id:v.request.decision_id,order:['r0','r1','r2','r3']})));
const b=e.battle,all=e.rosters.flatMap((rs,s)=>rs.map(r=>b.sides[s].pokemon.find(p=>p.set.name===r.id)||null));
const domain=loadDomain(e,cohort,certificate),p=all.find(Boolean),kind=process.argv[4];guardOmissions(e,all,domain);
const change={ability:()=>p.ability='pickup',item:()=>p.item='leppaberry',known_type:()=>p.knownType=false,lock:()=>p.volatiles.encore={},
 event:()=>b.events={onEmergencyExit:[]},generation:()=>b.gen=2,field:()=>b.field.pseudoWeather.magicroom={},
 slot_condition:()=>b.sides[0].slotConditions[0].reflect={},transform:()=>p.transformed=true,
 move:()=>{p.set.moves[0]='lastresort';p.moveSlots[0].id='lastresort';},
 identity:()=>p.baseMoveSlots[0]={...p.baseMoveSlots[0]},
 active_disable:()=>{const q=all.find(q=>q?.isActive&&q.hp&&q.moveSlots.some(m=>m.id==='fakeout'));const m=q.moveSlots.find(m=>m.id==='fakeout');m.disabled=true;m.disabledSource='Fake Out';}};
if(change[kind]){change[kind]();assert.throws(()=>guardOmissions(e,all,domain),/Unsupported omission/);}
else {
  const before=e.views();let changes=perturbOmissions(e,all,kind,0);guardOmissions(e,all,domain);
  assert.ok(changes>0);assert.deepEqual(e.views(),before);
}
"""

@pytest.mark.parametrize('kind',['ability','item','known_type','lock','event','generation','field','slot_condition','transform','move','identity','active_disable',
                                'moves','results','boosts','damage','attacked','items','slot_used','bench_disable','combined'])
def test_guard_excludes_consumers_and_histories_do_not_change_current_view(proof,kind):
    b=verify_manifest(BUILD)
    r=subprocess.run(['node','-e',JS,str(CERT),b['engine_root'],b['artifacts']['cohort.json']['path'],kind],cwd=ROOT,capture_output=True,text=True,timeout=20)
    assert r.returncode==0,r.stderr

def test_certificate_rejects_evidence_mutation(proof,tmp_path):
    c=copy.deepcopy(proof[0]);row=next(iter(c['artifacts'].values()));row['sha256']='0'*64
    from src.doubles.selfplay.provenance import digest
    c.pop('manifest_sha256');c['manifest_sha256']=digest(c);path=tmp_path/'bad.json';path.write_text(json.dumps(c))
    with pytest.raises(ValueError):read_certificate(path,BUILD,ROOT/'config/selfplay/history_omissions.json')

def test_witness_comparison_removes_only_declared_nonsemantic_metadata():
    from scripts.check_selfplay_omission_witnesses import semantic_reference
    a={'id':'base','initial':{'omissions':{}},'boundaries':[{'omissions':{},'trace':[{'channel':7,'word':11,'stack':['a']}],'log':['|t:|123','|move|p1a|Protect'],'hp':50}]}
    b=copy.deepcopy(a);b['id']='mutant';b['boundaries'][0]['log'][0]='|t:|456';b['boundaries'][0]['trace'][0]['stack']=['b']
    assert semantic_reference(a)==semantic_reference(b)
    for field,value in [('hp',49),('log',['|t:|456','|move|p1a|Struggle'])]:
        c=copy.deepcopy(b);c['boundaries'][0][field]=value
        assert semantic_reference(a)!=semantic_reference(c)
    c=copy.deepcopy(b);c['boundaries'][0]['trace'][0]['word']=12
    assert semantic_reference(a)!=semantic_reference(c)


def test_native_repair_is_exactly_the_reviewable_journal_delta(proof):
    from scripts.build_selfplay_history import transforms,FOUNDATION
    from scripts.build_selfplay_boundary import replace_once
    base=verify_manifest(FOUNDATION);build=verify_manifest(BUILD)
    from src.doubles.selfplay.provenance import file_hash
    assert build['foundation']['sha256']==file_hash(FOUNDATION)
    for name,row in base['artifacts'].items():
        if '/' in name or not name.endswith('.rs'):continue
        expected=Path(row['path']).read_text(encoding='utf-8-sig')
        for old,new in transforms().get(name,[]):expected=replace_once(expected,old,new)
        if name=='combined.rs':expected+='\ninclude!("history_repairs.rs");\n'
        assert Path(build['artifacts'][name]['path']).read_text(encoding='utf-8-sig')==expected,name


def test_legal_intimidate_cap_complete_game_matches_both_journals(proof):
    import tempfile
    from scripts.check_selfplay_omissions import check,references
    # The temporary parent is explicitly inside this workspace's tmp directory.
    with tempfile.TemporaryDirectory(prefix='pytest-intimidate-',dir=ROOT/'tmp') as parent:
        out=Path(parent)/'campaign'
        check(out,BUILD,schedule_path=ROOT/'tests/fixtures/selfplay_journal/intimidate_cap.json',certificate_path=CERT)
        m=verify_manifest(out/'run-manifest.json')
        assert m['errors']==0 and m['complete_diagnostic_games']==1
        ref=next(references(out/'reference.jsonl'))
        assert any(e['type']=='-unboost' and e['fields'][1:]==['atk','0'] for e in ref['boundaries'][-1]['journals'][0]['events'])
