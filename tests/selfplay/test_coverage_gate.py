"""Fresh coverage schema, pure public-view preferences and closed entry rejects."""
import copy,json,subprocess,sys
from pathlib import Path
import pytest
from src.doubles.selfplay.coverage_driver import validate_schedule
from src.doubles.selfplay.closed_driver import strict_json
ROOT=Path(__file__).resolve().parents[2]
def schedule():return strict_json(ROOT/'tmp/selfplay-p3x-start-01/dev-schedule.json')
def test_fixed_new_schedule_keeps_exact_domain():
    s=schedule();assert len(validate_schedule(s)['games'])==8;assert {r['mechanics_policy'] for r in s['games']}=={'burn','freeze','contact','terrain'}
@pytest.mark.parametrize('key,value',[('seed',True),('seed',1.0),('chance_mode','legacy'),('mechanics_policy','uniform'),('teams',[0,2]),('construction_seed',[0]*3),('bring',[0]*8),('cap',0),('cap',1001),('mode','diagnostic')])
def test_bad_coverage_rows_reject(key,value):
    s=schedule();s['games'][0][key]=value
    with pytest.raises(ValueError):validate_schedule(s)
@pytest.mark.parametrize('key',['patches','scripted','callback','reseed','format_id','reference_run'])
def test_no_new_input_routes(key):
    s=schedule();s['games'][0][key]=None
    with pytest.raises(ValueError):validate_schedule(s)
def test_old_design_hash_cannot_masquerade_as_new_family():
    s=schedule();s['design_sha256']=strict_json(ROOT/'tmp/selfplay-p3w-start-01/dev-schedule.json')['design_sha256']
    with pytest.raises(ValueError):validate_schedule(s)
def test_python_bad_input_precedes_output_and_native(tmp_path):
    s=schedule();s['games'][0]['patches']=[];path=tmp_path/'bad.json';path.write_text(json.dumps(s));out=tmp_path/'absent'
    r=subprocess.run([sys.executable,'scripts/check_selfplay_coverage.py','--build','absent-build','--schedule',str(path),'--out',str(out)],cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert r.returncode and 'Unsupported row keys' in r.stderr and not out.exists()
@pytest.mark.parametrize('change',['duplicate','float','extra','old-policy'])
def test_direct_node_bad_input_before_engine(change,tmp_path):
    s=schedule()
    if change=='extra':s['games'][0]['scripted']=[]
    if change=='old-policy':s['games'][0]['mechanics_policy']='uniform'
    text=json.dumps(s,indent=2)+'\n'
    if change=='float':text=text.replace('"cap": 200','"cap": 200.0',1)
    if change=='duplicate':text=text.replace('"cap": 200','"cap": 200, "cap": 200',1)
    p=tmp_path/'bad.json';p.write_text(text);b=strict_json(ROOT/'tmp/selfplay-p3w-build-01/build-manifest.json');out=ROOT/'tmp'/('p3x-node-reject-'+tmp_path.name)
    r=subprocess.run(['node','scripts/selfplay_coverage_oracle.js',b['engine_root'],b['artifacts']['cohort.json']['path'],b['artifacts']['dex.json']['path'],str(p),str(out),b['history_certificate']['path'],'tmp/selfplay-p3w-build-01/build-manifest.json'],cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert r.returncode and 'Closed driver' in r.stderr and not out.exists()
def view(species='Raichu',status='',foe_status=''):
    return {'observation':{'own':[{'active_slot':0,'set':{'species':species},'status':status,'hp':{'hp':100,'max_hp':100}}], 'public':{'active':{'foe':['f0','f1']},'creatures':{'f0':{'species':'Arcanine-Hisui','status':foe_status,'hp':{'fainted':False}},'f1':{'species':'Raichu','status':'','hp':{'fainted':False}}}}},'request':{'phase':'move','slots':[[{'kind':'move','move_id':m,'target':t,'code':i} for i,(m,t) in enumerate([('zapcannon',1),('fakeout',1),('protect',0),('extremespeed',2),('scald',1),('icebeam',1),('recover',0)])],[{'kind':'pass','code':99}]],'legal_pairs':[[i,99] for i in range(7)]}}
def choose(v,policy):
    script="const p=require('./scripts/selfplay_coverage_policy');const v=JSON.parse(process.argv[1]);function freeze(x){if(x&&typeof x==='object'){for(const y of Object.values(x))freeze(y);Object.freeze(x);}}freeze(v);console.log(JSON.stringify(p.pairs(v,process.argv[2])));"
    r=subprocess.run(['node','-e',script,json.dumps(v),policy],cwd=ROOT,capture_output=True,text=True,timeout=30);assert not r.returncode,r.stderr;return json.loads(r.stdout)
@pytest.mark.parametrize('species,status,foe,expected',[('Raichu','','',0),('Raichu','','par',1),('Arcanine-Hisui','','',3),('Arcanine-Hisui','par','',2)])
def test_contact_policy_reads_only_relevant_public_status(species,status,foe,expected):assert choose(view(species,status,foe),'contact')==[[expected,99]]
def test_hidden_extra_fields_and_rng_do_not_change_choice():
    v=view();before=choose(v,'contact');v['trusted']={'rng':[0]*4,'opponent_hp':1};v['observation']['public']['creatures']['f0']['hp']['exact']={'hp':1,'max_hp':1000}
    assert choose(v,'contact')==before
def test_fainted_paralyzed_public_entry_does_not_trigger_stalling():
    v=view(foe_status='par');v['observation']['public']['creatures']['f0']['hp']['fainted']=True;assert choose(v,'contact')==[[0,99]]
def test_own_hp_selects_recover_from_legal_pairs():
    v=view('Milotic');v['observation']['own'][0]['hp']['hp']=50;assert choose(v,'burn')==[[6,99]]
def test_targeted_milotic_preferences_are_different():
    assert choose(view('Milotic'),'burn')==[[4,99]];assert choose(view('Milotic'),'freeze')==[[5,99]]
