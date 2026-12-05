"""Closed Moonblast entry, public policy and independent one-cell arithmetic."""
import copy,json,subprocess,sys
from pathlib import Path
import pytest
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.moonblast_driver import validate_schedule
from src.doubles.selfplay.moonblast_statistics import evaluate
ROOT=Path(__file__).resolve().parents[2]

def schedule():return strict_json(ROOT/'tmp/selfplay-p3y-start-01/dev-schedule.json')
def design():return strict_json(ROOT/'config/selfplay/moonblast_statistics.json')
def test_frozen_complete_schedule():
    s=strict_json(ROOT/'tmp/selfplay-p3y-start-01/schedule.json');assert len(validate_schedule(s)['games'])==256
    assert {r['mechanics_policy'] for r in s['games']}=={'moonblast'}
@pytest.mark.parametrize('key,value',[('seed',True),('seed',1.0),('chance_mode','legacy'),('mechanics_policy','burn'),('teams',[0,2]),('cap',0),('cap',1001),('construction_seed',[0]*3),('bring',[0]*8),('patches',[]),('scripted',[]),('reference_run',None)])
def test_rejected_inputs(key,value):
    s=schedule();s['games'][0][key]=value
    with pytest.raises(ValueError):validate_schedule(s)
def test_old_family_hash_rejects():
    s=schedule();s['design_sha256']=strict_json(ROOT/'tmp/selfplay-p3x-start-01/dev-schedule.json')['design_sha256']
    with pytest.raises(ValueError):validate_schedule(s)
def test_rejection_before_output_or_native(tmp_path):
    s=schedule();s['games'][0]['patches']=[];p=tmp_path/'bad.json';p.write_text(json.dumps(s));out=tmp_path/'absent'
    r=subprocess.run([sys.executable,'scripts/check_selfplay_moonblast.py','--build','absent','--schedule',str(p),'--out',str(out)],cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert r.returncode and 'Unsupported row keys' in r.stderr and not out.exists()
@pytest.mark.parametrize('change',['duplicate','float','extra','old-policy'])
def test_node_rejects_before_engine(change,tmp_path):
    s=schedule()
    if change=='extra':s['games'][0]['scripted']=[]
    if change=='old-policy':s['games'][0]['mechanics_policy']='burn'
    text=json.dumps(s,indent=2)+'\n'
    if change=='float':text=text.replace('"cap": 200','"cap": 200.0',1)
    if change=='duplicate':text=text.replace('"cap": 200','"cap": 200, "cap": 200',1)
    p=tmp_path/'bad.json';p.write_text(text);b=strict_json(ROOT/'tmp/selfplay-p3w-build-01/build-manifest.json');out=ROOT/'tmp'/('p3y-reject-'+tmp_path.name)
    r=subprocess.run(['node','scripts/selfplay_moonblast_oracle.js',b['engine_root'],b['artifacts']['cohort.json']['path'],b['artifacts']['dex.json']['path'],str(p),str(out),b['history_certificate']['path'],'tmp/selfplay-p3w-build-01/build-manifest.json'],cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert r.returncode and 'Closed driver' in r.stderr and not out.exists()
def choose(v):
    script="const p=require('./scripts/selfplay_moonblast_policy');const v=JSON.parse(process.argv[1]);function freeze(x){if(x&&typeof x==='object'){Object.values(x).forEach(freeze);Object.freeze(x);}}freeze(v);console.log(JSON.stringify(p.pairs(v,'moonblast')));"
    r=subprocess.run(['node','-e',script,json.dumps(v)],cwd=ROOT,capture_output=True,text=True,timeout=30);assert not r.returncode,r.stderr;return json.loads(r.stdout)
def view():
    moves=[('moonblast',1),('moonblast',2),('protect',0),('scald',1),('recover',0),('moonblast',-1)]
    return {'observation':{'own':[{'active_slot':0,'set':{'species':'Primarina'},'hp':{'hp':100,'max_hp':100}}],'public':{'active':{'foe':['f0','f1']},'creatures':{'f0':{'species':'Milotic'},'f1':{'species':'Garchomp'}}}},'request':{'phase':'move','slots':[[{'kind':'move','move_id':m,'target':t,'code':i} for i,(m,t) in enumerate(moves)],[{'kind':'pass','code':99}]],'legal_pairs':[[i,99] for i in range(6)]}}
def test_policy_targets_public_milotic_and_preserves_inputs():assert choose(view())==[[0,99]]
def test_hidden_or_rng_extras_cannot_change_choice():
    v=view();before=choose(v);v['trusted']={'rng':[0]*4};v['observation']['opponent_private']={'hp':1};assert choose(v)==before
def test_own_hp_recover_uses_legal_menu():
    v=view();v['observation']['own'][0]['set']['species']='Milotic';v['observation']['own'][0]['hp']['hp']=30;assert choose(v)==[[4,99]]
def sample(i,outcome=None):return {'id':str(i),'complete':True,'boundaries':1,'unique_words':1,'selected':{} if outcome is None else {'secondary-spa-10':outcome}}
def test_old_missing_cell_does_not_pass_single_cell_gate():
    r=evaluate([sample(i,int(i<3)) for i in range(53)],design());assert not r['cell_pass'] and not r['tests'][0]['coverage_pass']
def test_fixed_well_powered_cell_passes():
    r=evaluate([sample(i,int(i<26)) for i in range(256)],design());assert r['cell_pass'] and len(r['tests'])==1 and r['prior_families_pooled'] is False
def test_first_eligible_game_denominator_and_missing_observations():
    r=evaluate([sample(i,int(i<26)) for i in range(256)]+[sample('missing')],design());assert r['tests'][0]['eligible_games']==256 and r['games']==257
def test_duplicate_games_reject():
    with pytest.raises(ValueError):evaluate([sample(0,1),sample(0,1)],design())
def test_rejected_distribution_never_passes():assert not evaluate([sample(i,1) for i in range(256)],design())['cell_pass']
