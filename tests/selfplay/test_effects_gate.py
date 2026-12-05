"""Closed entry, real application lineage, suppression and precision regressions."""
import copy,json,subprocess,sys
from pathlib import Path
import pytest
from src.doubles.selfplay.closed_driver import strict_json,validate_schedule,specification
from src.doubles.selfplay.effects_statistics import application,game_sample,evaluate,cells,nominal_trials,interval,combined_branch

ROOT=Path(__file__).resolve().parents[2]
def schedule():return strict_json(ROOT/'tmp/selfplay-p3w-start-01/dev-schedule.json')
def design():return strict_json(ROOT/'config/selfplay/effects_statistics.json')
def actual():
    with (ROOT/'tmp/selfplay-p3w-dev-06/reference.jsonl').open() as f:return json.loads(f.readline())
def event(role):return next(e for f in actual()['boundaries'] for e in f['mechanics'] if e['role']==role)

def test_valid_schedule_and_zero_constructor_seed():
    s=schedule();s['games'][0]['construction_seed']=[0,0,0,0];assert validate_schedule(s)==s

@pytest.mark.parametrize('key,value',[('chance_mode','legacy'),('mode','perfect_information_diagnostic'),('seed',True),('seed',1.0),('construction_seed',None),('construction_seed',[1,2,3,65536]),('teams',[0,2]),('teams',None),('permutations',None),('permutations',[[0]*6,[0]*6]),('bring',None),('bring',[0]*8),('cap',0),('cap',1001),('mechanics_policy','eval')])
def test_reject_invalid_row_before_loading(key,value,tmp_path):
    s=schedule();s['games'][0][key]=value
    with pytest.raises(ValueError):validate_schedule(s)

@pytest.mark.parametrize('key',['patches','scripted','reseed','callback','format_id','chance_profile'])
def test_reject_even_empty_extra_routes(key):
    s=schedule();s['games'][0][key]=None
    with pytest.raises(ValueError):validate_schedule(s)

@pytest.mark.parametrize('key,value',[('games',[]),('games',{}),('admission',True),('origin','bad\ntext'),('origin','\ud800'),('schema','other'),('design_sha256','0'*64)])
def test_reject_schedule_schema_and_design(key,value):
    s=schedule();s[key]=value
    with pytest.raises(ValueError):validate_schedule(s)

def test_duplicate_case_ids_and_json_keys_cannot_select_last_value(tmp_path):
    s=schedule();s['games'][1]['id']=s['games'][0]['id']
    with pytest.raises(ValueError):validate_schedule(s)
    p=tmp_path/'duplicate.json';p.write_text('{"seed":1,"seed":2}')
    with pytest.raises(ValueError,match='Duplicate'):strict_json(p)

def test_python_entry_rejects_before_output_or_native_work(tmp_path):
    s=schedule();s['games'][0]['patches']=[];p=tmp_path/'bad.json';p.write_text(json.dumps(s));out=tmp_path/'never-created'
    r=subprocess.run([sys.executable,'scripts/check_selfplay_effects.py','--build','missing-build','--schedule',str(p),'--out',str(out)],cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert r.returncode and not out.exists() and 'Unsupported row keys' in r.stderr and 'missing-build' not in r.stderr.split('ValueError:')[-1]

@pytest.mark.parametrize('kind',['unbound-seal','different-rows'])
def test_reference_replay_validates_before_output_or_native_loading(kind,tmp_path):
    s=tmp_path/'schedule.json';s.write_text(json.dumps(schedule(),indent=2)+'\n');out=tmp_path/'never-created'
    ref=tmp_path/'unbound.json';ref.write_text('{}')
    if kind=='different-rows':ref=ROOT/'tmp/selfplay-p3w-uniform-final-02/run-manifest.json'
    r=subprocess.run([sys.executable,'scripts/check_selfplay_effects.py','--build','tmp/selfplay-p3w-build-01/build-manifest.json','--schedule',str(s),'--reference-run',str(ref),'--out',str(out)],cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert r.returncode and not out.exists()
    assert ('closed sealed-reference binding' if kind=='unbound-seal' else 'Reference rows changed') in r.stderr

@pytest.mark.parametrize('kind',['patch','float','duplicate','noncanonical','alternate-pool'])
def test_direct_node_entry_rejects_before_engine_or_output(kind,tmp_path):
    b=strict_json(ROOT/'tmp/selfplay-p3u-build-final-02/build-manifest.json');s=schedule()
    if kind=='patch':s['games'][0]['patches']=[]
    if kind=='alternate-pool':s['games'][0]['teams']=[0,2]
    text=json.dumps(s,indent=2)+'\n'
    if kind=='float':text=text.replace('"cap": 200','"cap": 200.0',1)
    if kind=='duplicate':text=text.replace('"cap": 200','"cap": 200, "cap": 200',1)
    if kind=='noncanonical':text=json.dumps(s)
    p=tmp_path/'bad.json';p.write_text(text);out=ROOT/'tmp'/('node-reject-'+tmp_path.name+'.jsonl')
    args=['node','scripts/selfplay_effects_oracle.js',b['engine_root'],b['artifacts']['cohort.json']['path'],b['artifacts']['dex.json']['path'],str(p),str(out),b['history_certificate']['path'],'tmp/selfplay-p3u-build-final-02/build-manifest.json']
    r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert r.returncode and 'Closed driver' in r.stderr and not out.exists()

def test_real_applied_status_and_protect_checked():
    g=actual();assert game_sample(g,design())['coverage']['checked-application']>0

def test_successful_roll_without_actual_status_rejects():
    e=next(e for f in actual()['boundaries'] for e in f['mechanics'] if e['role']=='secondary' and any('|-status|' in line for line in e['application']['lines']))
    e['application']['lines']=[]
    with pytest.raises(ValueError,match='Applied mechanic mismatch'):application(e,design())

def test_knockout_suppresses_roll_instead_of_counting_as_failed_eligible_proc():
    e=next(e for f in actual()['boundaries'] for e in f['mechanics'] if e['role']=='secondary' and e['move']['id']=='zapcannon' and e['application']['before']['target']['hp']==0)
    a=application(e,design());assert a['blocked']=='knockout' and not a['eligible'] and a['success']==0

def test_false_application_to_knocked_out_target_rejects():
    e=next(e for f in actual()['boundaries'] for e in f['mechanics'] if e['role']=='secondary' and e['move']['id']=='zapcannon' and e['application']['before']['target']['hp']==0)
    e['application']['lines']=['|-status|'+e['application']['before']['target']['ident']+'|par']
    with pytest.raises(ValueError):application(e,design())

def test_bad_constructor_gender_rejects():
    g=actual();draw=next(d for d in g['initial']['chance']['state']['startup']['draws'] if d['role']=='gender');g['preview']['constructor_genders'][draw['uid']//6][draw['uid']%6]='bad'
    with pytest.raises(ValueError,match='constructor gender'):game_sample(g,design())

def test_inflated_protect_counter_rejects_before_sampling():
    e=event('protect');e['application']['before']['source']['stall']=999
    with pytest.raises(ValueError,match='Protect counter'):application(e,design())

def test_precision_is_required_even_when_distribution_does_not_reject():
    d=design();s={'id':'one','complete':True,'boundaries':1,'unique_words':1,'selected':{'thaw':0}}
    r=evaluate([s],d);t=next(t for t in r['tests'] if t['id']=='thaw')
    assert not t['distribution_rejected'] and not t['precision_pass'] and not r['applied_family_pass']

def test_planning_counts_are_prospective_and_realized_intervals_remain_checked():
    d=design();family=cells(d);assert len(family)==25
    for _,p in family:
        assert nominal_trials(p,d)>=64
    assert interval(0,0,25,d)==(0.,1.)

def par_attempt(blocked,will_act):
    return {'role':'paralysis','move':{'id':'protect'},'application':{'before':{'source':{'stall':3},'will_act':will_act}},'call':{'returned':blocked}}

@pytest.mark.parametrize('blocked',[False,True])
def test_last_action_is_excluded_before_paralysis_outcome(blocked):
    assert combined_branch([par_attempt(blocked,False)]) is None

def test_eligible_paralysis_block_is_a_combined_outcome():
    assert combined_branch([par_attempt(True,True)])=='par-block'

def test_eligible_unblocked_attempt_requires_real_protect_draw():
    with pytest.raises(ValueError,match='Missing conditional'):combined_branch([par_attempt(False,True)])
