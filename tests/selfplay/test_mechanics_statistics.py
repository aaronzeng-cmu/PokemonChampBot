"""Coverage, uncertainty, first-opportunity sampling and closed-driver regressions."""
import copy,json
from pathlib import Path
import pytest
from src.doubles.selfplay.mechanics_statistics import probability,validate_design,validate_observations,evaluate,game_samples
from src.doubles.selfplay.chance_reachability import validate_row,validate_argument,selected_rng_callers

ROOT=Path(__file__).resolve().parents[2]
def design():return json.loads((ROOT/'config/selfplay/mechanics_statistics.json').read_text())
def contract():return json.loads((ROOT/'config/selfplay/chance_reachability.json').read_text())
def row():return json.loads((ROOT/'tmp/selfplay-p3v-start-01/schedule.json').read_text())['games'][0]
def sample(i=0):return {'id':str(i),'complete':True,'boundaries':1,'events':0,'selected':{},'damage':None,'combined':None,'opportunities':{}}

def test_integer_mapping_accounts_for_nondividing_width():
    p=probability(24,1)
    assert p.numerator/p.denominator>1/24 and p.numerator/p.denominator-1/24<1/2**32
    assert probability(16,8)==.5 and probability(100,100)==1

@pytest.mark.parametrize('width,threshold',[(0,0),(2,3),(2,-1),(2.0,1)])
def test_invalid_probability_rejects(width,threshold):
    with pytest.raises(ValueError):probability(width,threshold)

def test_absent_cells_block_completion_without_changing_multiplicity():
    result=evaluate([sample()],design())
    assert len(result['tests'])==40 and len(result['coverage_missing'])==40
    assert result['bonferroni_threshold']==.01/40 and not result['opportunity_gate_pass']
    assert not result['distribution_rejections'] and result['native_training_teams_admitted']==0

def test_rare_coverage_does_not_pass_when_pvalue_is_large():
    s=sample();s['selected']['accuracy-70']={'success':1,'ordinal':0}
    r=evaluate([s],design());t=next(t for t in r['tests'] if t['id']=='accuracy-70')
    assert t['pvalue']>.00025 and not t['coverage_pass'] and t['simultaneous_interval'][0]<.7<t['simultaneous_interval'][1]

def test_outlier_rejects_and_reports_simultaneous_interval():
    samples=[]
    for i in range(64):
        s=sample(i);s['selected']['accuracy-70']={'success':0,'ordinal':0};samples.append(s)
    r=evaluate(samples,design());t=next(t for t in r['tests'] if t['id']=='accuracy-70')
    assert t['coverage_pass'] and t['distribution_rejected'] and t['simultaneous_interval'][1]<.7

def test_duplicate_seeded_game_cannot_inflate_denominator():
    with pytest.raises(ValueError,match='Duplicate'):evaluate([sample(),sample()],design())

def event(ordinal,result):return {'ordinal':ordinal,'role':'damage','from':0,'to':16,'result':result,'move':None,'call':None}

def test_multiple_events_contribute_only_first_eligible_per_game():
    g={'id':'one','complete':True,'boundaries':[{'mechanics':[event(0,7),event(1,12)]}]}
    s=game_samples(g,design());r=evaluate([s],design())
    assert s['damage']==7 and s['opportunities']['damage']==2
    assert all(t['eligible_games']==1 for t in r['tests'] if t['id'].startswith('damage-'))

def test_repeated_trace_prefix_is_rejected():
    g={'id':'one','complete':True,'boundaries':[{'mechanics':[event(0,7)]},{'mechanics':[event(0,7)]}]}
    with pytest.raises(ValueError,match='Repeated'):game_samples(g,design())

def attack(role,ordinal,result,returned=None):
    return {'ordinal':ordinal,'role':role,'from':0,'to':{'accuracy':100,'critical':24,'damage':16}[role],'result':result,
        'move':{'group':0,'id':'focusblast','target':'normal','secondaries':[{'chance':10}]},'call':None if role=='damage' else {'kind':'chance','numerator':70 if role=='accuracy' else 1,'denominator':100 if role=='accuracy' else 24,'returned':returned},'applied_critical':returned}

def test_combined_missing_conditional_hit_draws_fails():
    g={'id':'one','complete':True,'boundaries':[{'mechanics':[attack('accuracy',0,60,True)]}]}
    with pytest.raises(ValueError,match='Missing real hit'):game_samples(g,design())

def test_combined_miss_has_its_own_branch_and_denominator():
    g={'id':'one','complete':True,'boundaries':[{'mechanics':[attack('accuracy',0,75,False)]}]}
    s=game_samples(g,design());assert s['combined']['branch']=='miss' and s['damage'] is None

def test_combined_real_hit_branch_and_applied_critical():
    g={'id':'one','complete':True,'boundaries':[{'mechanics':[attack('accuracy',0,60,True),attack('critical',1,0,True),attack('damage',2,7)]}]}
    assert game_samples(g,design())['combined']['branch']=='hit-crit-low'
    g['boundaries'][0]['mechanics'][1]['applied_critical']=False
    with pytest.raises(ValueError,match='critical application'):game_samples(g,design())

def test_closed_driver_accepts_frozen_valid_row_and_zero_seed():
    r=row();r['construction_seed']=[0,0,0,0];validate_row(r,contract())

@pytest.mark.parametrize('key,value',[('chance_mode','legacy'),('construction_seed',[1,2,3,65536]),('construction_seed',[True,2,3,4]),('seed',1.5),('teams',[0,2]),('mode','perfect_information_diagnostic'),('bring',[0]*8),('mechanics_policy','eval'),('cap',0)])
def test_closed_driver_rejects_unreviewed_values(key,value):
    r=row();r[key]=value
    with pytest.raises(ValueError):validate_row(r,contract())

@pytest.mark.parametrize('key',['patches','scripted','reseed','callback','format_id'])
def test_closed_driver_rejects_additional_routes(key):
    r=row();r[key]=None
    with pytest.raises(ValueError):validate_row(r,contract())

def test_argument_cannot_open_admission_or_omit_error_path():
    c=contract();validate_argument(c)
    c['proofs']=[p for p in c['proofs'] if p['id']!='source-snapshot-and-errors']
    with pytest.raises(ValueError):validate_argument(c)
    c=contract();c['admission']=True
    with pytest.raises(ValueError):validate_argument(c)

def test_selected_new_mutator_cannot_hide_behind_existing_callers():
    b=json.loads((ROOT/'tmp/selfplay-p3u-build-final-02/build-manifest.json').read_text());d=json.loads(Path(b['artifacts']['forward-domain.json']['path']).read_text());assert len(selected_rng_callers(d))==5
    d['payload']['constructor']['transport']['control']['closure']['functions'].append({'kind':'abilities','effect':'future','path':'onStart','body':'onStart(){ this.resetRNG(); }'})
    with pytest.raises(ValueError,match='mutator'):selected_rng_callers(d)

def actual_game():
    with (ROOT/'tmp/selfplay-p3v-dev-policies-01/reference.jsonl').open() as f:return json.loads(f.readline())

def test_actual_original_mechanic_observations_cover_every_native_checked_word():
    g=actual_game();n=validate_observations(g)
    assert n==len(g['boundaries'][-1]['gen5']['post_entry_words'])>0
    assert game_samples(g,design())['combined'] is not None

def test_deleted_actual_observation_cannot_pass_as_absent_coverage():
    g=actual_game();next(f for f in g['boundaries'] if f['mechanics'])['mechanics'].pop()
    with pytest.raises(ValueError):validate_observations(g)

def test_falsified_mechanic_label_rejects_against_independent_semantics():
    g=actual_game();next(f for f in g['boundaries'] if f['mechanics'])['mechanics'][0]['role']='accuracy'
    with pytest.raises(ValueError,match='observation disagreement'):validate_observations(g)

def test_falsified_actual_ordering_rejects_after_original_shuffle():
    g=actual_game()
    e=next(e for f in g['boundaries'] for e in f['mechanics'] if e['call'] and e['call']['kind']=='shuffle' and e['call']['end']-e['call']['start']==2)
    e['call']['after'][e['call']['start']]='false-participant'
    with pytest.raises(ValueError,match='ordering application'):game_samples(g,design())
