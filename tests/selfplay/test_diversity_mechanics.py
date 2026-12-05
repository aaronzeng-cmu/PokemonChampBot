"""Actual mechanic application, source erasure, prospective selection and gates."""
import copy,json
from pathlib import Path
import pytest
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_diversity_mechanics import driver_sources,edits
from src.doubles.selfplay.diversity_mechanics import NativeDiversityMechanicsPool
from src.doubles.selfplay import diversity_mechanics_statistics as stats
from src.doubles.selfplay.provenance import file_hash
from src.doubles.selfplay.retention import audit_contract

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/'tmp/selfplay-p3aw-build-03/build-manifest.json'

def event(word=0,position=1,forced=False):
 return dict(kind='hh-accuracy',turn=1,position=position,source=0,target=6,accuracy=None if forced else 95,
    forced=forced,hit=True if forced else word*100//2**32<95,word=None if forced else word,
    source_accuracy_stage=0,target_evasion_stage=0,source_ability='noguard' if forced else 'grassysurge',target_ability='static')

def game(events,words):
 frame={'proof':{'mechanic_events':events,'connected':{'queue':{'actions':[]}}},
    'state':{'phase':4,'mons':[{'hp':1,'status':0,'ability':0} for _ in range(12)],'active':[0,1,6,7]},
    'effects':{'sides':[{},{}],'active_speeds':[1]*12},'words':words}
 return {'id':0,'complete':True,'boundaries':[frame]},{'construction_seed':[1,2,3,4],'audit_rng':True,'mechanic_audit':True}

def test_first_eligible_failure_is_selected_before_later_success():
 g,r=game([event(2**32-1,1),event(0,2)],[2**32-1,0])
 s=stats.sample(g,r,{'aerilate':1});assert s['highhorsepower']['success']==0
 assert s['highhorsepower']['receipt']['ordinal']==0 and s['event_counts']['hh-accuracy']==2

def test_forced_hit_consumes_no_word_and_cannot_enter_numeric_cell():
 g,r=game([event(forced=True,position=0)],[])
 assert stats.sample(g,r,{'aerilate':1})['highhorsepower'] is None

@pytest.mark.parametrize('field,value', [('hit',False),('word',2**32),('position',0),('forced',True),
 ('accuracy',94),('source_accuracy_stage',7),('source',12),('target',-1),('source_ability','noguard')])
def test_accuracy_application_or_word_drift_rejects(field,value):
 e=event();e[field]=value
 with pytest.raises(ValueError):stats.validate_event(e,[0])

@pytest.mark.parametrize('mutation',('forced-word','forced-miss','unknown','foreign-side','duration','power','marker'))
def test_non_accuracy_application_controls(mutation):
 if mutation.startswith('forced'):
  e=event(forced=True,position=0);e['word' if mutation=='forced-word' else 'hit']=0 if mutation=='forced-word' else False
 elif mutation=='unknown':e={'kind':'foreign','turn':1,'position':0,'source':0}
 elif mutation in ('foreign-side','duration'):
  e=dict(kind='tailwind',turn=1,position=0,source=0,side=1 if mutation=='foreign-side' else 0,action='start',duration=3 if mutation=='duration' else 4)
 else:
  e=dict(kind='aerilate-power',turn=1,position=0,source=0,target=6,move='hypervoice',type='Flying',marker=mutation!='marker',base_power=90,modified_power=107 if mutation=='power' else 108,tailwind=True)
 with pytest.raises(ValueError):stats.validate_event(e,[])

@pytest.mark.parametrize('mutation',('incomplete','counterfactual','disabled','no-words','changed-prefix'))
def test_non_natural_or_broken_trace_cannot_enter_samples(mutation):
 g,r=game([event()],[0])
 if mutation=='incomplete':g['complete']=False
 elif mutation=='counterfactual':r['perturb']='history'
 elif mutation=='disabled':r['mechanic_audit']=False
 elif mutation=='no-words':r['audit_rng']=False
 else:
  g['boundaries'].append(copy.deepcopy(g['boundaries'][0]));g['boundaries'][1]['proof']['mechanic_events']=[]
 with pytest.raises(ValueError):stats.sample(g,r,{'aerilate':1})

def samples(n=1000,k=950):
 return [{'id':i,'construction_seed':[i,2,3,4],'boundaries':100,
    'highhorsepower':{'success':int(i<k)},'coverage':{name:{} for name in stats.INTERACTION_FLOORS}} for i in range(n)]

def test_synthetic_nominal_gates_pass_without_admission_or_historical_credit():
 r=stats.evaluate(samples());assert r['extension_validation_pass']
 assert r['admission'] is False and r['complete_supported_domain_contract'] is False
 assert r['historical_family']['validation_credit'] is False

def test_coverage_precision_distribution_are_separate_gates():
 low=stats.evaluate(samples(20,19));assert not low['highhorsepower']['coverage_pass'] and not low['highhorsepower']['precision_pass']
 biased=stats.evaluate(samples(1000,1000));assert not biased['highhorsepower']['distribution_pass'] and not biased['extension_validation_pass']

def test_repeated_seed_or_label_cannot_create_samples():
 s=samples(2,1);s[1]['construction_seed']=s[0]['construction_seed']
 with pytest.raises(ValueError):stats.evaluate(s)
 s=samples(2,1);s[1]['id']=s[0]['id']
 with pytest.raises(ValueError):stats.evaluate(s)

@pytest.mark.parametrize('field',('admission','admission_campaign_allowed','complete_supported_domain_contract','conditional_iid_claim'))
def test_proposal_cannot_self_approve(tmp_path,monkeypatch,field):
 d=stats.specification();d[field]=True;p=tmp_path/'proposal.json';p.write_text(json.dumps(d));monkeypatch.setattr(stats,'DESIGN',p)
 with pytest.raises(ValueError):stats.specification()

@pytest.mark.parametrize('name',stats.HISTORICAL_SOURCES)
def test_every_old_requirement_or_acceptance_binding_is_required(tmp_path,monkeypatch,name):
 d=stats.specification();d['historical_family_sources'].pop(name);p=tmp_path/'proposal.json';p.write_text(json.dumps(d));monkeypatch.setattr(stats,'DESIGN',p)
 with pytest.raises(ValueError):stats.specification()

@pytest.mark.parametrize('name',tuple(driver_sources()))
def test_driver_changes_are_exact_separate_transforms(name):
 assert (ROOT/name).read_text()==driver_sources()[name]

def test_audit_source_transform_erases_to_exact_prior_files():
 b=verify_manifest(BUILD);base=verify_manifest(ROOT/'tmp/selfplay-p3av-build-06/build-manifest.json')
 for name,rows in edits().items():
  text=Path(b['artifacts'][name]['path']).read_text(encoding='utf-8-sig')
  for old,new in reversed(rows):
   assert text.count(new)==1;text=text.replace(new,old)
  assert text==Path(base['artifacts'][name]['path']).read_text(encoding='utf-8-sig')
 c=json.loads(Path(b['artifacts']['mechanic-retention-contract.json']['path']).read_text());inv=audit_contract(b,c)
 assert (inv['types'],inv['fields'])==(18,143)

@pytest.mark.parametrize('teams',([0,2],[2,0],[2,2]))
def test_opt_in_is_atomic_owned_readonly_and_never_enables_training(teams):
 with NativeDiversityMechanicsPool(BUILD,2) as p:
  p.reset_preview_diagnostic(0,[10,21,30,40],42,teams);p.enable_gen5_diagnostic(0)
  with pytest.raises(ValueError):p.enable_mechanic_audit(0)
  p.submit_preview_diagnostic(0,[[0,3,1,4],[0,3,1,4]],0)
  assert p.mechanic_events_trusted(0) is None
  p.enable_mechanic_audit(0);before=p.future_trusted(0,1)
  assert p.mechanic_events_trusted(0)==[] and p.future_trusted(0,1)==before
  with pytest.raises(ValueError):p.enable_mechanic_audit(0)
  assert p.future_trusted(0,1)==before
  snap=p.snapshot_trusted(0);p.restore_trusted(1,snap);p.free_snapshot(snap);assert p.mechanic_events_trusted(1)==[]
  with pytest.raises(ValueError):p.reset_training(0)

def test_all_260_prior_sources_stay_exact():
 f=verify_manifest(ROOT/'tmp/selfplay-p3av-freeze-01/run-manifest.json')
 assert len(f['sources'])==260 and all(file_hash(ROOT/n)==h for n,h in f['sources'].items())
