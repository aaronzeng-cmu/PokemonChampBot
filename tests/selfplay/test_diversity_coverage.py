"""Sparse policies, complete gates, fixed allocation and measurement controls."""
from pathlib import Path
import copy,json,subprocess,math
import pytest
from scripts.build_selfplay_diversity_coverage import driver_sources
from src.doubles.selfplay.diversity_sampling import schedule,allocate,block_allocation,LONG_WEIGHTS,DIAGNOSTIC_WEIGHTS,BENCHMARK_WEIGHTS
from src.doubles.selfplay.diversity_campaign_gates import specification,decision,SOURCE_OBLIGATIONS,COMPARISONS
from src.doubles.selfplay.diversity_profile import Measurements,Function
from src.doubles.selfplay.campaign_statistics import family
from src.doubles.selfplay.diversity_mechanics_statistics import specification as extension_spec
from src.doubles.selfplay.provenance import file_hash
ROOT=Path(__file__).resolve().parents[2]


def test_preserved_accepted_source_and_generated_adapters():
    from scripts.audit_selfplay_admission import verify_manifest
    f=verify_manifest(ROOT/'tmp/selfplay-p3ax-freeze-02/run-manifest.json')
    assert len(f['sources'])==280 and all(file_hash(ROOT/n)==h for n,h in f['sources'].items())
    for n,t in driver_sources().items():assert (ROOT/n).read_text()==t


def test_frozen_policy_counts_and_unique_prospective_seeds():
    s=schedule(DIAGNOSTIC_WEIGHTS,123,[(1,2,3,4)]);assert len(s['games'])==192
    assert s==schedule(DIAGNOSTIC_WEIGHTS,123,[(1,2,3,4)])
    seeds={tuple(r['construction_seed']) for r in s['games']};assert len(seeds)==192 and (1,2,3,4) not in seeds
    assert sum(LONG_WEIGHTS.values())==8192 and sum(BENCHMARK_WEIGHTS.values())==32
    for r in s['games']:
        assert len(r['bring'])==8 and all(sorted(p)==list(range(6)) for p in r['permutations'])
        assert len(set(r['bring'][:4]))==len(set(r['bring'][4:]))==4
        assert r['audit_rng'] and r['historical_audit'] and r['mechanic_audit']
    interaction=[r for r in s['games'] if r['policy']=='interaction']
    assert {(tuple(r['teams']),r['mode']) for r in interaction}=={((i,j),m) for i in range(3) for j in range(3) for m in ('cts','ots')}


@pytest.mark.parametrize('weights,seed',[({},1),({'x':1},1),({'parprotect':False},1),({'parprotect':0},1),({'parprotect':1},-1),({'parprotect':1},True)])
def test_invalid_sampling_rejected(weights,seed):
    with pytest.raises(ValueError):schedule(weights,seed)


@pytest.mark.parametrize('lanes',[2,4])
def test_block_plan_exact_and_stable(lanes):
    rows=schedule(DIAGNOSTIC_WEIGHTS,1)['games'];cost={p:i+1 for i,p in enumerate(LONG_WEIGHTS)}
    parts,loads,ordered=block_allocation(rows,lanes,cost)
    assert len(parts)==lanes and len({r['id'] for r in ordered})==192
    assert sorted(r['id'] for r in ordered)==list(range(192))
    assert all(len(part)==192//(lanes*8) for part in parts)
    chunks=[ordered[i:i+8] for i in range(0,len(ordered),8)]
    for lane in range(lanes):assert chunks[lane::lanes]==parts[lane]
    assert sum(loads)==sum(cost[r['policy']] for r in rows)
    assert (parts,loads,ordered)==block_allocation(rows,lanes,cost)


@pytest.mark.parametrize('cost',[0,-1,float('nan'),float('inf'),True])
def test_bad_costs_rejected(cost):
    with pytest.raises(ValueError):allocate([{'id':0,'policy':'p'}],2,{'p':cost})


@pytest.mark.parametrize('policy',['protect-streak','parprotect','deepfreeze','burn-long','moonblast','terrain','hh-direct'])
def test_public_policy_is_legal_deterministic_and_nonmutating(policy):
    p=ROOT/'tmp/selfplay-p3ay-probe-01/reference.jsonl'
    if not p.exists():pytest.skip('Retained development fixtures required')
    g=json.loads(next(p.open(encoding='utf-8')));views=[v for b in g['boundaries'] for v in b['views']]
    js="""
const P=require('./scripts/selfplay_sparse_coverage_policy'),assert=require('assert');const data=JSON.parse(require('fs').readFileSync(0,'utf8'));
for(const v of data.views){const before=JSON.stringify(v),a=P.choose(v,0,32,2,data.policy),b=P.choose(v,0,32,2,data.policy);assert.deepStrictEqual(a,b);assert.strictEqual(JSON.stringify(v),before);if(a)assert(v.request.legal_pairs.some(p=>JSON.stringify(p)===JSON.stringify(a.codes)));}
assert.throws(()=>P.choose(data.views[0],0,1,1,'unknown'),/Unclassified/);
"""
    r=subprocess.run(['node','-e',js],cwd=ROOT,input=json.dumps({'views':views,'policy':policy}),capture_output=True,text=True,timeout=30)
    assert r.returncode==0,r.stderr


def test_development_sparse_opportunities_are_real_not_first_successes():
    p=ROOT/'tmp/selfplay-p3ay-probe-01/historical-samples.json'
    if not p.exists():pytest.skip('Development fixture required')
    samples=json.loads(p.read_text());assert 'protect-27' in samples[0]['selected'] and samples[0]['selected']['protect-27']==0
    assert 'thaw' in samples[2]['selected'] and 'combined-par-block' in samples[1]['selected']


def good():
    h={'test_count':22,'games':8192,'boundaries':100000,'ordinary_family_pass':True,'coverage_missing':[],
       'precision_missing':[],'distribution_rejections':[],'tests':[{'id':label,'eligible_games':1000,'coverage_pass':True,'precision_pass':True,'distribution_rejected':False} for label,p in family()]}
    x={'games':8192,'boundaries':100000,'extension_validation_pass':True,
       'highhorsepower':{'eligible_games':1000,'half_width':.02,'coverage_pass':True,'precision_pass':True,'distribution_pass':True},
       'interactions':{k:{'eligible_games':v,'pass':True} for k,v in extension_spec()['interaction_minimum_eligible_games'].items()}}
    e={'scheduled_games':8192,'complete_games':8192,'unique_games':8192,'boundaries':100000,'mismatches':0,'unexplained_exits':0,
       'all_actual_exits_zero':True,'all_single_attempts':True,'receipts_reconciled':True,'all_complete_comparisons':dict.fromkeys(COMPARISONS,True)}
    s={'obligations':{k:{'evidence_ready':True} for k in SOURCE_OBLIGATIONS}}
    kwargs={'review':{'accepted':True,'contract_source_transfer_accepted':True,'rare_transfer_accepted':True},
            'benchmark':{'reviewed_for_frozen_plan':True},'prelaunch':{'resource_refresh_pass':True,'window_announced':True}}
    return e,h,x,s,kwargs


def test_all_complete_gates_and_no_admission_even_for_synthetic_pass():
    specification();e,h,x,s,kwargs=good();r=decision(e,h,x,s,**kwargs)
    assert r['validation_evidence_pass'] and not r['admission'] and not r['complete_admission_certificate'] and not r['statistical_families_combined_as_23']
    r=decision(e,h,x,s);assert not r['validation_evidence_pass']
    assert 'rare-protect-current-pool-transfer-review' in r['failure_reasons']


@pytest.mark.parametrize('key,value',[
    ('scheduled_games',8193),('complete_games',999),('unique_games',8191),('boundaries',99999),('boundaries',True),
    ('mismatches',1),('mismatches',False),('unexplained_exits',1),('all_actual_exits_zero',False),
    ('all_single_attempts',False),('receipts_reconciled',False),('all_complete_comparisons',{})])
def test_complete_execution_gate_failures(key,value):
    e,h,x,s,kwargs=good();e[key]=value;assert not decision(e,h,x,s,**kwargs)['validation_evidence_pass']


@pytest.mark.parametrize('kind',['historical-flag','historical-count','historical-cell','historical-precision','historical-coverage',
    'hh-count','hh-precision','hh-flag','interaction','source','rare-review','contract-review','benchmark','warning'])
def test_global_flags_cannot_hide_missing_gates(kind):
    e,h,x,s,kwargs=good()
    if kind=='historical-flag':h['ordinary_family_pass']=False
    elif kind=='historical-count':h['games']-=1
    elif kind=='historical-cell':h['tests'].pop()
    elif kind=='historical-precision':h['tests'][0]['precision_pass']=False
    elif kind=='historical-coverage':h['tests'][0]['eligible_games']=63
    elif kind=='hh-count':x['highhorsepower']['eligible_games']=999
    elif kind=='hh-precision':x['highhorsepower']['half_width']=.025001
    elif kind=='hh-flag':x['highhorsepower']['distribution_pass']=False
    elif kind=='interaction':x['interactions']['aerilate_pending_suffix']['eligible_games']=15
    elif kind=='source':s['obligations'].pop('pending_payload_forward_queue')
    elif kind=='rare-review':kwargs['review']['rare_transfer_accepted']=False
    elif kind=='contract-review':kwargs['review']=None
    elif kind=='benchmark':kwargs['benchmark']=None
    elif kind=='warning':kwargs['prelaunch']['window_announced']=False
    assert not decision(e,h,x,s,**kwargs)['validation_evidence_pass']


def test_timer_preserves_identity_exceptions_and_signature_attributes():
    m=Measurements(True);value=object()
    assert m.call('value',lambda:value) is value
    def fail():raise ValueError('original exception')
    with pytest.raises(ValueError,match='original exception'):m.call('failure',fail)
    assert m.report()['rows']['failure']['calls']==1
    def fn(x):return x
    fn.argtypes=['original'];f=Function(fn,m,'fn');assert f(value) is value
    f.argtypes=['new'];assert fn.argtypes==['new']
    off=Measurements(False);assert off.call('nothing',lambda:value) is value and off.report()['rows']=={}


def test_two_lane_runtime_guard_remains_closed(monkeypatch):
    import src.doubles.selfplay.diversity_coverage_execution as x
    monkeypatch.setattr(x,'verify_manifest',lambda p:{'schema':'three-team-coverage-diagnostic-freeze-v1','admission':False,
        'complete_supported_domain_contract':False,'maximum_attempts_per_shard':1,'lanes':4})
    with pytest.raises(ValueError,match='Bounded diagnostic'):x.read_freeze(Path('proposal.json'))


def test_four_lane_benchmark_is_prepared_but_execution_rejected(tmp_path):
    from scripts.benchmark_selfplay_diversity_coverage import benchmark
    out=tmp_path/'four'
    with pytest.raises(ValueError,match='two-lane guard'):benchmark(out,Path('unreviewed.json'),4)
    assert not out.exists()


def test_benchmark_normalization_preserves_all_nonclock_values():
    from scripts.benchmark_selfplay_diversity_coverage import normalized
    value={'n':17,'words':[1,2],'log':['|t:|1234','|damage|1234','|t:|<wall-clock>'],'type':False}
    result=normalized(value)
    assert result=={**value,'log':['|t:|<wall-clock>','|damage|1234','|t:|<wall-clock>']}
    assert value['log'][0]=='|t:|1234'


def test_complete_prospective_sets_are_disjoint_before_execution():
    d=schedule(DIAGNOSTIC_WEIGHTS,320261234);seeds={tuple(r['construction_seed']) for r in d['games']}
    b=schedule(BENCHMARK_WEIGHTS,320261235,seeds);bs={tuple(r['construction_seed']) for r in b['games']};assert not seeds&bs
    long=schedule(LONG_WEIGHTS,320261236,seeds|bs,origin='unlaunched-full-validation-proposal')
    ls={tuple(r['construction_seed']) for r in long['games']};assert len(ls)==8192 and not ls&(seeds|bs)


@pytest.mark.parametrize('missing',SOURCE_OBLIGATIONS)
def test_each_source_obligation_required(missing):
    e,h,x,s,kwargs=good();s['obligations'].pop(missing)
    assert not decision(e,h,x,s,**kwargs)['validation_evidence_pass']


@pytest.mark.parametrize('kind',['old-build','missing-source','changed-source'])
def test_readiness_and_checker_use_same_exact_overlay_guard(kind):
    from scripts.build_selfplay_diversity_coverage import SOURCES,verify_runtime_build
    b={'diversity_coverage_extension':'three-team-sparse-policy-diagnostic-v1',
       'artifacts':{'source/'+n:{'sha256':file_hash(ROOT/n)} for n in SOURCES}}
    verify_runtime_build(b)
    if kind=='old-build':b.pop('diversity_coverage_extension')
    elif kind=='missing-source':b['artifacts'].pop('source/'+SOURCES[-1])
    else:b['artifacts']['source/'+SOURCES[-1]]['sha256']='0'*64
    with pytest.raises(ValueError):verify_runtime_build(b)
