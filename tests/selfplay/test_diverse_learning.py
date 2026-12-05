"""Family isolation, actor-only opponents and continuation/audit authority controls."""
import copy
import json
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
import pytest
import torch

from src.doubles.selfplay import diverse_design as d
from src.doubles.selfplay import diverse_scope as scope
from src.doubles.selfplay import diverse_statistics as stats
from src.doubles.selfplay import diverse_opponents as opponents
from src.doubles.selfplay import archival_contract as archive
from src.doubles.selfplay.provenance import digest, file_hash, write_json
from src.doubles.selfplay.restricted_capability import ROOT
from src.doubles.selfplay.smoke_model import seed_runtime, from_json, parameter_hash
from src.doubles.selfplay.coordinate_tasks import dataset
from src.doubles.selfplay.three_team_learner import assets
from src.doubles.selfplay.diverse_projector import Projector


def config():return archive.strict_json(ROOT/d.CONFIG)


@pytest.mark.parametrize('key,value',[('launch_approved',True),('games_per_seed',8192),('games_per_rollout',128),
    ('epochs',3),('training_opponent','population'),('training_sampling','variants'),('pool_width',17),
    ('microbatch',32),('development_families',7),('final_families',15),('evaluation_chunk_games',65),
    ('final_contexts_per_family',31),('evaluation_opponents',['uniform']),('device','x'),
    ('minimum_useful_score_gain',0),('bootstrap_draws',999),('training_seeds',[1,2,3])])
def test_design_changes_need_new_contract(key,value):
    c=config();c[key]=value
    with pytest.raises(ValueError):d.validate(c)


@pytest.mark.parametrize('families',[8,16,32])
@pytest.mark.parametrize('count_per_family',[4,8,32,128])
def test_family_mode_side_balance_and_cross_pairs(families,count_per_family):
    ids=list(range(families));rows=d.contexts(123,'test',ids,families*count_per_family)
    from collections import Counter
    cells=Counter((r['teams'][r['learner_side']],r['mode'],r['learner_side']) for r in rows)
    assert len(cells)==families*4 and set(cells.values())=={count_per_family//4}
    assert all(r['teams'][0]!=r['teams'][1] for r in rows)
    assert len({r['context_id'] for r in rows})==len(rows)
    assert len({tuple(r['seed']) for r in rows})==len(rows)
    assert rows==d.contexts(123,'test',ids,families*count_per_family)


def test_schedule_domain_separation_and_shard_invariance():
    ids=list(range(32));a=d.contexts(1,'a',ids,128);b=d.contexts(1,'b',ids,128)
    assert not {r['context_id'] for r in a}&{r['context_id'] for r in b}
    assert a==d.contexts(1,'a',ids,64)+d.contexts(1,'a',ids,64,start=64)
    ensemble=d.opponent_rows(a,'ensemble')
    assert ensemble==d.opponent_rows(a[:32],'ensemble')+d.opponent_rows(a[32:],'ensemble')
    assert {r['opponent'] for r in ensemble}=={f'prior-{i}' for i in range(6)}
    assert all(r['seed']==x['seed'] and r['policy_seeds']==x['policy_seeds'] for r,x in zip(a,ensemble))


def test_plan_exact_budget_and_no_three_team_rerun():
    c=config();pool={'selected':{'train':list(range(32)),'development':list(range(8)),'final':list(range(16))}}
    b=d.budget(c,pool)
    assert b['primary_training_games']==12288 and b['maximum_primary_optimizer_steps']==384
    assert b['evaluation_games']==3*(256+64+512)*6==14976
    assert b['recovery_replays']==192 and b['learned_reference_control_executions']==768
    assert b['total_backend_executions']==28560


def test_family_overlap_rejected():
    class Corpus:
        def __init__(self,split):self.path=ROOT/'AGENTS.md';self.split=split
        def team(self,t):return {'family_id':'same','split':self.split,'sources':[]}
        def binding(self,t):return {}
    with pytest.raises(ValueError):scope.pool_document({s:Corpus(s) for s in ('train','final')},{'train':['a'],'final':['b']})


@pytest.mark.parametrize('purpose',['train','development','final'])
def test_training_admission_is_separate_and_holdouts_never_train(purpose):
    pool=scope.DiversePool.__new__(scope.DiversePool);pool.purpose=purpose;pool.admitted=False
    with pytest.raises(ValueError):pool.reset_training()
    pool.admitted=True;pool.reset_validation=lambda *a,**k:'allowed'
    if purpose=='train':assert pool.reset_training()=='allowed'
    else:
        with pytest.raises(ValueError):pool.reset_training()


@pytest.mark.parametrize('ids,mode',[(['a','heldout'],'cts'),(['a'],'cts'),(['a','b'],'truth'),(['a','a','b'],'ots')])
def test_scope_refuses_unknown_or_mixed_split(ids,mode):
    p=scope.DiversePool.__new__(scope.DiversePool);p.ids=('a','b')
    with pytest.raises(ValueError):p._validate_reset(ids,mode)


@pytest.mark.parametrize('key,value',[('accepted',False),('schema','reference-cohort-proposal-v1'),
    ('native_widening_allowed',True),('training_allowed',False),('evaluation_allowed',False),
    ('source_digest','changed'),('pool_sha256','changed'),('reference_training_team_ids',['heldout'])])
def test_independent_integration_exact_scope(key,value,monkeypatch):
    m={'source_digest':'x','design':config(),'pool':{'selected':{'train':['t'],'development':['d'],'final':['f']}}}
    pin={'path':'p','sha256':'s'}
    row={'schema':'independent-diverse-reference-integration-v1','accepted':True,'proposal':pin,
        'source_digest':'x','pool_sha256':digest(m['pool']),'reference_training_team_ids':['t'],
        'evaluation_only_team_ids':{'development':['d'],'final':['f']},'native_widening_allowed':False,
        'training_allowed':True,'evaluation_allowed':True,'diagnostic':{'path':'diagnostic'},'audit':{'path':'audit'},'report':pin}
    diagnostic={'schema':'diverse-reference-integration-diagnostic-v1','passed':True,'proposal':pin,
        'source_digest':'x','pool_sha256':digest(m['pool']),'counts':scope.diagnostic_counts(m),'training_credit':0,
        'reference_admission_issued':False,'long_run_launched':False,'information_controls':12,'all32_mode_role_cells':4}
    audited={'schema':'diverse-reference-integration-audit-v1','passed':True,'proposal':pin,'diagnostic':row['diagnostic'],
        'verified_counts':diagnostic['counts'],'verified_updates':6,'training_credit':0}
    monkeypatch.setattr(scope.archive,'checked',lambda r:Path(r['path']))
    monkeypatch.setattr(scope.archive,'manifest',lambda p:{'p':row,'diagnostic':diagnostic,'audit':audited}[str(p)])
    scope.validate_review(m,pin,pin,'train');row[key]=value
    with pytest.raises(ValueError):scope.validate_review(m,pin,pin,'train')


@pytest.mark.parametrize('change',['canonical','budget','run_id','source_digest','proposal','integration','launch_approved'])
def test_fresh_launch_approval_cannot_be_copied(change,monkeypatch,tmp_path):
    p=tmp_path/'proposal.json';p.write_text('{}')
    m={'budget':{'games':1},'source_digest':'x','run_id':'a'*32,'canonical_output':str(tmp_path/'canonical'),'design':{},'runtime':{}}
    approval={'schema':'human-diverse-launch-approval-v1','launch_approved':True,'proposal':{'path':str(p.resolve()),'sha256':file_hash(p)},
        'integration':{'path':'i'},**{k:m[k] for k in ('budget','source_digest','run_id','canonical_output')}}
    monkeypatch.setattr(d,'load',lambda *a:m);monkeypatch.setattr(d,'validate_review',lambda *a:None)
    monkeypatch.setattr(d,'runtime_fingerprint',lambda *a:{})
    monkeypatch.setattr(d.archive,'checked',lambda x:p);monkeypatch.setattr(d.archive,'manifest',lambda x:approval)
    assert d.authority(p,'x',{'path':'i'},{},tmp_path/'canonical')==m
    if change=='canonical':out=tmp_path/'copied'
    else:
        out=tmp_path/'canonical';approval[change]=False if change=='launch_approved' else 'tamper'
    with pytest.raises(ValueError):d.authority(p,'x',{'path':'i'},{},out)


@pytest.fixture(scope='module')
def actor_assets():
    a=assets();dex=archive.strict_json(a[-2]);return a,dex,dataset(dex)['coordinated-targeting'][0]['actor']


def test_heuristic_is_actor_only_deterministic_legal_and_dex_immunities(actor_assets):
    _,dex,actor=actor_assets;h=opponents.JointHeuristic(dex)
    d=h.decision(actor);assert d==h.decision(from_json(actor.as_json()))
    assert 0<=d.candidate<len(actor.pairs) and d.log_probability==d.value==0
    species={r['id']:r['numeric_id'] for r in dex['species']}
    assert h.effectiveness('Electric',species['garchomp'])==0
    assert h.effectiveness('Ground',species['rotom'],'levitate')==0
    assert h.effectiveness('Fire',species['venusaur'])==2
    assert 'MaxDamagePlayer' not in h.version


def test_population_heuristic_never_enters_neural_banks(actor_assets):
    from src.doubles.selfplay.coordinate_policy import CoordinateModel
    a,dex,actor=actor_assets;seed_runtime(123)
    model=CoordinateModel(a[1]['model'],a[-1]).eval()
    rows=d.opponent_rows(d.contexts(1,'unit',list(range(32)),4),'heuristic')
    pop=opponents.DiversePopulation({'learner':model,'unused':copy.deepcopy(model)},rows,4,opponents.JointHeuristic(dex))
    assert set(pop.banks)=={'learner'}
    decisions=pop.select_many([((0,0),actor),((0,1),actor)])
    assert decisions[(0,1)].version==pop.heuristic.version
    saved=pop.state();pop.restore(saved);assert pop.state()==saved


def test_cts_heuristic_has_no_sheet_or_hidden_team_argument(actor_assets):
    _,dex,actor=actor_assets;h=opponents.JointHeuristic(dex)
    first=h.decision(actor)
    with pytest.raises(TypeError):h.decision(actor,hidden_team={})
    assert h.decision(actor)==first


def _statistics_records(reward):
    rows=[]
    for seed in (1,2,3):
        for f in range(16):
            for side in (0,1):
                families=[str(f),str((f+1)%16)]
                if side:families.reverse()
                rows.append({'seed':seed,'families':families,'learner_side':side,'reward':reward})
    return rows


@pytest.mark.parametrize('reward,score',[(-1,0),(0,.5),(1,1)])
def test_crossed_family_intervals_constant_and_reproducible(reward,score):
    result=stats.crossed_interval(_statistics_records(reward),seed=7,draws=1000)
    assert result['mean']==result['lower95']==result['upper95']==score
    assert result['seeds']==3 and result['families']==16 and result['unique_contexts']==96
    assert result==stats.crossed_interval(_statistics_records(reward),seed=7,draws=1000)


def test_statistics_refuse_single_seed_and_boundary_pseudon():
    rows=_statistics_records(1)
    with pytest.raises(ValueError):stats.crossed_interval([r for r in rows if r['seed']==1],seed=1,draws=1000)
    with pytest.raises(ValueError):stats.crossed_interval(rows,seed=1,draws=100)


def _endpoint_fixture(case):
    c=config();c.update(training_seeds=[1,2,3],games_per_seed=128,bootstrap_draws=1000,
        train_contexts_per_family=4,development_contexts_per_family=4,final_contexts_per_family=4)
    selected={s:[f'{s}-{i}' for i in range(n)] for s,n in (('train',32),('development',8),('final',16))}
    pool={'selected':selected,'teams':{t:{'family_id':t} for ids in selected.values() for t in ids}}
    m={'design':c,'pool':pool};schedules=d.schedules(c,pool);records=[]
    for seed in c['training_seeds']:
        for split in selected:
            for policy in c['evaluation_policies']:
                for opponent in c['evaluation_opponents']:
                    for r in schedules[str(seed)][split+'-evaluation']:
                        reward=({'positive':1,'negative':-1,'mixed':{1:1,2:0,3:-1}[seed]}[case]
                            if policy=='final' else 0)
                        records.append({'seed':seed,'phase':split+'-evaluation','policy':policy,'opponent':opponent,
                            'context_id':r['context_id'],'teams':r['teams'],'mode':r['mode'],'learner_side':r['learner_side'],
                            'families':[selected[split][i] for i in r['teams']],
                            'selected_opponent':f'prior-{r["ensemble_member"]}' if opponent=='ensemble' else opponent,'reward':reward})
    return m,schedules,records


@pytest.mark.parametrize('case,verdict',[('positive','useful-improvement'),('negative','below-useful-threshold'),('mixed','inconclusive')])
def test_complete_fixed_endpoint_and_valid_negative_results(case,verdict):
    m,schedules,records=_endpoint_fixture(case);result=stats.final_statistics(records,m,schedules)
    assert result['primary_gain']['verdict']==verdict and result['competitive_strength_claim'] is False
    assert result['final:final:predecessor']['families']==16 and result['primary_gain']['seeds']==3
    assert sum(result['final:final:predecessor']['results'].values())==192
    assert set(result['final:predecessor:predecessor']['per_seed'].values())=={.5}


@pytest.mark.parametrize('mutation',['duplicate','missing','family','role','opponent','bool-reward'])
def test_endpoint_fabrication_missing_and_relabeling_reject(mutation):
    m,schedules,records=_endpoint_fixture('positive')
    if mutation=='duplicate':records.append(records[0])
    elif mutation=='missing':records.pop()
    elif mutation=='family':records[0]['families']=['train-0','train-0']
    elif mutation=='role':records[0]['learner_side']=1-records[0]['learner_side']
    elif mutation=='opponent':records[0]['selected_opponent']='uniform'
    else:records[0]['reward']=True
    with pytest.raises(ValueError):stats.final_statistics(records,m,schedules)


def test_cached_projector_rejects_truth(actor_assets):
    _,dex,_=actor_assets;p=Projector(dex)
    with pytest.raises(ValueError):p({'observation':{'schema':'observation-v1','diagnostic_truth':{}},'request':{'schema':'decision-request-v2'}})


def test_forced_recharge_menu_is_not_a_dex_move(actor_assets):
    _,dex,actor=actor_assets;dto=actor.as_json();ctx=json.loads(bytes(dto['observation']['context']))
    ctx['own_menu'][0]['moves']=[{'id':'recharge'}]
    dto['observation']['context']=list(json.dumps(ctx,separators=(',',':')).encode())
    dto['pairs']=[[9,0]]
    selected=opponents.JointHeuristic(dex).decision(from_json(dto))
    assert selected.candidate==0 and selected.log_probability==0


@pytest.mark.parametrize('learner_side',[0,1])
def test_real_batch_packing_only_learner_returns(actor_assets,learner_side):
    from src.doubles.selfplay.diverse_learning import pack_and_audit
    from src.doubles.selfplay.coordinate_policy import CoordinateModel
    a,dex,actor=actor_assets;seed_runtime(456)
    model=CoordinateModel(a[1]['model'],a[-1]).eval()
    row=dict(d.contexts(2,'mask',list(range(32)),1)[0],learner_side=learner_side,opponent='heuristic')
    pop=opponents.DiversePopulation({'learner':model},[row],4,opponents.JointHeuristic(dex))
    decisions=pop.select_many([((0,s),actor) for s in range(2)])
    terminal=dict(actor.as_json(),phase='terminal',pairs=[],preview_orders=[]);streams=[]
    for side in range(2):
        x=decisions[(0,side)]
        streams.append([{'episode':'synthetic','side':side,'boundary':0,'actor':actor.as_json(),
            'candidate':x.candidate,'old_log_probability':x.log_probability,'old_value':x.value,'policy_version':x.version,
            'phase':actor.phase,'reward':1 if side==learner_side else -1,'terminated':True,'truncated':False,
            'bootstrap_allowed':False,'next_actor':terminal}])
    game={'complete':True,'terminated':True,'truncated':False,'boundaries':1,'actor_decisions':2,
        'trajectories':streams,'rewards':[1 if side==learner_side else -1 for side in range(2)]}
    samples,_=pack_and_audit({'learner':model},pop,[game],[row],a[1])
    assert len(samples)==1 and samples[0].side==learner_side and samples[0].target==1
    assert abs(samples[0].advantage-(1-streams[learner_side][0]['old_value']))<1e-10
    game['trajectories'][learner_side][0]['old_log_probability']-=.5
    with pytest.raises(ValueError):pack_and_audit({'learner':model},pop,[game],[row],a[1])


@pytest.mark.parametrize('mutation',['side','ticket','candidate','phase','revision'])
def test_reference_choices_transactionally_reject_before_backend(actor_assets,mutation):
    from src.doubles.selfplay.training_adapter import LearnerView
    _,_,actor=actor_assets
    views=tuple(LearnerView(actor,'episode',s,'ticket') for s in (0,1))
    pool=scope.DiversePool.__new__(scope.DiversePool);pool.width=1;pool._closed=False
    pool.adapter=SimpleNamespace(views=lambda i:views,step=lambda *a:pytest.fail('Invalid choice reached backend'))
    choices=[views[s].select(0) for s in (0,1)]
    changes={'side':1,'ticket':'stale','candidate':-1,'phase':'preview','revision':actor.revision+1}
    choices[0]=replace(choices[0],**{mutation:changes[mutation]})
    with pytest.raises(ValueError):pool.step(0,choices)


def test_runtime_source_closure_includes_controller_host_and_auditors():
    parent=archive.envelope(ROOT/d.PARENT);names=d.source_names(parent)
    assert set(parent['sources'])<=names
    assert {f'src/doubles/selfplay/diverse_{n}.py' for n in (
        'scope','design','campaign','host','diagnostic','statistics','learning','opponents','projector')}<=names
    assert 'scripts/selfplay_diverse_learning.py' in names and d.CONFIG in names


@pytest.mark.parametrize('case,expected',[('normal',True),('failure',False),('timeout',False)])
def test_actual_owned_process_exit_timeout_and_power_release(tmp_path,case,expected):
    import sys
    from src.doubles.selfplay.diverse_host import run_owned
    args=[sys.executable,'-c',{'normal':'pass','failure':'import sys;sys.exit(7)',
        'timeout':'import time;time.sleep(20)'}[case]]
    caps={'wall_seconds':1 if case=='timeout' else 30,'cpu_seconds':30,'rss_bytes':2**30,'output_bytes':2**30}
    folder=tmp_path/case
    result=run_owned(args,folder,caps,[folder])
    assert result['normal_completion'] is expected
    assert archive.strict_json(folder/'power-released.json')['released'] is True
    if case=='failure':assert result['exit_code']==7
    if case=='timeout':assert result['timeout'] and result['owned_cleanup_pids']
    with pytest.raises(FileExistsError):run_owned(args,folder,caps,[folder])


@pytest.mark.parametrize('checkpoint_round',[1,2,3])
def test_cold_recovery_runtime_order_and_copied_prefix_guard(tmp_path,monkeypatch,checkpoint_round):
    from src.doubles.selfplay import diverse_campaign as campaign
    root=tmp_path/'canonical';saved=root/'1'/f'round-{checkpoint_round}/live/run-manifest.json'
    ct={'seed':1};ready=[]
    monkeypatch.setattr(campaign,'load',lambda *a:{})
    monkeypatch.setattr(campaign,'fresh_output',lambda p:p)
    monkeypatch.setattr(campaign.archive,'envelope',lambda p:{'contract':ct})
    def initialize(*a):ready.append(True);return {},None,0
    def contract(*a,**k):assert ready;return ct
    monkeypatch.setattr(campaign,'initialize',initialize);monkeypatch.setattr(campaign,'contract',contract)
    def stop(*a):raise LookupError('validated cold runtime before pool construction')
    monkeypatch.setattr(campaign,'load_corpora',stop)
    if checkpoint_round==1:
        with pytest.raises(LookupError,match='validated cold runtime'):
            campaign.recovery('p','sha',None,None,root,saved,saved.parent/'replay',diagnostic=True)
        assert ready
    else:
        with pytest.raises(ValueError,match='copied prefixes'):
            campaign.recovery('p','sha',None,None,root,saved,saved.parent/'replay',diagnostic=True)
        assert not ready


@pytest.mark.parametrize('extra',[0,1])
def test_aggregate_parent_and_recovery_gpu_cap(extra):
    from src.doubles.selfplay.diverse_campaign import check_recovery
    r={'target':{},'learning':{},'hashes':[],'games':64,'gpu_peak':{'reserved_bytes':1024},'gpu_reserved_limit':2048}
    replay={'target':{},'learning':{},'hashes':[],'prefix_boundaries':1,'complete_replays':64,
        'new_training_credit':0,'gpu_peak':{'reserved_bytes':1024+extra}}
    if extra:
        with pytest.raises(ValueError,match='reservation'):check_recovery(replay,r)
    else:check_recovery(replay,r)
