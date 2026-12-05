import json
import random
from types import SimpleNamespace

import pytest

import src.doubles.selfplay.actor_search as search
import src.doubles.selfplay.joint_search_study as study


def test_decide_keeps_parent_unless_a_scored_candidate_clears_the_margin():
    assert search.decide([.5,.53,.51],.02)==1
    assert search.decide([.5,.51,.515],.02)==0
    assert search.decide([None,.9],.0)==0
    assert search.decide([.5,None,.6],.05)==2
    assert search.decide([.5,.6,.6],.0)==1


def test_species_and_prior_fall_back_from_species_to_nature_to_all():
    dex = {'species':[{'id':'garchompmega','base_species':'garchomp'},{'id':'rotomwash','base_species':'rotom'},
                      {'id':'garchomp','base_species':'garchomp'}]}
    species = search.Species(dex)
    assert species('Garchomp-Mega')==species('Garchomp')=='garchomp' and species('Rotom-Wash')=='rotom'
    a = {'hp':2,'atk':32,'def':0,'spa':0,'spd':0,'spe':32}; b = {'hp':32,'atk':0,'def':2,'spa':0,'spd':32,'spe':0}
    prior = search.PointPrior([{'species':'Garchomp','nature':'Jolly','points':a},{'species':'Amoonguss','nature':'Calm','points':b}])
    rng = random.Random(1)
    assert prior.sample('Garchomp','Adamant',rng)==a and prior.sample('Incineroar','Careful',rng)==b
    assert prior.sample('Incineroar','Hardy',rng) in (a,b)
    with pytest.raises(ValueError,match='stat points'):
        search.PointPrior([{'species':'X','nature':'Jolly','points':a | {'hp':33}}])


def snapshot():
    roster = [{'id':f'r{i}','set':{'species':s,'nature':'Jolly','evs':{k:0 for k in search.STATS}}}
              for i,s in enumerate(['Garchomp','Rotom-Wash','Amoonguss','Incineroar','Rillaboom','Kingambit'])]
    creatures = {'a':{'side':'foe','species':'Garchomp-Mega','hp':{'fraction':.5,'fainted':False}},
                 'b':{'side':'foe','species':'Rotom-Wash','hp':{'fraction':0,'fainted':True}},
                 'c':{'side':'ally','species':'Whatever','hp':{'fraction':1,'fainted':False}}}
    return {'rosters':[[],roster],'knowledge':[{'creatures':creatures},{}],
            'battle':{'sides':[{},{'pokemon':[{}]*4}],'prng':'1,2,3,4'}}


def test_world_resamples_hidden_back_line_points_and_rng_but_keeps_revealed_members():
    dex = {'species':[{'id':'garchompmega','base_species':'garchomp'},{'id':'rotomwash','base_species':'rotom'}]}
    species = search.Species(dex)
    revealed,fractions = search.foe_evidence(snapshot(),0,species)
    assert revealed==['r0','r1'] and fractions=={'r0':.5,'r1':0.}
    prior = SimpleNamespace(sample=lambda s,n,rng:{'hp':rng.randrange(33)})
    seen = set()
    for k in range(20):
        w = search.sample_world(snapshot(),0,prior,random.Random(k),species)
        assert w['back'][:2]==['r0','r1'] and len(w['back'])==4 and len(set(w['back']))==4
        assert set(w['points'])=={f'r{i}' for i in range(6)} and len(w['prng'].split(','))==4
        seen |= set(w['back'][2:])
    assert seen=={'r2','r3','r4','r5'}


def test_schedule_is_open_sheet_balanced_and_fresh():
    from src.doubles.selfplay.joint_value_scheduled import schedule as p3cc
    ids = {i:{'family_id':str(i)} for i in range(40)}
    p = {'pool':{'teams':ids,'selected':{'train':list(range(32)),'development':list(range(32,40))}}}
    table = study.schedule(p,[1,2,3])
    for k in ('1','2','3'):
        rows = table['primary'][k]
        assert len(rows)==288 and all(r['mode']=='ots' for g in table.values() for r in g[k])
        assert study.Counter(r['override_ordinal'] for r in rows)=={0:96,1:96,2:96}
        assert study.Counter(r['learner_side'] for r in rows)=={0:144,1:144}
    old = {r['context_id'] for g in p3cc(p,[1,2,3]).values() for rs in g.values() for r in rs}
    assert not old & {r['context_id'] for g in table.values() for rs in g.values() for r in rs}


def test_receipt_comparison_tolerates_only_score_rounding():
    a = {'worlds':[1],'cells':[{'status':'critic','score':.5},{'status':'rejected'}]}
    assert study.same_receipt(a,{'worlds':[1],'cells':[{'status':'critic','score':.5+5e-7},{'status':'rejected'}]})
    assert not study.same_receipt(a,{'worlds':[1],'cells':[{'status':'critic','score':.51},{'status':'rejected'}]})
    assert not study.same_receipt(a,{'worlds':[2],'cells':a['cells']})
    assert study.close([None,.5],[None,.5]) and not study.close([None,.5],[.1,.5])


@pytest.fixture
def replay(monkeypatch):
    class Rival:
        version = 'rival'
        def __init__(self,dex,**kw): pass
        def decision(self,actor): return SimpleNamespace(candidate=0,log_probability=0.,value=0.)
    class Features:
        def __init__(self,dex,config): pass
        def menu(self,actor,candidate,logp): return {'candidates':[{'candidate':candidate},{'candidate':candidate+10}]}
    monkeypatch.setattr(study,'JointHeuristic',Rival); monkeypatch.setattr(study,'TacticalTeacher',Rival)
    monkeypatch.setattr(study,'CandidateFeatures',Features)
    monkeypatch.setattr(study,'validate_stream',lambda g,s,v:g['trajectories'][s])
    monkeypatch.setattr(study,'from_json',lambda a:SimpleNamespace(key=a['key'],preview_orders=[SimpleNamespace(tolist=list)]))
    monkeypatch.setattr(study,'order_receipt',lambda a,o,p:'preview')
    monkeypatch.setattr(study,'actor_hash',lambda a:a.key)
    monkeypatch.setattr(study,'original_history',lambda g:[[SimpleNamespace(candidate=t['candidate']) for t in ts]
                                                          for ts in zip(*g['trajectories'])])


def game(candidates):
    stream = [{'boundary':0,'phase':'preview','candidate':0,'old_log_probability':-.1,'old_value':0.,'actor':{'key':'p'},'policy_version':'v'}]
    for b,c in enumerate(candidates,start=1):
        stream.append({'boundary':b,'phase':'move','candidate':c,'old_log_probability':0. if c>=10 else -1.,
                       'old_value':0.,'actor':{'key':f'a{b}'},'policy_version':'v'})
    other = [{'boundary':b,'phase':'move' if b else 'preview','candidate':0,'old_log_probability':0.,'old_value':0.,'actor':{'key':'o'}}
             for b in range(len(stream))]
    return {'trajectories':[stream,other],'rewards':[1,-1]}


def trace(key,values,chosen,changed,arm='value',ordinal=1,sampled=4):
    return {'id':0,'actor_hash':key,'arm':arm,'ordinal':ordinal,'logp':[-1.]*20,'menu':[{'candidate':sampled},{'candidate':sampled+10}],
            'sampled':{'candidate':sampled,'log_probability':-1.,'value':0.,'version':'v'},'values':values,'chosen':chosen,
            'changed':changed,'receipt':{},'snapshot_sha256':'x','rule_ns':1}


def test_records_replay_scheduled_value_arm_searches_only(replay):
    row = lambda arm:{'id':0,'arm':arm,'learner_side':0,'opponent':'heuristic','permutations':[[],[]],'override_ordinal':1}
    out,_ = study.search_records([row('value')],[game([3,14,5])],[trace('a2',[.5,.6],1,True)],{},{})
    assert out[0]['first_change']['selected']==14 and out[0]['first_change']['ordinal']==1
    out,_ = study.search_records([row('value')],[game([3,4,5])],[trace('a2',[.5,.49],0,False)],{},{})
    assert out[0]['first_change'] is None
    with pytest.raises(ValueError,match='did not reproduce'):
        study.search_records([row('value')],[game([3,4,5])],[trace('a2',[.5,.6],0,False)],{},{})
    with pytest.raises(ValueError,match='outside its scheduled'):
        study.search_records([row('parent')],[game([3,4,5])],[trace('a2',[.5,.49],0,False,arm='parent')],{},{})


def test_identity_world_reproduces_both_views_on_the_real_engine():
    from pathlib import Path
    from src.doubles.selfplay import archival_contract as archive
    from src.doubles.selfplay.campaign_preparation import binding
    from src.doubles.selfplay.preview_study import assets
    from src.doubles.selfplay.tactical_protocol import TacticalPool
    plan_path = Path(study.ROOT/'tmp/selfplay-p3cc-play-01/basis/run-manifest.json')
    if not plan_path.exists():
        pytest.skip('sealed P3CC basis unavailable')
    try:
        plan = archive.manifest(plan_path); _,_,proposal,corpora = assets(open_corpora=True)
    except ValueError as e:
        pytest.skip(f'sealed inputs unavailable: {e}')
    work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    with TacticalPool(work,binding(plan_path),corpora,purpose='train') as pool, study.engine_pool(proposal) as worlds:
        ids = pool.ids
        pool.reset_validation(0,[ids[0],ids[5]],[1,2,3,4],information_mode='ots',permutations=[list(range(6))]*2)
        ref = pool.adapter
        for _ in range(2):
            pool.step(0,[None if not v.action_count else v.select(min(3,v.action_count-1)) for v in ref.views(0)])
        live = [ref.pool.call({'op':'view','id':ref.ids[0],'side':s}) for s in (0,1)]
        snap = ref.pool.snapshot_trusted(ref.ids[0])
        for searcher in (0,1):
            got = worlds.batch([{'op':'open','id':worlds.new_id(),'snapshot':snap,'world':search.identity_world(snap,searcher)}])[0]
            assert got['ok'] and [json.dumps(v,sort_keys=True) for v in got['result']['views']]==[json.dumps(v,sort_keys=True) for v in live]
        with pytest.raises(AssertionError):
            cts = dict(snap,mode='cts')
            assert worlds.batch([{'op':'open','id':worlds.new_id(),'snapshot':cts,'world':search.identity_world(snap,0)}])[0]['ok']


def test_snapshot_digest_ignores_only_wall_clock_log_stamps():
    base = {'battle':{'log':['|t:|100','|move|p1a: X|Tackle','|t:|101'],'turn':2},'mode':'ots'}
    later = {'battle':{'log':['|t:|900','|move|p1a: X|Tackle','|t:|901'],'turn':2},'mode':'ots'}
    assert study.snapshot_digest(base)==study.snapshot_digest(later)
    assert study.snapshot_digest(base)!=study.snapshot_digest({'battle':{'log':['|t:|100','|move|p1a: X|Growl','|t:|101'],'turn':2},'mode':'ots'})
    assert base['battle']['log'][0]=='|t:|100'


def test_search_report_handles_open_sheet_only_pairs_and_list_menus(monkeypatch):
    import src.doubles.selfplay.protect_branches as branches
    monkeypatch.setattr(branches,'family_interval',lambda rows,seed:{'mean':.1,'lower95':-.1,'upper95':.3,
                        'per_seed':{'1':.2,'2':.1,'3':-.01}})
    pairs = []
    for i in range(12):
        delta = (.5,-.5,0.)[i%3]
        first = None if delta==0 else {'ordinal':i%3,'credited_boundary':2,'attempt_boundary':2}
        pairs.append({'seed':1+i%3,'families':['A','B'] if i%2 else ['C','D'],'learner_side':i%2,'context_id':str(i),'mode':'ots',
                      'score_delta':delta,'parent_reward':0,'value_reward':int(2*delta),'first_change':first,
                      'override_ordinal':i%3,'reached':True})
    traces = [{'changed':True,'chosen':1,'menu':[{'kinds':['damage']},{'kinds':['switch','damage']}],'rule_ns':5e8,
               'receipt':{'cells':[{'status':'critic'},{'status':'terminal'}]}}]
    r = study.search_report(pairs,traces,[500.]*12,study.DESIGN['primary'])
    assert set(r['mode_side'])=={'ots-side0','ots-side1'} and r['changed_contexts']==8 and r['override_kinds']=={'switch':1,'damage':1}
    assert r['by_scheduled_ordinal']['0']['gain']==.5 and r['screens']['battle_p95_ms'] and not r['pass']
    assert r['cell_statuses']=={'critic':1,'terminal':1} and r['search_seconds']['p50']==.5
