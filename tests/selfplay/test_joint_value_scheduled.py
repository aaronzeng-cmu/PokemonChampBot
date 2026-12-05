from types import SimpleNamespace

import pytest

import src.doubles.selfplay.joint_value_scheduled as sched
from src.doubles.selfplay.joint_value_rollouts import PAIR_COMPARISON
from src.doubles.selfplay.restricted_collector import PolicyDecision


def test_scheduled_law_consults_only_the_assigned_request():
    assert [sched.scheduled_step('parent',k,1,1) for k in range(4)]==[(False,False),(True,False),(False,False),(False,False)]
    assert sched.scheduled_step('value',2,2,1)==(True,True)
    assert sched.scheduled_step('value',2,2,0)==(True,False)
    assert sched.scheduled_step('value',0,2,1)==(False,False)


def menu(actor,candidate,logp):
    return {'candidates':[{'candidate':candidate},{'candidate':candidate+10}]}


def test_live_population_overrides_only_at_the_scheduled_request(monkeypatch):
    calls = []
    monkeypatch.setattr(sched,'rank',lambda candidates,head:calls.append(candidates[0]['candidate']) or [0.,.001])
    monkeypatch.setattr(sched,'actor_hash',lambda a:a.key)
    p = object.__new__(sched.ScheduledPopulation)
    class Base:
        def select_many(self,requests): return {k:PolicyDecision(3,-1.,0.,'v') for k,_ in requests}
        def role(self,key): return 'learner' if key[1]==0 else 'heuristic'
    p.base = Base(); p.bank = SimpleNamespace(distributions={(0,0):[0.]*20,(1,0):[0.]*20})
    p.model = SimpleNamespace(menu=menu); p.head = {}; p.records = {}; p.inference = 0.; p.ordinals = sched.Counter()
    p.__dict__['specs'] = {0:{'arm':'parent','override_ordinal':1},1:{'arm':'value','override_ordinal':1}}
    taken = []
    for turn in range(4):
        for game in (0,1):
            out = p.select_many([((game,0),SimpleNamespace(phase='move',key=f'{game}-{turn}')),
                                 ((game,1),SimpleNamespace(phase='move',key='opp'))])
            taken.append(out[(game,0)].candidate)
        p.select_many([((0,0),SimpleNamespace(phase='replacement',key='r'))])
    # Margin 0: any positive estimate overrides, but only at the scheduled second move request.
    assert taken==[3,3,3,13,3,3,3,3] and len(calls)==2
    assert sorted((r['id'],r['ordinal'],r['changed']) for r in p.records.values())==[(0,1,False),(1,1,True)]


@pytest.fixture
def replay(monkeypatch):
    class Rival:
        version = 'rival'
        def __init__(self,dex,**kw): pass
        def decision(self,actor): return SimpleNamespace(candidate=0,log_probability=0.,value=0.)
    class Features:
        def __init__(self,dex,config): pass
        def menu(self,actor,candidate,logp): return menu(actor,candidate,logp)
    monkeypatch.setattr(sched,'JointHeuristic',Rival); monkeypatch.setattr(sched,'TacticalTeacher',Rival)
    monkeypatch.setattr(sched,'CandidateFeatures',Features)
    monkeypatch.setattr(sched,'validate_stream',lambda g,s,v:g['trajectories'][s])
    monkeypatch.setattr(sched,'from_json',lambda a:SimpleNamespace(key=a['key'],preview_orders=[SimpleNamespace(tolist=list)]))
    monkeypatch.setattr(sched,'order_receipt',lambda a,o,p:'preview')
    monkeypatch.setattr(sched,'actor_hash',lambda a:a.key)
    monkeypatch.setattr(sched,'original_history',lambda g:[[SimpleNamespace(candidate=t['candidate']) for t in ts]
                                                          for ts in zip(*g['trajectories'])])
    monkeypatch.setattr(sched,'rank',lambda candidates,head:[0.,.01])


def game(candidates):
    stream = [{'boundary':0,'phase':'preview','candidate':0,'old_log_probability':-.1,'old_value':0.,'actor':{'key':'p'},
               'policy_version':'v'}]
    for b,c in enumerate(candidates,start=1):
        stream.append({'boundary':b,'phase':'move','candidate':c,'old_log_probability':0. if c>=10 else -1.,
                       'old_value':0.,'actor':{'key':f'a{b}'},'policy_version':'v'})
    other = [{'boundary':b,'phase':'move' if b else 'preview','candidate':0,'old_log_probability':0.,'old_value':0.,
              'actor':{'key':'o'}} for b in range(len(stream))]
    return {'trajectories':[stream,other],'rewards':[1,-1]}


def trace(game_id,ordinal,key,sampled,arm,changed):
    return {'id':game_id,'actor_hash':key,'arm':arm,'ordinal':ordinal,'logp':[-1.]*30,
            'sampled':{'candidate':sampled,'log_probability':-1.,'value':0.,'version':'v'},
            'menu':menu(None,sampled,None),'estimates':[0.,.01],'chosen':1,'changed':changed,'rule_ns':1}


def test_records_replay_the_schedule_and_flag_off_schedule_rule_calls(replay):
    row = lambda i,arm,k:{'id':i,'arm':arm,'learner_side':0,'opponent':'heuristic','permutations':[[],[]],'override_ordinal':k}
    games = [game([3,4,5]),game([3,4,15])]
    traces = [trace(0,2,'a3',5,'parent',False),trace(1,2,'a3',5,'value',True)]
    records,_ = sched.scheduled_records([row(0,'parent',2),row(1,'value',2)],games,traces,{},{},{})
    assert records[0]['first_change'] is None and records[0]['reached']
    first = records[1]['first_change']
    assert first['comparison']==PAIR_COMPARISON and first['ordinal']==2 and first['selected']==15
    with pytest.raises(ValueError,match='outside its scheduled request'):
        sched.scheduled_records([row(0,'parent',2)],[games[0]],traces[:1]+[trace(0,0,'a1',3,'parent',False)],{},{},{})
    short,_ = sched.scheduled_records([row(0,'parent',3)],[game([3,4,5])],[],{},{},{})
    assert not short[0]['reached'] and short[0]['first_change'] is None


def test_schedule_balances_ordinals_and_uses_fresh_contexts():
    from src.doubles.selfplay.joint_value_window import schedule as p3cb
    ids = {i:{'family_id':str(i)} for i in range(40)}
    p = {'pool':{'teams':ids,'selected':{'train':list(range(32)),'development':list(range(32,40))}}}
    table = sched.schedule(p,[1,2,3])
    for k in ('1','2','3'):
        rows = table['primary'][k]
        assert len(rows)==288 and sched.Counter(r['override_ordinal'] for r in rows)=={0:96,1:96,2:96}
        for o in range(3):
            assert {(r['mode'],r['learner_side']) for r in rows if r['override_ordinal']==o}=={(m,s) for m in ('cts','ots') for s in (0,1)}
        assert sorted(r['override_ordinal'] for r in table['cold'][k])==[0,1,2]
    seen = {r['context_id'] for g in p3cb(p,[1,2,3]).values() for rs in g.values() for r in rs}
    assert not seen & {r['context_id'] for g in table.values() for rs in g.values() for r in rs}


def test_report_splits_gain_by_scheduled_ordinal(monkeypatch):
    monkeypatch.setattr(sched,'window_report',lambda p,t,c,g:{'pass':False})
    pairs = [{'override_ordinal':0,'reached':True,'first_change':None,'score_delta':0.},
             {'override_ordinal':1,'reached':True,'first_change':{'ordinal':1},'score_delta':1.},
             {'override_ordinal':1,'reached':False,'first_change':None,'score_delta':0.}]
    by = sched.scheduled_report(pairs,[],[],{})['by_scheduled_ordinal']
    assert by['1']=={'pairs':2,'reached':1,'changed':1,'gain':.5} and by['2']['gain'] is None
