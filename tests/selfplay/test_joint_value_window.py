from types import SimpleNamespace

import pytest

import src.doubles.selfplay.joint_value_window as window
from src.doubles.selfplay.joint_value_rollouts import PAIR_COMPARISON
from src.doubles.selfplay.restricted_collector import PolicyDecision


def test_window_law_consults_three_requests_until_the_first_override():
    assert [window.window_step('parent',k,False,1) for k in range(4)]==[(True,False)]*3+[(False,False)]
    assert window.window_step('value',0,False,0)==(True,False)
    assert window.window_step('value',2,False,1)==(True,True)
    assert window.window_step('value',1,True,1)==(False,False)
    assert window.window_step('value',3,False,1)==(False,False)


def menu(actor,candidate,logp):
    return {'candidates':[{'candidate':candidate},{'candidate':candidate+10}]}


@pytest.fixture
def scripted(monkeypatch):
    """Estimates per (game, ordinal): index 1 clears the margin when its value is 1."""
    plan = {}
    monkeypatch.setattr(window,'rank',lambda candidates,head:[0.,plan.pop(0)])
    monkeypatch.setattr(window,'choose',lambda values:int(values[1]>0))
    monkeypatch.setattr(window,'actor_hash',lambda a:a.key)
    return plan


def population(arms):
    p = object.__new__(window.WindowPopulation)
    decisions = {}
    class Base:
        def select_many(self,requests):
            return {k:PolicyDecision(3,-1.,0.,'v') for k,_ in requests}
        def role(self,key):
            return 'learner' if key[1]==0 else 'heuristic'
    p.base = Base(); p.bank = SimpleNamespace(distributions={})
    p.model = SimpleNamespace(menu=menu); p.head = {}; p.records = {}; p.inference = 0.
    p.ordinals = window.Counter(); p.used = set()
    p.__dict__['specs'] = {i:{'arm':a} for i,a in enumerate(arms)}
    return p


def test_live_population_overrides_once_inside_the_window(scripted):
    p = population(['parent','value'])
    taken = []
    for turn,(ests) in enumerate([(1,0),(1,1),(1,1),(1,1),(1,1)]):
        requests = []
        for game in (0,1):
            actor = SimpleNamespace(phase='move',key=f'{game}-{turn}')
            p.bank.distributions[(game,0)] = [0.]*20
            requests += [((game,0),actor),((game,1),SimpleNamespace(phase='move',key='opp'))]
        for game in (0,1):
            if turn<3 and not (game==1 and turn>1):
                scripted[0] = ests[game]
                result = p.select_many([r for r in requests if r[0][0]==game])
            else:
                result = p.select_many([r for r in requests if r[0][0]==game])
            taken.append((game,turn,result[(game,0)].candidate))
    # Parent consults turns 0-2 but never overrides; value overrides only at its first positive estimate (turn 1).
    assert [t for t in taken if t[0]==0]==[(0,k,3) for k in range(5)]
    assert [t for t in taken if t[0]==1]==[(1,0,3),(1,1,13),(1,2,3),(1,3,3),(1,4,3)]
    assert sorted((r['id'],r['ordinal'],r['changed']) for r in p.records.values())==[
        (0,0,False),(0,1,False),(0,2,False),(1,0,False),(1,1,True)]
    replacement = SimpleNamespace(phase='replacement',key='r')
    assert p.select_many([((0,0),replacement)])[(0,0)].candidate==3 and len(p.records)==5


def fake_game(candidates,*,learner_side=0):
    stream = [{'boundary':0,'phase':'preview','candidate':0,'old_log_probability':-.1,'old_value':0.,'actor':{'key':'p'}}]
    for b,c in enumerate(candidates,start=1):
        stream.append({'boundary':b,'phase':'move','candidate':c,'old_log_probability':0. if c>=10 else -1.,
                       'old_value':0.,'actor':{'key':f'a{b}'}})
    other = [{'boundary':b,'phase':'move' if b else 'preview','candidate':0,'old_log_probability':0.,'old_value':0.,
              'actor':{'key':'o'}} for b in range(len(stream))]
    trajectories = [stream,other] if learner_side==0 else [other,stream]
    return {'trajectories':trajectories,'rewards':[1,-1]}


@pytest.fixture
def replay(monkeypatch):
    class Rival:
        version = 'rival'
        def __init__(self,dex,**kw): pass
        def decision(self,actor): return SimpleNamespace(candidate=0,log_probability=0.,value=0.)
    class Features:
        def __init__(self,dex,config): pass
        def menu(self,actor,candidate,logp): return menu(actor,candidate,logp)
    actor = lambda a:SimpleNamespace(key=a['key'],preview_orders=SimpleNamespace(__getitem__=None))
    monkeypatch.setattr(window,'JointHeuristic',Rival); monkeypatch.setattr(window,'TacticalTeacher',Rival)
    monkeypatch.setattr(window,'CandidateFeatures',Features)
    monkeypatch.setattr(window,'validate_stream',lambda g,s,v:g['trajectories'][s])
    monkeypatch.setattr(window,'from_json',lambda a:SimpleNamespace(key=a['key'],preview_orders=[SimpleNamespace(tolist=list)]))
    monkeypatch.setattr(window,'order_receipt',lambda a,o,p:'preview')
    monkeypatch.setattr(window,'actor_hash',lambda a:a.key)
    monkeypatch.setattr(window,'original_history',lambda g:[[SimpleNamespace(candidate=t['candidate']) for t in ts]
                                                           for ts in zip(*g['trajectories'])])
    monkeypatch.setattr(window,'rank',lambda candidates,head:[0.,1. if candidates[0]['candidate']==4 else 0.])
    monkeypatch.setattr(window,'choose',lambda values:int(values[1]>0))


def trace(game,ordinal,key,sampled,arm,changed):
    return {'id':game,'actor_hash':key,'arm':arm,'ordinal':ordinal,'logp':[-1.]*20,
            'sampled':{'candidate':sampled,'log_probability':-1.,'value':0.,'version':'v'},
            'menu':menu(None,sampled,None),'estimates':[0.,1. if sampled==4 else 0.],'chosen':int(sampled==4),
            'changed':changed,'rule_ns':1}


def test_records_replay_the_window_and_reject_out_of_window_rule_calls(replay):
    row = lambda i,arm:{'id':i,'arm':arm,'learner_side':0,'opponent':'heuristic','permutations':[[],[]]}
    games = [fake_game([3,4,5,6]),fake_game([3,14,5,6])]
    for g in games:
        for t in g['trajectories'][0]: t['policy_version'] = 'v'
    traces = [trace(0,0,'a1',3,'parent',False),trace(0,1,'a2',4,'parent',False),trace(0,2,'a3',5,'parent',False),
              trace(1,0,'a1',3,'value',False),trace(1,1,'a2',4,'value',True)]
    records,_ = window.window_records([row(0,'parent'),row(1,'value')],games,traces,{},{},{})
    assert records[0]['first_change'] is None
    first = records[1]['first_change']
    assert first['comparison']==PAIR_COMPARISON and first['ordinal']==1 and first['attempt_boundary']==first['credited_boundary']==2
    assert first['sample']==4 and first['selected']==14
    with pytest.raises(ValueError,match='outside its single-override window'):
        window.window_records([row(1,'value')],[games[1]],traces[3:]+[trace(1,2,'a3',5,'value',False)],{},{},{})
    with pytest.raises(ValueError,match='outside its single-override window'):
        window.window_records([row(0,'parent')],[games[0]],traces[:3]+[trace(0,3,'a4',6,'parent',False)],{},{},{})
    with pytest.raises(KeyError):
        window.window_records([row(0,'parent')],[games[0]],traces[:2],{},{},{})


def test_battle_costs_and_report_screen_per_battle_latency(monkeypatch):
    rows = [{'id':0,'arm':'parent'},{'id':1,'arm':'value'},{'id':2,'arm':'parent'},{'id':3,'arm':'value'}]
    traces = [{'id':1,'arm':'value','rule_ns':20e6},{'id':1,'arm':'value','rule_ns':15e6},{'id':0,'arm':'parent','rule_ns':9e6}]
    assert window.battle_costs(rows,traces)==[35.,0.]
    base = {'screens':{'score':True,'lower95':True,'ancestry_floor':True,'positive_ancestries':True,'changed_contexts':True,
                       'p95_ms':True},'pass':True}
    seen = {}
    monkeypatch.setattr(window,'play_report',lambda p,t,g:seen.setdefault('gates',g) and base)
    gates = window.DESIGN['primary']
    pairs = [{'first_change':{'ordinal':0}},{'first_change':None}]
    ok = window.window_report(pairs,[],[10.,49.],gates)
    assert ok['pass'] and ok['battle_rule_ms']['p95']==49. and ok['first_change_ordinals']=={'0':1}
    assert seen['gates']['p95_ms']==float('inf') and 'battle_p95_ms' not in seen['gates']
    slow = window.window_report(pairs,[],[10.,51.],gates)
    assert not slow['pass'] and not slow['screens']['battle_p95_ms'] and 'p95_ms' not in slow['screens']


def test_schedule_is_fresh_and_sized_and_forecast_counts_both_opponents():
    from src.doubles.selfplay.joint_value_study import context_schedule
    ids = {i:{'family_id':str(i)} for i in range(40)}
    p = {'pool':{'teams':ids,'selected':{'train':list(range(32)),'development':list(range(32,40))}}}
    table = window.schedule(p,[1,2,3])
    assert all(len(table['primary'][k])==192 and len(table['secondary'][k])==64 for k in ('1','2','3'))
    old = context_schedule(p,[1,2,3])['rows']
    seen = {r['context_id'] for g in old.values() for rs in g.values() for r in rs}
    assert not seen & {r['context_id'] for g in table.values() for rs in g.values() for r in rs}
    f = window.forecast({'counts':{'cal-heuristic':24,'cal-variant':24},'seconds':{'cal-heuristic':24.,'cal-variant':30.}})
    assert f['play_seconds']==int(-(-(1.60*2*3*(192+64+2)*1.25+180)//1))
    assert f['total_seconds']==f['calibration_seconds']+f['play_seconds']+f['passive_audit_seconds']
