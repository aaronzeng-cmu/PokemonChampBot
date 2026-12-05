from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.doubles.selfplay.joint_value import CHEAP, choose, choices, compact, fit, rank
from src.doubles.selfplay.joint_value_rollouts import RankedBank, branch_rows, live_rows, pair_records
from src.doubles.selfplay.joint_value_statistics import attach_returns, classify_rank
from src.doubles.selfplay.joint_value_study import context_schedule, forecast, verify_fork_parity
from src.doubles.selfplay.tactical_model import TypedBank


def item(key,logp,tactic,*,move=True,swap=False,support=False,active_support=False):
    return {'signature':key,'logp':logp,'tactical':tactic,'switch':swap,'support':support,
            'non_guard_support':active_support,'damage':move}


def test_fallback_semantic_dedup_and_meaningful_switch_support_coverage():
    records = [item('attack',-3,3),item('attack',-4,2),item('guard',-1,2,move=False,support=True),
               item('switch',-8,1,move=False,swap=True),item('tailwind',-6,-1,move=False,support=True,active_support=True),
               item('ordinary teacher',-9,5)]
    selected,modal,teacher = choices(records,0)
    assert selected==[0,2,3,4] and modal==2 and teacher==5
    s = compact(records,selected,modal,teacher)
    assert s['deduplicated_mega_variants']==1 and s['excluded_distinct']==1
    assert s['non_guard_support_represented'] and s['tactical_mode_excluded']
    assert choices(records[:2],1)[0]==[1]


def sample_row(partition='train'):
    a = [0.]*(CHEAP+38)
    return {'partition':partition,'menu':{'candidates':[{'features':a},{'features':[1.,*a[1:]]}]},'terminal_mean':[0.,1.]}


def test_fit_is_deterministic_and_fallback_uses_frozen_margin():
    rows = [sample_row() for _ in range(28)]
    first = fit(rows)
    assert first==fit(rows) and first['relative_labels']==28
    assert choose(rank(rows[0]['menu']['candidates'],first))==1
    assert choose([0.,.0599,.04])==0 and choose([0.,.06,.04])==1
    assert choose([0.,-.2])==0 and choose([0.])==0
    with pytest.raises(ValueError,match='training only'):
        fit([sample_row('development')])


def test_multi_action_outcomes_are_matched_and_grouped_by_source():
    c = {'case_id':'root','learner_side':1,'menu':{'candidates':[{},{}]},'commands':[{'weight':.6},{'weight':.4}],'row':{}}
    planned = branch_rows([c]); assert len(planned)==8
    assert planned[0]['policy_seeds']==planned[3]['policy_seeds']!=planned[4]['policy_seeds']
    report = []
    for p in planned:
        report.append(p | {'event':{'before':[1,2],'decisions':[p['command'],p['choice']]},
                           'reward':(-1 if p['choice']==0 else 1),'leaf_score':.3})
    expected = attach_returns([c],report)[0]
    assert expected['terminal_mean']==[0.,1.] and expected['leaf_streams']==[[.3,.3],[.3,.3]]
    assert classify_rank([0.,1.],expected['terminal_mean'])==(1.,1)
    assert classify_rank([0.,0.],expected['terminal_mean'])==(.5,1)
    with pytest.raises(ValueError,match='Duplicate'):
        attach_returns([c],report+[report[0]])


def test_source_folds_hold_out_both_seats_and_keep_fresh_actual_contexts():
    ids = {i:{'family_id':str(i)} for i in range(40)}
    p = {'pool':{'teams':ids,'selected':{'train':list(range(32)),'development':list(range(32,40))}}}
    sched = context_schedule(p,[1,2,3]); table = sched['rows']
    for key in ('1','2','3'):
        s = table['calibration'][key]+table['source'][key]
        assert len(s)==48 and len(table['calibration'][key])==4
        assert {r['fold'] for r in table['calibration'][key]}==set(range(4))
        for r in s:
            assert r['opponent']=='heuristic'
            assert all(str(t) in sched['fold_families'][str(r['fold'])] for t in r['teams'])
        assert len(table['primary'][key])==96 and len(table['secondary'][key])==32


def test_forecast_reserves_fit_audit_cold_and_both_opponents():
    counted = {'source':12,'branch':192,'cal-heuristic':24,'cal-variant':24}
    measured={'source':8.,'branch':90.,'cal-heuristic':23.,'cal-variant':27.,'fitting':2.5}
    f=forecast({'counts':counted,'seconds':measured})
    assert f['play_seconds']>=1.60*(576+192+12)*27/24+180
    assert f['total_seconds']==sum(f[k] for k in ('calibration_seconds','fit_seconds','play_seconds','passive_audit_seconds'))


def test_fork_parity_allows_float_rounding_with_exact_trajectories_and_rewards():
    r = {'leaf_score':.5576300509274,'reward':1,'semantic_sha256':'shared'}
    verify_fork_parity([r],[r | {'leaf_score':.55763011053}])
    with pytest.raises(ValueError,match='branch mismatch'):
        verify_fork_parity([r],[r | {'leaf_score':.558}])
    with pytest.raises(ValueError,match='branch mismatch'):
        verify_fork_parity([r],[r | {'semantic_sha256':'changed'}])


def test_identical_fallbacks_still_count_as_a_whole_game_pair():
    row = {'context_id':'x','learner_side':0,'teams':[0,1],'mode':'cts','seed':[0,1,0,1],
           'permutations':[], 'policy_seeds':[10,11]}
    rows = live_rows([row],'heuristic')
    result = {'reward':1,'first_change':None,'ordered_preview':[],'decisions':[[1,2],[3,4]]}
    indexes = [{'semantic_sha256':'same'}]*2
    pool = {'teams':{'a':{'family_id':'A'},'b':{'family_id':'B'}}}
    scored = pair_records(rows,[{},{}],[result,result],indexes,1,['a','b'],pool)
    assert len(scored)==1 and scored[0]['score_delta']==0 and scored[0]['first_change'] is None
    with pytest.raises(ValueError,match='without an override'):
        pair_records(rows,[{},{}],[result,result | {'decisions':[[1,2],[3,0]]}],indexes,1,['a','b'],pool)


def test_ranked_bank_preserves_the_base_draw(monkeypatch):
    import src.doubles.selfplay.joint_value_rollouts as new
    import src.doubles.selfplay.tactical_model as old
    def chart(a):
        return SimpleNamespace(actor=a,to_original=(1,0),to_canonical=(1,0))
    def encode(a,config):
        return SimpleNamespace(phase=1,context=(1,),candidates=(0,1))
    for m in (old,new):
        monkeypatch.setattr(m,'canonical',chart)
        monkeypatch.setattr(m,'encode',encode)
        monkeypatch.setattr(m,'collate',lambda rs,dev:torch.zeros((len(rs),2)))
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.w = torch.nn.Parameter(torch.tensor([1.,3.])); self.config={}
        def forward(self,b):
            return self.w.log_softmax(0).expand(len(b),2),torch.zeros(len(b)),torch.zeros(len(b))
    m=Model(); rows=[{'id':0,'policy_seeds':[10,20]}]
    std=TypedBank(m,rows,2); ext=RankedBank(m,rows,2)
    request=[((0,1),SimpleNamespace(phase='move'))]
    for _ in range(5):
        assert std.select_many(request)==ext.select_many(request)
        assert np.allclose(ext.distributions[(0,1)],m.w.log_softmax(0).detach().numpy()[::-1])


# Held-choice accounting. Learner side 0; each step is (learner, opponent, correction_side, learner actor).
def corrected_game(steps,*,trace=True,extra_credit=()):
    history = [{'decisions':[None if l is None else {'candidate':l},None if o is None else {'candidate':o}],
                'before':[h,f'opp-{i}']} | ({} if c is None else {'correction_side':c})
               for i,(l,o,c,h) in enumerate(steps)]
    credited = sorted({i for i,(l,_,c,_) in enumerate(steps) if l is not None and c!=1} | set(extra_credit))
    stream = [{'boundary':i,'candidate':steps[i][0],'phase':'preview' if i==0 else 'move','actor':{'hash':steps[i][3]}}
              | ({'request_correction':True} if steps[i][2]==0 else {}) for i in credited]
    game = {'trajectories':[stream,[]]}
    if trace:
        game['reference_corrections'] = {'schema':'reference-request-correction-v1','history':history}
    return game


def override(attempt,credited,*,actor='A2',sample=5,selected=7,rejected=False):
    from src.doubles.selfplay.joint_value_rollouts import PAIR_COMPARISON
    return {'comparison':PAIR_COMPARISON,'attempt_boundary':attempt,'credited_boundary':credited,'actor_hash':actor,
            'sample':sample,'selected':selected,'request_correction':rejected}


def compare(parent,value,first):
    row = {'context_id':'x','learner_side':0,'teams':[0,1],'mode':'cts','seed':[0,1,0,1],'permutations':[],'policy_seeds':[10,11]}
    records = [{'reward':r,'first_change':f,'ordered_preview':[],'decisions':[[None if d is None else d['candidate'] for d in h['decisions']]
                for h in g['reference_corrections']['history']] if 'reference_corrections' in g else g['decisions']}
               for r,f,g in ((-1,None,parent),(1,first,value))]
    pool = {'teams':{'a':{'family_id':'A'},'b':{'family_id':'B'}}}
    return pair_records(live_rows([row],'heuristic'),[parent,value],records,[{'semantic_sha256':'p'},{'semantic_sha256':'v'}],
                        1,['a','b'],pool)


@pytest.fixture
def plain_actors(monkeypatch):
    import src.doubles.selfplay.joint_value_rollouts as rollouts
    monkeypatch.setattr(rollouts,'from_json',lambda a:a)
    monkeypatch.setattr(rollouts,'actor_hash',lambda a:a['hash'])


PREFIX = [(0,0,None,'A0'),(1,1,None,'A1')]


def test_credit_spans_trace_held_choices_back_to_their_first_attempt():
    from src.doubles.selfplay.joint_value_rollouts import credit_spans
    once = corrected_game(PREFIX+[(5,8,1,'A2'),(5,9,None,'A2'),(3,4,None,'A3')])
    assert credit_spans(once,0)=={0:0,1:1,3:2,4:4}
    twice = corrected_game(PREFIX+[(5,8,1,'A2'),(5,9,1,'A2'),(5,6,None,'A2')])
    assert credit_spans(twice,0)=={0:0,1:1,4:2}
    rejected = corrected_game(PREFIX+[(5,8,1,'A2'),(5,9,0,'A2'),(3,9,None,'A3')])
    assert credit_spans(rejected,0)=={0:0,1:1,3:2,4:4}
    waiting = corrected_game(PREFIX+[(None,8,1,'A2'),(5,9,None,'A2')])
    assert credit_spans(waiting,0)=={0:0,1:1,3:3}
    assert credit_spans(corrected_game(PREFIX,trace=False),0)=={0:0,1:1}


def test_immediate_commit_override_is_attempted_and_credited_at_once(plain_actors):
    parent = {'trajectories':corrected_game(PREFIX+[(5,8,None,'A2')],trace=False)['trajectories'],
              'decisions':[[0,0],[1,1],[5,8]]}
    value = {'trajectories':corrected_game(PREFIX+[(7,8,None,'A2')],trace=False)['trajectories'],
             'decisions':[[0,0],[1,1],[7,8]]}
    scored = compare(parent,value,override(2,2))
    assert scored[0]['score_delta']==1. and scored[0]['first_change']['attempt_boundary']==2


@pytest.mark.parametrize('corrections',[1,3])
def test_held_override_is_compared_at_its_attempt_and_credited_once(plain_actors,corrections):
    held = [(None,8+k,1,'A2') for k in range(corrections)]
    parent = corrected_game(PREFIX+[(5,o,c,h) for _,o,c,h in held]+[(5,20,None,'A2')])
    value = corrected_game(PREFIX+[(7,o,c,h) for _,o,c,h in held]+[(7,20,None,'A2')])
    first = override(2,2+corrections)
    assert compare(parent,value,first)[0]['first_change']==first
    with pytest.raises(ValueError,match='First divergence'):
        compare(parent,value,override(2+corrections,2+corrections))
    with pytest.raises(ValueError,match='credit boundary'):
        compare(parent,value,override(2,2))


def test_rejected_learner_override_is_credited_at_its_correction(plain_actors):
    parent = corrected_game(PREFIX+[(5,8,None,'A2'),(2,2,None,'A3')])
    value = corrected_game(PREFIX+[(7,8,0,'A2'),(3,8,None,'A2b')])
    assert compare(parent,value,override(2,2,rejected=True))[0]['first_change']['request_correction']
    # The learner's held override can also be rejected after an opposing correction.
    parent = corrected_game(PREFIX+[(5,8,1,'A2'),(5,9,None,'A2')])
    value = corrected_game(PREFIX+[(7,8,1,'A2'),(7,9,0,'A2'),(3,9,None,'A2b')])
    compare(parent,value,override(2,3,rejected=True))


def test_mismatched_actor_command_or_duplicate_credit_is_rejected(plain_actors):
    parent = corrected_game(PREFIX+[(5,8,1,'A2'),(5,9,None,'A2')])
    value = corrected_game(PREFIX+[(7,8,1,'A2'),(7,9,None,'A2')])
    with pytest.raises(ValueError,match='different actor'):
        compare(parent,value,override(2,3,actor='other'))
    with pytest.raises(ValueError,match='different actor'):
        compare(parent,corrected_game(PREFIX+[(7,6,1,'A2'),(7,9,None,'A2')]),override(2,3))
    with pytest.raises(ValueError,match='different actor'):
        compare(parent,value,override(2,3,sample=4))
    with pytest.raises(ValueError,match='held or skipped'):
        compare(parent,corrected_game(PREFIX+[(7,8,1,'A2'),(7,9,None,'A2')],extra_credit=[2]),override(2,3))
    with pytest.raises(ValueError,match='actor changed'):
        compare(parent,corrected_game(PREFIX+[(7,8,1,'A2'),(7,9,None,'A2c')]),override(2,3))
    with pytest.raises(ValueError,match='First divergence'):
        compare(parent,value,{k:v for k,v in override(2,3).items() if k!='comparison'})


def test_sealed_v1_receipts_map_to_unheld_v2_receipts():
    from src.doubles.selfplay.joint_value_study import DESIGN, v1_first_change
    old = {'boundary':4,'actor_hash':'h','sample':1,'selected':2,'request_correction':False}
    assert v1_first_change(old)==override(4,4,actor='h',sample=1,selected=2)
    assert v1_first_change(None) is None and DESIGN['pair_comparison']=='p3ca-first-attempt-credit-v2'


def test_archived_imprison_clock_compares_a_held_override_at_its_attempt():
    """Replay the archived correction with the held learner choice replaced on its recorded clock."""
    from copy import deepcopy
    from dataclasses import replace
    from src.doubles.selfplay.defensive_parity import fixture_pin, load_fixture
    from src.doubles.selfplay.joint_value_rollouts import PAIR_COMPARISON, credit_spans
    from src.doubles.selfplay.restricted_collector import PolicyDecision
    from src.doubles.selfplay.tactical_corrections import CONTRACT, CorrectionAdapter, CorrectionSession
    try:
        fixture,build,corpus = load_fixture(fixture_pin())
    except (FileNotFoundError,ValueError) as e:
        pytest.skip(f'archived held-choice fixture unavailable: {e}')
    rejected = fixture['history'][-1]['correction_side']; s = 1-rejected; root = len(fixture['history'])-1
    opposing,held = (PolicyDecision(**fixture['history'][root]['decisions'][k]) for k in (rejected,s))
    adapter = CorrectionAdapter(SimpleNamespace(_corpus=corpus,build_path=build,validate_reset=lambda ids,mode:None))
    def arm(choice):
        session = CorrectionSession.recover(adapter,0,fixture | {'history':fixture['history'][:root]})
        assert session.advance([opposing,choice] if s else [choice,opposing]).get('correction_side')==rejected
        (key,_), = session.requests()
        assert key[1]==rejected and session.held[s]==choice
        assert 'correction_side' not in session.advance(session.staged_decisions({key:PolicyDecision(0,0.,0.,session.version[rejected])}))
        return {'trajectories':[session.trajectories[k]+[p for p in [session.pending[k]] if p] for k in (0,1)],
                'reference_corrections':{'schema':CONTRACT['schema'],'history':deepcopy(session.history)}}
    try:
        parent = arm(held)
        alternative = next(i for i in range(len(parent['trajectories'][s][-1]['actor']['pairs'])) if i!=held.candidate)
        value = arm(replace(held,candidate=alternative,log_probability=0.))
    finally:
        adapter.close()
    assert credit_spans(value,s)[root+1]==root and credit_spans(parent,s)[root+1]==root
    first = {'comparison':PAIR_COMPARISON,'attempt_boundary':root,'credited_boundary':root+1,'sample':held.candidate,
             'selected':alternative,'actor_hash':value['reference_corrections']['history'][root]['before'][s],'request_correction':False}
    row = {'context_id':'fixture','learner_side':s,'teams':[0,1],'mode':'cts','seed':[0,1,0,1],'permutations':[],'policy_seeds':[1,2]}
    history = lambda g:[[None if d is None else d['candidate'] for d in h['decisions']] for h in g['reference_corrections']['history']]
    records = [{'reward':0,'first_change':f,'ordered_preview':[],'decisions':history(g)} for f,g in ((None,parent),(first,value))]
    pool = {'teams':{'a':{'family_id':'A'},'b':{'family_id':'B'}}}
    scored = pair_records(live_rows([row],'heuristic'),[parent,value],records,[{'semantic_sha256':'p'},{'semantic_sha256':'v'}],
                          1,['a','b'],pool)
    assert scored[0]['first_change']==first
    with pytest.raises(ValueError,match='First divergence'):
        pair_records(live_rows([row],'heuristic'),[parent,value],[records[0],records[1] | {'first_change':first | {'attempt_boundary':root+1}}],
                     [{'semantic_sha256':'p'},{'semantic_sha256':'v'}],1,['a','b'],pool)
