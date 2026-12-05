from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.doubles.selfplay.actions import SemanticAction
from src.doubles.selfplay.joint_target_rollouts import TargetPopulation, branch_rows, live_rows, verify_pairs
from src.doubles.selfplay.joint_target_statistics import contrasts
from src.doubles.selfplay.joint_target_study import budget, schedule
from src.doubles.selfplay.joint_targeting import THRESHOLDS, exact_redirects, expected_hits, should_redirect, utility
from src.doubles.selfplay.restricted_collector import PolicyDecision


def test_exact_redirect_preserves_move_partner_and_mega_code():
    a = SemanticAction('move',0,move_slot=2,target=1,mechanic='mega')
    b = SemanticAction('move',1,move_slot=3,target=1)
    changed = replace(a,target=2).encode()
    rows = [[a.encode(),b.encode()], [replace(a,target=2,mechanic='none').encode(),b.encode()],
            [a.encode(),replace(b,target=2,move_slot=4).encode()], [changed,b.encode()]]
    assert exact_redirects(np.array(rows),0,[a,b]) == [(0,3)]
    assert exact_redirects(np.array(rows[:3]),0,[a,b]) == []
    assert exact_redirects(np.array(rows),0,[replace(a,target=0),b]) == []


def test_damage_proxy_can_favor_both_targeting_styles():
    hit = expected_hits(.64,1.)
    focus = ((1,hit),(1,hit)); split = ((1,hit),(2,hit))
    assert utility([1.,1.],focus)['ko'] == [1.,0.]
    assert utility([1.,1.],focus)['utility'] > utility([1.,1.],split)['utility']
    assert utility([.3,.3],focus)['utility'] < utility([.3,.3],split)['utility']
    assert should_redirect({'style':'split','gain':np.float64(.09)},THRESHOLDS[0]) is True
    assert should_redirect({'style':'focus','gain':.10},THRESHOLDS[1]) is False
    assert not should_redirect(None,THRESHOLDS[0])


def test_branch_law_pairs_commands_and_uses_independent_policy_streams():
    row = {'seed':[1,2,3,4], 'teams':[3,4], 'learner_side':0}
    r = branch_rows([{'case_id':'fork','commands':[{},{}],'row':row}])
    assert len(r)==8 and len({x['id'] for x in r})==8
    assert {tuple(x['policy_seeds']) for x in r[:4]} != {tuple(x['policy_seeds']) for x in r[4:]}
    assert all(a['policy_seeds']==b['policy_seeds'] and a['command']==b['command']
               and {a['arm'],b['arm']}=={'parent','redirect'} for a,b in zip(r[::2],r[1::2]))
    assert all(x['seed']==row['seed'] for x in r)


def test_branch_contrast_reports_conflict_and_opposing_sensitivity():
    case = {'pair':{'style':'focus'},'learner_side':0,'commands':[{'candidate':0,'weight':.5},{'candidate':1,'weight':.5}]}
    event = {'before':['ours','theirs'],'decisions':[{},{}]}
    receipts = {}
    for i, ds in enumerate(((1,0),(0,-1))):
        for j,d in enumerate(ds):
            for arm, reward in [('parent',-d),('redirect',d)]:
                receipts[i,j,arm] = {'reward':reward,'event':event,'board_after':None}
    c = contrasts(case,receipts,{})
    assert c['label']=='conflict' and c['focus_effect']==0 and c['focus_streams']==[.5,-.5]
    assert c['command_sign_change'] and c['command_range']==1


def test_actual_play_counts_identical_no_intervention_game_and_rejects_drift():
    c = {'context_id':'c','seed':[1,1,1,1],'teams':[0,1],'permutations':[], 'policy_seeds':[11,22], 'mode':'cts','learner_side':1}
    rows = live_rows([c],'heuristic')
    p = {'ordered_preview':[[0,1,2,3],[0,1,2,3]], 'reward':1, 'root_decisions':[[1,1],[2,3]],'first_redirect':None}
    indexes = [{'semantic_sha256':'same'}]*2
    result = verify_pairs(rows,[{},{}],[p,p],indexes)
    assert len(result)==1 and result[0]['score_delta']==0 and result[0]['first_divergence'] is None
    with pytest.raises(ValueError,match='without an intervention'):
        verify_pairs(rows,[{},{}],[p,p | {'root_decisions':[[1,1],[2,1]]}],indexes)


def test_selector_applies_after_sampling_and_preserves_the_opposing_decision(monkeypatch):
    import src.doubles.selfplay.joint_target_rollouts as rollouts
    monkeypatch.setattr(rollouts,'JointTargeting',lambda *_: SimpleNamespace(analyze=lambda *_:{'style':'split','gain':.2,'alternative':9}))
    monkeypatch.setattr(rollouts,'actor_hash',lambda a:a.hash)
    draws = {(0,1):PolicyDecision(2,-.6,.1,'policy'),(0,0):PolicyDecision(4,0.,0.,'opponent')}
    base = SimpleNamespace(select_many=lambda _:draws.copy(),role=lambda k:'learner' if k[1]==1 else 'heuristic',
                           specs={0:{'arm':'redirect'}})
    pop = TargetPopulation(base,{},THRESHOLDS[0]); req = [((0,s),SimpleNamespace(phase='move',hash=str(s))) for s in (0,1)]
    out = pop.select_many(req)
    assert out[(0,0)]==draws[(0,0)] and out[(0,1)]==PolicyDecision(9,0.,.1,'policy')
    assert pop.evidence[0,'1']['sampled']['candidate']==2
    with pytest.raises(ValueError,match='Held or duplicate'):
        pop.select_many(req)


def test_balanced_schedule_and_budget_includes_conditional_matches():
    batches = schedule({'pool':{'selected':{'train':list(range(32)),'development':list(range(8))}}},[1,2,3])
    for stage, group in batches.items():
        for rows in group.values():
            assert len(rows)=={'primary':96,'secondary':32}.get(stage,4)
            assert {(r['mode'],r['learner_side']) for r in rows}=={('cts',0),('ots',0),('cts',1),('ots',1)}
    rate = {'branch_seconds':40.,'training_branches':48,
            'actual_calibration':{'heuristic':{'wall_seconds':12.,'games':24},'variant':{'wall_seconds':16.,'games':24}}}
    cases = [{'seed':seed,'case_id':str(seed*10+i),'row':{},'commands':[{},{}]} for seed in (1,2,3) for i in range(3)]
    caps = budget(cases,[1,2,3],rate)
    assert caps['wall_seconds']>=1.7*.7*2*3*(96+32)+240
    with pytest.raises(ValueError,match='needs approval'):
        budget(cases,[1,2,3],rate | {'actual_calibration':{'variant':{'wall_seconds':1000.,'games':24}}})
