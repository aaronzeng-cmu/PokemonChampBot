from itertools import permutations
from types import SimpleNamespace

import pytest

from src.doubles.selfplay.preview_selection import (FEATURES, fit_selector, opportunity, order_receipt,
                                                   preview_alternatives, select_preview)
from src.doubles.selfplay.preview_study import PreviewPopulation, attach_scores, derive_seed, game_rows, schedule
from src.doubles.selfplay.restricted_collector import PolicyDecision


def test_uses_legal_same_four_promotion_and_order_preserving_reserve_change():
    orders = list(permutations(range(6), 4))
    scores = [sum((4-j)*v for j,v in enumerate(row)) for row in orders]
    picks = preview_alternatives(orders, 0, scores)
    parent, lead, roster, coverage = (orders[picks[k]] for k in ('parent','lead','roster','coverage'))
    assert parent == (0,1,2,3)
    assert set(lead) == set(parent) and set(lead[:2]) != set(parent[:2])
    assert sum(a != b for a,b in zip(parent,lead,strict=True)) == 2
    assert roster[:2] == parent[:2] and sum(a != b for a,b in zip(parent,roster,strict=True)) == 1
    assert coverage == (5,4,3,2)


def test_partial_menu_keeps_ineligible_contrasts_explicit():
    orders = [(0,1,2,3), (1,0,2,3), (0,1,3,2), (2,3,0,1), (1,0,2,4)]
    assert preview_alternatives(orders, 0, [2,1,0,3,4]) == {'parent':0,'lead':None,'roster':None,'coverage':4}


def training_case(*, partition='train', margin=1.):
    zero = [0.]*len(FEATURES)
    features = [margin,*zero[1:]]
    return {'partition':partition, 'candidates': {'parent': {'features':zero}, 'lead': {'features':features}},
            'scores': {'parent':[0.,0.], 'lead':[1.,.5]}}


def test_fit_restricts_labels_and_falls_back_when_prediction_has_no_support():
    rule = fit_selector([training_case() for _ in range(32)])
    assert rule == fit_selector([training_case() for _ in range(32)])
    assert rule['training_contexts'] == rule['training_comparisons'] == 32
    assert select_preview(training_case()['candidates'], rule)[0] == 'lead'
    assert select_preview(training_case(margin=-1.)['candidates'], rule)[0] == 'parent'
    with pytest.raises(ValueError, match='restricted to training'):
        fit_selector([training_case(partition='development')])


def test_paired_continuations_do_not_use_the_preview_rng_or_duplicate_aliases():
    context = training_case() | {'selected':'lead', 'row': {'id':8,'context_id':'example','learner_side':1,
                    'seed':[1,2,3,4], 'policy_seeds':[11,12], 'mode':'ots', 'permutations':[list(range(6))]*2}}
    rows = game_rows([context])
    assert [r['preview_role'] for r in rows] == ['parent','lead','parent','lead']
    assert rows[0]['policy_seeds'] == rows[1]['policy_seeds'] != rows[2]['policy_seeds'] == rows[3]['policy_seeds']
    assert rows[0]['policy_seeds'] != [derive_seed('preview','example',0,s) for s in (0,1)]
    assert all(r['seed'] == [1,2,3,4] and r['permutations'] == [list(range(6))]*2 for r in rows)
    assert attach_scores([context], rows, [0.,1.,1.,.5])[0]['scores'] == {'parent':[0.,1.],'lead':[1.,.5]}
    with pytest.raises(ValueError, match='Duplicate'):
        attach_scores([context], rows[:-1]+[rows[0]], [0.,1.,1.,.5])


def test_hindsight_does_not_credit_cross_stream_reversal():
    values = opportunity({'scores':{'parent':[0.,1.], 'lead':[1.,0.]}})
    assert values == {'best_of_menu_gain':0.,'cross_stream_gain':-.5,'stream_directions':{'lead':{1:1,-1:1}}}


def test_schedule_crosses_mode_and_ownership_without_train_dev_family_overlap():
    train, dev = list(range(32)), list(range(32,40))
    plan = {'pool':{'selected':{'train':train,'development':dev}, 'teams':{i:{'family_id':str(i)} for i in train+dev}}}
    schedule_by_split = schedule(plan, [11,22,33])
    for split, table in schedule_by_split.items():
        for rows in table.values():
            assert len(rows) == (31 if split == 'train' else 32)
            assert {(r['mode'],r['learner_side']) for r in rows} == {('cts',0),('ots',0),('cts',1),('ots',1)}
            if split == 'train':
                assert len({r['teams'][r['learner_side']] for r in rows}) == 31
                assert len({(r['mode'],r['learner_side']) for r in rows[:4]}) == 4


def test_order_receipt_preserves_positions_and_sequential_leads_reserves():
    actor = SimpleNamespace(observation={'own':__import__('numpy').array([[i] for i in range(20,26)])})
    record = order_receipt(actor, [3,0,4,1], [5,4,3,2,1,0])
    assert record == {'preview_positions':[3,0,4,1],'source_roster_positions':[2,5,1,4],
                      'species':[23,20,24,21],'ordered_leads':[3,0],'ordered_reserves':[4,1]}


def test_forced_preview_leaves_the_post_preview_sampler_untouched(monkeypatch):
    import src.doubles.selfplay.preview_study as study
    monkeypatch.setattr(study,'actor_hash',lambda actor: actor.name)
    c = {'row':{'context_id':'pair','learner_side':0},'actor_hashes':['ours','theirs'], 'opposing_candidate':4,
         'versions':['m','h'],'candidates':{'lead':{'candidate':7}}, 'parent_value':.1}
    requested = []
    def sample(rows):
        requested.extend(rows)
        return {key:PolicyDecision(8,-.1,.2,'m') for key,_ in rows}
    baseline = SimpleNamespace(select_many=sample, specs={0:{'context_id':'pair','preview_role':'lead'}})
    policy = PreviewPopulation(baseline, [c])
    p = [((0,0),SimpleNamespace(phase='preview',name='ours')), ((0,1),SimpleNamespace(phase='preview',name='theirs'))]
    assert policy.select_many(p) == {(0,0): PolicyDecision(7,0.,.1,'m'), (0,1): PolicyDecision(4,0.,0.,'h')}
    assert requested == []
    battle = [((0,0), SimpleNamespace(phase='move'))]
    assert policy.select_many(battle)[0,0].candidate == 8
    assert requested == battle
