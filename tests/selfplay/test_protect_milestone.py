import math

import torch

from src.doubles.selfplay.protect_branches import branch_rows, family_interval
from src.doubles.selfplay.protect_fitting import paired_rank_loss


def test_terminal_branch_pairs_share_every_seed_but_change_the_first_action():
    source = {'id': 12, 'seed': [1, 2, 3, 4], 'policy_seeds': [5, 6], 'teams': [0, 1],
              'learner_side': 0, 'mode': 'cts', 'opponent': 'heuristic'}
    attack, protect, later_attack, later_protect = branch_rows([{'row': source, 'case_id': 'source-game'}])
    for a, b in [(attack, protect), (later_attack, later_protect)]:
        assert a['first_action'] == 'attack' and b['first_action'] == 'guard'
        assert {k: v for k, v in a.items() if k not in ('id', 'first_action')} == {
            k: v for k, v in b.items() if k not in ('id', 'first_action')}
        assert a['seed'] == source['seed']
    assert later_attack['policy_seeds'] != attack['policy_seeds']


def test_family_interval_retains_opposing_family_weights_without_an_undefined_owned_mean():
    rows = [
        {'seed': seed, 'families': [f'own-{n}', f'foe-{n}'], 'learner_side': 0, 'value': .5}
        for seed in range(3) for n in range(4)
    ]
    result = family_interval(rows, seed=100)
    assert result['families'] == 8 and result['unique_contexts'] == 12
    assert set(result['per_owned_family']) == {f'own-{n}' for n in range(4)}
    assert all(math.isfinite(v) and v == .5 for v in (result['mean'], result['lower95'], result['upper95']))


def test_pair_loss_pushes_towards_protect_on_favorable_cases_and_away_on_costly_cases():
    logits = torch.zeros(2, 2, requires_grad=True)
    loss = paired_rank_loss(logits, torch.tensor([0, 0]), torch.tensor([1, 1]), torch.tensor([.5, -1.]))
    loss.backward()
    assert logits.grad[0, 1] < 0 < logits.grad[0, 0]
    assert logits.grad[1, 0] < 0 < logits.grad[1, 1]
    assert torch.isclose(logits.grad[1, 1], -2*logits.grad[0, 1])
