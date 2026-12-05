import pytest
import torch

from src.doubles.selfplay.protect_command_fit import FixedPreviewPolicy, decision_metrics
from src.doubles.selfplay.protect_command_labels import classify, experiment_rows, label_case, receipt_key


def test_equal_budget_single_and_marginal_share_cells_and_use_exact_weights():
    row = {'id': 12, 'learner_side': 0, 'teams': [0, 1], 'seed': [1, 2, 3, 4]}
    case = {'case_id': 'episode', 'partition': 'validation', 'row': row, 'single_command': 1,
            'commands': [{'weight': .7}, {'weight': .3}]}
    schedule = experiment_rows([case])
    assert len([r for r in schedule if r['panel'] == 'fit']) == 20
    assert len([r for r in schedule if r['panel'] == 'reference']) == 24
    fit = [r for r in schedule if r['panel'] == 'fit' and r['half'] == r['slot'] == 0]
    assert len({tuple(r['policy_seeds']) for r in fit}) == 1
    ref = next(r for r in schedule if r['panel'] == 'reference')
    assert ref['policy_seeds'] != fit[0]['policy_seeds']
    ledger = {}
    for r in schedule:
        reward = ((1 if r['command'] == 0 else -1)
                  * (1 if r['first_action'] == 'guard' else -1))
        event = {'before': ['same-ally', 'same-foe'], 'decisions': [r['first_action'], r['command']]}
        ledger[receipt_key(r)] = {'reward': reward, 'event': event}
    label = label_case(case, ledger)['labels']
    assert label['single']['delta'] == -1 and label['single']['status'] == 'costly'
    assert label['averaged']['delta'] == label['reference']['delta'] == pytest.approx(.4)
    assert label['reference']['status'] == 'favorable'


def test_opposite_panel_directions_are_ambiguous_even_at_large_mean():
    value, status = classify([-.2, .9])
    assert value == pytest.approx(.35) and status == 'conflict'
    assert classify([0., 0.]) == (0., 'small_or_tied')
    assert classify([.4, 0.]) == (.2, 'favorable')


def test_ambiguous_states_count_for_policy_value_and_coverage_but_not_signed_accuracy():
    from types import SimpleNamespace

    examples = [SimpleNamespace(case={'labels': {'reference': {'delta': v, 'status': status}}})
                for v, status in [(.5, 'favorable'), (-.5, 'costly'), (-.2, 'conflict')]]
    score = decision_metrics(examples, [1, -1, 1])
    assert score['balanced_accuracy'] == 1 and score['picked_ambiguous'] == 1
    assert score['mean_reference_value'] == pytest.approx(.1)


def test_preview_policy_mixes_parent_preview_and_fitted_turns_in_original_batch_order():
    class Policy(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.value = value
            self.config = {}
            self.vocabulary = {}

        def forward(self, batch):
            size = len(batch['preview'])
            return torch.full((size, 2), self.value), torch.ones(size), torch.zeros(size)

    parent = Policy(7)
    fitted = Policy(3)
    policy = FixedPreviewPolicy(parent, fitted)
    logits, _, _ = policy({'preview': torch.tensor([True, False, True])})
    assert logits.tolist() == [[7, 7], [3, 3], [7, 7]]
