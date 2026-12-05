from types import SimpleNamespace

import numpy as np
import pytest

from src.doubles.selfplay.actions import SemanticAction
from src.doubles.selfplay.defensive_tactics import DefensiveTeacher, protect_choices
from src.doubles.selfplay.provenance import canonical_bytes
from src.doubles.selfplay.tactical_teacher import TacticalTeacher


def move(slot, index, target, mechanic='none'):
    return SemanticAction('move', slot, move_slot=index, target=target, mechanic=mechanic).encode()


def actor_fixture(*, hp=1/3, previous=None, both_low=False):
    context = {
        'public': {
            'active': {'ally': ['ally:r0', 'ally:r1'], 'foe': ['foe:seen0', 'foe:seen1']},
            'creatures': {'ally:r0': {'hp': {'fraction': hp}},
                          'ally:r1': {'hp': {'fraction': .20 if both_low else 1.}}},
            'turn': 4, 'events': [] if previous is None else [
                {'turn': 3, 'type': 'move', 'fields': ['ally0:r0', previous]}],
        },
        'own_menu': [{'moves': [{'id': 'scratch'}, {'id': 'protect'}]} for _ in range(2)],
    }
    pairs = [[move(0, 1, 1), move(1, 1, 1)], [move(0, 2, 0), move(1, 1, 1)],
             [move(0, 1, 1, 'mega'), move(1, 1, 1)], [move(0, 2, 0), move(1, 1, 2)],
             [move(0, 1, 1), move(1, 2, 0)]]
    return SimpleNamespace(phase='move', pairs=np.array(pairs),
                           observation={'context': np.frombuffer(canonical_bytes(context), dtype=np.uint8)})


def test_protect_preserves_partner_target_and_mechanic_and_normalizes(monkeypatch):
    dex = {'species': [], 'moves': [{'id': 'scratch', 'category': 'Physical'}, {'id': 'protect', 'category': 'Status'}],
           'items': [], 'abilities': [], 'types': []}
    monkeypatch.setattr(TacticalTeacher, 'scores', lambda self, actor: np.zeros(len(actor.pairs)))
    teacher = DefensiveTeacher(dex)
    actor = actor_fixture()
    assert protect_choices(actor, teacher.moves).alternatives == {0: (0, 1)}
    q = teacher.targets(actor)
    assert q == pytest.approx([.16, .24, .20, .20, .20])
    assert q.sum() == pytest.approx(1.)


@pytest.mark.parametrize('args', [{'hp': .34}, {'previous': 'Protect'}, {'both_low': True}])
def test_no_transfer_when_guard_has_no_unique_fresh_match(args):
    moves = {'scratch': {'category': 'Physical'}}
    assert not protect_choices(actor_fixture(**args), moves).alternatives
