import numpy as np

from src.doubles.selfplay.actions import SemanticAction
from src.doubles.selfplay.diverse_opponents import JointHeuristic
from src.doubles.selfplay.general_observation import GeneralActorView
from src.doubles.selfplay.occupied_target_policy import OccupiedTargetHeuristic
from src.doubles.selfplay.restricted_collector import PolicyDecision


def actor(targets, *, foe_fainted=1, phase='move'):
    own = np.zeros((1, 11), dtype=np.int32)
    foe = np.zeros((2, 9), dtype=np.int32)
    foe[:, 6] = [0, 1]
    foe[0, 5] = foe_fainted
    actions = [SemanticAction('move', 0, move_slot=1, target=t).encode() for t in targets]
    return GeneralActorView({'own': own, 'foe': foe}, phase, 1,
                            np.array([[a, 0] for a in actions]), np.empty((0, 4), dtype=np.int32))


def test_fainted_and_empty_targets_preserve_original_candidate_indices(monkeypatch):
    def score(self, view):
        assert view.pairs.tolist() == actor([2, 0]).pairs.tolist()
        return PolicyDecision(0, 0., 0., 'base')

    monkeypatch.setattr(JointHeuristic, 'decision', score)
    candidate = OccupiedTargetHeuristic.__new__(OccupiedTargetHeuristic)
    assert candidate.decision(actor([1, -1, 2, 0])).candidate == 2


def test_keep_visible_unknown_hp_and_delegate_when_no_candidate_remains(monkeypatch):
    def score(self, view):
        return PolicyDecision(0, 0., 0., 'base')

    monkeypatch.setattr(JointHeuristic, 'decision', score)
    candidate = OccupiedTargetHeuristic.__new__(OccupiedTargetHeuristic)
    assert candidate.decision(actor([1, 2], foe_fainted=-1)).candidate == 0
    assert candidate.decision(actor([1, -1])).candidate == 0
