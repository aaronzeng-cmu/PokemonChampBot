from __future__ import annotations

from types import SimpleNamespace

import torch

from src.doubles.battle.joint_action_scorer import JointActionSelection
from src.doubles.planning import bounded_lookahead as module


def test_stall_escape_requires_a_legal_damaging_candidate(monkeypatch) -> None:
    class FakeOrder:
        def __init__(self, key: tuple[int, int]) -> None:
            self.key = key

    monkeypatch.setattr(module, "DoubleBattleOrder", FakeOrder)
    monkeypatch.setattr(
        module,
        "canonical_indices_to_battle_order",
        lambda _battle, a0, a1: FakeOrder((a0, a1)),
    )
    monkeypatch.setattr(
        module,
        "_damage_fraction",
        lambda _battle, order: 0.5 if order.key == (9, 9) else 0.0,
    )
    monkeypatch.setattr(
        module,
        "joint_order_is_all_status_or_pass",
        lambda order: order.key != (9, 9),
    )
    battle = SimpleNamespace(
        force_switch=[False, False],
        opponent_active_pokemon=[
            SimpleNamespace(current_hp_fraction=0.8, fainted=False)
        ],
    )
    candidates = [
        JointActionSelection(index, index, -0.1 * index, 8)
        for index in range(1, 8)
    ] + [JointActionSelection(9, 9, -8.0, 8)]

    decision = module.rerank_with_bounded_lookahead(
        battle,
        candidates,
        config=module.BoundedLookaheadConfig(
            enabled=True, top_k=2, escape_top_k=10
        ),
        no_progress_streak=2,
    )

    assert decision.selected == (9, 9)
    assert "required_damage_escape" in decision.reason
    assert any(row.damage_fraction > 0 for row in decision.candidates)


def test_damage_escape_scans_legal_pairs_without_damage_rolls(monkeypatch) -> None:
    class FakeOrder:
        def __init__(self, key: tuple[int, int]) -> None:
            self.key = key

    monkeypatch.setattr(module, "DoubleBattleOrder", FakeOrder)
    monkeypatch.setattr(
        module,
        "canonical_indices_to_battle_order",
        lambda _battle, a0, a1: FakeOrder((a0, a1)),
    )
    monkeypatch.setattr(
        module,
        "_damage_potential",
        lambda order: 100.0 if order.key == (2, 3) else 0.0,
    )

    selected = module.find_legal_damage_escape(
        SimpleNamespace(),
        torch.tensor([False, True, True, False]),
        lambda _a0: torch.tensor([False, True, False, True]),
    )

    assert selected == (2, 3)


def test_optional_value_weight_can_select_lower_policy_candidate() -> None:
    candidates = [
        JointActionSelection(1, 1, 0.0, 8),
        JointActionSelection(2, 2, -0.1, 8),
    ]
    decision = module.rerank_scored_candidates(
        candidates,
        config=module.BoundedLookaheadConfig(
            enabled=True, top_k=2, escape_top_k=2, value_weight=1.0,
            damage_weight=0.0, max_policy_margin=1.0,
        ),
        active_foe_hp_fraction=1.0,
        evaluate_candidate=lambda row: module.TacticalEvaluation(
            damage_fraction=0.0, all_status_or_pass=False,
            value=1.0 if row.actions == (2, 2) else 0.0,
        ),
    )
    assert decision.selected == (2, 2)
