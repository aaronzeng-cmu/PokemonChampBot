from __future__ import annotations

import numpy as np
import pytest

from src.core.data.log_tracker import BattleLogState
from src.core.data.perspective import MonPerspective
from src.cv_bridge.live_shadow_lookahead import (
    LiveLookaheadCanary,
    LiveLookaheadCanaryLimits,
    LiveShadowLookahead,
    _ESTIMATOR_ID,
)
from src.cv_bridge.shadow_loop import ShadowLoop
from src.cv_bridge.state_tracker import LiveBattleTracker
from src.doubles.battle.joint_action_scorer import JointActionSelection
from src.doubles.battle.move_order import encode_move_action_index
from src.doubles.data.action_space_spec import ACTION_SIZE
from src.doubles.planning.bounded_lookahead import BoundedLookaheadConfig


class _RankedPolicy:
    def __init__(self, short, expanded=None) -> None:
        self.short = list(short)
        self.expanded = list(expanded if expanded is not None else short)
        self.requested: list[int] = []

    def rank_joint_actions(self, _obs, _masks, *, top_k):
        self.requested.append(top_k)
        rows = self.expanded if top_k > 6 else self.short
        return list(rows[:top_k])

    def __call__(self, _obs, _masks):
        return self.short[0].actions


def _state() -> BattleLogState:
    state = BattleLogState()
    state.mons = {
        "p1a": MonPerspective(
            slot="p1a",
            species="tauros",
            hp=100,
            max_hp=100,
            moves=["protect", "tackle"],
            active=True,
        ),
        "p1b": MonPerspective(
            slot="p1b",
            species="sinistcha",
            hp=100,
            max_hp=100,
            moves=["protect"],
            active=True,
        ),
        "p2a": MonPerspective(
            slot="p2a", species="pikachu", hp=100, max_hp=100, active=True
        ),
        "p2b": MonPerspective(
            slot="p2b", species="eevee", hp=100, max_hp=100, active=True
        ),
    }
    return state


def _actions() -> tuple[int, int, int]:
    protect_a = encode_move_action_index(["protect", "tackle"], "protect", 0)
    tackle_a = encode_move_action_index(["protect", "tackle"], "tackle", 1)
    protect_b = encode_move_action_index(["protect"], "protect", 0)
    return protect_a, tackle_a, protect_b


def _masks(*actions: int) -> dict[str, np.ndarray]:
    a = np.zeros(ACTION_SIZE, dtype=bool)
    b = np.zeros(ACTION_SIZE, dtype=bool)
    for action in actions[:-1]:
        a[action] = True
    b[actions[-1]] = True
    return {"slot_a": a, "slot_b": b}


def test_shadow_reranker_uses_shared_uncertainty_and_damage_scoring() -> None:
    protect_a, tackle_a, protect_b = _actions()
    baseline = (protect_a, protect_b)
    policy = _RankedPolicy(
        [
            JointActionSelection(*baseline, 0.0, 2),
            JointActionSelection(tackle_a, protect_b, -0.1, 2),
        ]
    )
    adapter = LiveShadowLookahead(
        BoundedLookaheadConfig(enabled=True, top_k=2, escape_top_k=4)
    )

    selected, trace = adapter.rerank(
        baseline,
        policy,
        np.zeros((39, 25), dtype=np.float32),
        _masks(protect_a, tackle_a, protect_b),
        _state(),
        player_side="p1",
        force_switch=False,
    )

    assert selected == (tackle_a, protect_b)
    assert trace["activated"] is True
    assert trace["reason"] == "uncertain_policy"
    assert trace["estimator"] == _ESTIMATOR_ID
    assert adapter.no_progress_streak == 0


def test_shadow_reranker_marginalizes_species_belief() -> None:
    protect_a, tackle_a, protect_b = _actions()
    baseline = (protect_a, protect_b)
    policy = _RankedPolicy(
        [
            JointActionSelection(*baseline, 0.0, 2),
            JointActionSelection(tackle_a, protect_b, -0.1, 2),
        ]
    )

    selected, trace = LiveShadowLookahead(
        BoundedLookaheadConfig(enabled=True, top_k=2, escape_top_k=4)
    ).rerank(
        baseline,
        policy,
        np.zeros((39, 25), dtype=np.float32),
        _masks(protect_a, tackle_a, protect_b),
        _state(),
        player_side="p1",
        force_switch=False,
        perception_belief={
            "slots": {
                "p2a": {
                    "candidates": [
                        {"species_id": "pikachu", "probability": 0.75},
                        {"species_id": "gastly", "probability": 0.25},
                    ]
                }
            }
        },
    )

    assert selected == (tackle_a, protect_b)
    assert len(trace["determinizations"]) == 2
    assert sum(row["weight"] for row in trace["determinizations"]) == pytest.approx(1.0)
    candidate = next(
        row
        for row in trace["candidates"]
        if (row["action0"], row["action1"]) == (tackle_a, protect_b)
    )
    assert candidate["damage_fraction"] == pytest.approx(0.15)


def test_shadow_reranker_guarantees_damage_escape_after_stall() -> None:
    protect_a, tackle_a, protect_b = _actions()
    baseline = (protect_a, protect_b)
    policy = _RankedPolicy([JointActionSelection(*baseline, 0.0, 2)])
    adapter = LiveShadowLookahead(
        BoundedLookaheadConfig(enabled=True, top_k=2, escape_top_k=64)
    )
    adapter.no_progress_streak = 2

    selected, trace = adapter.rerank(
        baseline,
        policy,
        np.zeros((39, 25), dtype=np.float32),
        _masks(protect_a, tackle_a, protect_b),
        _state(),
        player_side="p1",
        force_switch=False,
    )

    assert policy.requested == [64]
    assert selected == (tackle_a, protect_b)
    assert "required_damage_escape" in trace["reason"]
    assert adapter.no_progress_streak == 0


def test_shadow_reranker_caps_same_target_overkill() -> None:
    state = _state()
    state.mons["p1a"].moves = ["tackle"]
    state.mons["p1b"].moves = ["tackle"]
    state.mons["p2a"].hp = 50
    tackle_a = encode_move_action_index(["tackle"], "tackle", 1)
    tackle_b_left = encode_move_action_index(["tackle"], "tackle", 1)
    tackle_b_right = encode_move_action_index(["tackle"], "tackle", 2)
    baseline = (tackle_a, tackle_b_left)
    split_targets = (tackle_a, tackle_b_right)
    policy = _RankedPolicy(
        [
            JointActionSelection(*baseline, 0.0, 2),
            JointActionSelection(*split_targets, -0.05, 2),
        ]
    )
    adapter = LiveShadowLookahead(
        BoundedLookaheadConfig(enabled=True, top_k=2, escape_top_k=4)
    )
    masks = _masks(tackle_a, tackle_b_left)
    masks["slot_b"][tackle_b_right] = True

    selected, trace = adapter.rerank(
        baseline,
        policy,
        np.zeros((39, 25), dtype=np.float32),
        masks,
        state,
        player_side="p1",
        force_switch=False,
    )

    assert selected == split_targets
    assert trace["candidates"][0]["damage_fraction"] == 0.4
    assert trace["candidates"][1]["damage_fraction"] == 0.25


def test_live_reranker_does_not_score_ghost_damage_into_snorlax() -> None:
    """Regression for the first executed canary override (Shadow Sneak immunity)."""
    state = BattleLogState()
    sinistcha_moves = ["matchagotcha", "protect"]
    ceruledge_moves = ["bulkup", "shadowsneak"]
    state.mons = {
        "p1a": MonPerspective(
            slot="p1a",
            species="sinistcha",
            hp=178,
            max_hp=178,
            moves=sinistcha_moves,
            active=True,
        ),
        "p1b": MonPerspective(
            slot="p1b",
            species="ceruledge",
            hp=181,
            max_hp=181,
            moves=ceruledge_moves,
            active=True,
        ),
        "p2a": MonPerspective(
            slot="p2a", species="annihilape", hp=100, max_hp=100, active=True
        ),
        "p2b": MonPerspective(
            slot="p2b", species="snorlax", hp=100, max_hp=100, active=True
        ),
    }
    matcha = encode_move_action_index(sinistcha_moves, "matchagotcha", 0)
    protect = encode_move_action_index(sinistcha_moves, "protect", 0)
    bulk_up = encode_move_action_index(ceruledge_moves, "bulkup", 0)
    sneak_snorlax = encode_move_action_index(
        ceruledge_moves, "shadowsneak", 2
    )
    baseline = (protect, bulk_up)
    safe_damage = (matcha, bulk_up)
    immune_target = (matcha, sneak_snorlax)
    policy = _RankedPolicy(
        [
            JointActionSelection(*baseline, -2.1328, 3),
            JointActionSelection(*safe_damage, -2.1414, 3),
            JointActionSelection(*immune_target, -2.1597, 3),
        ]
    )
    mask_a = np.zeros(ACTION_SIZE, dtype=bool)
    mask_b = np.zeros(ACTION_SIZE, dtype=bool)
    mask_a[[matcha, protect]] = True
    mask_b[[bulk_up, sneak_snorlax]] = True

    selected, trace = LiveShadowLookahead(
        BoundedLookaheadConfig(enabled=True, top_k=3, escape_top_k=4)
    ).rerank(
        baseline,
        policy,
        np.zeros((39, 25), dtype=np.float32),
        {"slot_a": mask_a, "slot_b": mask_b},
        state,
        player_side="p1",
        force_switch=False,
    )

    assert selected == safe_damage
    candidates = {
        (row["action0"], row["action1"]): row for row in trace["candidates"]
    }
    assert candidates[immune_target]["damage_fraction"] == 0.6
    assert candidates[safe_damage]["damage_fraction"] == 0.6
    assert trace["estimator"] == _ESTIMATOR_ID


def test_live_canary_falls_back_when_baseline_target_type_is_unknown() -> None:
    protect_a, tackle_a, protect_b = _actions()
    state = _state()
    state.mons["p2a"].species = "unknownchampionform"
    baseline = (tackle_a, protect_b)
    policy = _RankedPolicy(
        [
            JointActionSelection(*baseline, 0.0, 2),
            JointActionSelection(protect_a, protect_b, -0.1, 2),
        ]
    )
    canary = LiveLookaheadCanary(
        LiveShadowLookahead(
            BoundedLookaheadConfig(enabled=True, top_k=2, escape_top_k=4)
        )
    )

    selected, trace = canary.rerank(
        baseline,
        policy,
        np.zeros((39, 25), dtype=np.float32),
        _masks(protect_a, tackle_a, protect_b),
        state,
        player_side="p1",
        force_switch=False,
    )

    assert selected == baseline
    assert trace["reason"] == "canary_fallback:baseline_not_evaluable"
    assert canary.fallback_reason == "baseline_not_evaluable"


def test_shadow_reranker_bypasses_and_resets_on_force_switch() -> None:
    protect_a, _tackle_a, protect_b = _actions()
    baseline = (protect_a, protect_b)
    policy = _RankedPolicy([JointActionSelection(*baseline, 0.0, 1)])
    adapter = LiveShadowLookahead()
    adapter.no_progress_streak = 2

    selected, trace = adapter.rerank(
        baseline,
        policy,
        np.zeros((39, 25), dtype=np.float32),
        _masks(protect_a, protect_b),
        _state(),
        player_side="p1",
        force_switch=True,
    )

    assert selected == baseline
    assert trace["reason"] == "force_switch"
    assert adapter.no_progress_streak == 0


def test_shadow_loop_logs_comparison_without_taps_or_committed_move() -> None:
    protect_a, tackle_a, protect_b = _actions()
    baseline = (protect_a, protect_b)
    policy = _RankedPolicy(
        [
            JointActionSelection(*baseline, 0.0, 2),
            JointActionSelection(tackle_a, protect_b, -0.1, 2),
        ]
    )
    tracker = LiveBattleTracker(battle_format="doubles", player_side="p1")
    tracker.state = _state()
    bridge = type("Bridge", (), {"tap": lambda *_args: None})()
    perception = type(
        "Perception", (), {"reset_log_frame_buffer": lambda _self: None}
    )()
    loop = ShadowLoop(
        bridge=bridge,
        perception=perception,
        tracker=tracker,
        policy=policy,
        shadow_lookahead=LiveShadowLookahead(
            BoundedLookaheadConfig(enabled=True, top_k=2, escape_top_k=4)
        ),
        execute_taps=False,
        save_screenshots=False,
    )

    decision = loop._on_decision(
        np.zeros((39, 25), dtype=np.float32),
        _masks(protect_a, tackle_a, protect_b),
    )

    assert decision["executed"] is False
    assert decision["shadow_lookahead"]["baseline"] == list(baseline)
    assert decision["shadow_lookahead"]["selected"] == [tackle_a, protect_b]
    assert decision["shadow_lookahead"]["changed"] is True
    assert "protect" in decision["shadow_lookahead"]["baseline_readable"]
    assert "tackle" in decision["shadow_lookahead"]["selected_readable"]
    assert tracker.state.mons["p1a"].last_move_id == 0


def test_live_canary_executes_one_override_then_latches_baseline() -> None:
    protect_a, tackle_a, protect_b = _actions()
    baseline = (protect_a, protect_b)
    policy = _RankedPolicy(
        [
            JointActionSelection(*baseline, 0.0, 2),
            JointActionSelection(tackle_a, protect_b, -0.1, 2),
        ]
    )
    canary = LiveLookaheadCanary(
        LiveShadowLookahead(
            BoundedLookaheadConfig(enabled=True, top_k=2, escape_top_k=4)
        ),
        LiveLookaheadCanaryLimits(max_overrides=1, max_decisions=10),
    )
    args = (
        baseline,
        policy,
        np.zeros((39, 25), dtype=np.float32),
        _masks(protect_a, tackle_a, protect_b),
        _state(),
    )

    first, first_trace = canary.rerank(
        *args, player_side="p1", force_switch=False
    )
    second, second_trace = canary.rerank(
        *args, player_side="p1", force_switch=False
    )

    assert first == (tackle_a, protect_b)
    assert first_trace["changed"] is True
    assert first_trace["canary"]["overrides"] == 1
    assert first_trace["canary"]["fallback_reason"] == "override_budget_exhausted"
    assert second == baseline
    assert second_trace["reason"] == "canary_fallback:override_budget_exhausted"


def test_validation_resets_per_battle_override_budget() -> None:
    protect_a, tackle_a, protect_b = _actions()
    baseline = (protect_a, protect_b)
    policy = _RankedPolicy(
        [
            JointActionSelection(*baseline, 0.0, 2),
            JointActionSelection(tackle_a, protect_b, -0.1, 2),
        ]
    )
    canary = LiveLookaheadCanary(
        LiveShadowLookahead(
            BoundedLookaheadConfig(enabled=True, top_k=2, escape_top_k=4)
        ),
        LiveLookaheadCanaryLimits(max_overrides=1, max_decisions=10),
        session_battles=3,
    )
    args = (
        baseline,
        policy,
        np.zeros((39, 25), dtype=np.float32),
        _masks(protect_a, tackle_a, protect_b),
        _state(),
    )

    first, first_trace = canary.rerank(
        *args, player_side="p1", force_switch=False
    )
    canary.begin_next_battle()
    second, second_trace = canary.rerank(
        *args, player_side="p1", force_switch=False
    )

    assert first == second == (tackle_a, protect_b)
    assert first_trace["canary"]["fallback_reason"] == "override_budget_exhausted"
    assert second_trace["canary"]["decisions"] == 1
    assert second_trace["canary"]["overrides"] == 1
    assert second_trace["canary"]["mode"] == "live_lookahead_validation_v1"


def test_validation_preserves_hard_fault_across_battles() -> None:
    canary = LiveLookaheadCanary(session_battles=3)

    canary.disable("control_recovery:move")
    canary.begin_next_battle()

    assert canary.enabled is False
    assert canary.fallback_reason == "control_recovery:move"
    assert canary.decision_count == 0
    assert canary.override_count == 0


def test_live_canary_rejects_unsupported_session_length() -> None:
    with pytest.raises(ValueError, match="exactly 1 or 3"):
        LiveLookaheadCanary(session_battles=2)


def test_live_canary_latency_guard_uses_baseline_and_disables() -> None:
    protect_a, tackle_a, protect_b = _actions()
    baseline = (protect_a, protect_b)

    class SlowAdapter:
        def reset(self):
            return None

        def rerank(self, *_args, **_kwargs):
            return (tackle_a, protect_b), {
                "baseline": list(baseline),
                "selected": [tackle_a, protect_b],
                "activated": True,
                "reason": "uncertain_policy",
                    "estimator": _ESTIMATOR_ID,
                "elapsed_ms": 151.0,
                "candidates": [],
            }

    canary = LiveLookaheadCanary(  # type: ignore[arg-type]
        SlowAdapter(),
        LiveLookaheadCanaryLimits(max_elapsed_ms=150.0),
    )
    selected, trace = canary.rerank(
        baseline,
        _RankedPolicy([JointActionSelection(*baseline, 0.0, 2)]),
        np.zeros((39, 25), dtype=np.float32),
        _masks(protect_a, tackle_a, protect_b),
        _state(),
        player_side="p1",
        force_switch=False,
    )

    assert selected == baseline
    assert trace["reason"] == "canary_fallback:latency_limit"
    assert canary.fallback_reason == "latency_limit"
