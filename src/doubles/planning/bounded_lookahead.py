"""Risk-controlled one-ply reranking of policy-proposed joint actions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import torch
from poke_env.battle.double_battle import DoubleBattle
from poke_env.battle.move import Move
from poke_env.battle.move_category import MoveCategory
from poke_env.player.battle_order import DoubleBattleOrder, SingleBattleOrder

from src.doubles.battle.canonical_inference import canonical_indices_to_battle_order
from src.doubles.battle.joint_action_scorer import JointActionSelection
from src.doubles.planning.damage_eval import slot_order_damage


@dataclass(frozen=True)
class BoundedLookaheadConfig:
    """Experimental search controls. Disabled is the production default."""

    enabled: bool = False
    depth: int = 1
    top_k: int = 6
    escape_top_k: int = 64
    policy_weight: float = 1.0
    damage_weight: float = 0.75
    # Optional learned leaf/value contribution. Kept at zero until a
    # transition-aware estimator is supplied; immediate damage remains the
    # measured default proxy.
    value_weight: float = 0.0
    no_progress_penalty: float = 1.5
    require_damage_after_no_progress: bool = True
    activate_after_no_progress: int = 2
    max_policy_margin: float = 0.35
    low_foe_hp_threshold: float = 0.35

    def __post_init__(self) -> None:
        if self.depth != 1:
            raise ValueError(
                "Only measured one-ply lookahead is implemented; depth must be 1"
            )
        if self.top_k < 2:
            raise ValueError("top_k must be at least two")
        if self.escape_top_k < self.top_k:
            raise ValueError("escape_top_k must be at least top_k")
        if not isinstance(self.value_weight, (int, float)):
            raise ValueError("value_weight must be numeric")


@dataclass(frozen=True)
class LookaheadCandidate:
    action0: int
    action1: int
    policy_log_probability: float
    damage_fraction: float
    all_status_or_pass: bool
    combined_score: float


@dataclass(frozen=True)
class LookaheadDecision:
    baseline: tuple[int, int]
    selected: tuple[int, int]
    activated: bool
    reason: str
    candidates: tuple[LookaheadCandidate, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "baseline": list(self.baseline),
            "selected": list(self.selected),
            "activated": self.activated,
            "reason": self.reason,
            "candidates": [asdict(row) for row in self.candidates],
        }


@dataclass(frozen=True)
class TacticalEvaluation:
    """Representation-independent immediate progress for one legal joint action."""

    damage_fraction: float
    all_status_or_pass: bool
    value: float = 0.0


CandidateEvaluator = Callable[[JointActionSelection], TacticalEvaluation | None]


def _active_foe_hp_fraction(battle: DoubleBattle) -> float:
    fractions = [
        float(mon.current_hp_fraction)
        for mon in battle.opponent_active_pokemon
        if mon is not None and not mon.fainted
    ]
    return min(fractions, default=1.0)


def joint_order_is_all_status_or_pass(order: DoubleBattleOrder) -> bool:
    def _status_or_pass(single: SingleBattleOrder) -> bool:
        value = single.order
        if isinstance(value, Move):
            return value.category == MoveCategory.STATUS or value.base_power <= 0
        return "pass" in str(single).lower()

    return _status_or_pass(order.first_order) and _status_or_pass(order.second_order)


def _damage_potential(order: DoubleBattleOrder) -> float:
    potential = 0.0
    for single in (order.first_order, order.second_order):
        value = single.order
        if isinstance(value, Move) and value.category != MoveCategory.STATUS:
            potential += max(0.0, float(value.base_power))
    return potential


def find_legal_damage_escape(
    battle: DoubleBattle,
    mask0: torch.Tensor,
    slot1_mask_for_action0,
) -> tuple[int, int] | None:
    """Find the highest-base-power legal pair without expensive damage rolls."""
    best: tuple[int, int] | None = None
    best_potential = 0.0
    for raw_a0 in torch.nonzero(mask0, as_tuple=False).flatten():
        a0 = int(raw_a0.item())
        mask1 = torch.as_tensor(
            slot1_mask_for_action0(a0), dtype=torch.bool, device=mask0.device
        )
        for raw_a1 in torch.nonzero(mask1, as_tuple=False).flatten():
            a1 = int(raw_a1.item())
            order = canonical_indices_to_battle_order(battle, a0, a1)
            if not isinstance(order, DoubleBattleOrder):
                continue
            potential = _damage_potential(order)
            if potential > best_potential:
                best = (a0, a1)
                best_potential = potential
    return best


def _damage_fraction(battle: DoubleBattle, order: DoubleBattleOrder) -> float:
    total_max_hp = sum(
        max(1, int(mon.max_hp or 1))
        for mon in battle.opponent_active_pokemon
        if mon is not None and not mon.fainted
    )
    if total_max_hp <= 0:
        return 0.0
    damage = slot_order_damage(battle, order.first_order, 0) + slot_order_damage(
        battle, order.second_order, 1
    )
    return max(0.0, float(damage) / float(total_max_hp))


def rerank_scored_candidates(
    policy_candidates: list[JointActionSelection],
    *,
    config: BoundedLookaheadConfig,
    no_progress_streak: int = 0,
    force_switch: bool = False,
    active_foe_hp_fraction: float = 1.0,
    evaluate_candidate: CandidateEvaluator,
) -> LookaheadDecision:
    """Shared activation/scoring core for simulator and live-state adapters."""
    if not policy_candidates:
        return LookaheadDecision((0, 0), (0, 0), False, "no_candidates", ())
    baseline = policy_candidates[0].actions
    if not config.enabled:
        return LookaheadDecision(baseline, baseline, False, "disabled", ())
    if force_switch:
        return LookaheadDecision(baseline, baseline, False, "force_switch", ())

    margin = (
        policy_candidates[0].score - policy_candidates[1].score
        if len(policy_candidates) > 1
        else float("inf")
    )
    reasons: list[str] = []
    if margin <= config.max_policy_margin:
        reasons.append("uncertain_policy")
    if no_progress_streak >= config.activate_after_no_progress:
        reasons.append("no_progress")
    if active_foe_hp_fraction <= config.low_foe_hp_threshold:
        reasons.append("low_foe_hp")
    if not reasons:
        return LookaheadDecision(baseline, baseline, False, "not_triggered", ())

    top_score = policy_candidates[0].score
    evaluated: list[LookaheadCandidate] = []
    candidate_limit = (
        len(policy_candidates)
        if no_progress_streak >= config.activate_after_no_progress
        else config.top_k
    )
    for candidate in policy_candidates[:candidate_limit]:
        tactical = evaluate_candidate(candidate)
        if tactical is None:
            continue
        damage = tactical.damage_fraction
        all_status = tactical.all_status_or_pass
        score = config.policy_weight * (candidate.score - top_score)
        score += config.damage_weight * damage
        score += config.value_weight * float(tactical.value)
        if all_status and no_progress_streak >= config.activate_after_no_progress:
            score -= config.no_progress_penalty
        evaluated.append(
            LookaheadCandidate(
                candidate.action0,
                candidate.action1,
                candidate.score,
                damage,
                all_status,
                score,
            )
        )
    if not evaluated:
        return LookaheadDecision(baseline, baseline, False, "no_evaluable_candidates", ())
    evaluated.sort(key=lambda row: (-row.combined_score, row.action0, row.action1))
    selectable = evaluated
    if (
        config.require_damage_after_no_progress
        and no_progress_streak >= config.activate_after_no_progress
    ):
        damaging = [row for row in evaluated if row.damage_fraction > 0.0]
        if damaging:
            selectable = damaging
            reasons.append("required_damage_escape")
    selected = (selectable[0].action0, selectable[0].action1)
    return LookaheadDecision(
        baseline,
        selected,
        True,
        "+".join(reasons),
        tuple(evaluated),
    )


def rerank_with_bounded_lookahead(
    battle: DoubleBattle,
    policy_candidates: list[JointActionSelection],
    *,
    config: BoundedLookaheadConfig,
    no_progress_streak: int = 0,
) -> LookaheadDecision:
    """Rerank policy top-K using immediate tactical progress.

    This is deliberately a one-ply first experiment, not an MCTS claim. It
    measures whether limited tactical evaluation fixes uncertain/endgame policy
    choices before introducing opponent branching or learned leaf values.
    """
    def _evaluate(candidate: JointActionSelection) -> TacticalEvaluation | None:
        order = canonical_indices_to_battle_order(
            battle, candidate.action0, candidate.action1
        )
        if not isinstance(order, DoubleBattleOrder):
            return None
        return TacticalEvaluation(
            damage_fraction=_damage_fraction(battle, order),
            all_status_or_pass=joint_order_is_all_status_or_pass(order),
        )

    return rerank_scored_candidates(
        policy_candidates,
        config=config,
        no_progress_streak=no_progress_streak,
        force_switch=any(battle.force_switch),
        active_foe_hp_fraction=_active_foe_hp_fraction(battle),
        evaluate_candidate=_evaluate,
    )
