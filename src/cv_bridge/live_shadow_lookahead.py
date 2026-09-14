"""Shadow-only bounded lookahead over the CV tracker's first-person state."""

from __future__ import annotations

import copy
import itertools
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Protocol

import numpy as np
from poke_env.battle.move import Move
from poke_env.battle.pokemon_type import PokemonType
from poke_env.battle.target import Target
from poke_env.data import GenData, to_id_str

from config.regulation import REGULATION
from config.settings import BATTLE_FORMAT, DEX_CACHE_PATH
from src.core.data.log_tracker import BattleLogState
from src.core.data.move_utils import canonical_move_list
from src.core.planning.dex_cache import load_dex_cache
from src.doubles.battle.joint_action_scorer import JointActionSelection
from src.doubles.battle.move_order import (
    apply_joint_slot1_mask_numpy,
    decode_move_action_index,
)
from src.doubles.planning.bounded_lookahead import (
    BoundedLookaheadConfig,
    TacticalEvaluation,
    rerank_scored_candidates,
)

_SPREAD_FOE_TARGETS = frozenset(
    {
        Target.ALL_ADJACENT_FOES,
        Target.ALL,
        Target.FOE_SIDE,
        Target.ALL_ADJACENT,
    }
)
_NON_FOE_TARGETS = frozenset(
    {Target.SELF, Target.ADJACENT_ALLY, Target.ADJACENT_ALLY_OR_SELF}
)
_ESTIMATOR_ID = REGULATION.lookahead_estimator_id
_GEN9 = GenData.from_gen(9)
_REG_DEX = load_dex_cache(DEX_CACHE_PATH)


@lru_cache(maxsize=512)
def _species_types(species: str) -> tuple[PokemonType, ...]:
    """Resolve standard type identity for a live species/form."""
    entry = _GEN9.pokedex.get(to_id_str(species)) or {}
    resolved: list[PokemonType] = []
    for raw_type in entry.get("types") or []:
        try:
            resolved.append(PokemonType.from_name(str(raw_type)))
        except (KeyError, ValueError):
            return ()
    return tuple(resolved[:2])


def _move_profile(move: Move) -> tuple[float, bool, PokemonType | None]:
    """Use the authoritative Regulation M-C cache, with poke-env fallback."""
    entry = (_REG_DEX.get("moves") or {}).get(to_id_str(move.id)) or {}
    base_power = float(entry.get("basePower", move.base_power) or 0.0)
    category = str(entry.get("category") or move.category.name).lower()
    type_name = str(entry.get("type") or getattr(move.type, "name", ""))
    try:
        move_type = PokemonType.from_name(type_name)
    except (KeyError, ValueError):
        move_type = None
    return base_power, category == "status" or base_power <= 0.0, move_type


def _type_multiplier(move_type: PokemonType | None, species: str) -> float | None:
    """Return matchup multiplier, or None when the proxy cannot resolve it safely."""
    defender_types = _species_types(species)
    if move_type is None or not defender_types:
        return None
    return float(
        move_type.damage_multiplier(
            defender_types[0],
            defender_types[1] if len(defender_types) > 1 else None,
            type_chart=_GEN9.type_chart,
        )
    )


@dataclass(frozen=True)
class LiveLookaheadCanaryLimits:
    """Hard execution bounds for the first Champions search-tap experiment."""

    max_overrides: int = 2
    max_decisions: int = 20
    max_elapsed_ms: float = 150.0

    def __post_init__(self) -> None:
        if self.max_overrides < 1:
            raise ValueError("max_overrides must be positive")
        if self.max_decisions < 1:
            raise ValueError("max_decisions must be positive")
        if self.max_elapsed_ms <= 0:
            raise ValueError("max_elapsed_ms must be positive")


class RankedDoublesPolicy(Protocol):
    def rank_joint_actions(
        self,
        obs: np.ndarray,
        masks: dict[str, np.ndarray] | None,
        *,
        top_k: int,
    ) -> list[JointActionSelection]: ...


def _living_actives(state: BattleLogState, side: str) -> list:
    return [
        mon
        for suffix in ("a", "b")
        if (mon := state.mons.get(f"{side}{suffix}")) is not None
        and mon.active
        and not mon.fainted
        and mon.hp > 0
    ]


class _LiveTacticalEvaluator:
    """Cheap deterministic proxy; never claims to be a full damage simulator."""

    def __init__(self, state: BattleLogState, player_side: str) -> None:
        self.state = state
        self.player_side = player_side
        self.opponent_side = "p2" if player_side == "p1" else "p1"
        self.foes = _living_actives(state, self.opponent_side)
        self.total_foe_hp = sum(max(1, int(mon.max_hp or 100)) for mon in self.foes)
        self._single_cache: dict[
            tuple[int, int], tuple[dict[str, float], bool] | None
        ] = {}

    @property
    def active_foe_hp_fraction(self) -> float:
        fractions = [mon.hp_fraction for mon in self.foes if mon.max_hp > 0]
        return min(fractions, default=1.0)

    def _single(self, slot: int, action: int) -> tuple[dict[str, float], bool] | None:
        key = (slot, action)
        if key in self._single_cache:
            return self._single_cache[key]
        if action == 0:
            result: tuple[dict[str, float], bool] | None = ({}, True)
        elif 1 <= action <= 6:
            # Switching makes board-position progress, matching the simulator's
            # all-status/pass classifier even though it deals no immediate damage.
            result = ({}, False)
        elif action < 7:
            result = None
        else:
            mon = self.state.mons.get(f"{self.player_side}{'a' if slot == 0 else 'b'}")
            if mon is None or not mon.active or mon.fainted:
                result = None
            else:
                move_slot, target_offset, _mega, _tera = decode_move_action_index(action)
                moves = canonical_move_list(list(mon.moves or []))
                if not 1 <= move_slot <= len(moves):
                    result = None
                else:
                    try:
                        move = Move(to_id_str(moves[move_slot - 1]), gen=9)
                    except Exception:
                        result = None
                    else:
                        base_power, status, move_type = _move_profile(move)
                        if status:
                            result = ({}, True)
                        else:
                            damage: dict[str, float] = {}
                            if target_offset in {-2, -1}:
                                target_slots: list[str] = []
                            elif target_offset in {1, 2}:
                                target_slots = [
                                    f"{self.opponent_side}{'a' if target_offset == 1 else 'b'}"
                                ]
                            else:
                                target_slots = (
                                    []
                                    if move.deduced_target in _NON_FOE_TARGETS
                                    else [mon.slot for mon in self.foes[:1]]
                                )
                            spread = (
                                target_offset == 0
                                and move.deduced_target in _SPREAD_FOE_TARGETS
                            )
                            random_target = (
                                target_offset == 0
                                and move.deduced_target == Target.RANDOM_NORMAL
                            )
                            if spread:
                                target_slots = [mon.slot for mon in self.foes]
                            foes_by_slot = {mon.slot: mon for mon in self.foes}
                            scale = (
                                1.0 / len(self.foes)
                                if random_target and self.foes
                                else 0.75 if spread else 1.0
                            )
                            unresolved = False
                            for target in target_slots:
                                defender = foes_by_slot.get(target)
                                if defender is None:
                                    continue
                                multiplier = _type_multiplier(
                                    move_type, defender.species
                                )
                                if multiplier is None:
                                    unresolved = True
                                    break
                                damage[target] = base_power * scale * multiplier
                            result = None if unresolved else (damage, False)
        self._single_cache[key] = result
        return result

    def evaluate(self, candidate: JointActionSelection) -> TacticalEvaluation | None:
        first = self._single(0, candidate.action0)
        second = self._single(1, candidate.action1)
        if first is None or second is None:
            return None
        damage_by_target: dict[str, float] = {}
        for contribution in (first[0], second[0]):
            for target, raw_damage in contribution.items():
                damage_by_target[target] = damage_by_target.get(target, 0.0) + raw_damage
        visible_hp = {mon.slot: max(0, int(mon.hp)) for mon in self.foes}
        capped_damage = sum(
            min(raw_damage, float(visible_hp.get(target, 0)))
            for target, raw_damage in damage_by_target.items()
        )
        fraction = capped_damage / float(self.total_foe_hp) if self.total_foe_hp else 0.0
        return TacticalEvaluation(
            damage_fraction=max(0.0, fraction),
            all_status_or_pass=first[1] and second[1],
        )


def _belief_determinizations(
    state: BattleLogState,
    player_side: str,
    perception_belief: dict[str, Any] | None,
    *,
    max_determinizations: int = 4,
) -> list[tuple[float, BattleLogState, dict[str, str]]]:
    """Materialize a small weighted set of plausible visible opponent boards."""

    opponent_side = "p2" if player_side == "p1" else "p1"
    slot_beliefs = (
        perception_belief.get("slots", {})
        if isinstance(perception_belief, dict)
        else {}
    )
    choices: list[tuple[str, list[tuple[str, float]]]] = []
    for suffix in ("a", "b"):
        slot = f"{opponent_side}{suffix}"
        mon = state.mons.get(slot)
        if mon is None or not mon.active or mon.fainted or mon.hp <= 0:
            continue
        belief = slot_beliefs.get(slot) if isinstance(slot_beliefs, dict) else None
        raw_candidates = belief.get("candidates", []) if isinstance(belief, dict) else []
        candidates: list[tuple[str, float]] = []
        for row in raw_candidates:
            if not isinstance(row, dict):
                continue
            species = to_id_str(str(row.get("species_id") or ""))
            try:
                probability = float(row.get("probability") or 0.0)
            except (TypeError, ValueError):
                continue
            if species and probability > 0.0 and _species_types(species):
                candidates.append((species, probability))
        if not candidates:
            candidates = [(to_id_str(mon.species), 1.0)]
        choices.append((slot, candidates[:3]))

    if not choices:
        return [(1.0, state, {})]

    rows: list[tuple[float, tuple[tuple[str, float], ...]]] = []
    for combination in itertools.product(*(options for _slot, options in choices)):
        weight = float(np.prod([probability for _species, probability in combination]))
        rows.append((weight, combination))
    rows.sort(key=lambda row: row[0], reverse=True)
    rows = rows[:max_determinizations]
    total = sum(weight for weight, _combination in rows)
    if total <= 0.0:
        return [(1.0, state, {})]

    result: list[tuple[float, BattleLogState, dict[str, str]]] = []
    for weight, combination in rows:
        resolved = copy.deepcopy(state)
        assignment: dict[str, str] = {}
        for (slot, _options), (species, _probability) in zip(choices, combination):
            resolved.mons[slot].species = species
            assignment[slot] = species
        result.append((weight / total, resolved, assignment))
    return result


class _BeliefMarginalizedEvaluator:
    """Expected tactical proxy over bounded perception determinizations."""

    def __init__(
        self,
        state: BattleLogState,
        player_side: str,
        perception_belief: dict[str, Any] | None,
    ) -> None:
        self.determinizations = _belief_determinizations(
            state, player_side, perception_belief
        )
        self.evaluators = [
            (weight, _LiveTacticalEvaluator(resolved, player_side), assignment)
            for weight, resolved, assignment in self.determinizations
        ]

    @property
    def active_foe_hp_fraction(self) -> float:
        return sum(
            weight * evaluator.active_foe_hp_fraction
            for weight, evaluator, _assignment in self.evaluators
        )

    def evaluate(self, candidate: JointActionSelection) -> TacticalEvaluation | None:
        weighted_damage = 0.0
        all_status_or_pass = True
        for weight, evaluator, _assignment in self.evaluators:
            tactical = evaluator.evaluate(candidate)
            if tactical is None:
                return None
            weighted_damage += weight * tactical.damage_fraction
            all_status_or_pass = all_status_or_pass and tactical.all_status_or_pass
        return TacticalEvaluation(
            damage_fraction=max(0.0, weighted_damage),
            all_status_or_pass=all_status_or_pass,
        )

    def trace(self) -> list[dict[str, Any]]:
        return [
            {"weight": weight, "species": assignment}
            for weight, _evaluator, assignment in self.evaluators
        ]


class LiveShadowLookahead:
    """V4 one-ply search adapter that emits suggestions but cannot execute taps."""

    def __init__(self, config: BoundedLookaheadConfig | None = None) -> None:
        self.config = config or BoundedLookaheadConfig(enabled=True)
        if not self.config.enabled:
            raise ValueError("LiveShadowLookahead requires enabled=True")
        self.no_progress_streak = 0

    def reset(self) -> None:
        self.no_progress_streak = 0

    def _damage_escape(
        self,
        evaluator: _BeliefMarginalizedEvaluator,
        masks: dict[str, np.ndarray],
        *,
        force_switch: bool,
    ) -> tuple[int, int] | None:
        mask0 = np.asarray(masks["slot_a"], dtype=bool)
        mask1 = np.asarray(masks["slot_b"], dtype=bool)
        best: tuple[int, int] | None = None
        best_damage = 0.0
        for raw_a0 in np.flatnonzero(mask0):
            a0 = int(raw_a0)
            legal1 = apply_joint_slot1_mask_numpy(
                mask1,
                a0_canonical=a0,
                force_switch=force_switch,
            )
            for raw_a1 in np.flatnonzero(legal1):
                candidate = JointActionSelection(a0, int(raw_a1), 0.0, 0)
                tactical = evaluator.evaluate(candidate)
                if tactical is not None and tactical.damage_fraction > best_damage:
                    best = candidate.actions
                    best_damage = tactical.damage_fraction
        return best

    def rerank(
        self,
        baseline: tuple[int, int],
        policy: RankedDoublesPolicy,
        obs: np.ndarray,
        masks: dict[str, np.ndarray] | None,
        state: BattleLogState,
        *,
        player_side: str,
        force_switch: bool,
        perception_belief: dict[str, Any] | None = None,
    ) -> tuple[tuple[int, int], dict[str, Any]]:
        started = time.perf_counter()
        streak_before = self.no_progress_streak
        if masks is None:
            return baseline, {
                "baseline": list(baseline),
                "selected": list(baseline),
                "activated": False,
                "reason": "missing_masks",
                "candidates": [],
                "estimator": _ESTIMATOR_ID,
                "no_progress_streak_before": streak_before,
                "no_progress_streak_after": streak_before,
                "elapsed_ms": (time.perf_counter() - started) * 1000.0,
            }

        evaluator = _BeliefMarginalizedEvaluator(
            state, player_side, perception_belief
        )
        ranking_k = (
            self.config.escape_top_k
            if streak_before >= self.config.activate_after_no_progress
            else self.config.top_k
        )
        candidates = policy.rank_joint_actions(obs, masks, top_k=ranking_k)
        if candidates and candidates[0].actions != baseline:
            return baseline, {
                "baseline": list(baseline),
                "selected": list(baseline),
                "activated": False,
                "reason": "baseline_ranking_mismatch",
                "ranked_baseline": list(candidates[0].actions),
                "candidates": [],
                "estimator": _ESTIMATOR_ID,
                "no_progress_streak_before": streak_before,
                "no_progress_streak_after": streak_before,
                "elapsed_ms": (time.perf_counter() - started) * 1000.0,
                "determinizations": evaluator.trace(),
            }

        if candidates and evaluator.evaluate(candidates[0]) is None:
            return baseline, {
                "baseline": list(baseline),
                "selected": list(baseline),
                "activated": False,
                "reason": "baseline_not_evaluable",
                "candidates": [],
                "estimator": _ESTIMATOR_ID,
                "no_progress_streak_before": streak_before,
                "no_progress_streak_after": streak_before,
                "elapsed_ms": (time.perf_counter() - started) * 1000.0,
                "determinizations": evaluator.trace(),
            }

        if streak_before >= self.config.activate_after_no_progress:
            escape = self._damage_escape(
                evaluator, masks, force_switch=force_switch
            )
            if escape is not None and all(row.actions != escape for row in candidates):
                floor = candidates[-1].score if candidates else -100.0
                pair_count = candidates[0].legal_pair_count if candidates else 0
                candidates.append(
                    JointActionSelection(
                        escape[0], escape[1], floor - 20.0, pair_count
                    )
                )

        decision = rerank_scored_candidates(
            candidates,
            config=self.config,
            no_progress_streak=streak_before,
            force_switch=force_switch,
            active_foe_hp_fraction=evaluator.active_foe_hp_fraction,
            evaluate_candidate=evaluator.evaluate,
        )
        selected = decision.selected if candidates else baseline
        tactical = evaluator.evaluate(
            JointActionSelection(selected[0], selected[1], 0.0, 0)
        )
        if force_switch or tactical is None or not tactical.all_status_or_pass:
            self.no_progress_streak = 0
        else:
            self.no_progress_streak += 1

        trace = decision.as_dict()
        trace.update(
            {
                "baseline": list(baseline),
                "selected": list(selected),
                "estimator": _ESTIMATOR_ID,
                "no_progress_streak_before": streak_before,
                "no_progress_streak_after": self.no_progress_streak,
                "elapsed_ms": (time.perf_counter() - started) * 1000.0,
                "perception_belief": perception_belief,
                "determinizations": evaluator.trace(),
            }
        )
        return selected, trace


class LiveLookaheadCanary:
    """One-battle execution guard around the measured V4 live adapter.

    This controller never sends taps itself. It authorizes at most a small number
    of legal search overrides and returns the PPO baseline immediately after any
    latency, contract, ranking, or control failure. ``ShadowLoop`` separately
    requires live execution, structured deploy logging, doubles, and exactly one
    battle before accepting this controller.
    """

    _FATAL_TRACE_REASONS = frozenset(
        {
            "missing_masks",
            "baseline_ranking_mismatch",
            "baseline_not_evaluable",
            "no_candidates",
            "no_evaluable_candidates",
        }
    )
    _PER_BATTLE_BUDGET_REASONS = frozenset(
        {"override_budget_exhausted", "decision_budget_exhausted"}
    )

    def __init__(
        self,
        adapter: LiveShadowLookahead | None = None,
        limits: LiveLookaheadCanaryLimits | None = None,
        *,
        session_battles: int = 1,
    ) -> None:
        if (
            _REG_DEX.get("format") != BATTLE_FORMAT
            or not (_REG_DEX.get("moves") or {})
        ):
            raise ValueError(
                "LiveLookaheadCanary requires the authoritative Regulation M-C "
                f"dex cache at {DEX_CACHE_PATH}"
            )
        if session_battles not in {1, 3}:
            raise ValueError("live lookahead supports exactly 1 or 3 session battles")
        self.adapter = adapter or LiveShadowLookahead()
        self.limits = limits or LiveLookaheadCanaryLimits()
        self.session_battles = int(session_battles)
        self.reset()

    def reset(self) -> None:
        self.adapter.reset()
        self.decision_count = 0
        self.override_count = 0
        self.fallback_reason: str | None = None

    def begin_next_battle(self) -> None:
        """Reset per-battle budgets while preserving a session-level hard fault."""
        prior_reason = self.fallback_reason
        self.adapter.reset()
        self.decision_count = 0
        self.override_count = 0
        if (
            self.session_battles == 1
            or prior_reason in self._PER_BATTLE_BUDGET_REASONS
        ):
            self.fallback_reason = None

    @property
    def enabled(self) -> bool:
        return self.fallback_reason is None

    def disable(self, reason: str) -> bool:
        """Latch baseline-only behavior; return True only on the first disable."""
        if self.fallback_reason is not None:
            return False
        self.fallback_reason = str(reason or "unspecified")
        return True

    def summary(self) -> dict[str, Any]:
        return {
            "mode": (
                "live_lookahead_canary_v2"
                if self.session_battles == 1
                else "live_lookahead_validation_v1"
            ),
            "estimator": _ESTIMATOR_ID,
            "dex_format": str(_REG_DEX.get("format") or ""),
            "session_battles": self.session_battles,
            "enabled": self.enabled,
            "fallback_reason": self.fallback_reason,
            "decisions": self.decision_count,
            "overrides": self.override_count,
            "limits": {
                "max_overrides": self.limits.max_overrides,
                "max_decisions": self.limits.max_decisions,
                "max_elapsed_ms": self.limits.max_elapsed_ms,
            },
        }

    @staticmethod
    def _joint_is_legal(
        selected: tuple[int, int],
        masks: dict[str, np.ndarray] | None,
        *,
        force_switch: bool,
    ) -> bool:
        if (
            masks is None
            or masks.get("slot_a") is None
            or masks.get("slot_b") is None
        ):
            return False
        try:
            mask0 = np.asarray(masks["slot_a"], dtype=bool).reshape(-1)
            mask1 = np.asarray(masks["slot_b"], dtype=bool).reshape(-1)
        except (TypeError, ValueError):
            return False
        a0, a1 = int(selected[0]), int(selected[1])
        if not 0 <= a0 < mask0.size or not bool(mask0[a0]):
            return False
        legal1 = apply_joint_slot1_mask_numpy(
            mask1,
            a0_canonical=a0,
            force_switch=force_switch,
        )
        return 0 <= a1 < legal1.size and bool(legal1[a1])

    def _fallback_trace(
        self,
        baseline: tuple[int, int],
        *,
        reason: str,
    ) -> dict[str, Any]:
        trace = {
            "baseline": list(baseline),
            "candidate_selected": list(baseline),
            "selected": list(baseline),
            "activated": False,
            "changed": False,
            "reason": reason,
            "estimator": _ESTIMATOR_ID,
            "elapsed_ms": 0.0,
            "candidates": [],
        }
        trace["canary"] = self.summary()
        return trace

    def rerank(
        self,
        baseline: tuple[int, int],
        policy: RankedDoublesPolicy,
        obs: np.ndarray,
        masks: dict[str, np.ndarray] | None,
        state: BattleLogState,
        *,
        player_side: str,
        force_switch: bool,
        perception_belief: dict[str, Any] | None = None,
    ) -> tuple[tuple[int, int], dict[str, Any]]:
        baseline = (int(baseline[0]), int(baseline[1]))
        if not self.enabled:
            return baseline, self._fallback_trace(
                baseline,
                reason=f"canary_fallback:{self.fallback_reason}",
            )

        self.decision_count += 1
        if self.decision_count > self.limits.max_decisions:
            self.disable("decision_budget_exhausted")
            return baseline, self._fallback_trace(
                baseline,
                reason="canary_fallback:decision_budget_exhausted",
            )

        try:
            candidate, trace = self.adapter.rerank(
                baseline,
                policy,
                obs,
                masks,
                state,
                player_side=player_side,
                force_switch=force_switch,
                perception_belief=perception_belief,
            )
        except Exception as exc:
            self.disable("adapter_error")
            trace = self._fallback_trace(
                baseline,
                reason="canary_fallback:adapter_error",
            )
            trace["error"] = repr(exc)
            return baseline, trace

        candidate = (int(candidate[0]), int(candidate[1]))
        trace = dict(trace)
        trace["candidate_selected"] = list(candidate)
        reason = str(trace.get("reason") or "")
        elapsed_ms = float(trace.get("elapsed_ms") or 0.0)
        guard_failure: str | None = None
        if reason in self._FATAL_TRACE_REASONS:
            guard_failure = reason
        elif trace.get("estimator") != _ESTIMATOR_ID:
            guard_failure = "estimator_mismatch"
        elif elapsed_ms > self.limits.max_elapsed_ms:
            guard_failure = "latency_limit"
        elif not self._joint_is_legal(candidate, masks, force_switch=force_switch):
            guard_failure = "illegal_selected_action"

        selected = candidate
        if guard_failure is not None:
            self.disable(guard_failure)
            selected = baseline
            trace["reason"] = f"canary_fallback:{guard_failure}"
        elif candidate != baseline:
            if self.override_count >= self.limits.max_overrides:
                self.disable("override_budget_exhausted")
                selected = baseline
                trace["reason"] = "canary_fallback:override_budget_exhausted"
            else:
                self.override_count += 1
                if self.override_count >= self.limits.max_overrides:
                    # The final authorized override may execute; all later turns
                    # are baseline-only even if search would change them.
                    self.disable("override_budget_exhausted")

        trace["selected"] = list(selected)
        trace["changed"] = selected != baseline
        trace["canary"] = self.summary()
        return selected, trace
