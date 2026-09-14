"""Configurable doubles rewards for PPO diagnostics.

``legacy_dense`` preserves the historical damage/faint shaping.  The
``terminal_potential`` mode is an opt-in alternative: intermediate rewards are
the discounted difference of an observable strategic potential and terminal
win/loss remains dominant.  Cycle and timeout penalties are explicit so setup
and Protect are not penalized merely because they are non-damaging moves.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Literal

from poke_env.battle.double_battle import DoubleBattle

WIN_REWARD = 5.0
LOSS_REWARD = -5.0
FAINT_ENEMY_REWARD = 1.0
FAINT_ALLY_REWARD = -1.0
REWARD_CONTRACT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class RewardConfig:
    mode: Literal["legacy_dense", "terminal_potential"] = "legacy_dense"
    gamma: float = 0.99
    terminal_win_reward: float = WIN_REWARD
    terminal_loss_reward: float = LOSS_REWARD
    hp_weight: float = 1.0
    material_weight: float = 1.0
    status_weight: float = 0.15
    boost_weight: float = 0.05
    field_weight: float = 0.1
    positioning_weight: float = 0.1
    cycle_penalty: float = 0.0
    cycle_window: int = 4
    timeout_penalty: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in {"legacy_dense", "terminal_potential"}:
            raise ValueError("reward mode must be legacy_dense or terminal_potential")
        if not 0.0 < float(self.gamma) <= 1.0:
            raise ValueError("reward gamma must be in (0, 1]")
        if int(self.cycle_window) <= 0:
            raise ValueError("cycle_window must be positive")

    def contract_payload(self) -> dict[str, object]:
        """Return every parameter that can affect a transition reward."""

        return {
            "schema_version": REWARD_CONTRACT_SCHEMA_VERSION,
            **asdict(self),
        }

    def contract_hash(self) -> str:
        """Return a stable hash binding rewards to their exact configuration."""

        encoded = json.dumps(
            self.contract_payload(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def _team_values(team: object) -> list[object]:
    if team is None:
        return []
    try:
        values = team.values() if hasattr(team, "values") else team
        return list(values)
    except (TypeError, ValueError):
        return []


def _hp_fraction(mon: object) -> float:
    if bool(getattr(mon, "fainted", False)):
        return 0.0
    try:
        value = getattr(mon, "current_hp_fraction", None)
        if value is not None:
            return max(0.0, min(1.0, float(value)))
        hp = float(getattr(mon, "hp", 0) or 0)
        max_hp = float(getattr(mon, "max_hp", 0) or 0)
        return max(0.0, min(1.0, hp / max_hp)) if max_hp > 0 else 0.0
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def _material_score(mon: object) -> float:
    """Approximate material without requiring hidden simulator internals."""
    if bool(getattr(mon, "fainted", False)):
        return 0.0
    stats = getattr(mon, "base_stats", None)
    if isinstance(stats, dict) and stats:
        try:
            return max(
                0.25,
                min(1.5, sum(float(value) for value in stats.values()) / 600.0),
            )
        except (TypeError, ValueError):
            pass
    return 1.0


def _status_count(mons: list[object]) -> int:
    return sum(
        bool(getattr(mon, "status", None))
        and not bool(getattr(mon, "fainted", False))
        for mon in mons
    )


def _boost_score(mons: list[object]) -> float:
    total = 0.0
    for mon in mons:
        boosts = getattr(mon, "boosts", None)
        if isinstance(boosts, dict):
            try:
                total += sum(float(value) for value in boosts.values())
            except (TypeError, ValueError):
                continue
    return total


def _field_score(battle: DoubleBattle) -> float:
    """Side-condition advantage; weather/terrain are neutral shared control."""
    ours = getattr(battle, "side_conditions", {}) or {}
    theirs = getattr(battle, "opponent_side_conditions", {}) or {}

    def condition_name(key: object) -> str:
        value = getattr(key, "value", key)
        name = getattr(key, "name", value)
        return "".join(char for char in str(name).casefold() if char.isalnum())

    # Poke-env stores remaining turns for most conditions.  Treating those
    # counters as magnitudes makes a newly refreshed screen worth more than an
    # existing screen, and incorrectly rewards the side that owns hazards.
    beneficial = {
        "auroraveil", "craftyshield", "lightscreen", "luckychant", "matblock",
        "mist", "quickguard", "reflect", "safeguard", "tailwind", "wideguard",
    }
    harmful = {
        "gmaxcannonade", "gmaxsteelsurge", "gmaxvinelash", "gmaxvolcalith",
        "gmaxwildfire", "firepledge", "grasspledge", "waterpledge", "spikes",
        "stealthrock", "stickyweb", "toxicspikes",
    }

    def side_score(conditions: object) -> float:
        if not hasattr(conditions, "items"):
            return 0.0
        score = 0.0
        try:
            for key, value in conditions.items():
                try:
                    active = bool(value) or float(value) > 0
                except (TypeError, ValueError):
                    active = bool(value)
                if not active:
                    continue
                name = condition_name(key)
                # Stack counts carry information, but are capped at their game
                # maximum.  All other numeric values are activation counters.
                magnitude = (
                    min(3.0, max(1.0, float(value)))
                    if name == "spikes"
                    else min(2.0, max(1.0, float(value)))
                    if name == "toxicspikes"
                    else 1.0
                )
                if name in beneficial:
                    score += magnitude
                elif name in harmful:
                    score -= magnitude
        except (TypeError, ValueError, AttributeError):
            return 0.0
        return score

    # Harmful conditions on the opponent are an advantage, hence subtracting
    # their signed side score below.
    return float(side_score(ours) - side_score(theirs))


@dataclass
class BattleSnapshot:
    our_hp_sum: float
    opp_hp_sum: float
    our_fainted: int
    opp_fainted: int
    our_material: float = 0.0
    opp_material: float = 0.0
    our_statuses: int = 0
    opp_statuses: int = 0
    our_boosts: float = 0.0
    opp_boosts: float = 0.0
    field_score: float = 0.0
    our_active: int = 0
    opp_active: int = 0
    # Opponent roster entries are revealed over time.  Potential should use
    # only active/fainted-or-otherwise-observable opponents so that discovering
    # a healthy reserve is not itself a reward event.
    opp_visible_hp_sum: float | None = None
    opp_visible_material: float | None = None
    opp_visible_statuses: int | None = None
    opp_visible_boosts: float | None = None
    active_species: tuple[str | None, ...] = ()
    opponent_active_species: tuple[str | None, ...] = ()
    force_switch: tuple[bool, ...] = ()
    remaining_team_count: int | None = None
    remaining_opponent_team_count: int | None = None

    @staticmethod
    def _visible_opponents(
        opponent_team: list[object], active: list[object]
    ) -> list[object]:
        visible: list[object] = []
        seen: set[int] = set()
        active_ids = {id(mon) for mon in active if mon is not None}
        # Active Pokémon are always observable, including a simulator object
        # that is not yet present in the opponent_team mapping.
        for mon in [*active, *opponent_team]:
            if mon is None:
                continue
            is_fainted = bool(getattr(mon, "fainted", False))
            is_active = id(mon) in active_ids
            # Inactive healthy entries can be present in a team mapping after
            # reveal; they must not change the potential merely by being seen.
            if not is_active and not is_fainted:
                continue
            marker = id(mon)
            if marker not in seen:
                seen.add(marker)
                visible.append(mon)
        return visible

    @classmethod
    def from_battle(cls, battle: DoubleBattle) -> "BattleSnapshot":
        ours = _team_values(getattr(battle, "team", None))
        opps = _team_values(getattr(battle, "opponent_team", None))
        active = [
            mon for mon in (getattr(battle, "active_pokemon", []) or []) if mon is not None
        ]
        opp_active = [
            mon
            for mon in (getattr(battle, "opponent_active_pokemon", []) or [])
            if mon is not None
        ]
        visible_opps = cls._visible_opponents(opps, opp_active)

        def remaining(mons: list[object]) -> int | None:
            if not mons:
                return None
            return sum(not bool(getattr(mon, "fainted", False)) for mon in mons)

        return cls(
            our_hp_sum=sum(_hp_fraction(mon) for mon in ours),
            opp_hp_sum=sum(_hp_fraction(mon) for mon in opps),
            our_fainted=sum(bool(getattr(mon, "fainted", False)) for mon in ours),
            opp_fainted=sum(bool(getattr(mon, "fainted", False)) for mon in opps),
            our_material=sum(_material_score(mon) for mon in ours),
            opp_material=sum(_material_score(mon) for mon in opps),
            our_statuses=_status_count(ours),
            opp_statuses=_status_count(opps),
            our_boosts=_boost_score(ours),
            opp_boosts=_boost_score(opps),
            field_score=_field_score(battle),
            our_active=sum(not bool(getattr(mon, "fainted", False)) for mon in active),
            opp_active=sum(
                not bool(getattr(mon, "fainted", False)) for mon in opp_active
            ),
            opp_visible_hp_sum=sum(_hp_fraction(mon) for mon in visible_opps),
            opp_visible_material=sum(_material_score(mon) for mon in visible_opps),
            opp_visible_statuses=_status_count(visible_opps),
            opp_visible_boosts=_boost_score(visible_opps),
            active_species=tuple(
                getattr(mon, "species", None) if mon is not None else None
                for mon in (getattr(battle, "active_pokemon", []) or [])
            ),
            opponent_active_species=tuple(
                getattr(mon, "species", None) if mon is not None else None
                for mon in (getattr(battle, "opponent_active_pokemon", []) or [])
            ),
            force_switch=tuple(bool(value) for value in (getattr(battle, "force_switch", []) or [])),
            remaining_team_count=remaining(ours),
            remaining_opponent_team_count=remaining(opps),
        )

    @property
    def potential(self) -> float:
        """A readable strategic advantage; component weights are applied later."""
        opp_hp = self.opp_visible_hp_sum if self.opp_visible_hp_sum is not None else self.opp_hp_sum
        opp_material = (
            self.opp_visible_material
            if self.opp_visible_material is not None
            else self.opp_material
        )
        opp_statuses = (
            self.opp_visible_statuses
            if self.opp_visible_statuses is not None
            else self.opp_statuses
        )
        opp_boosts = (
            self.opp_visible_boosts
            if self.opp_visible_boosts is not None
            else self.opp_boosts
        )
        return (
            self.our_hp_sum
            - opp_hp
            + self.our_material
            - opp_material
            + (opp_statuses - self.our_statuses) * 0.15
            + (self.our_boosts - opp_boosts) * 0.05
            + self.field_score * 0.1
            + (self.our_active - self.opp_active) * 0.1
        )

    def weighted_potential(self, config: RewardConfig) -> float:
        opp_hp = self.opp_visible_hp_sum if self.opp_visible_hp_sum is not None else self.opp_hp_sum
        opp_material = (
            self.opp_visible_material
            if self.opp_visible_material is not None
            else self.opp_material
        )
        opp_statuses = (
            self.opp_visible_statuses
            if self.opp_visible_statuses is not None
            else self.opp_statuses
        )
        opp_boosts = (
            self.opp_visible_boosts
            if self.opp_visible_boosts is not None
            else self.opp_boosts
        )
        return (
            (self.our_hp_sum - opp_hp) * config.hp_weight
            + (self.our_material - opp_material) * config.material_weight
            + (opp_statuses - self.our_statuses) * config.status_weight
            + (self.our_boosts - opp_boosts) * config.boost_weight
            + self.field_score * config.field_weight
            + (self.our_active - self.opp_active) * config.positioning_weight
        )

    def fingerprint(self, observation: object | None = None) -> object:
        """Stable observable identity for reward-side cycle detection.

        When an observation is available, use the same exact state identity as
        league evaluation (tokens plus active/force/roster context).  The
        fallback still includes every reward-relevant observable field for
        callers that only have a battle object.
        """
        values = (
            round(self.our_hp_sum, 5),
            round(self.opp_hp_sum, 5),
            self.our_fainted,
            self.opp_fainted,
            self.our_statuses,
            self.opp_statuses,
            round(self.our_boosts, 3),
            round(self.opp_boosts, 3),
            round(self.field_score, 3),
            self.our_active,
            self.opp_active,
            tuple(self.active_species),
            tuple(self.opponent_active_species),
            tuple(self.force_switch),
            self.remaining_team_count,
            self.remaining_opponent_team_count,
            None if self.opp_visible_hp_sum is None else round(self.opp_visible_hp_sum, 5),
            None if self.opp_visible_material is None else round(self.opp_visible_material, 5),
            self.opp_visible_statuses,
            None if self.opp_visible_boosts is None else round(self.opp_visible_boosts, 3),
        )
        if observation is None:
            return values
        try:
            import numpy as np

            array = np.ascontiguousarray(np.asarray(observation))
            context = json.dumps(
                {
                    "active": list(self.active_species),
                    "opponent_active": list(self.opponent_active_species),
                    "force_switch": list(self.force_switch),
                    "remaining": self.remaining_team_count,
                    "opponent_remaining": self.remaining_opponent_team_count,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            digest = hashlib.sha256()
            digest.update(array.tobytes())
            digest.update(context)
            return digest.hexdigest()[:16]
        except (TypeError, ValueError):
            return values


def calc_step_reward(
    last: BattleSnapshot | None,
    battle: DoubleBattle,
    config: RewardConfig | None = None,
    *,
    cycle_seen: bool = False,
    timeout: bool = False,
) -> tuple[float, BattleSnapshot]:
    """Calculate one transition reward under the selected reward contract."""
    config = config or RewardConfig()
    snap = BattleSnapshot.from_battle(battle)
    if last is None:
        reward = 0.0
    elif config.mode == "terminal_potential":
        reward = float(config.gamma) * snap.weighted_potential(config) - last.weighted_potential(config)
    else:
        damage_dealt = max(0.0, last.opp_hp_sum - snap.opp_hp_sum)
        damage_taken = max(0.0, last.our_hp_sum - snap.our_hp_sum)
        reward = damage_dealt - damage_taken
        reward += FAINT_ENEMY_REWARD * (snap.opp_fainted - last.opp_fainted)
        reward += FAINT_ALLY_REWARD * (snap.our_fainted - last.our_fainted)

    if bool(getattr(battle, "won", False)):
        reward += float(config.terminal_win_reward)
    elif bool(getattr(battle, "lost", False)):
        reward += float(config.terminal_loss_reward)
    if cycle_seen:
        reward -= float(config.cycle_penalty)
    if timeout:
        reward += float(config.timeout_penalty)
    return float(reward), snap
