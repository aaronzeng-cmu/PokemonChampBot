"""Speed relationships and action order.

Two different questions live here and are kept apart on purpose:

* **Effective Speed** — what each active Pokémon's Speed currently is, after
  stages, paralysis, items, abilities, Tailwind and weather. The pinned
  simulator computes this, so ordering and rounding rules are its own.
* **Action order** — who actually moves first, which is decided by priority
  bracket before Speed, and reversed *within a bracket only* by Trick Room.

Uncertainty is represented rather than averaged away. When candidate sets
disagree about a Speed, the profile carries an interval and the relationship
becomes ``uncertain`` with the tie possibility preserved: one observed action
order never proves a strict Speed inequality.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations
from typing import Iterable, Mapping, Sequence

from .contracts import BattleSnapshot, PokemonState, Provenance, SLOTS, Side
from .engine.client import ChampionsEngine, EngineError, EngineTimeout, EngineUnavailable
from .engine.context import BundleContext
from .results import (
    ActionOrderPrediction,
    SpeedProfile,
    SpeedRelationship,
    SpeedVerdict,
    SpeedView,
)
from .stats import boosted_stat

# Speed modifiers worth naming in the panel, detected from context state rather
# than recomputed: the simulator has already applied them to the number.
_MODIFIER_LABELS: Mapping[str, str] = {
    "tailwind": "Tailwind",
    "choicescarf": "Choice Scarf",
    "ironball": "Iron Ball",
    "macho brace": "Macho Brace",
    "par": "paralysis",
    "trickroom": "Trick Room",
    "swiftswim": "Swift Swim",
    "chlorophyll": "Chlorophyll",
    "sandrush": "Sand Rush",
    "slushrush": "Slush Rush",
    "surgesurfer": "Surge Surfer",
    "unburden": "Unburden",
    "quickfeet": "Quick Feet",
    "slowstart": "Slow Start",
    "protosynthesis": "Protosynthesis",
    "quarkdrive": "Quark Drive",
}


@dataclass(frozen=True)
class SpeedSample:
    """One candidate bundle's view of one Pokémon's Speed."""

    bundle_id: str
    provenance: Provenance
    stored_spe: int
    effective_spe: int
    action_speed: int
    boost_stage: int = 0


def _modifiers_for(mon: PokemonState, sample: SpeedSample, *, tailwind: bool, trick_room: bool) -> tuple[str, ...]:
    """Name only the modifiers that actually moved this Pokémon's Speed.

    A present effect is not necessarily a Speed effect: Protosynthesis may have
    boosted Special Attack instead, and labelling it here would make the panel
    claim a Speed change that did not happen. The comparison against the
    boost-only value is what decides whether any multiplier applied at all.
    """
    out: list[str] = []
    if sample.boost_stage:
        out.append(f"{sample.boost_stage:+d} Speed stage")
    boost_only = boosted_stat(sample.stored_spe, sample.boost_stage)
    if sample.effective_spe == boost_only:
        return tuple(out)

    # Trick Room changes the ordering, not the number, and the panel header
    # already carries it, so it is not repeated per Pokémon here.
    if tailwind:
        out.append(_MODIFIER_LABELS["tailwind"])
    if mon.status.known and mon.status.value == "par":
        out.append(_MODIFIER_LABELS["par"])
    item = (mon.item.value or "").replace(" ", "").lower() if mon.item.known else ""
    if item in _MODIFIER_LABELS:
        out.append(_MODIFIER_LABELS[item])
    for volatile in mon.volatiles.value or ():
        label = _MODIFIER_LABELS.get(str(volatile).lower())
        if label:
            out.append(label)
    if not out:
        out.append("ability or field modifier")
    return tuple(dict.fromkeys(out))


class SpeedService:
    """Build the speed panel from open engine contexts."""

    def __init__(self, engine: ChampionsEngine):
        self.engine = engine

    def samples(
        self, contexts: Sequence[BundleContext]
    ) -> tuple[Mapping[str, tuple[SpeedSample, ...]], bool, tuple[str, ...]]:
        """Per-entity Speed samples across bundles, plus the Trick Room flag."""
        by_entity: dict[str, list[SpeedSample]] = {}
        trick_room = False
        problems: list[str] = []
        for context in contexts:
            try:
                payload = self.engine.speed(context.handle.context_id)
            except (EngineError, EngineTimeout, EngineUnavailable) as exc:
                problems.append(f"speed_unavailable:{context.bundle_id}:{exc}")
                continue
            trick_room = trick_room or bool(payload.get("trick_room"))
            for entity_id, entry in (payload.get("speeds") or {}).items():
                by_entity.setdefault(entity_id, []).append(
                    SpeedSample(
                        bundle_id=context.bundle_id,
                        provenance=getattr(context.bundle, "provenance", Provenance.DEFAULT),
                        stored_spe=int(entry.get("stored_spe") or 0),
                        effective_spe=int(entry.get("effective_spe") or 0),
                        action_speed=int(entry.get("action_speed") or 0),
                        boost_stage=int(entry.get("boost_stage") or 0),
                    )
                )
        return {key: tuple(value) for key, value in by_entity.items()}, trick_room, tuple(problems)

    def build_view(
        self, snapshot: BattleSnapshot, contexts: Sequence[BundleContext]
    ) -> SpeedView:
        samples, trick_room, problems = self.samples(contexts)
        profiles: list[SpeedProfile] = []
        for side in ("us", "them"):
            for slot in SLOTS:
                mon = snapshot.active(side, slot)  # type: ignore[arg-type]
                if mon is None:
                    continue
                profiles.append(
                    self._profile(
                        mon,
                        samples.get(mon.entity_id, ()),
                        side=side,  # type: ignore[arg-type]
                        tailwind=snapshot.field_conditions.side_effect(side, "tailwind") is not None,  # type: ignore[arg-type]
                        trick_room=trick_room,
                    )
                )

        relationships = build_relationships(profiles, trick_room=trick_room)
        timer = ""
        effect = snapshot.field_conditions.trick_room
        if effect is not None:
            timer = effect.describe_timer()
        return SpeedView(
            profiles=tuple(profiles),
            relationships=relationships,
            trick_room=trick_room,
            trick_room_turns=timer,
            notes=problems,
        )

    def _profile(
        self,
        mon: PokemonState,
        samples: Sequence[SpeedSample],
        *,
        side: Side,
        tailwind: bool,
        trick_room: bool,
    ) -> SpeedProfile:
        if not samples:
            return SpeedProfile(
                entity_id=mon.entity_id,
                label=mon.label(),
                side=side,
                slot=mon.slot,
                notes=("no_speed_sample",),
            )
        effective = sorted(sample.effective_spe for sample in samples)
        stored = sorted(sample.stored_spe for sample in samples)
        exact = effective[0] == effective[-1]
        # Own-team Speed is factual when it came from our own profile or the
        # screen; opposing Speed is candidate-derived unless it was corrected.
        provenance = (
            mon.final_stats.provenance
            if mon.final_stats.is_factual
            else samples[0].provenance
        )
        return SpeedProfile(
            entity_id=mon.entity_id,
            label=mon.label(),
            side=side,
            slot=mon.slot,
            raw_speed=stored[0] if stored[0] == stored[-1] else None,
            raw_speed_interval=None if stored[0] == stored[-1] else (stored[0], stored[-1]),
            effective_speed=effective[0] if exact else None,
            effective_speed_interval=None if exact else (effective[0], effective[-1]),
            provenance=provenance,
            boost_stage=samples[0].boost_stage,
            modifiers=_modifiers_for(mon, samples[0], tailwind=tailwind, trick_room=trick_room),
            candidate_count=len(samples),
        )


def compare_speeds(
    left: SpeedProfile, right: SpeedProfile, *, trick_room: bool = False
) -> SpeedRelationship:
    """Who acts first at equal priority, with ties and overlap preserved."""
    left_bounds = left.bounds
    right_bounds = right.bounds
    if left_bounds is None or right_bounds is None:
        return SpeedRelationship(
            left_id=left.entity_id,
            right_id=right.entity_id,
            left_label=left.label,
            right_label=right.label,
            verdict="unavailable",
            trick_room=trick_room,
            basis="missing_speed",
        )

    left_low, left_high = left_bounds
    right_low, right_high = right_bounds
    overlap = left_low <= right_high and right_low <= left_high
    tie_possible = overlap

    if left_low == left_high and right_low == right_high and left_low == right_low:
        verdict: SpeedVerdict = "tie"
    elif overlap:
        verdict = "uncertain"
    else:
        left_first = (left_low > right_high) != trick_room
        verdict = "faster" if left_first else "slower"

    margin = None
    margin_interval = None
    if left_low == left_high and right_low == right_high:
        margin = left_low - right_low
    else:
        margin_interval = (left_low - right_high, left_high - right_low)

    basis = "exact_speeds" if margin is not None else "candidate_interval"
    return SpeedRelationship(
        left_id=left.entity_id,
        right_id=right.entity_id,
        left_label=left.label,
        right_label=right.label,
        verdict=verdict,
        tie_possible=tie_possible,
        margin=margin,
        margin_interval=margin_interval,
        trick_room=trick_room,
        basis=basis,
        notes=("trick_room_reverses_equal_priority",) if trick_room else (),
    )


def build_relationships(
    profiles: Sequence[SpeedProfile], *, trick_room: bool = False
) -> tuple[SpeedRelationship, ...]:
    """Cross-side comparisons first, then the two same-side ones."""
    cross = [
        compare_speeds(left, right, trick_room=trick_room)
        for left, right in combinations(profiles, 2)
        if left.side != right.side
    ]
    same = [
        compare_speeds(left, right, trick_room=trick_room)
        for left, right in combinations(profiles, 2)
        if left.side == right.side
    ]
    return tuple(cross + same)


def predict_action_order(
    left: SpeedProfile,
    right: SpeedProfile,
    *,
    left_move: str = "",
    right_move: str = "",
    left_priority: int = 0,
    right_priority: int = 0,
    trick_room: bool = False,
) -> ActionOrderPrediction:
    """Order for two selected actions: priority bracket first, then Speed.

    Trick Room only reverses comparisons inside a bracket, so a priority move
    still goes first under it.
    """
    base = ActionOrderPrediction(
        first_id=None,
        second_id=None,
        left_id=left.entity_id,
        right_id=right.entity_id,
        left_move=left_move,
        right_move=right_move,
        left_priority=left_priority,
        right_priority=right_priority,
        trick_room=trick_room,
    )
    if left_priority != right_priority:
        left_first = left_priority > right_priority
        return replace(
            base,
            first_id=left.entity_id if left_first else right.entity_id,
            second_id=right.entity_id if left_first else left.entity_id,
            decided_by="priority",
        )

    relationship = compare_speeds(left, right, trick_room=trick_room)
    if relationship.verdict in ("uncertain", "unavailable"):
        return replace(
            base,
            decided_by=relationship.verdict,
            tie_possible=relationship.tie_possible,
            notes=("candidate_speeds_overlap",),
        )
    if relationship.verdict == "tie":
        return replace(base, decided_by="tie", tie_possible=True)
    left_first = relationship.verdict == "faster"
    return replace(
        base,
        first_id=left.entity_id if left_first else right.entity_id,
        second_id=right.entity_id if left_first else left.entity_id,
        decided_by="speed",
        tie_possible=relationship.tie_possible,
    )


def speed_order(profiles: Iterable[SpeedProfile], *, trick_room: bool = False) -> tuple[str, ...]:
    """Entity ids in likely action order at equal priority; ties keep input order."""
    ranked = sorted(
        profiles,
        key=lambda profile: (profile.bounds or (0, 0))[0],
        reverse=not trick_room,
    )
    return tuple(profile.entity_id for profile in ranked)
