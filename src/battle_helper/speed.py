"""Speed relationships and action order.

Two different questions live here and are kept apart on purpose:

* **Effective Speed** — what each active Pokémon's Speed currently is, after
  stages, paralysis, items, abilities, Tailwind and weather. The pinned
  simulator computes this, so ordering and rounding rules are its own.
* **Action order** — who actually moves first, which is decided by priority
  bracket before Speed, and reversed *within a bracket only* by Trick Room.

Uncertainty is represented rather than averaged away. When candidate sets
disagree about a Speed, the profile carries an interval and the relationship
becomes ``uncertain`` with the tie possibility preserved. Equal-priority move
order already seen in this battle can clip those intervals.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations
from typing import Any, Iterable, Mapping, Sequence

from src.core.data.roster_profile import roster_species_key

from .contracts import (
    BattleSnapshot,
    PokemonState,
    Provenance,
    SLOTS,
    Side,
    SpeedOrderFact,
    parse_speed_order_fact,
)
from .dex import ChampionsDex, to_id
from .engine.client import ChampionsEngine, EngineError, EngineTimeout, EngineUnavailable
from .engine.context import BundleContext
from .results import (
    ActionOrderPrediction,
    SpeedProfile,
    SpeedRelationship,
    SpeedVerdict,
    SpeedView,
)
from .stats import boosted_stat, champions_stat, CHAMPIONS_MAX_PER_STAT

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

_ORDER_CONFOUNDING_ITEMS = frozenset({"custapberry", "fullincense", "laggingtail", "quickclaw"})
_ORDER_CONFOUNDING_ABILITIES = frozenset({"quickdraw", "stall"})


@dataclass(frozen=True)
class SpeedSample:
    """One candidate bundle's view of one Pokémon's Speed."""

    bundle_id: str
    provenance: Provenance
    stored_spe: int
    effective_spe: int
    action_speed: int
    boost_stage: int = 0


@dataclass(frozen=True)
class SpeedInference:
    """A rendered Speed view plus the contexts surviving hard evidence.

    Candidate bundles remain the unit of inference.  This preserves teammate
    correlations and lets damage use the same posterior instead of independently
    clipping four unrelated min/max ranges.
    """

    view: SpeedView
    contexts: tuple[BundleContext, ...]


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
    item = ""
    if "item_absent" not in mon.notes:
        if mon.item.known and mon.item.value:
            item = to_id(mon.item.value)
        elif mon.original_item.known and mon.original_item.value:
            item = to_id(mon.original_item.value)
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

    def __init__(self, engine: ChampionsEngine, *, dex: ChampionsDex | None = None):
        self.engine = engine
        self.dex = dex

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
        return self.infer(snapshot, contexts).view

    def infer(
        self, snapshot: BattleSnapshot, contexts: Sequence[BundleContext]
    ) -> SpeedInference:
        """Apply reliable order evidence to joint candidate bundles.

        A contradiction is recoverable: if every closed-world candidate would
        be rejected, the prior contexts are retained and the view is marked
        contradictory.  Open-world/incomplete bundles are never eliminated by
        a numeric Speed test they do not actually model.
        """

        samples, trick_room, problems = self.samples(contexts)
        prior_profiles = self._profiles(snapshot, samples, trick_room=trick_room)
        prior_profiles = self._unknown_spread_profiles(snapshot, prior_profiles, samples, contexts)
        posterior_contexts, rejected, evidence_count, contradiction, posterior_notes = (
            _speed_posterior_contexts(snapshot, contexts, samples, prior_profiles)
        )
        retained_ids = {context.bundle_id for context in posterior_contexts}
        posterior_samples = {
            entity_id: tuple(sample for sample in entity_samples if sample.bundle_id in retained_ids)
            for entity_id, entity_samples in samples.items()
        }
        profiles = self._profiles(
            snapshot,
            posterior_samples,
            trick_room=trick_room,
            prior_samples=samples,
        )
        profiles = self._unknown_spread_profiles(snapshot, profiles, posterior_samples, posterior_contexts)
        # An incomplete candidate's zero-investment engine set is a damage
        # fallback, not a closed numeric Speed claim. Preserve that context but
        # constrain its broad Speed interval with reliable observed move order.
        by_species = _profiles_by_species(profiles, snapshot)
        interval_facts = []
        for raw in snapshot.observed_speed_order:
            fact = parse_speed_order_fact(raw)
            if fact is None or not fact.trusted or fact.confounders:
                continue
            pair = [by_species.get(roster_species_key(name)) for name in (fact.faster, fact.slower)]
            if any(p is None or p.bounds is None for p in pair):
                continue
            if not any("unknown_speed_spread" in p.notes for p in pair):
                continue
            if any(_order_confounder_for_bundle(context, p, snapshot)
                   for context in posterior_contexts for p in pair):
                continue
            interval_facts.append(fact)
        if interval_facts:
            profiles = apply_observed_speed_order(profiles, replace(snapshot, observed_speed_order=tuple(interval_facts)))
            remaining_notes = []
            for note in posterior_notes:
                if note.startswith("speed_evidence_unresolved:"):
                    remaining = max(0, int(note.rsplit(":", 1)[-1]) - len(interval_facts))
                    if remaining:
                        remaining_notes.append(f"speed_evidence_unresolved:{remaining}")
                else:
                    remaining_notes.append(note)
            posterior_notes = tuple(remaining_notes)
            posterior_notes += ("speed_interval_evidence:" + str(len(interval_facts)),)
            contradiction = contradiction or any(
                "observed_speed_order_contradiction" in profile.notes for profile in profiles
            )
        relationships = build_relationships(profiles, trick_room=trick_room)
        timer = ""
        effect = snapshot.field_conditions.trick_room
        if effect is not None:
            timer = effect.describe_timer()
        view = SpeedView(
            profiles=profiles,
            relationships=relationships,
            trick_room=trick_room,
            trick_room_turns=timer,
            prior_bundle_count=len(contexts),
            posterior_bundle_count=len(posterior_contexts),
            posterior_bundle_ids=tuple(context.bundle_id for context in posterior_contexts),
            rejected_bundle_ids=rejected,
            evidence_count=max(evidence_count, len(interval_facts)),
            posterior_contradiction=contradiction,
            notes=tuple(dict.fromkeys((*problems, *posterior_notes))),
        )
        return SpeedInference(view=view, contexts=posterior_contexts)

    def _unknown_spread_profiles(
        self,
        snapshot: BattleSnapshot,
        profiles: Sequence[SpeedProfile],
        samples: Mapping[str, tuple[SpeedSample, ...]],
        contexts: Sequence[BundleContext],
    ) -> tuple[SpeedProfile, ...]:
        """Legal investment/nature bounds when a candidate has no Speed spread.

        Keep the engine's known stage/status/Tailwind modifiers. More complex
        item/ability modifiers cannot be safely extrapolated from one default
        sample, so those incomplete profiles remain unavailable.
        """
        if self.dex is None:
            return tuple(profiles)
        by_bundle = {context.bundle_id: context for context in contexts}
        out = []
        for profile in profiles:
            mon = snapshot.mons.get(profile.entity_id)
            if (profile.side != "them" or mon is None
                    or mon.final_stats.is_factual and (mon.final_stats.value or {}).get("spe")):
                out.append(profile)
                continue
            stored, effective = [], []
            incomplete = False
            unavailable = False
            mods = _current_speed_mods(profile, snapshot)
            for sample in samples.get(profile.entity_id, ()):
                context = by_bundle.get(sample.bundle_id)
                if context is None:
                    continue
                candidate = context.bundle.assignment.get(profile.entity_id)
                if candidate is not None and candidate.has_spread and not candidate.is_unknown_alternative:
                    stored.append(sample.stored_spe)
                    effective.append(sample.effective_spe)
                    continue
                incomplete = True
                species = ((context.handle.entities.get(profile.entity_id) or {}).get("species")
                           or (candidate.mega_species if candidate else None) or mon.species.value)
                entry = self.dex.species(species)
                if not entry:
                    unavailable = True
                    continue
                # A multiplier the stage/paralysis/Tailwind model does not know can be carried to the
                # legal bounds only when it is constant for every spread (Swift Swim in rain, Choice
                # Scarf, ...) and explains the engine's sample. Spread-dependent effects such as
                # Protosynthesis, or an unexplained ratio, keep the profile unavailable.
                ratio = _constant_speed_multiplier(sample, mods, entry, candidate)
                if ratio is None:
                    unavailable = True
                    continue
                base = self.dex.base_stats(species)["spe"]
                limits = (champions_stat(base, 0, stat="spe", nature="Brave"),
                          champions_stat(base, CHAMPIONS_MAX_PER_STAT, stat="spe", nature="Timid"))
                stored.extend(limits)
                effective.extend(max(1, int(_apply_speed_mods(value, mods) * ratio)) for value in limits)
            if not incomplete:
                out.append(profile)
            elif unavailable or not stored:
                out.append(replace(profile, raw_speed=None, raw_speed_interval=None,
                    effective_speed=None, effective_speed_interval=None,
                    notes=(*profile.notes, "unknown_speed_spread")))
            else:
                out.append(replace(profile, raw_speed=None, raw_speed_interval=(min(stored), max(stored)),
                    effective_speed=None, effective_speed_interval=(min(effective), max(effective)),
                    notes=(*profile.notes, "unknown_speed_spread")))
        return tuple(out)

    def _profiles(
        self,
        snapshot: BattleSnapshot,
        samples: Mapping[str, tuple[SpeedSample, ...]],
        *,
        trick_room: bool,
        prior_samples: Mapping[str, tuple[SpeedSample, ...]] | None = None,
    ) -> tuple[SpeedProfile, ...]:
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
                        tailwind=(
                            snapshot.field_conditions.side_effect(side, "tailwind") is not None  # type: ignore[arg-type]
                        ),
                        trick_room=trick_room,
                        prior_candidate_count=len((prior_samples or samples).get(mon.entity_id, ())),
                    )
                )
        return tuple(profiles)

    def _profile(
        self,
        mon: PokemonState,
        samples: Sequence[SpeedSample],
        *,
        side: Side,
        tailwind: bool,
        trick_room: bool,
        prior_candidate_count: int,
    ) -> SpeedProfile:
        if not samples:
            return SpeedProfile(
                entity_id=mon.entity_id,
                label=mon.label(),
                side=side,
                slot=mon.slot,
                prior_candidate_count=prior_candidate_count,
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
            prior_candidate_count=prior_candidate_count,
            notes=("observed_speed_order",) if len(samples) < prior_candidate_count else (),
        )


@dataclass(frozen=True)
class _SpeedMods:
    boost_stage: int = 0
    tailwind: bool = False
    paralyzed: bool = False


# Speed multipliers that do not depend on the spread, so one engine sample proves them for every spread.
_CONSTANT_SPEED_ABILITIES: Mapping[str, float] = {
    "swiftswim": 2.0, "chlorophyll": 2.0, "sandrush": 2.0, "slushrush": 2.0, "surgesurfer": 2.0,
    "unburden": 2.0, "quickfeet": 1.5, "slowstart": 0.5,
}
_CONSTANT_SPEED_ITEMS: Mapping[str, float] = {
    "choicescarf": 1.5, "ironball": 0.5, "machobrace": 0.5, "poweranklet": 0.5, "powerband": 0.5,
    "powerbelt": 0.5, "powerbracer": 0.5, "powerlens": 0.5, "powerweight": 0.5,
}


def _constant_speed_multiplier(sample: SpeedSample, mods: "_SpeedMods", species_entry: Mapping[str, Any],
                               candidate: Any) -> float | None:
    """The extra multiplier in ``sample`` if a constant ability/item explains it, else None."""
    known = _apply_speed_mods(sample.stored_spe, mods)
    if sample.effective_spe == known:
        return 1.0
    abilities = {to_id(name) for name in (species_entry.get("abilities") or {}).values()}
    if candidate is not None and getattr(candidate, "ability", None):
        abilities.add(to_id(candidate.ability))
    item = to_id(getattr(candidate, "item", None) or "") if candidate is not None else ""
    item_options = (1.0, _CONSTANT_SPEED_ITEMS[item]) if item in _CONSTANT_SPEED_ITEMS else (1.0,)
    for ability in abilities:
        for ability_mult in (1.0, _CONSTANT_SPEED_ABILITIES.get(ability, 1.0)):
            for item_mult in item_options:
                multiplier = ability_mult * item_mult
                if multiplier != 1.0 and abs(int(known * multiplier) - sample.effective_spe) <= 1:
                    return multiplier
    return None


def _apply_speed_mods(stored: int, mods: _SpeedMods) -> int:
    """Known Speed modifiers at a moment: stages, then paralysis, then Tailwind."""

    value = boosted_stat(max(1, int(stored)), mods.boost_stage)
    if mods.paralyzed:
        value //= 2
    if mods.tailwind:
        value *= 2
    return max(1, value)


def _min_stored_for_effective(target: int, mods: _SpeedMods) -> int:
    lo, hi = 1, 2000
    answer = 2000
    while lo <= hi:
        mid = (lo + hi) // 2
        if _apply_speed_mods(mid, mods) >= target:
            answer = mid
            hi = mid - 1
        else:
            lo = mid + 1
    return answer


def _max_stored_for_effective(target: int, mods: _SpeedMods) -> int:
    lo, hi = 1, 2000
    answer = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if _apply_speed_mods(mid, mods) <= target:
            answer = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return answer


def _mods_from_fact(fact: SpeedOrderFact, *, faster: bool) -> _SpeedMods:
    if faster:
        return _SpeedMods(fact.faster_boost, fact.faster_tailwind, fact.faster_paralyzed)
    return _SpeedMods(fact.slower_boost, fact.slower_tailwind, fact.slower_paralyzed)


def _current_speed_mods(profile: SpeedProfile, snapshot: BattleSnapshot) -> _SpeedMods:
    boost = int(profile.boost_stage or 0)
    tailwind = any(str(item).lower() == "tailwind" for item in profile.modifiers)
    paralyzed = any(str(item).lower() == "paralysis" for item in profile.modifiers)
    mon = snapshot.mons.get(profile.entity_id)
    if mon is not None and mon.boosts.known:
        boost = int((mon.boosts.value or {}).get("spe") or 0)
    if mon is not None and mon.status.known:
        paralyzed = str(mon.status.value or "").lower() in {"par", "paralyze", "paralysis"}
    if snapshot.field_conditions.side_effect(profile.side, "tailwind") is not None:
        tailwind = True
    return _SpeedMods(boost_stage=boost, tailwind=tailwind, paralyzed=paralyzed)


def _stored_bounds(profile: SpeedProfile, cur_mods: _SpeedMods) -> tuple[int, int] | None:
    if profile.raw_speed is not None:
        return (profile.raw_speed, profile.raw_speed)
    if profile.raw_speed_interval is not None:
        return profile.raw_speed_interval
    bounds = profile.bounds
    if bounds is None:
        return None
    return (
        _min_stored_for_effective(bounds[0], cur_mods),
        _max_stored_for_effective(bounds[1], cur_mods),
    )


def _effective_from_stored(
    profile: SpeedProfile,
    new_stored: tuple[int, int],
    cur_mods: _SpeedMods,
    old_stored: tuple[int, int],
) -> tuple[int, int]:
    """Keep Choice Scarf / Unburden / weather abilities that are already in effective Speed."""

    new_known_lo = _apply_speed_mods(new_stored[0], cur_mods)
    new_known_hi = _apply_speed_mods(new_stored[1], cur_mods)
    old_bounds = profile.bounds
    if old_bounds is None:
        return (new_known_lo, new_known_hi)
    old_known_lo = _apply_speed_mods(old_stored[0], cur_mods)
    old_known_hi = _apply_speed_mods(old_stored[1], cur_mods)
    if old_known_lo <= 0 or old_known_hi <= 0:
        return (new_known_lo, new_known_hi)
    return (
        max(1, old_bounds[0] * new_known_lo // old_known_lo),
        max(1, old_bounds[1] * new_known_hi // old_known_hi),
    )


def _replace_speed_bounds(
    profile: SpeedProfile,
    stored: tuple[int, int],
    effective: tuple[int, int],
) -> SpeedProfile:
    stored_lo, stored_hi = stored
    if stored_lo > stored_hi:
        stored_hi = stored_lo
    eff_lo, eff_hi = effective
    if eff_lo > eff_hi:
        eff_hi = eff_lo
    raw = stored_lo if stored_lo == stored_hi else None
    exact = eff_lo == eff_hi
    return replace(
        profile,
        raw_speed=raw,
        raw_speed_interval=None if raw is not None else (stored_lo, stored_hi),
        effective_speed=eff_lo if exact else None,
        effective_speed_interval=None if exact else (eff_lo, eff_hi),
        notes=tuple(dict.fromkeys((*profile.notes, "observed_speed_order"))),
    )


def _species_keys_for_profile(profile: SpeedProfile, snapshot: BattleSnapshot) -> tuple[str, ...]:
    keys: list[str] = []
    mon = snapshot.mons.get(profile.entity_id)
    values = [profile.label]
    if mon is not None:
        values.extend(
            [
                str(mon.base_species.value or ""),
                str(mon.species.value or ""),
                str(mon.display_name or ""),
            ]
        )
    for value in values:
        key = roster_species_key(value)
        if key and key not in keys:
            keys.append(key)
    return tuple(keys)


def _profiles_by_species(
    profiles: Sequence[SpeedProfile], snapshot: BattleSnapshot
) -> dict[str, SpeedProfile]:
    buckets: dict[str, list[SpeedProfile]] = {}
    for profile in profiles:
        for key in _species_keys_for_profile(profile, snapshot):
            buckets.setdefault(key, []).append(profile)
    out: dict[str, SpeedProfile] = {}
    for key, group in buckets.items():
        unique = {item.entity_id: item for item in group}
        if len(unique) == 1:
            out[key] = next(iter(unique.values()))
    return out


def _sample_at_observation(
    sample: SpeedSample,
    observed: _SpeedMods,
    current: _SpeedMods,
) -> int:
    """Translate one candidate's current action Speed to observation-time mods.

    The engine owns item, ability, weather, and rounding behavior.  When the
    recorded stage/status/Tailwind context matches the current one, its exact
    action Speed is used.  Otherwise the known-modifier ratio is applied while
    preserving the engine-derived latent multiplier.  The result is used only
    as a hard candidate compatibility test, never promoted to an observed stat.
    """

    if observed == current:
        return max(1, sample.action_speed)
    current_known = _apply_speed_mods(sample.stored_spe, current)
    observed_known = _apply_speed_mods(sample.stored_spe, observed)
    if current_known <= 0:
        return observed_known
    return max(1, sample.action_speed * observed_known // current_known)


def _bundle_models_profile(context: BundleContext, profile: SpeedProfile) -> bool:
    """Whether this bundle makes a closed numeric claim for one profile."""

    if profile.side == "us":
        return True
    candidate = context.bundle.assignment.get(profile.entity_id)
    return bool(
        candidate is not None
        and candidate.has_spread
        and not candidate.is_unknown_alternative
    )


def _order_confounder_for_bundle(
    context: BundleContext,
    profile: SpeedProfile,
    snapshot: BattleSnapshot,
) -> bool:
    """Whether order can differ from Speed for this entity in this bundle."""

    mon = snapshot.mons.get(profile.entity_id)
    candidate = context.bundle.assignment.get(profile.entity_id)
    item = mon.item.value if mon is not None and mon.item.known else getattr(candidate, "item", None)
    ability = (
        mon.ability.value
        if mon is not None and mon.ability.known
        else getattr(candidate, "ability", None)
    )
    item_id = roster_species_key(item or "")
    ability_id = roster_species_key(ability or "")
    return item_id in _ORDER_CONFOUNDING_ITEMS or ability_id in _ORDER_CONFOUNDING_ABILITIES


def _speed_posterior_contexts(
    snapshot: BattleSnapshot,
    contexts: Sequence[BundleContext],
    samples: Mapping[str, tuple[SpeedSample, ...]],
    profiles: Sequence[SpeedProfile],
) -> tuple[tuple[BundleContext, ...], tuple[str, ...], int, bool, tuple[str, ...]]:
    """Filter closed-world bundles against all usable Speed-order facts."""

    parsed = tuple(
        fact
        for raw in snapshot.observed_speed_order
        if (fact := parse_speed_order_fact(raw)) is not None
    )
    trusted = tuple(fact for fact in parsed if fact.trusted and not fact.confounders)
    notes: list[str] = []
    ignored = len(parsed) - len(trusted)
    if ignored:
        notes.append(f"speed_evidence_ignored:{ignored}:untrusted_or_confounded")
    if not trusted or not contexts:
        return tuple(contexts), (), 0, False, tuple(notes)

    by_species = _profiles_by_species(profiles, snapshot)
    by_bundle: dict[str, dict[str, SpeedSample]] = {}
    for entity_id, entity_samples in samples.items():
        for sample in entity_samples:
            by_bundle.setdefault(sample.bundle_id, {})[entity_id] = sample
    profile_by_id = {profile.entity_id: profile for profile in profiles}

    compatible: set[str] = set()
    rejected: set[str] = set()
    modeled_ids: set[str] = set()
    evaluated_facts: set[int] = set()
    for context in contexts:
        if not context.bundle.assignment or context.bundle.is_unknown_alternative:
            compatible.add(context.bundle_id)
            continue
        modeled_ids.add(context.bundle_id)
        bundle_samples = by_bundle.get(context.bundle_id, {})
        bundle_ok = True
        evaluated = False
        for index, fact in enumerate(trusted):
            faster_profile = by_species.get(roster_species_key(fact.faster))
            slower_profile = by_species.get(roster_species_key(fact.slower))
            if faster_profile is None or slower_profile is None:
                continue
            if not _bundle_models_profile(context, faster_profile) or not _bundle_models_profile(
                context, slower_profile
            ):
                continue
            if _order_confounder_for_bundle(
                context, faster_profile, snapshot
            ) or _order_confounder_for_bundle(context, slower_profile, snapshot):
                continue
            faster_sample = bundle_samples.get(faster_profile.entity_id)
            slower_sample = bundle_samples.get(slower_profile.entity_id)
            if faster_sample is None or slower_sample is None:
                continue
            evaluated = True
            evaluated_facts.add(index)
            faster_now = _current_speed_mods(profile_by_id[faster_profile.entity_id], snapshot)
            slower_now = _current_speed_mods(profile_by_id[slower_profile.entity_id], snapshot)
            faster_value = _sample_at_observation(
                faster_sample, _mods_from_fact(fact, faster=True), faster_now
            )
            slower_value = _sample_at_observation(
                slower_sample, _mods_from_fact(fact, faster=False), slower_now
            )
            agrees = faster_value > slower_value if fact.strict else faster_value >= slower_value
            if not agrees:
                bundle_ok = False
                break
        if not evaluated or bundle_ok:
            compatible.add(context.bundle_id)
        else:
            rejected.add(context.bundle_id)

    unresolved = len(trusted) - len(evaluated_facts)
    if unresolved:
        notes.append(f"speed_evidence_unresolved:{unresolved}")
    retained_modeled = modeled_ids & compatible
    if modeled_ids and evaluated_facts and not retained_modeled:
        notes.append("speed_posterior_contradiction:prior_retained")
        return tuple(contexts), (), len(evaluated_facts), True, tuple(notes)
    if rejected:
        notes.append(f"speed_posterior:{len(contexts) - len(rejected)}/{len(contexts)}_bundles")
    retained = tuple(context for context in contexts if context.bundle_id in compatible)
    return retained, tuple(sorted(rejected)), len(evaluated_facts), False, tuple(notes)


def apply_observed_speed_order(
    profiles: Sequence[SpeedProfile],
    snapshot: BattleSnapshot,
    *,
    trick_room: bool | None = None,
) -> tuple[SpeedProfile, ...]:
    """Conservatively propagate order evidence over interval-only profiles.

    This compatibility helper remains useful for manual interval profiles.  The
    engine-backed path uses the joint bundle posterior above.  A normal observed
    order permits a Speed tie; only ``strict=True`` proves a strict inequality.
    Contradictory evidence keeps the prior bounds and is annotated instead of
    manufacturing a value outside the original interval.

    The recorded fact is ``faster`` had at least as much effective Speed as
    ``slower`` at observation time, after stages / Tailwind / paralysis.
    Trick Room is not a Speed multiplier: a later Trick Room does not drop the
    fact, and the current Trick Room flag only affects action-order display.
    """

    del trick_room  # recorded on each fact; not a gate for applying it
    facts = snapshot.observed_speed_order
    if not facts:
        return tuple(profiles)
    by_species = _profiles_by_species(profiles, snapshot)
    out = {profile.entity_id: profile for profile in profiles}
    for raw in facts:
        fact = parse_speed_order_fact(raw)
        if fact is None:
            continue
        faster = by_species.get(roster_species_key(fact.faster))
        slower = by_species.get(roster_species_key(fact.slower))
        if faster is None or slower is None:
            continue
        faster = out[faster.entity_id]
        slower = out[slower.entity_id]
        fast_now = _current_speed_mods(faster, snapshot)
        slow_now = _current_speed_mods(slower, snapshot)
        fast_stored = _stored_bounds(faster, fast_now)
        slow_stored = _stored_bounds(slower, slow_now)
        if fast_stored is None or slow_stored is None:
            continue
        obs_fast = _mods_from_fact(fact, faster=True)
        obs_slow = _mods_from_fact(fact, faster=False)
        fast_obs_lo = _apply_speed_mods(fast_stored[0], obs_fast)
        fast_obs_hi = _apply_speed_mods(fast_stored[1], obs_fast)
        slow_obs_lo = _apply_speed_mods(slow_stored[0], obs_slow)
        slow_obs_hi = _apply_speed_mods(slow_stored[1], obs_slow)
        delta = 1 if fact.strict else 0
        if fast_obs_hi < slow_obs_lo + delta:
            contradiction = "observed_speed_order_contradiction"
            out[faster.entity_id] = replace(
                faster, notes=tuple(dict.fromkeys((*faster.notes, contradiction)))
            )
            out[slower.entity_id] = replace(
                slower, notes=tuple(dict.fromkeys((*slower.notes, contradiction)))
            )
            continue
        new_fast_obs_lo = max(fast_obs_lo, slow_obs_lo + delta)
        new_slow_obs_hi = min(slow_obs_hi, fast_obs_hi - delta)
        new_fast_lo = _min_stored_for_effective(new_fast_obs_lo, obs_fast)
        new_fast_lo = max(fast_stored[0], new_fast_lo)
        new_fast_hi = fast_stored[1]
        if new_fast_lo > new_fast_hi:
            continue
        new_slow_hi = _max_stored_for_effective(new_slow_obs_hi, obs_slow)
        new_slow_hi = min(slow_stored[1], new_slow_hi)
        new_slow_lo = slow_stored[0]
        if new_slow_lo > new_slow_hi:
            continue
        if (
            new_fast_lo == fast_stored[0]
            and new_fast_hi == fast_stored[1]
            and new_slow_lo == slow_stored[0]
            and new_slow_hi == slow_stored[1]
        ):
            if new_fast_obs_lo <= fast_obs_lo and new_slow_obs_hi >= slow_obs_hi:
                continue
        out[faster.entity_id] = _replace_speed_bounds(
            faster,
            (new_fast_lo, new_fast_hi),
            _effective_from_stored(faster, (new_fast_lo, new_fast_hi), fast_now, fast_stored),
        )
        out[slower.entity_id] = _replace_speed_bounds(
            slower,
            (new_slow_lo, new_slow_hi),
            _effective_from_stored(slower, (new_slow_lo, new_slow_hi), slow_now, slow_stored),
        )
        by_species[roster_species_key(fact.faster)] = out[faster.entity_id]
        by_species[roster_species_key(fact.slower)] = out[slower.entity_id]
    return tuple(out[profile.entity_id] for profile in profiles)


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
