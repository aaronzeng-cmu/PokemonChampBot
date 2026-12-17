"""Damage evaluation: roll ladders per candidate, aggregated honestly.

The calculator interface is deliberately thin (:class:`DamageCalculator`) so the
engine behind it can be replaced without touching the aggregation rules, which
are the part that is easy to get subtly wrong:

* A candidate bundle assigns sets to a *whole* opposing side at once, because
  abilities such as Beads of Ruin change what the partner's attack does. Mixing
  per-Pokémon favourites would produce a board nobody is playing.
* Displayed opposing HP is re-derived per candidate: the same percentage means a
  different HP interval behind a different maximum HP.
* A KO claim records the scope it holds in. "Every modelled candidate dies on
  every roll" is not "guaranteed", because the unlisted-set alternative stays.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Protocol, Sequence

from .contracts import (
    FACTUAL_PROVENANCE,
    BattleSnapshot,
    CandidateBundle,
    OBSERVED_ONLY_BUNDLE,
    PokemonState,
    SetCandidate,
)
from .dex import ChampionsDex, to_id
from .engine.client import ChampionsEngine, EngineError, EngineTimeout, EngineUnavailable
from .engine.context import BundleContext, ContextBuilder, EngineContextHandle
from .results import (
    Assumption,
    CandidateDamage,
    CoverageUnit,
    Feasibility,
    KoAssessment,
    MoveDamageResult,
    RollDistribution,
    TargetScope,
    envelope,
)
from .stats import HpInterval, hp_interval_exact
from .calculation_receipts import QueryCalculation, canonical


@dataclass(frozen=True)
class DamageQuery:
    """One attacker/move/target question."""

    attacker_id: str
    target_id: str
    move: str
    query_id: str = ""
    spread_hit: bool | None = None
    helping_hand: bool = False
    attacker_label: str = ""
    target_label: str = ""

    @property
    def key(self) -> str:
        return self.query_id or f"{self.attacker_id}|{self.move}|{self.target_id}"


class DamageCalculator(Protocol):
    """What the aggregation layer needs from any calculation engine."""

    def open_context(
        self,
        snapshot: BattleSnapshot,
        *,
        own_sets: Mapping[str, Mapping[str, Any]] | None = ...,
        candidates: Mapping[str, SetCandidate] | None = ...,
        hp_preference: str = ...,
    ) -> EngineContextHandle: ...

    def close_context(self, handle: EngineContextHandle) -> None: ...

    def raw_damage(
        self, handle: EngineContextHandle, queries: Sequence[DamageQuery]
    ) -> Mapping[str, Mapping[str, Any]]: ...


class ShowdownDamageCalculator:
    """:class:`DamageCalculator` backed by the pinned Champions simulator."""

    def __init__(self, engine: ChampionsEngine, dex: ChampionsDex):
        self.engine = engine
        self.dex = dex
        self.builder = ContextBuilder(dex)

    def open_context(
        self,
        snapshot: BattleSnapshot,
        *,
        own_sets: Mapping[str, Mapping[str, Any]] | None = None,
        candidates: Mapping[str, SetCandidate] | None = None,
        hp_preference: str = "high",
    ) -> EngineContextHandle:
        payload, assumptions, unsupported = self.builder.build(
            snapshot, own_sets=own_sets, candidates=candidates, hp_preference=hp_preference
        )
        result = self.engine.create_context(payload)
        return EngineContextHandle(
            context_id=int(result["context_id"]),
            generation=self.engine.generation,
            input_fingerprint=snapshot.context_fingerprint(),
            entities=result.get("entities") or {},
            field_report=result.get("field") or {},
            warnings=tuple(result.get("warnings") or ()),
            unsupported=tuple(result.get("unsupported") or ()) + tuple({"code": code} for code in unsupported),
            assumptions=assumptions,
            payload_json=canonical(payload),
        )

    def close_context(self, handle: EngineContextHandle) -> None:
        if handle.is_valid_for(self.engine.generation):
            self.engine.release_context(handle.context_id)

    def raw_damage(
        self, handle: EngineContextHandle, queries: Sequence[DamageQuery]
    ) -> Mapping[str, Mapping[str, Any]]:
        if not handle.is_valid_for(self.engine.generation):
            raise EngineUnavailable("Engine restarted; this context handle is stale")
        payload = [
            {
                "query_id": query.key,
                "attacker": query.attacker_id,
                "target": query.target_id,
                "move": query.move,
                "spread_hit": query.spread_hit,
                "helping_hand": query.helping_hand,
            }
            for query in queries
        ]
        return {
            str(result.get("query_id")): result
            for result in self.engine.damage(handle.context_id, payload)
        }


def target_hp_interval(mon: PokemonState | None, engine_max_hp: int | None) -> HpInterval | None:
    """The target's HP interval under this candidate's maximum HP.

    A displayed 62% means different HP behind 130 maximum than behind 218, so the
    percentage is re-inverted per candidate instead of being cached as a value.
    """
    if mon is None:
        return hp_interval_exact(engine_max_hp, engine_max_hp) if engine_max_hp else None
    interval = mon.hp_interval(engine_max_hp)
    if interval is not None:
        return interval
    return hp_interval_exact(engine_max_hp, engine_max_hp) if engine_max_hp else None


def _feasibility_from_engine(raw: Mapping[str, Any]) -> Feasibility:
    payload = raw.get("feasibility") or {}
    return Feasibility(
        type_immune=bool(raw.get("type_immune")),
        ability_immune=bool(payload.get("ability_immune")),
        immune_reason=str(raw.get("immune_reason") or ""),
        protect_available=bool(payload.get("protect_available")),
        protect_active=bool(payload.get("protect_active")),
        breaks_protect=bool(payload.get("breaks_protect")),
        substitute_present=bool(payload.get("substitute_present")),
        accuracy=raw.get("accuracy"),
        priority_block_candidates=tuple(
            str(entry.get("ability")) for entry in payload.get("priority_block_candidates") or ()
        ),
        redirect_candidates=tuple(
            str(entry.get("ability")) for entry in payload.get("redirect_candidates") or ()
        ),
        survival_modifiers=tuple(
            str(entry.get("id")) for entry in payload.get("survival_modifiers") or ()
        ),
        unmodeled_intercepts=tuple(
            f"{entry.get('holder')}:{entry.get('id')}" for entry in payload.get("unmodeled_intercepts") or ()
        ),
        notes=tuple(str(entry.get("code")) for entry in payload.get("notes") or ()),
    )


def _candidate_damage(
    bundle: CandidateBundle,
    raw: Mapping[str, Any],
    target: PokemonState | None,
    target_entity_id: str,
    query: DamageQuery | None = None,
) -> CandidateDamage:
    engine_max_hp = raw.get("target_max_hp")
    hp = target_hp_interval(target, int(engine_max_hp) if engine_max_hp else None)
    rolls = tuple(int(value) for value in (raw.get("rolls") or ()) if value is not None)
    crit_rolls = tuple(int(value) for value in (raw.get("crit_rolls") or ()) if value is not None)
    max_hp = int(engine_max_hp) if engine_max_hp else (hp.max_hp if hp else 0)
    distribution = RollDistribution(rolls, max_hp) if rolls and max_hp else None
    crit_distribution = RollDistribution(crit_rolls, max_hp) if crit_rolls and max_hp else None

    best = worst = 0.0
    if distribution and hp:
        best = distribution.ko_fraction(hp.low)
        worst = distribution.ko_fraction(hp.high)

    candidate = bundle.assignment.get(target_entity_id)
    notes = list(bundle.notes)
    notes.extend(str(entry.get("code")) for entry in raw.get("notes") or ())
    return CandidateDamage(
        candidate_id=bundle.bundle_id,
        candidate_label=(candidate.describe() if candidate else bundle.label),
        provenance=bundle.provenance,
        distribution=distribution,
        crit_distribution=crit_distribution,
        target_hp=hp,
        ko_fraction_best_case=best,
        ko_fraction_worst_case=worst,
        weight=bundle.weight if bundle.has_defensible_weight else None,
        immune=bool(raw.get("immune")),
        notes=tuple(dict.fromkeys(notes)),
        calculation=QueryCalculation(canonical({
            "query_id": query.key, "attacker": query.attacker_id, "target": query.target_id,
            "move": query.move, "spread_hit": query.spread_hit, "helping_hand": query.helping_hand,
        }), canonical({**raw, "mechanic_notes": [str(entry.get("code")) for entry in raw.get("notes") or ()]})) if query is not None else None,
    )


def _coverage_unit(bundles: Sequence[CandidateBundle]) -> CoverageUnit:
    modeled = [bundle for bundle in bundles if not bundle.is_unknown_alternative]
    if not modeled:
        return "none"
    if all(bundle.has_defensible_weight for bundle in modeled):
        return "joint_pairs"
    return "candidates"


def _target_scope(dex: ChampionsDex | None, move: object, *, is_spread: bool) -> TargetScope:
    if dex is None:
        return "spread" if is_spread else "unknown"
    scope = dex.target_scope_for(move)
    if is_spread and scope in ("single", "unknown"):
        return "spread"
    return scope


def _coverage_for(bundles: Sequence[CandidateBundle], target_id: str) -> float:
    """How much of the opponent's possibility space the bundles actually cover.

    When bundles carry real usage frequencies, coverage is the population mass
    they account for — which is the honest number, because the ten published
    spreads for a popular Pokémon can be well under half of what it runs.
    Otherwise it falls back to the share of bundles that supplied a spread at all.
    """
    modeled = [bundle for bundle in bundles if not bundle.is_unknown_alternative]
    if not modeled:
        return 0.0
    if all(bundle.has_defensible_weight for bundle in modeled):
        return min(1.0, sum(float(bundle.weight or 0.0) for bundle in modeled))
    with_spread = sum(
        1.0
        for bundle in modeled
        if (bundle.assignment.get(target_id) or SetCandidate("", "")).has_spread
    )
    return with_spread / len(modeled)


def _ko_assessment(
    candidates: Sequence[CandidateDamage],
    bundles: Sequence[CandidateBundle],
    feasibility: Feasibility,
    *,
    unknown_retained: bool,
    coverage: float,
) -> KoAssessment:
    modeled = [
        (candidate, bundle)
        for candidate, bundle in zip(candidates, bundles)
        if candidate.distribution is not None and not bundle.is_unknown_alternative
    ]
    if not modeled:
        return KoAssessment(
            possible=False,
            candidate_count=0,
            candidate_coverage=coverage,
            coverage_unit=_coverage_unit(bundles),
            unknown_alternative_retained=unknown_retained,
            conditions=feasibility.caveats(),
        )

    possible = any(candidate.ko_fraction_best_case > 0 for candidate, _ in modeled)
    kills_every_roll = all(candidate.ko_fraction_worst_case >= 1.0 for candidate, _ in modeled)
    conditions = list(feasibility.caveats())
    # A KO that holds across every modelled candidate is still not guaranteed
    # while those candidates leave part of the opponent's space unaccounted for,
    # so the claim is withheld and the specific reason is named.
    guaranteed = kills_every_roll and coverage >= 1.0
    if kills_every_roll and coverage < 1.0:
        if any(bundle.has_defensible_weight for _, bundle in modeled):
            # Coverage is real population mass here, so name it.
            conditions.append(
                f"holds for the {100.0 * coverage:.0f}% of observed spreads modelled; "
                "bulkier sets are not excluded"
            )
        elif coverage > 0.0:
            conditions.append("holds for the modelled candidate sets only")
        else:
            conditions.append("assumes minimum defensive investment; no candidate spread available")

    probability: float | None = None
    basis: str = "none"
    if len(modeled) == 1:
        probability = modeled[0][0].ko_fraction_worst_case
        basis = "single_candidate"
    elif all(bundle.has_defensible_weight for _, bundle in modeled):
        total = sum(float(bundle.weight or 0.0) for _, bundle in modeled)
        if total > 0:
            probability = sum(
                float(bundle.weight or 0.0) * candidate.ko_fraction_worst_case
                for candidate, bundle in modeled
            ) / total
            basis = "weighted_candidates"

    return KoAssessment(
        possible=possible,
        guaranteed_across_candidates=guaranteed,
        probability=probability,
        probability_basis=basis,  # type: ignore[arg-type]
        candidate_count=len(modeled),
        candidate_coverage=coverage,
        coverage_unit=_coverage_unit(bundles),
        unknown_alternative_retained=unknown_retained,
        conditions=tuple(dict.fromkeys(conditions)),
    )


@dataclass(frozen=True)
class DamageBatch:
    """Damage results plus the assumptions and gaps that produced them."""

    results: tuple[MoveDamageResult, ...] = ()
    assumptions: tuple[Assumption, ...] = ()
    unsupported: tuple[str, ...] = ()


class DamageService:
    """Evaluate a batch of queries across candidate bundles."""

    def __init__(self, calculator: DamageCalculator, dex: ChampionsDex):
        self.calculator = calculator
        self.dex = dex

    def open_contexts(
        self,
        snapshot: BattleSnapshot,
        bundles: Sequence[CandidateBundle],
        *,
        own_sets: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> tuple[tuple[BundleContext, ...], tuple[str, ...]]:
        """One engine context per bundle, reused by speed and damage alike."""
        contexts: list[BundleContext] = []
        failures: list[str] = []
        for bundle in bundles or (OBSERVED_ONLY_BUNDLE,):
            try:
                handle = self.calculator.open_context(
                    snapshot, own_sets=own_sets, candidates=bundle.assignment
                )
            except (EngineError, EngineTimeout, EngineUnavailable) as exc:
                failures.append(f"engine_unavailable:{bundle.bundle_id}:{exc}")
                continue
            contexts.append(BundleContext(bundle=bundle, handle=handle))
        return tuple(contexts), tuple(failures)

    def close_contexts(self, contexts: Sequence[BundleContext]) -> None:
        for context in contexts:
            self.calculator.close_context(context.handle)

    def evaluate(
        self,
        snapshot: BattleSnapshot,
        queries: Sequence[DamageQuery],
        *,
        bundles: Sequence[CandidateBundle] = (OBSERVED_ONLY_BUNDLE,),
        own_sets: Mapping[str, Mapping[str, Any]] | None = None,
        selected_bundle_id: str = "",
    ) -> DamageBatch:
        """Open contexts, evaluate, and release them again."""
        contexts, failures = self.open_contexts(snapshot, tuple(bundles), own_sets=own_sets)
        try:
            batch = self.evaluate_in_contexts(
                snapshot, queries, contexts, selected_bundle_id=selected_bundle_id
            )
        finally:
            self.close_contexts(contexts)
        return replace(batch, unsupported=tuple(dict.fromkeys(batch.unsupported + failures)))

    def evaluate_in_contexts(
        self,
        snapshot: BattleSnapshot,
        queries: Sequence[DamageQuery],
        contexts: Sequence[BundleContext],
        *,
        selected_bundle_id: str = "",
    ) -> DamageBatch:
        """Damage results for already-open contexts."""
        if not queries or not contexts:
            return DamageBatch()
        assumptions: list[Assumption] = []
        unsupported: list[str] = []
        per_bundle: list[tuple[CandidateBundle, Mapping[str, Mapping[str, Any]]]] = []
        # Per-Pokémon assumptions are reported for the bundle whose numbers are on
        # screen. The alternatives are summarised by their own bundle assumption,
        # so a four-candidate panel does not repeat every spread four times.
        selected_index = next(
            (
                index
                for index, context in enumerate(contexts)
                if context.bundle_id == selected_bundle_id
            ),
            0,
        )

        for index, context in enumerate(contexts):
            if index == selected_index:
                assumptions.extend(context.handle.assumptions)
            unsupported.extend(context.handle.unsupported_codes())
            try:
                per_bundle.append(
                    (context.bundle, self.calculator.raw_damage(context.handle, queries))
                )
            except (EngineError, EngineTimeout, EngineUnavailable) as exc:
                unsupported.append(f"engine_unavailable:{context.bundle.bundle_id}:{exc}")

        if not per_bundle:
            return DamageBatch(
                assumptions=tuple(assumptions), unsupported=tuple(dict.fromkeys(unsupported))
            )

        # A candidate set is compatible, never confirmed: the unlisted-build
        # alternative stays on the table unless every bundle is built from facts.
        bundles = tuple(context.bundle for context in contexts)
        unknown_retained = not all(
            bundle.provenance in FACTUAL_PROVENANCE for bundle in bundles
        )
        results: list[MoveDamageResult] = []
        for query in queries:
            result = self._aggregate(
                snapshot, query, per_bundle, selected_bundle_id, unknown_retained
            )
            if result is not None:
                results.append(result)
                unsupported.extend(result.unsupported)
        return DamageBatch(
            results=tuple(results),
            assumptions=tuple(assumptions),
            unsupported=tuple(dict.fromkeys(unsupported)),
        )

    def _aggregate(
        self,
        snapshot: BattleSnapshot,
        query: DamageQuery,
        per_bundle: Sequence[tuple[CandidateBundle, Mapping[str, Mapping[str, Any]]]],
        selected_bundle_id: str,
        unknown_retained: bool,
    ) -> MoveDamageResult | None:
        target = snapshot.mons.get(query.target_id)
        attacker = snapshot.mons.get(query.attacker_id)
        candidates: list[CandidateDamage] = []
        bundles: list[CandidateBundle] = []
        head: Mapping[str, Any] | None = None
        unsupported: list[str] = []

        for bundle, raw_by_query in per_bundle:
            raw = raw_by_query.get(query.key)
            if raw is None:
                unsupported.append(f"missing_result:{query.key}:{bundle.bundle_id}")
                continue
            if raw.get("error"):
                error = raw["error"]
                unsupported.append(f"query_failed:{error.get('code')}:{error.get('message')}")
                continue
            head = head or raw
            candidates.append(_candidate_damage(bundle, raw, target, query.target_id, query))
            bundles.append(bundle)
            unsupported.extend(str(entry.get("code")) for entry in raw.get("unsupported") or ())

        if head is None:
            return MoveDamageResult(
                attacker_id=query.attacker_id,
                attacker_label=query.attacker_label or (attacker.label() if attacker else query.attacker_id),
                target_id=query.target_id,
                target_label=query.target_label or (target.label() if target else query.target_id),
                move_id=to_id(query.move),
                move_label=str(query.move),
                target_scope=_target_scope(self.dex, query.move, is_spread=False),
                unsupported=tuple(dict.fromkeys(unsupported)) or ("no_engine_result",),
            )

        feasibility = _feasibility_from_engine(head)
        coverage = _coverage_for(bundles, query.target_id)

        selected_index = 0
        for index, bundle in enumerate(bundles):
            if bundle.bundle_id == selected_bundle_id:
                selected_index = index
                break
        selected = candidates[selected_index] if candidates else None

        return MoveDamageResult(
            attacker_id=query.attacker_id,
            attacker_label=query.attacker_label or (attacker.label() if attacker else query.attacker_id),
            target_id=query.target_id,
            target_label=query.target_label or (target.label() if target else query.target_id),
            move_id=str(head.get("move") or to_id(query.move)),
            move_label=str(head.get("move_name") or query.move),
            category=str(head.get("category") or ""),
            move_type=str(head.get("move_type") or ""),
            base_power=head.get("base_power") or head.get("static_base_power"),
            type_effectiveness=head.get("type_effectiveness"),
            is_spread=bool(head.get("is_spread")),
            target_scope=_target_scope(self.dex, query.move, is_spread=bool(head.get("is_spread"))),
            selected=selected,
            candidates=tuple(candidates),
            envelope_percent=envelope([candidate.distribution for candidate in candidates]),
            ko=_ko_assessment(
                candidates,
                bundles,
                feasibility,
                unknown_retained=unknown_retained,
                coverage=coverage,
            ),
            feasibility=feasibility,
            status_move=bool(head.get("status_move")),
            unsupported=tuple(dict.fromkeys(unsupported)),
            notes=tuple(str(entry.get("code")) for entry in head.get("notes") or ()),
        )


def queries_for_attacker(
    attacker: PokemonState,
    targets: Sequence[PokemonState],
    moves: Sequence[str],
    *,
    helping_hand: bool = False,
) -> tuple[DamageQuery, ...]:
    """The move-by-target grid for one attacker."""
    out: list[DamageQuery] = []
    for move in moves:
        for target in targets:
            out.append(
                DamageQuery(
                    attacker_id=attacker.entity_id,
                    target_id=target.entity_id,
                    move=move,
                    attacker_label=attacker.label(),
                    target_label=target.label(),
                    helping_hand=helping_hand,
                )
            )
    return tuple(out)
