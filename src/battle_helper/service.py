"""Snapshot orchestration: one input board in, one analysis snapshot out.

The service owns the ordering that keeps results honest:

1. Pick the candidate bundles to calculate with — matched public teams if any,
   metagame fallback if not, observed values only when neither exists.
2. Open one engine context per bundle and reuse it for speed and damage alike.
3. Build the speed view, the outgoing grid, the incoming threats and the survival
   summary from those same contexts, so every panel describes one board.
4. Attach the assumptions, unsupported cases and staleness that the numbers
   depend on, and stamp the input sequence and fingerprint so a late result can
   be discarded instead of drawn over a board that has moved on.

Nothing here reads the game or sends input. The service is given snapshots.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

from config.settings import (
    BATTLE_HELPER_LATENCY_BUDGET_MS,
    BATTLE_HELPER_MAX_SNAPSHOT_AGE_NS,
)
from config.regulation import REGULATION

from .contracts import (
    BattleSnapshot,
    CandidateBundle,
    OBSERVED_ONLY_BUNDLE,
    PokemonState,
    Provenance,
    TeamHypothesis,
)
from .damage import DamageQuery, DamageService, ShowdownDamageCalculator, queries_for_attacker
from .dex import ChampionsDex, get_dex, to_id
from .engine import BundleContext, ChampionsEngine
from .engine.client import EngineError, EngineTimeout, EngineUnavailable
from .engine.context import own_moves_for
from .providers.champions_battle_data import (
    MEGA_STONE_USAGE_THRESHOLD,
    ChampionsBattleDataProvider,
    load_champions_battle_data,
)
from .providers.pikalytics import MetaProvider, load_pikalytics
from .results import (
    AnalysisSnapshot,
    Assumption,
    ConditionSummary,
    IncomingThreatResult,
    MoveDamageResult,
    SpeedView,
    SurvivalEstimate,
    ThreatKind,
)
from .speed import SpeedService
from .team_index import (
    TeamIndex,
    battle_data_bundles,
    bundles_from_hypotheses,
    build_team_index,
    constraints_from_snapshot,
    match_teams,
    meta_bundles,
)
from .calculation_receipts import build_inputs

# Abilities whose presence on the field implies a condition we should have seen.
_WEATHER_ABILITIES: Mapping[str, str] = {
    "drought": "sunnyday",
    "drizzle": "raindance",
    "sandstream": "sandstorm",
    "snowwarning": "snowscape",
    "orichalcumpulse": "sunnyday",
    "hadronengine": "electricterrain",
    "grassysurge": "grassyterrain",
    "mistysurge": "mistyterrain",
    "electricsurge": "electricterrain",
    "psychicsurge": "psychicterrain",
}

_CONDITION_LABELS: Mapping[str, str] = {
    "sunnyday": "Sun",
    "raindance": "Rain",
    "sandstorm": "Sandstorm",
    "snowscape": "Snow",
    "snow": "Snow",
    "grassyterrain": "Grassy Terrain",
    "mistyterrain": "Misty Terrain",
    "electricterrain": "Electric Terrain",
    "psychicterrain": "Psychic Terrain",
    "trickroom": "Trick Room",
    "gravity": "Gravity",
    "tailwind": "Tailwind",
    "reflect": "Reflect",
    "lightscreen": "Light Screen",
    "auroraveil": "Aurora Veil",
    "safeguard": "Safeguard",
    "spikes": "Spikes",
    "toxicspikes": "Toxic Spikes",
    "stealthrock": "Stealth Rock",
    "stickyweb": "Sticky Web",
}


@dataclass(frozen=True)
class HelperConfig:
    """Bounds on what one analysis is allowed to cost."""

    max_bundles: int = 4
    # Speed evidence must see more than the four builds shown in the damage UI.
    # Otherwise an uncommon fast spread can be truncated before an observed
    # action order gets the chance to eliminate the common slow spreads.
    max_inference_bundles: int = 24
    max_meta_spreads_per_species: int = 10
    max_incoming_candidate_moves: int = 4
    include_meta_fallback: bool = True
    include_public_teams: bool = True
    mega_stone_usage_threshold: float = MEGA_STONE_USAGE_THRESHOLD
    max_snapshot_age_ns: int = BATTLE_HELPER_MAX_SNAPSHOT_AGE_NS
    latency_budget_ms: float = BATTLE_HELPER_LATENCY_BUDGET_MS
    selected_bundle_id: str = ""


@dataclass
class HelperState:
    """Session state the UI mutates: selections, pins and corrections."""

    selected_bundle_id: str = ""
    pinned_hypothesis_id: str = ""
    rejected_hypothesis_ids: tuple[str, ...] = ()
    frozen: bool = False


@dataclass(frozen=True)
class IncomingBatch:
    """Incoming threats plus what they assumed and could not model."""

    threats: tuple[IncomingThreatResult, ...] = ()
    assumptions: tuple[Assumption, ...] = ()
    unsupported: tuple[str, ...] = ()


def _select_analysis_contexts(
    contexts: Sequence[BundleContext],
    *,
    selected_bundle_id: str,
    limit: int,
) -> tuple[BundleContext, ...]:
    """Cap the posterior without dropping an explicitly selected candidate."""
    if limit <= 0 or len(contexts) <= limit:
        return tuple(contexts)
    chosen = list(contexts[:limit])
    selected = next(
        (context for context in contexts if context.bundle_id == selected_bundle_id),
        None,
    )
    if selected is not None and all(context.bundle_id != selected.bundle_id for context in chosen):
        chosen[-1] = selected
    return tuple(chosen)


class BattleHelperService:
    """Builds :class:`AnalysisSnapshot` objects from board snapshots."""

    def __init__(
        self,
        *,
        engine: ChampionsEngine | None = None,
        dex: ChampionsDex | None = None,
        team_index: TeamIndex | None = None,
        meta: MetaProvider | None = None,
        battle_data: ChampionsBattleDataProvider | None = None,
        config: HelperConfig | None = None,
        clock=time.monotonic_ns,
    ):
        self.dex = dex or get_dex()
        self.engine = engine or ChampionsEngine(format_id=self.dex.format_id)
        if getattr(self.engine, "format_id", self.dex.format_id) != self.dex.format_id:
            raise ValueError("Helper engine and dex formats differ")
        self.config = config or HelperConfig()
        self.clock = clock
        singles = self.dex.format_id == REGULATION.singles_format
        if meta is not None:
            self.meta = meta
        elif singles:
            self.meta = None
        elif self.config.include_meta_fallback or self.config.include_public_teams:
            self.meta = load_pikalytics()
        else:
            self.meta = MetaProvider({})
        if battle_data is not None:
            self.battle_data = battle_data
        elif not self.config.include_meta_fallback:
            self.battle_data = None if singles else ChampionsBattleDataProvider({})
        else:
            self.battle_data = load_champions_battle_data(battle_format="Singles" if singles else "Doubles")
        if not self.config.include_public_teams:
            self.team_index = TeamIndex(version="disabled")
        elif team_index is not None:
            self.team_index = team_index
        elif singles:
            self.team_index = TeamIndex(version="singles-no-public-teams")
        else:
            self.team_index = build_team_index(self.dex, meta=self.meta)
        if self.battle_data is not None and self.battle_data.format != ("Singles" if singles else "Doubles"):
            raise ValueError("Helper battle-data cache has the wrong format")
        self.calculator = ShowdownDamageCalculator(self.engine, self.dex)
        self.damage = DamageService(self.calculator, self.dex)
        self.speed = SpeedService(self.engine, dex=self.dex)
        self.state = HelperState(selected_bundle_id=self.config.selected_bundle_id)

    def set_battle_data(self, provider: ChampionsBattleDataProvider | None) -> None:
        """Install a detached cache snapshot at a safe battle boundary."""
        expected = "Singles" if self.dex.format_id == REGULATION.singles_format else "Doubles"
        if provider is not None and provider.format != expected:
            raise ValueError("Helper battle-data cache has the wrong format")
        self.battle_data = provider

    # --- candidate selection ------------------------------------------------

    def hypotheses_for(self, snapshot: BattleSnapshot) -> tuple[TeamHypothesis, ...]:
        if not self.config.include_public_teams:
            return ()
        preview = tuple(snapshot.preview_roster.get("them", ()))
        constraints = constraints_from_snapshot(snapshot, self.dex)
        if not preview and not constraints:
            return ()
        hypotheses = match_teams(self.team_index, preview, constraints, dex=self.dex)
        if self.state.rejected_hypothesis_ids:
            hypotheses = tuple(
                item for item in hypotheses if item.hypothesis_id not in self.state.rejected_hypothesis_ids
            )
        if self.state.pinned_hypothesis_id:
            pinned = [item for item in hypotheses if item.hypothesis_id == self.state.pinned_hypothesis_id]
            others = [item for item in hypotheses if item.hypothesis_id != self.state.pinned_hypothesis_id]
            hypotheses = tuple(pinned + others)
        return hypotheses

    def bundles_for(
        self, snapshot: BattleSnapshot, hypotheses: Sequence[TeamHypothesis]
    ) -> tuple[CandidateBundle, ...]:
        """Candidate pool to constrain with evidence, in prior order.

        This pool is intentionally wider than ``max_bundles``. Speed inference
        runs over it first; only then is the posterior capped for the more
        expensive damage calculations and for display.

        The sources are used as coherent modes rather than mixed, because their
        weights mean different things and combining them would destroy both:

        1. A public team whose whole six-species roster matches is the strongest
           evidence available and carries real correlations between its members,
           so it wins outright when present.
        2. Otherwise, in-game spread frequencies are preferred, because they are
           the only source whose weights support a real KO probability.
        3. Otherwise the Pikalytics marginal/featured fallback, unweighted.
        4. Otherwise observed values only, which is a bound, not an estimate.
        """
        exact = [item for item in hypotheses if item.match_category == "exact_roster"]
        if exact:
            bundles = list(
                bundles_from_hypotheses(
                    exact,
                    snapshot,
                    dex=self.dex,
                    limit=self.config.max_inference_bundles,
                )
            )
            if bundles:
                return tuple(bundles[: self.config.max_inference_bundles])

        if self.config.include_meta_fallback:
            weighted = battle_data_bundles(
                snapshot,
                self.battle_data,
                dex=self.dex,
                max_bundles=self.config.max_inference_bundles,
                spreads_per_species=self.config.max_meta_spreads_per_species,
                mega_stone_threshold=self.config.mega_stone_usage_threshold,
            )
            if weighted:
                return weighted

        bundles = list(
            bundles_from_hypotheses(
                hypotheses,
                snapshot,
                dex=self.dex,
                limit=self.config.max_inference_bundles,
            )
        )
        if self.config.include_meta_fallback and not any(
            all(candidate.has_spread for candidate in bundle.assignment.values())
            for bundle in bundles
        ):
            bundles.extend(meta_bundles(snapshot, self.meta, dex=self.dex))
        if not bundles:
            return (OBSERVED_ONLY_BUNDLE,)
        return tuple(bundles[: self.config.max_inference_bundles])

    # --- analysis -----------------------------------------------------------

    def analyze(
        self,
        snapshot: BattleSnapshot,
        *,
        own_sets: Mapping[str, Mapping[str, Any]] | None = None,
        bundles: Sequence[CandidateBundle] | None = None,
        hypotheses: Sequence[TeamHypothesis] | None = None,
    ) -> AnalysisSnapshot:
        if snapshot.format_id != self.dex.format_id:
            raise ValueError(f"Battle format {snapshot.format_id} does not match helper data {self.dex.format_id}")
        if self.dex.format_id == REGULATION.singles_format and any(
            len(snapshot.actives_for(side)) > 1 for side in ("us", "them")
        ):
            raise ValueError("Singles helper received multiple active Pokémon on one side")
        started = time.perf_counter()
        timings: dict[str, float] = {}
        resolved_hypotheses = tuple(hypotheses) if hypotheses is not None else self.hypotheses_for(snapshot)
        timings["match_ms"] = (time.perf_counter() - started) * 1000.0

        resolved_bundles = (
            tuple(bundles) if bundles is not None else self.bundles_for(snapshot, resolved_hypotheses)
        )
        selected = self.state.selected_bundle_id or (
            resolved_bundles[0].bundle_id if resolved_bundles else ""
        )

        mark = time.perf_counter()
        contexts, failures = self.damage.open_contexts(snapshot, resolved_bundles, own_sets=own_sets)
        timings["context_ms"] = (time.perf_counter() - mark) * 1000.0
        analysis_contexts = contexts
        retained_bundles = resolved_bundles

        assumptions: list[Assumption] = []
        unsupported: list[str] = list(failures)
        speed_view = SpeedView()
        outgoing: tuple[MoveDamageResult, ...] = ()
        incoming_results: tuple[IncomingThreatResult, ...] = ()
        degraded = False
        calculation_inputs = None
        try:
            mark = time.perf_counter()
            speed_inference = self.speed.infer(snapshot, contexts)
            speed_view = speed_inference.view
            analysis_contexts = _select_analysis_contexts(
                speed_inference.contexts,
                selected_bundle_id=selected,
                limit=self.config.max_bundles,
            )
            speed_view = replace(
                speed_view,
                analyzed_bundle_ids=tuple(context.bundle_id for context in analysis_contexts),
            )
            retained_bundles = tuple(context.bundle for context in analysis_contexts)
            if analysis_contexts and selected not in {item.bundle_id for item in analysis_contexts}:
                selected = analysis_contexts[0].bundle_id
            timings["speed_ms"] = (time.perf_counter() - mark) * 1000.0

            mark = time.perf_counter()
            outgoing_batch = self.damage.evaluate_in_contexts(
                snapshot,
                self._outgoing_queries(snapshot, own_sets),
                analysis_contexts,
                selected_bundle_id=selected,
            )
            timings["outgoing_ms"] = (time.perf_counter() - mark) * 1000.0

            mark = time.perf_counter()
            incoming_batch = self._incoming(snapshot, analysis_contexts, selected)
            timings["incoming_ms"] = (time.perf_counter() - mark) * 1000.0

            assumptions.extend(outgoing_batch.assumptions)
            assumptions.extend(incoming_batch.assumptions)
            unsupported.extend(outgoing_batch.unsupported)
            unsupported.extend(incoming_batch.unsupported)
            outgoing = outgoing_batch.results
            incoming_results = incoming_batch.threats
        except (EngineError, EngineTimeout, EngineUnavailable) as exc:
            # A dead or slow engine must produce a visibly empty panel, never a
            # crash and never yesterday's numbers presented as current.
            degraded = True
            unsupported.append(f"engine_failed:{type(exc).__name__}:{exc}")
        finally:
            self.damage.close_contexts(contexts)

        survival = self._survival(snapshot, incoming_results)
        conditions = self._conditions(snapshot)
        assumptions.extend(self._condition_assumptions(snapshot))
        assumptions.extend(self._speed_posterior_assumptions(speed_view))
        assumptions.extend(self._candidate_assumptions(retained_bundles))

        try:
            calculation_inputs = build_inputs(
                analysis_contexts, snapshot=snapshot, own_sets=own_sets, bundles=retained_bundles,
                selected=selected, outgoing=outgoing, incoming=incoming_results,
                assumptions=assumptions, unsupported=unsupported, engine=self.engine, dex=self.dex,
                providers={"team_index_version": self.team_index.version,
                           "battle_data_sha256": getattr(self.battle_data, "content_sha256", None),
                           "meta_sha256": getattr(self.meta, "content_sha256", None)},
            )
        except Exception:
            # Receipt capture is best effort and cannot discard valid damage.
            unsupported.append("calculation_inputs_unavailable")

        age = snapshot.age_ns(self.clock())
        elapsed = (time.perf_counter() - started) * 1000.0
        timings["total_ms"] = elapsed
        notes: list[str] = list(snapshot.notes)
        if elapsed > self.config.latency_budget_ms:
            notes.append(f"analysis_exceeded_budget:{elapsed:.0f}ms>{self.config.latency_budget_ms:.0f}ms")
        if degraded:
            notes.append("engine_unavailable_results_incomplete")

        return AnalysisSnapshot(
            battle_id=snapshot.battle_id,
            input_sequence=snapshot.sequence,
            input_fingerprint=snapshot.context_fingerprint(),
            engine_version=self.engine.version.label,
            dex_version=self.dex.version,
            candidate_version=self.team_index.version,
            computed_at_ns=self.clock(),
            input_age_ns=age,
            stale=(
                degraded
                or self.state.frozen
                or snapshot.is_stale(self.clock(), self.config.max_snapshot_age_ns)
            ),
            speed=speed_view,
            outgoing=outgoing,
            incoming=incoming_results,
            survival=survival,
            conditions=conditions,
            hypotheses=tuple(resolved_hypotheses),
            assumptions=tuple(dict.fromkeys(assumptions)),
            unsupported=tuple(dict.fromkeys(unsupported)),
            blockers=snapshot.coverage.blockers,
            timings_ms=timings,
            notes=tuple(dict.fromkeys(notes)),
            calculation_inputs=calculation_inputs,
        )

    # --- query construction -------------------------------------------------

    def _outgoing_queries(
        self,
        snapshot: BattleSnapshot,
        own_sets: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> tuple[DamageQuery, ...]:
        targets = [mon for mon in snapshot.actives_for("them") if not self._is_fainted(mon)]
        queries: list[DamageQuery] = []
        for attacker in snapshot.actives_for("us"):
            if self._is_fainted(attacker):
                continue
            moves = list(own_moves_for(attacker, own_sets))
            if not moves:
                continue
            queries.extend(queries_for_attacker(attacker, targets, moves))
        return tuple(queries)

    def _incoming(
        self,
        snapshot: BattleSnapshot,
        contexts: Sequence[BundleContext],
        selected_bundle_id: str,
    ) -> IncomingBatch:
        """Revealed opposing attacks first, then clearly labelled possible ones."""
        our_targets = [mon for mon in snapshot.actives_for("us") if not self._is_fainted(mon)]
        if not our_targets:
            return IncomingBatch()

        revealed_queries: list[DamageQuery] = []
        candidate_queries: list[DamageQuery] = []
        kinds: dict[str, ThreatKind] = {}
        sources: dict[str, str] = {}

        for attacker in snapshot.actives_for("them"):
            if self._is_fainted(attacker):
                continue
            revealed = [move.move_id for move in attacker.revealed_moves]
            for query in queries_for_attacker(attacker, our_targets, revealed):
                revealed_queries.append(query)
                kinds[query.key] = "revealed"
                sources[query.key] = "seen this battle"

            extra = self._candidate_moves_for(attacker, contexts, exclude=set(revealed))
            for move, (kind, label) in extra.items():
                for query in queries_for_attacker(attacker, our_targets, [move]):
                    candidate_queries.append(query)
                    kinds[query.key] = kind
                    sources[query.key] = label

        batch = self.damage.evaluate_in_contexts(
            snapshot,
            tuple(revealed_queries + candidate_queries),
            contexts,
            selected_bundle_id=selected_bundle_id,
        )
        threats = tuple(
            IncomingThreatResult(
                kind=kinds.get(self._result_key(result), "candidate_possible"),
                result=result,
                source_label=sources.get(self._result_key(result), ""),
            )
            for result in batch.results
        )
        # Revealed threats first, then the biggest possible ones.
        ordered = sorted(
            threats,
            key=lambda threat: (
                0 if threat.is_revealed else 1,
                -(threat.result.selected.distribution.mean if threat.result.selected and threat.result.selected.distribution else 0.0),
            ),
        )
        return IncomingBatch(
            threats=tuple(ordered),
            assumptions=batch.assumptions,
            unsupported=batch.unsupported,
        )

    def _candidate_moves_for(
        self,
        attacker: PokemonState,
        contexts: Sequence[BundleContext],
        *,
        exclude: set[str],
    ) -> dict[str, tuple[ThreatKind, str]]:
        """Damaging moves a candidate set could have, capped and labelled."""
        out: dict[str, tuple[ThreatKind, str]] = {}
        for context in contexts:
            bundle = context.bundle
            candidate = bundle.assignment.get(attacker.entity_id)
            if candidate is None:
                continue
            kind: ThreatKind = (
                "meta_possible"
                if bundle.provenance is Provenance.META_ASSUMPTION
                else "candidate_possible"
            )
            for move in candidate.moves:
                move_id = to_id(move)
                if move_id in exclude or move_id in out:
                    continue
                entry = self.dex.move(move_id)
                if entry is None or entry.get("category") == "Status":
                    continue
                out[move_id] = (kind, bundle.label)
                if len(out) >= self.config.max_incoming_candidate_moves:
                    return out
        return out

    @staticmethod
    def _result_key(result: MoveDamageResult) -> str:
        return f"{result.attacker_id}|{result.move_id}|{result.target_id}"

    # --- summaries ----------------------------------------------------------

    def _survival(
        self, snapshot: BattleSnapshot, threats: Sequence[IncomingThreatResult]
    ) -> tuple[SurvivalEstimate, ...]:
        out: list[SurvivalEstimate] = []
        for mon in snapshot.actives_for("us"):
            if self._is_fainted(mon):
                continue
            relevant = [
                threat
                for threat in threats
                if threat.result.target_id == mon.entity_id and threat.result.has_damage
            ]
            if not relevant:
                out.append(
                    SurvivalEstimate(
                        entity_id=mon.entity_id,
                        label=mon.label(),
                        hp=mon.hp_interval(self._own_max_hp(mon)),
                        notes=("no_modelled_incoming_attack",),
                    )
                )
                continue

            interval = mon.hp_interval(self._own_max_hp(mon))
            remaining = interval.low if interval else None
            worst = max(
                relevant,
                key=lambda threat: threat.result.selected.distribution.high  # type: ignore[union-attr]
                if threat.result.selected and threat.result.selected.distribution
                else 0,
            )
            worst_distribution = worst.result.selected.distribution if worst.result.selected else None
            survives: bool | None = None
            notes: list[str] = []
            if remaining is not None and worst_distribution is not None:
                survives = worst_distribution.high < remaining
                if not survives and worst_distribution.low < remaining:
                    notes.append("survival_depends_on_the_roll")
            if any(not threat.is_revealed for threat in relevant):
                notes.append("includes_unrevealed_candidate_moves")

            pair_survives = self._focused_pair_survival(relevant, remaining, notes)
            out.append(
                SurvivalEstimate(
                    entity_id=mon.entity_id,
                    label=mon.label(),
                    hp=interval,
                    worst_single_hit_percent=(
                        worst_distribution.percent(worst_distribution.high) if worst_distribution else None
                    ),
                    worst_single_hit_label=f"{worst.result.attacker_label} {worst.result.move_label}",
                    survives_worst_single_hit=survives,
                    survives_worst_focused_pair=pair_survives,
                    revealed_only=all(threat.is_revealed for threat in relevant),
                    considered_threats=len(relevant),
                    notes=tuple(dict.fromkeys(notes)),
                )
            )
        return tuple(out)

    @staticmethod
    def _focused_pair_survival(
        threats: Sequence[IncomingThreatResult], remaining: int | None, notes: list[str]
    ) -> bool | None:
        """Can both opposing Pokémon focus this target down?

        Only the two clear cases are asserted: surviving both maximum rolls, and
        dying to both minimum rolls. Anything between depends on order and on
        intermediate effects, so it stays unknown rather than summing maxima into
        a confident claim.
        """
        by_attacker: dict[str, IncomingThreatResult] = {}
        for threat in threats:
            existing = by_attacker.get(threat.result.attacker_id)
            current = threat.result.selected.distribution if threat.result.selected else None
            best = existing.result.selected.distribution if existing and existing.result.selected else None
            if current is None:
                continue
            if best is None or current.high > best.high:
                by_attacker[threat.result.attacker_id] = threat
        if len(by_attacker) < 2 or remaining is None:
            return None
        distributions = [
            threat.result.selected.distribution
            for threat in by_attacker.values()
            if threat.result.selected and threat.result.selected.distribution
        ]
        if len(distributions) < 2:
            return None
        if sum(dist.high for dist in distributions) < remaining:
            return True
        if sum(dist.low for dist in distributions) >= remaining:
            notes.append("focused_pair_kills_if_both_connect_in_order")
            return False
        notes.append("focused_pair_outcome_depends_on_rolls_and_order")
        return None

    def _conditions(self, snapshot: BattleSnapshot) -> ConditionSummary:
        conditions = snapshot.field_conditions
        entries: list[tuple[str, str, str]] = []
        for scope, effect in (("field", conditions.weather), ("field", conditions.terrain)):
            if effect is not None and effect.active:
                entries.append((scope, _label(effect.effect_id), effect.describe_timer()))
        for effect in conditions.pseudo_weather:
            if effect.active:
                entries.append(("field", _label(effect.effect_id), effect.describe_timer()))
        for side in ("us", "them"):
            for effect in conditions.side_conditions.get(side, ()):  # type: ignore[arg-type]
                if effect.active:
                    entries.append((side, _label(effect.effect_id), effect.describe_timer()))
        for mon in snapshot.actives_for("us") + snapshot.actives_for("them"):
            if mon.status.known and mon.status.value:
                entries.append((mon.side, f"{mon.label()} {mon.status.value}", ""))
            boosts = {stat: value for stat, value in (mon.boosts.value or {}).items() if value}
            if boosts:
                text = ", ".join(f"{stat} {value:+d}" for stat, value in sorted(boosts.items()))
                entries.append((mon.side, f"{mon.label()} {text}", ""))
        return ConditionSummary(entries=tuple(entries))

    def _condition_assumptions(self, snapshot: BattleSnapshot) -> tuple[Assumption, ...]:
        """Flag conditions an active ability implies but that were not observed."""
        conditions = snapshot.field_conditions
        active_ids = set(conditions.active_effect_ids())
        out: list[Assumption] = []
        for mon in snapshot.actives_for("us") + snapshot.actives_for("them"):
            if not mon.ability.known or not mon.ability.value:
                continue
            implied = _WEATHER_ABILITIES.get(to_id(mon.ability.value))
            if implied and implied not in active_ids:
                out.append(
                    Assumption(
                        scope="battle conditions",
                        text=(
                            f"{mon.label()} has {mon.ability.value}, which sets "
                            f"{_label(implied)}, but no such condition was observed. "
                            "Calculations assume it is not active."
                        ),
                        provenance=Provenance.DEFAULT,
                        entity_id=mon.entity_id,
                    )
                )
        for mon in snapshot.actives_for("them"):
            if not mon.hp.known:
                out.append(
                    Assumption(
                        scope="opposing HP",
                        text=f"{mon.label()}: HP not observed; assumed undamaged.",
                        provenance=Provenance.DEFAULT,
                        entity_id=mon.entity_id,
                    )
                )
        out.extend(self._legality_assumptions(snapshot))
        return tuple(out)

    def _legality_assumptions(self, snapshot: BattleSnapshot) -> tuple[Assumption, ...]:
        """Flag species the pinned format cannot legally contain."""
        out: list[Assumption] = []
        for mon in snapshot.mons.values():
            species = mon.base_species.value or mon.species.value
            if not species:
                continue
            legal, reason = self.dex.species_legality(species)
            if legal:
                continue
            out.append(
                Assumption(
                    scope="format legality",
                    text=(
                        f"{mon.label()} is not legal in {self.dex.format_id} ({reason}). "
                        "Either the identification is wrong or the helper is pinned to the wrong "
                        "regulation; treat every number for it as unreliable."
                    ),
                    provenance=Provenance.DEFAULT,
                    entity_id=mon.entity_id,
                )
            )
        return tuple(out)

    @staticmethod
    def _speed_posterior_assumptions(view: SpeedView) -> tuple[Assumption, ...]:
        if view.posterior_contradiction:
            return (
                Assumption(
                    scope="speed evidence",
                    text=(
                        "Observed action order contradicts every modelled candidate; "
                        "the prior candidate set was retained instead of forcing an impossible Speed."
                    ),
                    provenance=Provenance.INFERRED,
                ),
            )
        if view.rejected_bundle_ids:
            return (
                Assumption(
                    scope="speed evidence",
                    text=(
                        f"{view.posterior_bundle_count} of {view.prior_bundle_count} joint candidate "
                        f"bundles remain after {view.evidence_count} trusted action-order observation(s)."
                    ),
                    provenance=Provenance.INFERRED,
                ),
            )
        return ()

    @staticmethod
    def _candidate_assumptions(bundles: Sequence[CandidateBundle]) -> tuple[Assumption, ...]:
        out: list[Assumption] = []
        for bundle in bundles:
            if bundle.provenance is Provenance.OBSERVED:
                out.append(
                    Assumption(
                        scope="opposing sets",
                        text=(
                            "No candidate sets are in use. Opposing stats fall back to zero "
                            "investment, so damage dealt to them is an over-estimate and damage "
                            "from them an under-estimate."
                        ),
                        provenance=Provenance.DEFAULT,
                    )
                )
                continue
            out.append(
                Assumption(
                    scope="opposing sets",
                    text=f"{bundle.label}"
                    + (f" [{', '.join(bundle.notes)}]" if bundle.notes else ""),
                    provenance=bundle.provenance,
                    source_url=bundle.source.url,
                )
            )
        return tuple(out)

    # --- helpers ------------------------------------------------------------

    @staticmethod
    def _is_fainted(mon: PokemonState) -> bool:
        return bool(mon.fainted.known and mon.fainted.value)

    @staticmethod
    def _own_max_hp(mon: PokemonState) -> int | None:
        if mon.final_stats.known and mon.final_stats.value:
            value = mon.final_stats.value.get("hp")
            return int(value) if value else None
        return None

    def close(self) -> None:
        self.engine.close()

    def __enter__(self) -> "BattleHelperService":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def _label(effect_id: str) -> str:
    return _CONDITION_LABELS.get(to_id(effect_id), effect_id.replace("_", " ").title())
