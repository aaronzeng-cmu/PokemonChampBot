"""Public-team matching and metagame fallback.

Matching answers "which published team could this be?" and deliberately stops
short of "which team is this?". The output is a ranked list of
:class:`~src.battle_helper.contracts.TeamHypothesis` objects with match
*categories* and stated reasons — not calibrated probabilities, which would need
held-out calibration work this feature has not done.

Three rules shape the algorithm:

* Roster identity is compared on base species, because a team preview shows
  Salamence whether or not the player brought Salamencite.
* Only hard contradictions from reliable evidence eliminate a team. A revealed
  move missing from a candidate's four is hard; a mismatched item is not, because
  items get knocked off, tricked and swapped.
* An explicit unlisted-team hypothesis is always retained. Six independent
  favourite sets are never assembled into a fake team.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Iterable, Mapping, Sequence

from .contracts import (
    BattleSnapshot,
    CandidateBundle,
    CandidateSource,
    Provenance,
    SetCandidate,
    TeamHypothesis,
    UNKNOWN_SOURCE,
    unknown_alternative,
)
from .dex import ChampionsDex, to_id
from .providers.champions_battle_data import ChampionsBattleDataProvider
from .providers.pikalytics import MetaProvider
from .providers.vgcpastes import (
    LocalCorpus,
    PublicTeamRecord,
    base_species_id,
    load_local_public_teams,
    rosters_from_species_lists,
)
from src.core.data.species_forms import resolve_public_form

MAX_HYPOTHESES = 3

# Two shared species out of a six-Pokémon preview is close to background noise in
# a concentrated metagame, so a listed hypothesis needs either a wider roster
# overlap or a revealed move that the published set actually contains.
MIN_ROSTER_OVERLAP = 3

# Abilities and moves that legitimately move an item or ability between
# Pokémon, so a mismatch there is weak evidence rather than a contradiction.
_ITEM_TRANSFER_EFFECTS = frozenset({"knockoff", "trick", "switcheroo", "thief", "covet", "bestow", "magician", "pickpocket"})
_ABILITY_COPY_EFFECTS = frozenset({"trace", "roleplay", "skillswap", "entrainment", "doodle", "receiver", "powerofalchemy"})


@dataclass(frozen=True)
class RevealedConstraints:
    """What we have actually seen about one opposing Pokémon."""

    species: str
    moves: frozenset[str] = frozenset()
    item: str | None = None
    ability: str | None = None
    mega_observed: bool = False

    @property
    def is_empty(self) -> bool:
        return not self.moves and self.item is None and self.ability is None


@dataclass(frozen=True)
class MatchEvidence:
    """Why a team was ranked where it was."""

    roster_matched: int
    roster_size: int
    move_support: int
    move_contradictions: tuple[str, ...] = ()
    soft_conflicts: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()

    @property
    def hard_contradiction(self) -> bool:
        return bool(self.move_contradictions)


@dataclass(frozen=True)
class TeamIndex:
    """A normalized, deduplicated corpus with lookup structures."""

    records: tuple[PublicTeamRecord, ...] = ()
    version: str = ""
    problems: tuple[str, ...] = ()
    _by_species: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    _by_roster: Mapping[frozenset[str], tuple[int, ...]] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.records)

    def indices_for_species(self, species: object) -> tuple[int, ...]:
        return self._by_species.get(to_id(species), ())

    def records_for_species(self, species: object) -> tuple[PublicTeamRecord, ...]:
        return tuple(self.records[index] for index in self.indices_for_species(species))

    def records_for_roster(self, roster: Iterable[str]) -> tuple[PublicTeamRecord, ...]:
        key = frozenset(to_id(name) for name in roster)
        return tuple(self.records[index] for index in self._by_roster.get(key, ()))

    def summary(self) -> dict[str, object]:
        return {
            "teams": self.size,
            "version": self.version,
            "teams_with_full_spreads": sum(1 for record in self.records if record.has_spreads),
            "distinct_rosters": len(self._by_roster),
            "indexed_species": len(self._by_species),
            "problems": list(self.problems),
        }


def build_team_index(
    dex: ChampionsDex,
    *,
    corpus: LocalCorpus | None = None,
    meta: MetaProvider | None = None,
    include_meta_rosters: bool = True,
) -> TeamIndex:
    """Build the index from local pastes plus tournament rosters.

    Identical builds collapse by content hash while every source link is kept, so
    a team appearing in two places cannot double its own weight later.
    """
    corpus = corpus if corpus is not None else load_local_public_teams(dex)
    records: list[PublicTeamRecord] = []
    problems: list[str] = list(corpus.problems)
    by_hash: dict[str, int] = {}

    def add(record: PublicTeamRecord) -> None:
        existing = by_hash.get(record.content_hash)
        if existing is not None:
            merged = records[existing]
            extra = (f"also_listed_as:{record.team_id}",)
            records[existing] = PublicTeamRecord(
                team_id=merged.team_id,
                roster=merged.roster,
                members=merged.members,
                source=merged.source,
                content_hash=merged.content_hash,
                has_spreads=merged.has_spreads,
                missing_fields=merged.missing_fields,
                description=merged.description,
                notes=tuple(dict.fromkeys(merged.notes + extra)),
            )
            return
        by_hash[record.content_hash] = len(records)
        records.append(record)

    for record in corpus.records:
        add(record)

    if include_meta_rosters and meta is not None:
        rosters = meta.featured_rosters()
        source = CandidateSource(
            kind="published_team",
            name=f"Pikalytics featured tournament rosters {meta.data_date}".strip(),
            url=meta.source_url,
            retrieved_at=meta.fetched_at,
            population="tournament team submissions (roster only, no spreads)",
        )
        for record in rosters_from_species_lists(rosters, dex=dex, source=source, id_prefix="meta_roster"):
            add(record)

    by_species: dict[str, list[int]] = {}
    by_roster: dict[frozenset[str], list[int]] = {}
    for index, record in enumerate(records):
        for species in record.roster:
            by_species.setdefault(species, []).append(index)
        by_roster.setdefault(record.roster_key, []).append(index)

    version = f"teams={len(records)};rosters={len(by_roster)}"
    return TeamIndex(
        records=tuple(records),
        version=version,
        problems=tuple(problems),
        _by_species={key: tuple(value) for key, value in by_species.items()},
        _by_roster={key: tuple(value) for key, value in by_roster.items()},
    )


def constraints_from_snapshot(
    snapshot: BattleSnapshot, dex: ChampionsDex
) -> dict[str, RevealedConstraints]:
    """Per-entity revealed constraints for the opposing side."""
    out: dict[str, RevealedConstraints] = {}
    for mon in snapshot.mons.values():
        if mon.side != "them":
            continue
        species = mon.base_species.value or mon.species.value
        if not species:
            continue
        out[mon.entity_id] = RevealedConstraints(
            species=str(species),
            moves=frozenset(mon.revealed_move_ids),
            item=(mon.item.value or None) if mon.item.known else None,
            ability=(mon.ability.value or None) if mon.ability.known else None,
            mega_observed=bool(mon.mega_evolved.known and mon.mega_evolved.value),
        )
    return out


def _evaluate(
    record: PublicTeamRecord,
    preview: Sequence[str],
    constraints: Mapping[str, RevealedConstraints],
    *,
    dex: ChampionsDex,
) -> MatchEvidence:
    preview_ids = [base_species_id(dex, name) for name in preview if name]
    roster_set = set(record.roster)
    matched = sum(1 for species in preview_ids if species in roster_set)

    reasons: list[str] = []
    move_support = 0
    move_contradictions: list[str] = []
    soft: list[str] = []

    if preview_ids:
        reasons.append(f"roster overlap {matched}/{len(preview_ids)}")

    for constraint in constraints.values():
        member = record.member_for(constraint.species)
        if member is None:
            base = base_species_id(dex, constraint.species)
            member = next(
                (item for item in record.members if base_species_id(dex, item.species) == base), None
            )
        if member is None:
            if constraint.moves or constraint.item or constraint.ability:
                soft.append(f"{constraint.species}: not on this team")
            continue

        member_moves = {to_id(move) for move in member.moves}
        matched_moves = 0
        for move in sorted(constraint.moves):
            if move in member_moves:
                matched_moves += 1
                continue
            if len(member.moves) >= 4:
                # A complete published moveset that lacks a move we watched being
                # used is a real contradiction, absent copying effects.
                move_contradictions.append(f"{constraint.species}: {move} not in published set")
            else:
                soft.append(f"{constraint.species}: {move} unknown (set has {len(member.moves)} moves)")
        move_support += matched_moves
        if matched_moves:
            reasons.append(f"{constraint.species}: {matched_moves} revealed move(s) match")

        if constraint.item is not None and member.item is not None:
            if to_id(constraint.item) == to_id(member.item):
                reasons.append(f"{constraint.species}: item matches")
            elif constraint.item:
                soft.append(
                    f"{constraint.species}: item {constraint.item} != {member.item} "
                    "(items can be knocked off or traded)"
                )
        if constraint.ability is not None and member.ability is not None:
            if to_id(constraint.ability) == to_id(member.ability):
                reasons.append(f"{constraint.species}: ability matches")
            elif constraint.ability:
                soft.append(
                    f"{constraint.species}: ability {constraint.ability} != {member.ability} "
                    "(abilities can be copied or changed)"
                )
        if constraint.mega_observed and member.mega_species is None:
            soft.append(f"{constraint.species}: observed Mega, published set holds no stone")

    return MatchEvidence(
        roster_matched=matched,
        roster_size=len(preview_ids),
        move_support=move_support,
        move_contradictions=tuple(dict.fromkeys(move_contradictions)),
        soft_conflicts=tuple(dict.fromkeys(soft)),
        reasons=tuple(dict.fromkeys(reasons)),
    )


def _category(evidence: MatchEvidence, record: PublicTeamRecord) -> str:
    if evidence.roster_size and evidence.roster_matched == evidence.roster_size == len(record.roster):
        return "exact_roster"
    if evidence.roster_size and evidence.roster_matched == evidence.roster_size:
        return "partial_roster"
    if evidence.roster_matched >= 2:
        return "species_overlap"
    return "unlisted"


def match_teams(
    index: TeamIndex,
    preview: Sequence[str],
    constraints: Mapping[str, RevealedConstraints],
    *,
    dex: ChampionsDex,
    limit: int = MAX_HYPOTHESES,
    min_roster_overlap: int = MIN_ROSTER_OVERLAP,
) -> tuple[TeamHypothesis, ...]:
    """Ranked hypotheses, always including the unlisted-team alternative."""
    candidate_indices: set[int] = set()
    for name in preview:
        candidate_indices.update(index.indices_for_species(base_species_id(dex, name)))
    for constraint in constraints.values():
        candidate_indices.update(index.indices_for_species(base_species_id(dex, constraint.species)))

    scored: list[tuple[tuple[int, int, int, float], PublicTeamRecord, MatchEvidence]] = []
    for position in sorted(candidate_indices):
        record = index.records[position]
        evidence = _evaluate(record, preview, constraints, dex=dex)
        if evidence.hard_contradiction:
            continue
        if evidence.roster_matched < min_roster_overlap and evidence.move_support == 0:
            continue
        if evidence.roster_matched == 0:
            continue
        key = (
            evidence.roster_matched,
            evidence.move_support,
            1 if record.has_spreads else 0,
            record.completeness,
        )
        scored.append((key, record, evidence))

    scored.sort(key=lambda item: item[0], reverse=True)
    hypotheses: list[TeamHypothesis] = []
    for rank, (_, record, evidence) in enumerate(scored[:limit], start=1):
        hypotheses.append(
            TeamHypothesis(
                hypothesis_id=f"team:{record.team_id}",
                roster=record.roster,
                members=record.members,
                source=record.source,
                match_category=_category(evidence, record),  # type: ignore[arg-type]
                match_reasons=evidence.reasons,
                contradictions=evidence.soft_conflicts,
                rank=rank,
                notes=record.notes + (tuple(f"missing:{gap}" for gap in record.missing_fields[:6])),
            )
        )
    hypotheses.append(
        TeamHypothesis(
            hypothesis_id="unlisted",
            roster=tuple(base_species_id(dex, name) for name in preview),
            members=tuple(unknown_alternative(str(name)) for name in preview),
            source=UNKNOWN_SOURCE,
            match_category="unlisted",
            match_reasons=("retained because a roster match cannot prove a set",),
            rank=len(hypotheses) + 1,
            is_unknown_alternative=True,
        )
    )
    return tuple(hypotheses)


def bundles_from_hypotheses(
    hypotheses: Sequence[TeamHypothesis],
    snapshot: BattleSnapshot,
    *,
    dex: ChampionsDex,
    limit: int = MAX_HYPOTHESES,
) -> tuple[CandidateBundle, ...]:
    """Turn hypotheses into calculable bundles for the opposing actives."""
    opposing = [mon for mon in snapshot.actives_for("them")]
    if not opposing:
        return ()
    out: list[CandidateBundle] = []
    for hypothesis in hypotheses:
        if hypothesis.is_unknown_alternative:
            continue
        assignment: dict[str, SetCandidate] = {}
        for mon in opposing:
            species = mon.base_species.value or mon.species.value or ""
            base = base_species_id(dex, species)
            member = next(
                (item for item in hypothesis.members if base_species_id(dex, item.species) == base), None
            )
            if member is not None:
                assignment[mon.entity_id] = member
        if not assignment:
            continue
        out.append(
            CandidateBundle(
                bundle_id=hypothesis.hypothesis_id,
                label=_bundle_label(hypothesis),
                provenance=Provenance.PUBLISHED_CANDIDATE,
                assignment=assignment,
                weight=None,
                weight_basis="none",
                source=hypothesis.source,
                hypothesis_id=hypothesis.hypothesis_id,
                notes=(f"match={hypothesis.match_category}",),
            )
        )
        if len(out) >= limit:
            break
    return tuple(out)


def _bundle_label(hypothesis: TeamHypothesis) -> str:
    name = hypothesis.source.name or hypothesis.hypothesis_id
    return f"{name} [{hypothesis.match_category}]"


def battle_data_bundles(
    snapshot: BattleSnapshot,
    provider: ChampionsBattleDataProvider | None,
    *,
    dex: ChampionsDex,
    max_bundles: int = 4,
    spreads_per_species: int = 3,
    mega_stone_threshold: float | None = None,
) -> tuple[CandidateBundle, ...]:
    """Weighted bundles from in-game spread frequencies.

    The upstream data gives a spread distribution per species but nothing about
    how the two slots correlate, so the joint weight is the product of the two
    marginals. That independence assumption is stated on every bundle, and the
    weights stay unnormalised so the population mass they actually cover — often
    well under half — is visible instead of being rounded up to certainty.
    """
    if provider is None:
        return ()
    opposing = list(snapshot.actives_for("them"))
    if not opposing:
        return ()

    per_slot: list[tuple[str, tuple[SetCandidate, ...]]] = []
    form_prior_unknown = False
    for mon in opposing:
        species = mon.base_species.value or mon.species.value or ""
        item = (mon.item.value or None) if mon.item.known else None
        ability = (mon.ability.value or None) if mon.ability.known else None
        form_options = tuple(mon.species_candidates) or (str(species),)
        resolved_form = resolve_public_form(
            species,
            ability=ability or "",
            moves=mon.revealed_move_ids,
        )
        if len(form_options) > 1 and resolved_form in form_options:
            form_options = (str(resolved_form),)
        if len(form_options) > 1:
            form_prior_unknown = True
        gathered: list[SetCandidate] = []
        for form_species in form_options:
            if mega_stone_threshold is None:
                form_candidates = provider.spread_candidates(
                    form_species, dex=dex, limit=spreads_per_species, item=item, ability=ability
                )
            else:
                form_candidates = provider.spread_candidates(
                    form_species,
                    dex=dex,
                    limit=spreads_per_species,
                    item=item,
                    ability=ability,
                    mega_stone_threshold=mega_stone_threshold,
                )
            if not form_candidates:
                # Omitting one compatible form would be stronger than the
                # public evidence. Fall through to a less specific provider
                # instead of silently calculating only the form with data.
                return ()
            gathered.extend(form_candidates)
        candidates = tuple({candidate.candidate_id: candidate for candidate in gathered}.values())
        if not candidates:
            return ()
        per_slot.append((mon.entity_id, candidates))

    joint: list[tuple[float, dict[str, SetCandidate]]] = []
    for combination in product(*[candidates for _, candidates in per_slot]):
        weight = 1.0
        for candidate in combination:
            weight *= float(candidate.weight or 0.0)
        assignment = {
            entity_id: candidate
            for (entity_id, _), candidate in zip(per_slot, combination)
        }
        joint.append((weight, assignment))
    joint.sort(key=lambda item: item[0], reverse=True)

    selected_joint = list(joint[:max_bundles])
    preserves_each_spread = False
    # With two top-ten marginals, the highest-probability Cartesian products
    # can otherwise consume the whole inference budget before a low-frequency
    # fast spread appears.  When the budget can represent every marginal at
    # least once, reserve each spread's most likely joint pairing, then fill the
    # remaining slots by joint probability.  This keeps the speed posterior
    # compatible with the full published per-species range without opening all
    # 100 pair contexts on every refresh.
    marginal_count = sum(len(candidates) for _, candidates in per_slot)
    if max_bundles >= marginal_count:
        required: list[tuple[float, dict[str, SetCandidate]]] = []
        seen_required: set[tuple[tuple[str, str], ...]] = set()

        def assignment_key(assignment: Mapping[str, SetCandidate]) -> tuple[tuple[str, str], ...]:
            return tuple(
                sorted((entity_id, candidate.candidate_id) for entity_id, candidate in assignment.items())
            )

        for entity_id, candidates in per_slot:
            for candidate in candidates:
                representative = next(
                    (
                        row
                        for row in joint
                        if row[1][entity_id].candidate_id == candidate.candidate_id
                    ),
                    None,
                )
                if representative is None:
                    continue
                key = assignment_key(representative[1])
                if key not in seen_required:
                    required.append(representative)
                    seen_required.add(key)
        for row in joint:
            if len(required) >= max_bundles:
                break
            key = assignment_key(row[1])
            if key not in seen_required:
                required.append(row)
                seen_required.add(key)
        selected_joint = sorted(required, key=lambda item: item[0], reverse=True)
        preserves_each_spread = True

    covered = sum(weight for weight, _ in selected_joint)
    out: list[CandidateBundle] = []
    for index, (weight, assignment) in enumerate(selected_joint):
        labels = " + ".join(
            (candidate.spread.describe() if candidate.spread else candidate.species)
            for candidate in assignment.values()
        )
        out.append(
            CandidateBundle(
                bundle_id=f"ingame_{index}",
                label=(
                    f"in-game form/spreads #{index + 1}: {labels}"
                    if form_prior_unknown
                    else f"in-game spreads #{index + 1} ({100.0 * weight:.1f}% of pairs): {labels}"
                ),
                provenance=Provenance.META_ASSUMPTION,
                assignment=assignment,
                weight=None if form_prior_unknown else weight,
                weight_basis="none" if form_prior_unknown else "usage_frequency",
                source=next(iter(assignment.values())).source,
                notes=(
                    "assumes_independent_spreads_across_slots",
                    *(
                        (
                            "public_form_ambiguous",
                            "form_prior_unavailable_probability_withheld",
                        )
                        if form_prior_unknown
                        else (f"bundles_cover={100.0 * covered:.1f}%_of_observed_spread_pairs",)
                    ),
                    *(
                        ("candidate_pool_preserves_each_published_spread",)
                        if preserves_each_spread
                        else ()
                    ),
                ),
            )
        )
    return tuple(out)


def meta_bundles(
    snapshot: BattleSnapshot,
    meta: MetaProvider | None,
    *,
    dex: ChampionsDex,
    include_featured: int = 2,
) -> tuple[CandidateBundle, ...]:
    """Fallback bundles when no public team matches convincingly.

    The marginal bundle is explicitly a composition of independent most-common
    fields; the featured bundles are real tournament choices with a borrowed
    spread. Neither carries a usable weight.
    """
    if meta is None:
        return ()
    opposing = list(snapshot.actives_for("them"))
    if not opposing:
        return ()

    bundles: list[CandidateBundle] = []
    marginal: dict[str, SetCandidate] = {}
    for mon in opposing:
        species = mon.base_species.value or mon.species.value or ""
        candidate = meta.marginal_candidate(species, dex=dex)
        if candidate is not None:
            marginal[mon.entity_id] = candidate
    if marginal:
        bundles.append(
            CandidateBundle(
                bundle_id="meta_marginal",
                label="most common spread and choices (modelled composition)",
                provenance=Provenance.META_ASSUMPTION,
                assignment=marginal,
                weight=None,
                weight_basis="none",
                source=next(iter(marginal.values())).source,
                notes=("composed_from_independent_marginals",),
            )
        )

    for index in range(include_featured):
        assignment: dict[str, SetCandidate] = {}
        for mon in opposing:
            species = mon.base_species.value or mon.species.value or ""
            featured = meta.featured_candidates(species, dex=dex, limit=index + 1)
            if len(featured) > index:
                assignment[mon.entity_id] = featured[index]
        if not assignment:
            continue
        bundles.append(
            CandidateBundle(
                bundle_id=f"meta_featured_{index}",
                label=f"tournament featured set #{index + 1} (spread borrowed)",
                provenance=Provenance.META_ASSUMPTION,
                assignment=assignment,
                weight=None,
                weight_basis="none",
                source=next(iter(assignment.values())).source,
                notes=("tournament_featured_set", "spread_borrowed_from_top_marginal"),
            )
        )
    return tuple(bundles)
