"""Metagame priors from the locally cached Pikalytics snapshot.

The cache holds, per species: usage, move/item/ability marginals, one top spread
(``top_evs`` + ``top_nature`` + ``top_spread_pct``), teammates, and tournament
``featured_sets`` that list a complete moveset, item, ability and six-species
roster but no spread.

Two rules follow from that shape and are enforced here:

* Composing the most common item with the most common moves and the top spread
  produces a set that may never have been played. Such a set is emitted with
  ``composed_from_independent_marginals`` and no weight, so it can be displayed
  as a modelled assumption but never counted as a published build.
* Only one spread is available per species. A featured set therefore borrows that
  spread and says so; the borrowed numbers are not the tournament player's.
"""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from config.settings import PIKALYTICS_META_PATH

from ..contracts import CandidateSource, SetCandidate
from ..dex import ChampionsDex, to_id
from ..stats import STAT_IDS, StatSpread, champions_points_spread, parse_stat_values, validate_spread

MAX_MOVES = 4


@dataclass(frozen=True)
class WeightedName:
    name: str
    usage_pct: float

    @property
    def fraction(self) -> float:
        return max(0.0, min(1.0, self.usage_pct / 100.0))


@dataclass(frozen=True)
class FeaturedSet:
    """A tournament set: complete choices, no spread."""

    author: str
    record: str
    event: str
    roster: tuple[str, ...]
    item: str | None
    ability: str | None
    moves: tuple[str, ...]


@dataclass(frozen=True)
class SpeciesMeta:
    """Everything the cache knows about one species."""

    species: str
    usage_pct: float = 0.0
    win_rate_pct: float = 0.0
    data_date: str = ""
    source_url: str = ""
    moves: tuple[WeightedName, ...] = ()
    items: tuple[WeightedName, ...] = ()
    abilities: tuple[WeightedName, ...] = ()
    teammates: tuple[WeightedName, ...] = ()
    top_spread: StatSpread | None = None
    top_spread_pct: float | None = None
    featured_sets: tuple[FeaturedSet, ...] = ()
    problems: tuple[str, ...] = ()

    @property
    def has_spread(self) -> bool:
        return self.top_spread is not None

    def top_moves(self, count: int = MAX_MOVES) -> tuple[str, ...]:
        return tuple(entry.name for entry in self.moves[:count])

    def top_item(self) -> str | None:
        return self.items[0].name if self.items else None

    def top_ability(self) -> str | None:
        return self.abilities[0].name if self.abilities else None


def _weighted(entries: Any) -> tuple[WeightedName, ...]:
    out: list[WeightedName] = []
    for entry in entries or ():
        if not isinstance(entry, Mapping):
            continue
        name = str(entry.get("name") or "").strip()
        if not name:
            continue
        try:
            usage = float(entry.get("usage_pct") or 0.0)
        except (TypeError, ValueError):
            usage = 0.0
        out.append(WeightedName(name=name, usage_pct=usage))
    return tuple(sorted(out, key=lambda item: item.usage_pct, reverse=True))


def _top_spread(entry: Mapping[str, Any], species: str) -> tuple[StatSpread | None, tuple[str, ...]]:
    raw = entry.get("top_evs")
    if not raw:
        return None, ()
    nature = str(entry.get("top_nature") or "")
    problems: list[str] = []
    if isinstance(raw, Mapping):
        values = {stat: int(raw.get(stat, 0)) for stat in STAT_IDS}
    elif isinstance(raw, (list, tuple)) and len(raw) == len(STAT_IDS):
        values = {stat: int(raw[index]) for index, stat in enumerate(STAT_IDS)}
    else:
        text = str(raw)
        values = parse_stat_values(text)
        if not values:
            parts = [part for part in text.replace("-", "/").split("/") if part.strip()]
            if len(parts) == len(STAT_IDS):
                try:
                    values = {stat: int(parts[index]) for index, stat in enumerate(STAT_IDS)}
                except ValueError:
                    return None, (f"{species}:unparsed_top_evs:{text[:40]}",)
            else:
                return None, (f"{species}:unparsed_top_evs:{text[:40]}",)
    spread = champions_points_spread(values, nature=nature, raw_text=str(raw))
    validation = validate_spread(spread)
    if not validation.legal:
        problems.extend(f"{species}:{problem}" for problem in validation.problems)
        spread = spread.with_issue("provider_spread_illegal")
    return spread, tuple(problems)


def _featured_sets(entry: Mapping[str, Any]) -> tuple[FeaturedSet, ...]:
    out: list[FeaturedSet] = []
    for raw in entry.get("featured_sets") or ():
        if not isinstance(raw, Mapping):
            continue
        out.append(
            FeaturedSet(
                author=str(raw.get("author") or ""),
                record=str(raw.get("record") or ""),
                event=str(raw.get("event") or ""),
                roster=tuple(str(name) for name in (raw.get("team_pokemon") or ())),
                item=str(raw.get("item")) if raw.get("item") else None,
                ability=str(raw.get("ability")) if raw.get("ability") else None,
                moves=tuple(str(move) for move in (raw.get("moves") or ())),
            )
        )
    return tuple(out)


class MetaProvider:
    """Read-only access to the cached metagame snapshot."""

    def __init__(self, payload: Mapping[str, Any], *, path: Path | None = None):
        self.path = path
        self.content_sha256 = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
        self._format = payload.get("format") or {}
        self.format_code = str(self._format.get("format_code") or "")
        self.data_date = str(self._format.get("data_date") or "")
        self.fetched_at = str(payload.get("fetched_at") or "")
        self.source_url = str(self._format.get("source_url") or "")
        self.problems: tuple[str, ...] = tuple(
            f"{species}:{message}" for species, message in (payload.get("errors") or {}).items()
        )
        self._species: dict[str, SpeciesMeta] = {}
        for name, entry in (payload.get("pokemon") or {}).items():
            if not isinstance(entry, Mapping):
                continue
            spread, spread_problems = _top_spread(entry, str(name))
            self._species[to_id(name)] = SpeciesMeta(
                species=str(entry.get("species") or name),
                usage_pct=float(entry.get("usage_pct") or 0.0),
                win_rate_pct=float(entry.get("win_rate_pct") or 0.0),
                data_date=str(entry.get("data_date") or self.data_date),
                source_url=str(entry.get("source_url") or self.source_url),
                moves=_weighted(entry.get("moves")),
                items=_weighted(entry.get("items")),
                abilities=_weighted(entry.get("abilities")),
                teammates=_weighted(entry.get("teammates")),
                top_spread=spread,
                top_spread_pct=float(entry["top_spread_pct"]) if entry.get("top_spread_pct") is not None else None,
                featured_sets=_featured_sets(entry),
                problems=spread_problems,
            )

    def __contains__(self, species: object) -> bool:
        return to_id(species) in self._species

    def get(self, species: object) -> SpeciesMeta | None:
        return self._species.get(to_id(species))

    @property
    def species_count(self) -> int:
        return len(self._species)

    def usage_ranked(self) -> tuple[SpeciesMeta, ...]:
        return tuple(sorted(self._species.values(), key=lambda item: item.usage_pct, reverse=True))

    def featured_rosters(self) -> tuple[tuple[str, ...], ...]:
        """Six-species rosters from tournament featured sets, deduplicated."""
        seen: set[frozenset[str]] = set()
        out: list[tuple[str, ...]] = []
        for meta in self._species.values():
            for featured in meta.featured_sets:
                if len(featured.roster) < 2:
                    continue
                key = frozenset(to_id(name) for name in featured.roster)
                if key in seen:
                    continue
                seen.add(key)
                out.append(featured.roster)
        return tuple(out)

    def source_for(self, meta: SpeciesMeta, *, kind: str) -> CandidateSource:
        return CandidateSource(
            kind=kind,  # type: ignore[arg-type]
            name=f"Pikalytics {self.format_code or 'champions'} {meta.data_date}".strip(),
            url=meta.source_url or self.source_url,
            retrieved_at=self.fetched_at,
            population="Pikalytics reported usage; ladder and tournament populations differ",
            notes=("single_top_spread_only",),
        )

    def marginal_candidate(
        self,
        species: object,
        *,
        dex: ChampionsDex,
        candidate_id: str = "",
    ) -> SetCandidate | None:
        """The most-common-everything set, labelled as a modelled composition."""
        meta = self.get(species)
        if meta is None:
            return None
        item = meta.top_item()
        source = self.source_for(meta, kind="meta_marginal")
        return SetCandidate(
            candidate_id=candidate_id or f"meta_marginal:{to_id(species)}",
            species=meta.species,
            spread=meta.top_spread,
            item=item,
            ability=meta.top_ability(),
            moves=meta.top_moves(),
            mega_species=dex.mega_species_for(meta.species, item) if item else None,
            source=source,
            weight=None,
            weight_basis="none",
            notes=(
                "composed_from_independent_marginals",
                f"top_spread_share={meta.top_spread_pct}" if meta.top_spread_pct is not None else "top_spread_share_unknown",
            ),
        )

    def featured_candidates(
        self,
        species: object,
        *,
        dex: ChampionsDex,
        limit: int = 3,
    ) -> tuple[SetCandidate, ...]:
        """Tournament sets, with the missing spread borrowed and marked as such."""
        meta = self.get(species)
        if meta is None:
            return ()
        source = self.source_for(meta, kind="meta_featured_set")
        out: list[SetCandidate] = []
        for index, featured in enumerate(meta.featured_sets[:limit]):
            notes = ["tournament_featured_set"]
            spread = meta.top_spread
            if spread is not None:
                notes.append("spread_borrowed_from_top_marginal_not_this_player")
            else:
                notes.append("no_spread_available")
            out.append(
                SetCandidate(
                    candidate_id=f"meta_featured:{to_id(species)}:{index}",
                    species=meta.species,
                    spread=spread,
                    item=featured.item,
                    ability=featured.ability,
                    moves=featured.moves,
                    mega_species=dex.mega_species_for(meta.species, featured.item) if featured.item else None,
                    source=CandidateSource(
                        kind="meta_featured_set",
                        name=f"{source.name}: {featured.author} {featured.record}".strip(),
                        url=source.url,
                        retrieved_at=source.retrieved_at,
                        population="tournament team submissions",
                        notes=(f"event={featured.event}",) if featured.event else (),
                    ),
                    weight=None,
                    weight_basis="none",
                    notes=tuple(notes),
                )
            )
        return tuple(out)


def load_pikalytics(path: Path | str | None = None) -> MetaProvider | None:
    """Load the cached metagame snapshot, or ``None`` when it is unavailable."""
    resolved = Path(path or PIKALYTICS_META_PATH)
    if not resolved.is_file():
        return None
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, Mapping):
        return None
    return MetaProvider(payload, path=resolved)
