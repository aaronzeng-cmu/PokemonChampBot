"""In-game Champions usage, including real stat-point spread distributions.

Source: the Pokémon Champions Battle Data API (``championsbattledata.com``),
cached locally by ``scripts/fetch_champions_battle_data.py``. This module only
reads the cache.

Why this provider matters: it is the first source that supplies **spread
frequencies from the population we actually play against**. Pikalytics publishes
no spreads for Champions, and Smogon's chaos dumps cover the Showdown ladder and
only Regulation M-B. Real frequencies are what make a KO probability meaningful
rather than decorative, so candidates built here are the only ones allowed to
carry ``weight_basis="usage_frequency"``.

Three properties of the upstream data shape the code:

* Categories are **separate marginals**. Spread rows carry no nature, and move
  rows are per-slot presence shares (they sum to roughly 400%, not 100%). Any
  combination across categories is therefore a modelled pairing, and is labelled.
* Only the top ten spreads are published, which for a popular Pokémon can be a
  third of the population. The remainder is real and is reported as coverage
  rather than normalised away.
* Season ``M6`` is Regulation M-C: the cache includes Rillaboom and Baxcalibur,
  both newly legal in M-C and absent from earlier M-series seasons. The fetcher
  still records that correspondence explicitly rather than inferring it from the
  season code alone.
"""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..contracts import CandidateSource, SetCandidate
from ..dex import ChampionsDex, to_id
from ..stats import STAT_IDS, StatId, champions_points_spread, validate_spread

SCHEMA_VERSION = 1
MAX_MOVES = 4
# A Mega stone this common is treated as a real set, not flavour text. Stones
# below the threshold stay as ordinary item noise (Rillaboom's 1.1% Lucarionite).
MEGA_STONE_USAGE_THRESHOLD = 10.0

# Upstream rows for a handful of forms carry no Showdown id. These are the only
# ones observed in the index; anything else unmapped is reported, not guessed.
NAME_ALIASES: Mapping[str, str] = {
    "floette form 5": "floetteeternal",
    "maushold form 1": "mausholdfour",
    "persian form 1": "persianalola",
    "squawkabilly form 2": "squawkabillyblue",
    "tauros form 1": "taurospaldeacombat",
    "basculegion male": "basculegion",
    "basculegion female": "basculegionf",
}

# Upstream nature rows name stats in display form.
_STAT_LABEL_TO_ID: Mapping[str, StatId] = {
    "hp": "hp",
    "attack": "atk",
    "defense": "def",
    "sp. atk": "spa",
    "sp. def": "spd",
    "speed": "spe",
}

# A nature that lowers a stat the spread invests in this heavily is internally
# inconsistent, so the modal nature is not forced onto such a spread.
_INVESTED_THRESHOLD = 8


def normalize_species_id(name: object, *, showdown_id: object = "") -> str:
    """Resolve an upstream name or id to a Showdown species id."""
    if showdown_id:
        return to_id(showdown_id)
    text = str(name or "").strip().lower()
    if text in NAME_ALIASES:
        return NAME_ALIASES[text]
    return to_id(text)


@dataclass(frozen=True)
class UsageShare:
    name: str
    percent: float

    @property
    def fraction(self) -> float:
        return max(0.0, min(1.0, self.percent / 100.0))


@dataclass(frozen=True)
class NatureShare:
    name: str
    percent: float
    raises: StatId | None = None
    lowers: StatId | None = None

    @property
    def fraction(self) -> float:
        return max(0.0, min(1.0, self.percent / 100.0))


@dataclass(frozen=True)
class SpreadShare:
    """One observed stat-point spread and how often it was used."""

    points: Mapping[StatId, int]
    percent: float
    rank: int = 0

    @property
    def fraction(self) -> float:
        return max(0.0, min(1.0, self.percent / 100.0))

    @property
    def total(self) -> int:
        return sum(int(self.points.get(stat, 0)) for stat in STAT_IDS)

    def describe(self) -> str:
        parts = [
            f"{int(self.points.get(stat, 0))} {stat}"
            for stat in STAT_IDS
            if int(self.points.get(stat, 0))
        ]
        return " / ".join(parts) or "no investment"


@dataclass(frozen=True)
class SpeciesBattleData:
    """Everything the in-game cache knows about one species in one format."""

    species: str
    showdown_id: str
    moves: tuple[UsageShare, ...] = ()
    items: tuple[UsageShare, ...] = ()
    abilities: tuple[UsageShare, ...] = ()
    natures: tuple[NatureShare, ...] = ()
    spreads: tuple[SpreadShare, ...] = ()
    teammates: tuple[str, ...] = ()
    displayed_base_stats: Mapping[str, int] | None = None
    source_path: str = ""
    problems: tuple[str, ...] = ()

    @property
    def has_spreads(self) -> bool:
        return bool(self.spreads)

    def spread_coverage(self, limit: int | None = None) -> float:
        """Population share covered by the published spreads considered."""
        chosen = self.spreads[:limit] if limit else self.spreads
        return min(1.0, sum(entry.fraction for entry in chosen))

    def top_moves(self, count: int = MAX_MOVES) -> tuple[str, ...]:
        return tuple(entry.name for entry in self.moves[:count])

    def top_item(self) -> str | None:
        return self.items[0].name if self.items else None

    def top_ability(self) -> str | None:
        return self.abilities[0].name if self.abilities else None

    def item_share(self, name: object) -> UsageShare | None:
        key = to_id(name)
        for item in self.items:
            if to_id(item.name) == key:
                return item
        return None

    def mega_stones(
        self,
        dex: ChampionsDex,
        *,
        threshold: float = MEGA_STONE_USAGE_THRESHOLD,
    ) -> tuple[tuple[UsageShare, str], ...]:
        """Mega stones used at least ``threshold`` percent, with their forme."""
        out: list[tuple[UsageShare, str]] = []
        for item in self.items:
            if item.percent + 1e-9 < threshold:
                continue
            mega = dex.mega_species_for(self.species, item.name)
            if mega:
                out.append((item, mega))
        return tuple(out)

    def nature_for(self, spread: SpreadShare) -> tuple[str, str]:
        """Pick a nature consistent with the spread, and say how it was chosen.

        The upstream data gives natures and spreads as independent marginals, so
        the pairing is always modelled. The modal nature is used unless it lowers
        a stat this spread invests heavily in, which no real set would do; then the
        most-used nature that avoids that contradiction is chosen instead.
        """
        if not self.natures:
            return "", "no_nature_data"
        invested = {
            stat
            for stat in STAT_IDS
            if int(spread.points.get(stat, 0)) >= _INVESTED_THRESHOLD
        }
        modal = self.natures[0]
        if modal.lowers is None or modal.lowers not in invested:
            return modal.name, f"nature_paired_from_marginal:{modal.name}:{modal.percent:g}%"
        for entry in self.natures[1:]:
            if entry.lowers is None or entry.lowers not in invested:
                return (
                    entry.name,
                    f"nature_chosen_to_avoid_lowering_invested_stat:{entry.name}:{entry.percent:g}%",
                )
        return modal.name, f"nature_paired_from_marginal:{modal.name}:{modal.percent:g}%"


def _shares(rows: Sequence[Mapping[str, Any]]) -> tuple[UsageShare, ...]:
    out = [
        UsageShare(name=str(row.get("name") or "").strip(), percent=float(row.get("percent") or 0.0))
        for row in rows
        if str(row.get("name") or "").strip()
    ]
    return tuple(sorted(out, key=lambda item: item.percent, reverse=True))


def _natures(rows: Sequence[Mapping[str, Any]]) -> tuple[NatureShare, ...]:
    out: list[NatureShare] = []
    for row in rows:
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        out.append(
            NatureShare(
                name=name,
                percent=float(row.get("percent") or 0.0),
                raises=_STAT_LABEL_TO_ID.get(str(row.get("raises") or "").strip().lower()),
                lowers=_STAT_LABEL_TO_ID.get(str(row.get("lowers") or "").strip().lower()),
            )
        )
    return tuple(sorted(out, key=lambda item: item.percent, reverse=True))


def _spreads(rows: Sequence[Mapping[str, Any]]) -> tuple[tuple[SpreadShare, ...], tuple[str, ...]]:
    out: list[SpreadShare] = []
    problems: list[str] = []
    for row in rows:
        points_raw = row.get("points") or {}
        points = {stat: int(points_raw.get(stat, 0) or 0) for stat in STAT_IDS}
        share = SpreadShare(
            points=points,
            percent=float(row.get("percent") or 0.0),
            rank=int(row.get("rank") or 0),
        )
        spread = champions_points_spread(points)
        validation = validate_spread(spread)
        if not validation.legal:
            problems.append(f"illegal_spread_rank_{share.rank}:{','.join(validation.problems)}")
            continue
        out.append(share)
    return tuple(sorted(out, key=lambda item: item.percent, reverse=True)), tuple(problems)


class ChampionsBattleDataProvider:
    """Read-only access to the cached in-game usage snapshot."""

    def __init__(self, payload: Mapping[str, Any], *, path: Path | None = None):
        self.path = path
        self.content_sha256 = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
        provenance = payload.get("provenance") or {}
        self.source_name = str(provenance.get("source") or "championsbattledata.com")
        self.api_base = str(provenance.get("api_base") or "")
        self.format = str(provenance.get("format") or "Doubles")
        self.season = str(provenance.get("season") or "")
        self.data_version = str(provenance.get("data_version") or "")
        self.generated_at = str(provenance.get("generated_at") or "")
        self.fetched_at = str(provenance.get("fetched_at") or "")
        self.regulation_confirmed = provenance.get("regulation_confirmed")
        self.population = str(
            provenance.get("population") or "in-game Champions ranked battles"
        )
        self.problems: tuple[str, ...] = tuple(str(item) for item in (payload.get("problems") or ()))

        self._species: dict[str, SpeciesBattleData] = {}
        for key, entry in (payload.get("species") or {}).items():
            spreads, spread_problems = _spreads(entry.get("spreads") or ())
            resolved = normalize_species_id(entry.get("name"), showdown_id=entry.get("showdown_id") or key)
            self._species[resolved] = SpeciesBattleData(
                species=str(entry.get("name") or key),
                showdown_id=resolved,
                moves=_shares(entry.get("moves") or ()),
                items=_shares(entry.get("items") or ()),
                abilities=_shares(entry.get("abilities") or ()),
                natures=_natures(entry.get("natures") or ()),
                spreads=spreads,
                teammates=tuple(str(name) for name in (entry.get("teammates") or ())),
                displayed_base_stats=entry.get("displayed_base_stats"),
                source_path=str(entry.get("source_path") or ""),
                problems=spread_problems,
            )

    def __contains__(self, species: object) -> bool:
        return normalize_species_id(species) in self._species

    def get(self, species: object) -> SpeciesBattleData | None:
        return self._species.get(normalize_species_id(species))

    @property
    def species_count(self) -> int:
        return len(self._species)

    @property
    def species_with_spreads(self) -> int:
        return sum(1 for entry in self._species.values() if entry.has_spreads)

    def label(self) -> str:
        season = self.season or "current"
        return f"{self.source_name} {self.format} season {season}"

    def source_for(self, entry: SpeciesBattleData) -> CandidateSource:
        notes = [
            f"season={self.season or 'current'}",
            f"format={self.format}",
            "categories_are_independent_marginals",
        ]
        if self.regulation_confirmed:
            notes.append(f"season_confirmed_as_regulation:{self.regulation_confirmed}")
        else:
            # The season code is not the regulation code; saying so is cheaper
            # than a silently mismatched metagame.
            notes.append("season_to_regulation_correspondence_unverified")
        return CandidateSource(
            kind="meta_marginal",
            name=self.label(),
            url=f"{self.api_base}/api/battle/{self.format}/{entry.showdown_id}" if self.api_base else "",
            retrieved_at=self.fetched_at or self.generated_at,
            population=self.population,
            notes=tuple(notes),
        )

    def spread_candidates(
        self,
        species: object,
        *,
        dex: ChampionsDex,
        limit: int = 3,
        item: str | None = None,
        ability: str | None = None,
        moves: Sequence[str] | None = None,
        mega_stone_threshold: float = MEGA_STONE_USAGE_THRESHOLD,
    ) -> tuple[SetCandidate, ...]:
        """Candidates for the most-used spreads, each carrying their real frequency.

        An unrevealed Mega stone used at least ``mega_stone_threshold`` percent
        is emitted as its own item variant so the engine can calculate the Mega
        forme, not just the base species holding the stone.
        """
        entry = self.get(species)
        if entry is None or not entry.has_spreads:
            return ()
        source = self.source_for(entry)
        dex_entry = dex.require_species(entry.showdown_id)
        candidate_species = str(dex_entry.get("name") or entry.showdown_id)
        resolved_item = item if item is not None else entry.top_item()
        resolved_ability = ability if ability is not None else entry.top_ability()
        resolved_moves = tuple(moves) if moves is not None else entry.top_moves()

        items: list[str | None] = [resolved_item]
        extra_stones = () if item is not None else entry.mega_stones(dex, threshold=mega_stone_threshold)
        for stone, _mega in extra_stones:
            if resolved_item is None or to_id(stone.name) != to_id(resolved_item):
                items.append(stone.name)

        out: list[SetCandidate] = []
        for item_name in items:
            stone = entry.item_share(item_name) if item_name else None
            mega_species = dex.mega_species_for(entry.species, item_name) if item_name else None
            assume_mega = bool(mega_species) and (
                item is not None
                or (stone is not None and stone.percent + 1e-9 >= mega_stone_threshold)
            )
            extra_mega = assume_mega and item is None and item_name != resolved_item
            suffix = f":mega:{to_id(item_name)}" if extra_mega else ""
            for index, share in enumerate(entry.spreads[:limit]):
                nature, nature_note = entry.nature_for(share)
                spread = champions_points_spread(
                    share.points, nature=nature, raw_text=share.describe()
                )
                notes = [
                    f"observed_spread_share={share.percent:g}%",
                    nature_note,
                    f"published_spreads_cover={100.0 * entry.spread_coverage(limit):.0f}%_of_this_population",
                ]
                if item is None and item_name is not None:
                    notes.append("item_from_marginal")
                if assume_mega and stone is not None:
                    notes.append(f"mega_assumed:{mega_species}")
                    notes.append(f"mega_stone_usage={stone.percent:g}%")
                weight = share.fraction
                if extra_mega and stone is not None:
                    weight = share.fraction * stone.fraction
                    notes.append("weight_includes_mega_stone_share")
                out.append(
                    SetCandidate(
                        candidate_id=f"ingame_spread:{entry.showdown_id}:{index}{suffix}",
                        species=candidate_species,
                        spread=spread,
                        item=item_name,
                        ability=resolved_ability,
                        moves=resolved_moves,
                        mega_species=mega_species if assume_mega else None,
                        source=source,
                        weight=weight,
                        weight_basis="usage_frequency",
                        notes=tuple(notes),
                    )
                )
        return tuple(out)

    def summary(self) -> dict[str, Any]:
        with_spreads = [entry for entry in self._species.values() if entry.has_spreads]
        coverage = [entry.spread_coverage(3) for entry in with_spreads]
        return {
            "source": self.source_name,
            "format": self.format,
            "season": self.season,
            "generated_at": self.generated_at,
            "fetched_at": self.fetched_at,
            "regulation_confirmed": self.regulation_confirmed,
            "species": self.species_count,
            "species_with_spreads": len(with_spreads),
            "mean_top3_spread_coverage": (sum(coverage) / len(coverage)) if coverage else None,
            "problems": list(self.problems),
        }


def load_champions_battle_data(
    path: Path | str | None = None,
    *, battle_format: str = "Doubles",
) -> ChampionsBattleDataProvider | None:
    """Load direct local records, or an explicitly selected legacy JSON file."""
    if path is None:
        from ..meta_cache import MetaCache, provider_payload
        cache = MetaCache()
        ids = cache.cached_species(battle_format)
        if not ids:
            return None
        payload = provider_payload(cache, battle_format, ids)
        return ChampionsBattleDataProvider(payload) if payload["species"] else None
    resolved = Path(path)
    if not resolved.is_file():
        return None
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, Mapping):
        return None
    if int(payload.get("schema_version") or 0) != SCHEMA_VERSION:
        return None
    return ChampionsBattleDataProvider(payload, path=resolved)


def cross_check_base_stats(
    provider: ChampionsBattleDataProvider, dex: ChampionsDex
) -> dict[str, Any]:
    """Compare the API's displayed base stats with the Champions stat formula.

    The API shows each species at zero investment and a neutral nature, which is
    exactly ``base + 75`` for HP and ``base + 20`` otherwise. Agreement here is an
    independent check on the stat formula against in-game data rather than against
    the simulator.
    """
    checked = 0
    mismatches: list[dict[str, Any]] = []
    for entry in provider._species.values():  # noqa: SLF001 - provider-owned data
        displayed = entry.displayed_base_stats
        if not displayed:
            continue
        species = dex.species(entry.showdown_id)
        if species is None:
            continue
        base = species["base_stats"]
        expected = {
            stat: int(base[stat]) + (75 if stat == "hp" else 20) for stat in STAT_IDS
        }
        actual = {stat: int(displayed[stat]) for stat in STAT_IDS if stat in displayed}
        checked += 1
        differing = {
            stat: (expected[stat], actual[stat])
            for stat in actual
            if expected[stat] != actual[stat]
        }
        if differing:
            mismatches.append({"species": entry.showdown_id, "differences": differing})
    return {
        "species_checked": checked,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:10],
    }
