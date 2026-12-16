"""Public teams from the locally cached VGCPastes/Pokepaste corpus.

The existing training fetcher (``src/doubles/teams/fetch_sources.py``) keeps only
rows whose sheet marks both EVs and replica status as present, and it rewrites
classic EV spreads into Champions stat points on the way in. Both behaviours are
wrong for this feature:

* A public team with no spread is still strong roster evidence, so incomplete
  teams are retained here with ``has_spreads`` false and the missing fields named.
* A rewritten spread is a modelling assumption, not a published one, so a
  classic-EV paste keeps its declared system and is flagged rather than rescaled.

Nothing in this module performs network access.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from config.regulation import REGULATION
from config.settings import BATTLE_HELPER_PUBLIC_TEAMS_DIR, OPPONENT_CSV_CACHE

from ..contracts import CandidateSource, SetCandidate
from ..dex import ChampionsDex, to_id
from ..spec import TeamMember, parse_team_paste
from ..stats import StatSystem

_POKEPASTE_ID_RE = re.compile(r"pokepast\.es/([A-Za-z0-9]+)")
_PASTE_FILE_RE = re.compile(r"^(\d+)_([a-z]+)_(.+)\.txt$")

POKEPASTE_URL = "https://pokepast.es/{paste_id}"


@dataclass(frozen=True)
class PublicTeamRecord:
    """One public team, normalized for matching, with its gaps made explicit."""

    team_id: str
    roster: tuple[str, ...]
    """Base-species ids, sorted. Mega formes are folded into their base species."""

    members: tuple[SetCandidate, ...]
    source: CandidateSource
    content_hash: str
    has_spreads: bool = False
    missing_fields: tuple[str, ...] = ()
    description: str = ""
    notes: tuple[str, ...] = ()

    @property
    def roster_key(self) -> frozenset[str]:
        return frozenset(self.roster)

    @property
    def completeness(self) -> float:
        if not self.members:
            return 0.0
        return sum(member.completeness for member in self.members) / len(self.members)

    def member_for(self, species: object) -> SetCandidate | None:
        wanted = to_id(species)
        for member in self.members:
            if to_id(member.species) == wanted:
                return member
        return None


def base_species_id(dex: ChampionsDex, species: object) -> str:
    """Fold a Mega/battle-only forme into the species a team preview shows."""
    entry = dex.species(species)
    if entry is None:
        return to_id(species)
    base = entry.get("changes_from") or entry.get("base_species") or entry.get("name")
    return to_id(base)


def _member_candidate(
    member: TeamMember,
    *,
    dex: ChampionsDex,
    team_id: str,
    source: CandidateSource,
) -> SetCandidate:
    mega_species = dex.mega_species_for(member.species, member.item) if member.item else None
    spread = member.spread if member.spread.system is not StatSystem.UNKNOWN else None
    if spread is not None and spread.total == 0:
        # A published paste with an all-zero spread has no spread information.
        spread = None
    return SetCandidate(
        candidate_id=f"{team_id}:{to_id(member.species)}",
        species=member.species,
        spread=spread,
        item=member.item or None,
        ability=member.ability or None,
        moves=tuple(member.moves),
        tera_type=member.tera_type or None,
        level=member.level,
        mega_species=mega_species,
        source=source,
        weight_basis="none",
    )


def record_from_paste(
    text: str,
    *,
    dex: ChampionsDex,
    team_id: str,
    source: CandidateSource,
    description: str = "",
) -> PublicTeamRecord:
    """Normalize one Showdown export into a matchable record."""
    members, issues = parse_team_paste(text, stat_system="auto")
    candidates = tuple(
        _member_candidate(member, dex=dex, team_id=team_id, source=source) for member in members
    )
    roster = tuple(sorted(base_species_id(dex, member.species) for member in members))
    missing: list[str] = []
    for candidate in candidates:
        for gap in candidate.missing_fields():
            missing.append(f"{to_id(candidate.species)}:{gap}")
    content = json.dumps(
        [
            {
                "species": to_id(candidate.species),
                "item": to_id(candidate.item or ""),
                "ability": to_id(candidate.ability or ""),
                "moves": sorted(to_id(move) for move in candidate.moves),
                "spread": dict(sorted((candidate.spread.values or {}).items())) if candidate.spread else None,
                "nature": candidate.spread.nature if candidate.spread else "",
            }
            for candidate in sorted(candidates, key=lambda item: to_id(item.species))
        ],
        sort_keys=True,
        separators=(",", ":"),
    )
    return PublicTeamRecord(
        team_id=team_id,
        roster=roster,
        members=candidates,
        source=source,
        content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
        has_spreads=all(candidate.has_spread for candidate in candidates) if candidates else False,
        missing_fields=tuple(dict.fromkeys(missing)),
        description=description,
        notes=tuple(issues),
    )


def parse_vgcpastes_metadata(csv_text: str) -> dict[str, dict[str, str]]:
    """Sheet metadata by paste id, keeping rows the training filter discards."""
    rows = list(csv.reader(io.StringIO(csv_text)))
    header_index = next(
        (index for index, row in enumerate(rows) if row and row[0].strip() == "Team ID"), None
    )
    if header_index is None:
        return {}
    header = rows[header_index]
    columns = {name.strip(): index for index, name in enumerate(header) if name.strip()}
    paste_column = columns.get("Pokepaste")
    if paste_column is None:
        return {}

    out: dict[str, dict[str, str]] = {}
    for row in rows[header_index + 1 :]:
        if not row or not row[0].strip().upper().startswith("PC"):
            continue
        if paste_column >= len(row):
            continue
        match = _POKEPASTE_ID_RE.search(row[paste_column])
        if not match:
            continue

        def cell(name: str) -> str:
            index = columns.get(name)
            return row[index].strip() if index is not None and index < len(row) else ""

        out[match.group(1)] = {
            "team_id": row[0].strip(),
            "description": cell("Team Description"),
            "evs": cell("EVs"),
            "replica_status": cell("Replica Status"),
            "extracted": cell("Extracted paste?"),
        }
    return out


@dataclass(frozen=True)
class LocalCorpus:
    """The public teams available offline, with provenance for each."""

    records: tuple[PublicTeamRecord, ...] = ()
    source_paths: tuple[str, ...] = ()
    problems: tuple[str, ...] = field(default_factory=tuple)

    @property
    def with_spreads(self) -> int:
        return sum(1 for record in self.records if record.has_spreads)

    def summary(self) -> dict[str, Any]:
        return {
            "teams": len(self.records),
            "teams_with_full_spreads": self.with_spreads,
            "distinct_content_hashes": len({record.content_hash for record in self.records}),
            "sources": list(self.source_paths),
            "problems": list(self.problems),
        }


_INFERRED_SPREAD_BASES = frozenset({"inferred", "partial"})


def _drop_spread_lines(text: str) -> str:
    """Remove ``EVs:`` lines, keeping species, item, ability, nature and moves."""
    kept = [line for line in text.splitlines() if not line.strip().startswith("EVs:")]
    return "\n".join(kept) + "\n"


def load_local_public_teams(
    dex: ChampionsDex,
    *,
    pool_dir: Path | str | None = None,
    csv_cache: Path | str | None = None,
    retrieved_at: str = "",
) -> LocalCorpus:
    """Load every locally cached public team, including incomplete ones.

    A ``manifest.json`` beside the pastes may name each team's source and its
    ``spread_basis``. Spreads a fetcher inferred (``inferred``/``partial``) are
    dropped, so the record reports them missing instead of presenting a guess as
    a published spread. A manifest that names another regulation is refused.
    """
    directory = Path(pool_dir or BATTLE_HELPER_PUBLIC_TEAMS_DIR)
    problems: list[str] = []
    if not directory.is_dir():
        return LocalCorpus(problems=(f"public_team_dir_missing:{directory}",))

    manifest: Mapping[str, Any] = {}
    manifest_path = directory / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"manifest_unreadable:{exc}")
    declared = manifest.get("regulation")
    if declared and str(declared).upper() != REGULATION.code:
        return LocalCorpus(problems=(f"public_team_pool_regulation:{declared}!={REGULATION.code}:{directory}",))
    by_file = {
        str(entry.get("file")): entry for entry in (manifest.get("teams") or []) if entry.get("file")
    }
    sheet_url = str((manifest.get("sources") or {}).get("sheet_page") or "")

    sheet_metadata: dict[str, dict[str, str]] = {}
    csv_path = Path(csv_cache) if csv_cache is not None else Path(OPPONENT_CSV_CACHE)
    if csv_path.is_file():
        try:
            sheet_metadata = parse_vgcpastes_metadata(csv_path.read_text(encoding="utf-8"))
        except (OSError, csv.Error) as exc:
            problems.append(f"csv_cache_unreadable:{exc}")

    records: list[PublicTeamRecord] = []
    for path in sorted(directory.glob("*.txt")):
        entry = by_file.get(path.name, {})
        paste_id = str(entry.get("paste_id") or "")
        sheet = sheet_metadata.get(paste_id, {})
        team_id = str(entry.get("team_id") or sheet.get("team_id") or path.stem)
        spread_basis = str(entry.get("spread_basis") or "")
        source = CandidateSource(
            kind="published_team",
            name=str(entry.get("source_name") or (f"VGCPastes {team_id}" if team_id else "VGCPastes")),
            url=str(entry.get("source_url") or "")
            or (POKEPASTE_URL.format(paste_id=paste_id) if paste_id else sheet_url),
            retrieved_at=retrieved_at,
            population="public team sheets and tournament pastes",
            notes=tuple(
                note
                for note in (
                    f"sheet_evs={sheet.get('evs')}" if sheet.get("evs") else "",
                    f"replica_status={sheet.get('replica_status')}" if sheet.get("replica_status") else "",
                    f"spread_basis={spread_basis}" if spread_basis else "spread_may_have_been_converted_by_training_fetcher",
                    "inferred_spreads_dropped" if spread_basis in _INFERRED_SPREAD_BASES else "",
                )
                if note
            ),
        )
        text = path.read_text(encoding="utf-8")
        if spread_basis in _INFERRED_SPREAD_BASES:
            text = _drop_spread_lines(text)
        try:
            records.append(
                record_from_paste(
                    text,
                    dex=dex,
                    team_id=team_id,
                    source=source,
                    description=str(entry.get("description") or sheet.get("description") or ""),
                )
            )
        except Exception as exc:  # one bad paste must not lose the corpus
            problems.append(f"paste_unreadable:{path.name}:{exc}")

    return LocalCorpus(
        records=tuple(records),
        source_paths=(str(directory),) + ((str(csv_path),) if csv_path.is_file() else ()),
        problems=tuple(problems),
    )


def rosters_from_species_lists(
    species_lists: Iterable[Sequence[str]],
    *,
    dex: ChampionsDex,
    source: CandidateSource,
    id_prefix: str,
) -> tuple[PublicTeamRecord, ...]:
    """Roster-only records, e.g. tournament team lists that carry no spreads.

    These match a preview but supply nothing about stats, so every member is a
    bare species candidate and ``has_spreads`` stays false.
    """
    out: list[PublicTeamRecord] = []
    for index, species_list in enumerate(species_lists):
        names = [name for name in species_list if name]
        if len(names) < 2:
            continue
        roster = tuple(sorted(base_species_id(dex, name) for name in names))
        team_id = f"{id_prefix}:{index}"
        members = tuple(
            SetCandidate(
                candidate_id=f"{team_id}:{to_id(name)}",
                species=str(name),
                source=source,
                notes=("roster_only_record",),
            )
            for name in names
        )
        out.append(
            PublicTeamRecord(
                team_id=team_id,
                roster=roster,
                members=members,
                source=source,
                content_hash=hashlib.sha256(":".join(roster).encode("utf-8")).hexdigest(),
                has_spreads=False,
                missing_fields=tuple(f"{species}:spread" for species in roster),
                notes=("roster_only_record",),
            )
        )
    return tuple(out)
