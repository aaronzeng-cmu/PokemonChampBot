"""Match an observed party to saved pastes for its verified battle format."""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Mapping, Sequence

from config.helper_paths import working_root
from config.regulation import REGULATION
from src.core.data.roster_profile import roster_species_key

from .spec import load_team_paste

RECENT_OWN_TEAM_LIMIT = 10
IMPORTED_TEAM_NAME = "champions_imported_team.txt"


@dataclass(frozen=True)
class OwnTeamPaste:
    path: Path
    species: frozenset[str]
    modified_ns: int


def history_directory(root: Path | None = None, *, format_id: str | None = None) -> Path:
    folder = (root or working_root()) / "teams" / "history"
    return folder / "singles" if format_id == REGULATION.singles_format else folder


def imported_team_file(root: Path | None = None) -> Path:
    return (root or working_root()) / "teams" / IMPORTED_TEAM_NAME


def _imported_history(root: Path) -> Path:
    return root / "teams" / "history" / "imported"


def is_imported_team_path(path: Path) -> bool:
    return path.name == IMPORTED_TEAM_NAME or path.parent.name == "imported"


def recent_own_team_pastes(
    *,
    root: Path | None = None,
    limit: int = RECENT_OWN_TEAM_LIMIT,
    format_id: str | None = None,
) -> tuple[OwnTeamPaste, ...]:
    """Up to ``limit`` newest distinct rosters, current paste first by mtime."""

    base = root or working_root()
    files: list[Path] = []
    if format_id not in (None, REGULATION.doubles_format, REGULATION.singles_format):
        raise ValueError(f"Unsupported own-team format: {format_id}")
    live = base / "teams" / ("singles_bss_team.txt" if format_id == REGULATION.singles_format else "champions_live_team.txt")
    if live.is_file():
        files.append(live)
    if format_id != REGULATION.singles_format:
        reg_team = base / "teams" / REGULATION.team_filename
        if reg_team.is_file():
            files.append(reg_team)
        switch_pool = base / "teams" / REGULATION.switch_roster_dirname
        if switch_pool.is_dir():
            files.extend(sorted(path for path in switch_pool.glob("*.txt") if path.is_file()))
    folder = history_directory(base, format_id=format_id)
    if folder.is_dir():
        files.extend(path for path in folder.glob("*.txt") if path.is_file())
    if format_id in (REGULATION.singles_format, REGULATION.doubles_format):
        imported = imported_team_file(base)
        if imported.is_file():
            files.append(imported)
        imported_history = _imported_history(base)
        if imported_history.is_dir():
            files.extend(path for path in imported_history.glob("*.txt") if path.is_file())
    ranked = sorted(files, key=lambda path: path.stat().st_mtime_ns, reverse=True)
    chosen: list[OwnTeamPaste] = []
    seen: set[frozenset[str]] = set()
    for path in ranked:
        try:
            members, _issues = load_team_paste(path)
        except (OSError, ValueError):
            continue
        species = frozenset(
            key for member in members if (key := roster_species_key(member.species))
        )
        if not species or species in seen:
            continue
        seen.add(species)
        chosen.append(OwnTeamPaste(path, species, path.stat().st_mtime_ns))
        if len(chosen) >= limit:
            break
    return tuple(chosen)


def match_recent_own_team(
    observed: set[str],
    pastes: Sequence[OwnTeamPaste],
) -> OwnTeamPaste | None:
    """Unique matching roster; shared imports require named party evidence.

    An incomplete observed party can fit multiple different saved teams. In
    that case using either team's spreads would be an unsupported assumption.
    """

    keys = {key for value in observed if (key := roster_species_key(value))}
    if not keys:
        if any(is_imported_team_path(paste.path) for paste in pastes):
            return None
        return pastes[0] if pastes else None
    matches = [paste for paste in pastes if keys <= paste.species]
    return matches[0] if len(matches) == 1 else None


def party_species_from_packet(packet: Mapping[str, object]) -> set[str]:
    """Named player species. A full party list wins over the two actives."""

    party = packet.get("player_party")
    named = _species_keys(party if isinstance(party, (list, tuple)) else ())
    if named:
        return named
    keys: set[str] = set()
    keys.update(_species_keys(packet.get("observed_player")))
    actives = packet.get("actives")
    us = actives.get("us") if isinstance(actives, Mapping) else None
    if isinstance(us, Mapping):
        keys.update(_species_keys(us.values()))
    slots = packet.get("world_player_slots")
    if isinstance(slots, Mapping):
        keys.update(_species_keys(slots.values()))
    return keys


def archive_own_team_paste(path: Path) -> Path | None:
    """Keep the paste being replaced in the history pool."""

    if not path.is_file():
        return None
    history = path.parent / "history"
    if path.name == "singles_bss_team.txt":
        history /= "singles"
    elif path.name == IMPORTED_TEAM_NAME:
        history /= "imported"
    history.mkdir(parents=True, exist_ok=True)
    stamp = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y%m%d_%H%M%S")
    target = history / f"{stamp}.txt"
    index = 2
    payload = path.read_bytes()
    while target.exists():
        if target.read_bytes() == payload:
            return target
        target = history / f"{stamp}_{index}.txt"
        index += 1
    shutil.copy2(path, target)
    return target


def _species_keys(rows: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(rows, Mapping):
        rows = list(rows.values())
    elif isinstance(rows, str) or rows is None:
        return keys
    elif not isinstance(rows, (list, tuple)):
        try:
            rows = list(rows)  # type: ignore[arg-type]
        except TypeError:
            return keys
    for row in rows:
        if isinstance(row, str):
            species = row
        elif isinstance(row, Mapping):
            species = str(row.get("species") or "")
        else:
            continue
        key = roster_species_key(species)
        if key:
            keys.add(key)
    return keys
