"""Validate and save a pasted Champions team for live helper use."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from config.helper_paths import own_team_file

from .dex import get_dex
from .own_teams import archive_own_team_paste, imported_team_file
from .spec import SpecError, normalize_team_paste, parse_team_paste
from .stats import StatSystem, validate_spread


def save_champions_team_paste(text: str, format_id: str | None = None) -> tuple[str, ...]:
    normalized = normalize_team_paste(text)
    if len(normalized.encode("utf-8")) > 65536:
        raise SpecError("Team paste is too large")
    members, _ = parse_team_paste(normalized, stat_system=StatSystem.CHAMPIONS_POINTS.value)
    if not 1 <= len(members) <= 6:
        raise SpecError("Expected one to six team members")
    for member in members:
        validation = validate_spread(member.spread)
        if not validation.legal:
            raise SpecError(f"{member.species}: invalid Champions points ({', '.join(validation.problems)})")
    if format_id is None:
        from config.regulation import REGULATION

        dexes = [get_dex(format_id=candidate) for candidate in
                 (REGULATION.singles_format, REGULATION.doubles_format)]
        for member in members:
            if not any(dex.species(member.species) is not None for dex in dexes):
                raise SpecError(f"Unknown Pokémon in pasted team: {member.species}")
        # A paste has no reliable format marker. Preserve it in a shared pool
        # and let verified battle/party evidence choose the applicable team.
        destination = imported_team_file()
    else:
        dex = get_dex(format_id=format_id)
        for member in members:
            if dex.species(member.species) is None:
                raise SpecError(f"Unknown Pokémon in pasted team: {member.species}")
        destination = own_team_file(format_id)
    destination.parent.mkdir(parents=True, exist_ok=True)
    archive_own_team_paste(destination)
    # Live polling must see either the old paste or the complete validated one.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                         suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(normalized)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return tuple(member.species for member in members)
