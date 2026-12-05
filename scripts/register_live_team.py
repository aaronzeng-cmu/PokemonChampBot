#!/usr/bin/env python3
"""Register an explicitly supplied current live-team profile.

The repository's 622-team corpus contains Showdown exports but not the
in-game HP/profile evidence required by the CV bridge.  This command therefore
never synthesizes a live profile from a corpus export: an operator must supply
the six-Pokémon JSON produced by ``team_init`` and the matching Showdown export,
then acknowledge that the profile is current.  The manifest is updated only
after roster and hash checks pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.data.roster_profile import roster_species_key  # noqa: E402
from src.doubles.teams.team_corpus import analyze_team_export  # noqa: E402
from config.regulation import REGULATION, is_authoritative_regulation  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _species(value: Any) -> str:
    return roster_species_key(str(value or ""))


def _resolve_inside(root: Path, value: Path, *, label: str) -> Path:
    path = value.resolve()
    if root not in path.parents or not path.is_file():
        raise SystemExit(f"{label} must be an existing file under {root}: {path}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("teams/live_team_manifest.json"))
    parser.add_argument("--team-id", required=True, help="Stable live-team ID (not a corpus ID alias)")
    parser.add_argument("--profile", type=Path, required=True, help="Six-Pokémon team_init JSON profile")
    parser.add_argument("--showdown-export", type=Path, required=True, help="Matching Showdown export")
    parser.add_argument("--family-id", default=None, help="Optional roster-family provenance for audit logs")
    parser.add_argument(
        "--ack-current",
        action="store_true",
        help="Acknowledge that this profile matches the current in-game team",
    )
    parser.add_argument("--replace", action="store_true", help="Replace an existing entry with this exact team ID")
    parser.add_argument(
        "--profile-source",
        default="",
        help="Provenance note stored on the manifest entry",
    )
    args = parser.parse_args()
    if not args.ack_current:
        raise SystemExit("refusing to register a live team without --ack-current")
    manifest_path = args.manifest.resolve()
    root = manifest_path.parent
    if not manifest_path.is_file():
        raise SystemExit(f"live-team manifest not found: {manifest_path}")
    profile_path = _resolve_inside(root, args.profile, label="profile")
    export_path = _resolve_inside(root, args.showdown_export, label="showdown export")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or int(payload.get("schema_version", 0)) != 1:
        raise SystemExit("unsupported live-team manifest schema")
    if not is_authoritative_regulation(payload.get("authoritative_regulation")):
        raise SystemExit(
            f"live-team manifest must declare Regulation {REGULATION.code}"
        )
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    pokemon = profile.get("pokemon") if isinstance(profile, Mapping) else None
    if not isinstance(pokemon, list) or len(pokemon) != 6:
        raise SystemExit("profile must contain exactly six Pokemon")
    ordered_species = [_species(row.get("species")) for row in pokemon if isinstance(row, Mapping)]
    if len(ordered_species) != 6 or any(not value or value == "unknown" for value in ordered_species):
        raise SystemExit("profile contains unresolved species")
    moves: dict[str, list[str]] = {}
    for row, species in zip(pokemon, ordered_species):
        if not isinstance(row, Mapping):
            raise SystemExit("profile contains a non-object Pokemon row")
        raw_moves = row.get("moves")
        if not isinstance(raw_moves, list) or not raw_moves:
            raise SystemExit(f"{species} has no move list")
        moves[species] = [str(move).strip().casefold().replace(" ", "") for move in raw_moves if str(move).strip()]
        if not moves[species]:
            raise SystemExit(f"{species} has no usable moves")
    export_species, _ = analyze_team_export(export_path.read_text(encoding="utf-8"), team_id=args.team_id)
    if sorted(_species(value) for value in export_species) != sorted(ordered_species):
        raise SystemExit("profile and Showdown export rosters disagree")

    entries = list(payload.get("entries") or [])
    existing = [row for row in entries if isinstance(row, Mapping) and row.get("team_id") == args.team_id]
    if existing and not args.replace:
        raise SystemExit(f"team ID already registered; pass --replace to update: {args.team_id}")
    entry: dict[str, Any] = {
        "team_id": str(args.team_id),
        "profile": profile_path.relative_to(root).as_posix(),
        "showdown_export": export_path.relative_to(root).as_posix(),
        "profile_sha256": _sha256(profile_path),
        "showdown_sha256": _sha256(export_path),
        "species": ordered_species,
        "moves": moves,
        "execution_status": REGULATION.live_execution_status,
        "registered_by_acknowledgement": True,
    }
    if args.family_id:
        entry["family_id"] = str(args.family_id)
    if args.profile_source:
        entry["profile_source"] = str(args.profile_source)
    replaced = False
    kept: list[Any] = []
    for row in entries:
        if isinstance(row, Mapping) and row.get("team_id") == args.team_id:
            kept.append(entry)
            replaced = True
        else:
            kept.append(row)
    if not replaced:
        kept.append(entry)
    entries = kept
    output = dict(payload)
    output["entries"] = entries
    output["registration_note"] = (
        "Only explicitly supplied current in-game profiles may be registered. "
        "Corpus exports without HP/profile evidence remain simulator-only."
    )
    manifest_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "registered", "team_id": args.team_id, "manifest": str(manifest_path), "entry": entry}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

