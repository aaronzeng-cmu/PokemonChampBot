"""Manifest-bound live-team identity checks.

The CV bridge used to receive a dated JSON profile directly.  That made it easy
to run a model with a stale roster (or with a profile and Showdown export that
did not describe the same team).  This module keeps the selected live roster
explicit and gives the loop a small, side-effect-free fail-closed validator for
team-preview observations.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from poke_env.data import to_id_str

from config.settings import AUTHORITATIVE_REGULATION, is_authoritative_regulation
from src.core.data.roster_profile import roster_species_key
from src.doubles.teams.team_corpus import analyze_team_export


SCHEMA_VERSION = 1


def load_live_team_pool(path: Path | str) -> tuple[LiveTeamContract, ...]:
    """Load every registered profile, validating hashes before any device input."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = [row["team_id"] for row in payload["entries"]]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("team pool needs unique registered team IDs")
    return tuple(load_live_team_manifest(path, team_id=team_id) for team_id in ids)


def match_live_team(pool: tuple[LiveTeamContract, ...], observed: list[str]) -> dict[str, Any]:
    """Species identify a roster, never hidden item/move variants of that roster."""
    species = [_species_key(value) for value in observed]
    if len(species) != 6 or any(s in {"", "unknown"} for s in species) or len(set(species)) != 6:
        return {"status": "incomplete", "observed": species, "candidates": []}
    candidates = [team.team_id for team in pool if team.validate_roster(species).valid]
    return {"status": "matched" if len(candidates) == 1 else "ambiguous" if candidates else "unmatched",
            "observed": species, "candidates": candidates}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _species_key(value: Any) -> str:
    return roster_species_key(to_id_str(str(value or "")))


def _normal_species(values: Any) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple)):
        return ()
    return tuple(_species_key(value) for value in values if _species_key(value))


def _normal_moves(values: Any) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple)):
        return ()
    return tuple(to_id_str(str(value or "")) for value in values if to_id_str(str(value or "")))


@dataclass(frozen=True)
class TeamContractCheck:
    """Result of checking one observed roster or move map."""

    valid: bool
    complete: bool
    expected: tuple[str, ...]
    observed: tuple[str, ...]
    errors: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "complete": self.complete,
            "expected": list(self.expected),
            "observed": list(self.observed),
            "errors": list(self.errors),
        }


@dataclass(frozen=True)
class LiveTeamContract:
    """Pinned profile/export pair selected for one live session."""

    manifest_path: Path
    team_id: str
    profile_path: Path
    showdown_export_path: Path
    profile_sha256: str
    showdown_sha256: str
    species: tuple[str, ...]
    ordered_species: tuple[str, ...]
    moves: Mapping[str, tuple[str, ...]]
    authoritative_regulation: str = AUTHORITATIVE_REGULATION

    @property
    def manifest_sha256(self) -> str:
        return _sha256(self.manifest_path)

    @property
    def profile_fingerprint(self) -> str:
        payload = {
            "team_id": self.team_id,
            "species": list(self.ordered_species),
            "moves": {key: list(self.moves[key]) for key in sorted(self.moves)},
            "profile_sha256": self.profile_sha256,
            "showdown_sha256": self.showdown_sha256,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def as_dict(self) -> dict[str, Any]:
        return {
            "manifest": str(self.manifest_path),
            "manifest_sha256": self.manifest_sha256,
            "team_id": self.team_id,
            "profile": str(self.profile_path),
            "profile_sha256": self.profile_sha256,
            "showdown_export": str(self.showdown_export_path),
            "showdown_sha256": self.showdown_sha256,
            "species": list(self.ordered_species),
            "moves": {key: list(self.moves[key]) for key in sorted(self.moves)},
            "fingerprint": self.profile_fingerprint,
            "authoritative_regulation": self.authoritative_regulation,
        }

    def validate_roster(
        self,
        observed: Any,
        *,
        require_complete: bool = True,
        require_order: bool = False,
    ) -> TeamContractCheck:
        """Validate an OCR/sprite roster.

        Unknown or empty cells are treated as incomplete evidence rather than a
        disagreement.  Once all six species are resolved, any extra/missing
        species (or order when explicitly requested) is a hard mismatch.
        """

        raw = tuple(_species_key(value) for value in (observed or ()) if _species_key(value) not in {"", "unknown"})
        expected = self.ordered_species if require_order else self.species
        observed_set = tuple(sorted(set(raw)))
        expected_set = tuple(sorted(set(self.species)))
        # Six resolved cells are enough to decide whether this is a complete
        # roster read.  A duplicate then correctly becomes a set mismatch rather
        # than being treated as harmlessly incomplete evidence.
        complete = len(raw) >= len(self.species)
        if not complete:
            return TeamContractCheck(True, False, expected, raw)
        errors: list[str] = []
        if len(raw) != len(self.species):
            errors.append(
                f"roster cardinality mismatch: expected {len(self.species)}, got {len(raw)}"
            )
        if observed_set != expected_set:
            errors.append(
                f"species set mismatch: expected {list(expected_set)}, got {list(observed_set)}"
            )
        if require_order and tuple(raw[: len(self.ordered_species)]) != self.ordered_species:
            errors.append(
                f"species order mismatch: expected {list(self.ordered_species)}, got {list(raw)}"
            )
        return TeamContractCheck(not errors, True, expected, raw, tuple(errors))

    def validate_moves(
        self,
        observed_by_species: Mapping[str, Any] | None,
    ) -> TeamContractCheck:
        """Validate independently observed move lists when available.

        The current live perception path does not OCR the move list, so callers
        may pass ``None`` and receive an explicitly incomplete check.  Unknown
        species/moves never silently pass once a complete observation exists.
        """

        if not observed_by_species:
            return TeamContractCheck(True, False, self.species, ())
        observed_map = {
            _species_key(species): _normal_moves(moves)
            for species, moves in observed_by_species.items()
        }
        errors: list[str] = []
        for species, expected_moves in self.moves.items():
            if species not in observed_map:
                continue
            if set(observed_map[species]) != set(expected_moves):
                errors.append(
                    f"{species} moves mismatch: expected {list(expected_moves)}, "
                    f"got {list(observed_map[species])}"
                )
        unknown = sorted(set(observed_map) - set(self.moves))
        if unknown:
            errors.append(f"unknown species in move observation: {unknown}")
        complete = set(observed_map) >= set(self.moves)
        return TeamContractCheck(
            not errors,
            complete,
            self.species,
            tuple(sorted(observed_map)),
            tuple(errors),
        )

    def validate_active_species(self, observed: Any) -> TeamContractCheck:
        """Validate one or two resolved own active species.

        Active reads are intentionally partial (only two of six members), but a
        resolved species outside the pinned six is still an immediate contract
        violation.
        """

        raw = tuple(
            _species_key(value)
            for value in (observed or ())
            if _species_key(value) not in {"", "unknown"}
        )
        unknown = sorted(set(raw) - set(self.species))
        errors = (
            (f"unexpected active species: {unknown}",)
            if unknown
            else ()
        )
        return TeamContractCheck(not errors, bool(raw), self.species, raw, errors)


def load_live_team_manifest(
    path: Path | str,
    *,
    team_id: str | None = None,
) -> LiveTeamContract:
    """Load and hash-check one selected entry from a live-team manifest."""

    manifest_path = Path(path).resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if int(payload.get("schema_version", 0)) != SCHEMA_VERSION:
        raise ValueError(f"Unsupported live-team manifest schema: {payload.get('schema_version')}")
    if not is_authoritative_regulation(payload.get("authoritative_regulation", "")):
        raise ValueError(
            f"live-team manifest must declare Regulation {AUTHORITATIVE_REGULATION}"
        )
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("live-team manifest requires a non-empty entries list")
    selected_id = team_id or payload.get("default_team_id")
    if not isinstance(selected_id, str) or not selected_id.strip():
        raise ValueError("live-team manifest requires team_id or default_team_id")
    rows = [row for row in entries if isinstance(row, dict) and row.get("team_id") == selected_id]
    if len(rows) != 1:
        raise ValueError(f"live team {selected_id!r} is not uniquely registered")
    row = rows[0]
    root = manifest_path.parent

    def _required_path(name: str) -> Path:
        value = row.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{selected_id}: {name} is required")
        candidate = (root / value).resolve()
        if root not in candidate.parents or not candidate.is_file():
            raise FileNotFoundError(f"{selected_id}: {name} is outside/missing: {candidate}")
        return candidate

    profile_path = _required_path("profile")
    export_path = _required_path("showdown_export")

    def _checked_hash(name: str, candidate: Path) -> str:
        value = str(row.get(name) or "").lower()
        if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise ValueError(f"{selected_id}: {name} must be a SHA-256 digest")
        actual = _sha256(candidate)
        if actual != value:
            raise ValueError(f"{selected_id}: {name} mismatch; expected {value}, got {actual}")
        return actual

    profile_hash = _checked_hash("profile_sha256", profile_path)
    export_hash = _checked_hash("showdown_sha256", export_path)
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    pokemon = profile.get("pokemon") if isinstance(profile, dict) else None
    if not isinstance(pokemon, list) or len(pokemon) != 6:
        raise ValueError(f"{selected_id}: profile must contain exactly six Pokemon")
    ordered_species = tuple(_species_key(row.get("species")) for row in pokemon)
    if any(not species or species == "unknown" for species in ordered_species):
        raise ValueError(f"{selected_id}: profile contains an unresolved species")
    species = tuple(sorted(ordered_species))
    declared_species = _normal_species(row.get("species"))
    if declared_species and tuple(sorted(declared_species)) != species:
        raise ValueError(f"{selected_id}: manifest species do not match profile")
    export_species, _ = analyze_team_export(
        export_path.read_text(encoding="utf-8"), team_id=selected_id
    )
    export_roster = tuple(sorted(_species_key(value) for value in export_species))
    if export_roster != species:
        raise ValueError(f"{selected_id}: profile and Showdown export rosters disagree")
    moves = {
        _species_key(mon.get("species")): _normal_moves(mon.get("moves"))
        for mon in pokemon
    }
    declared_moves = row.get("moves")
    if isinstance(declared_moves, dict):
        expected_declared = {
            _species_key(key): _normal_moves(value)
            for key, value in declared_moves.items()
        }
        if expected_declared != moves:
            raise ValueError(f"{selected_id}: manifest moves do not match profile")
    return LiveTeamContract(
        manifest_path=manifest_path,
        team_id=selected_id,
        profile_path=profile_path,
        showdown_export_path=export_path,
        profile_sha256=profile_hash,
        showdown_sha256=export_hash,
        species=species,
        ordered_species=ordered_species,
        moves=moves,
        authoritative_regulation=str(payload.get("authoritative_regulation", "")).upper(),
    )
