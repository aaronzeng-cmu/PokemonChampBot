"""Manifest-bound, role-neutral team corpora for general-policy training."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from poke_env.data import to_id_str
from poke_env.teambuilder import Teambuilder

from config.regulation import REGULATION as REGULATION_PROFILE
from config.settings import AUTHORITATIVE_REGULATION, BATTLE_FORMAT, is_authoritative_regulation

TeamSplit = Literal["train", "validation", "holdout"]

# Version 1 is the original family-grouped corpus.  Version 2 adds an
# immutable split-policy record describing family-count balancing and is
# intentionally accepted by the same strict loader so downstream consumers can
# share validation code.
SCHEMA_VERSION = 1
SUPPORTED_SCHEMA_VERSIONS = frozenset({1, 2})
REGULATION = AUTHORITATIVE_REGULATION
SPLITS: tuple[TeamSplit, ...] = ("train", "validation", "holdout")
LEGALITY_KEYS = tuple(
    dict.fromkeys(
        ("legality", REGULATION_PROFILE.legality_key, "mc_legality", "mb_legality")
    )
)
LEGALITY_STATES = frozenset({"pending", "showdown_verified"})
_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class TeamCorpusEntry:
    team_id: str
    family_id: str
    split: TeamSplit
    path: Path
    sha256: str
    legality: str
    source: dict[str, Any]
    tags: tuple[str, ...]
    roster: tuple[str, ...]
    canonical_fingerprint: str


@dataclass(frozen=True)
class TeamCorpus:
    manifest_path: Path
    corpus_id: str
    entries: tuple[TeamCorpusEntry, ...]
    family_first_sampling: bool = False

    def entries_for_split(
        self,
        split: TeamSplit,
        *,
        require_showdown_verified: bool = False,
    ) -> tuple[TeamCorpusEntry, ...]:
        if split not in SPLITS:
            raise ValueError(f"Unsupported team split: {split}")
        result = tuple(entry for entry in self.entries if entry.split == split)
        if require_showdown_verified:
            pending = [
                entry.team_id
                for entry in result
                if entry.legality != "showdown_verified"
            ]
            if pending:
                raise ValueError(
                    f"Split {split} contains teams without Showdown verification: "
                    + ", ".join(sorted(pending))
                )
        return result

    def summary(self) -> dict[str, Any]:
        split_counts = Counter(entry.split for entry in self.entries)
        legality_counts = Counter(entry.legality for entry in self.entries)
        family_counts = Counter(entry.family_id for entry in self.entries)
        split_family_counts = {
            split: len({entry.family_id for entry in self.entries if entry.split == split})
            for split in SPLITS
        }
        return {
            "corpus_id": self.corpus_id,
            "manifest": str(self.manifest_path),
            "team_count": len(self.entries),
            "family_count": len(family_counts),
            "split_counts": {split: split_counts[split] for split in SPLITS},
            "split_family_counts": split_family_counts,
            "family_first_sampling": self.family_first_sampling,
            "legality_counts": dict(sorted(legality_counts.items())),
        }


def _require_string(row: dict[str, Any], name: str, *, team_id: str) -> str:
    value = row.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{team_id}: {name} must be a non-empty string")
    return value.strip()


def _legality_value(raw: dict[str, Any], *, team_id: str) -> str:
    for key in LEGALITY_KEYS:
        if key in raw:
            value = _require_string(raw, key, team_id=team_id)
            if value not in LEGALITY_STATES:
                raise ValueError(
                    f"{team_id}: {key} must be one of {sorted(LEGALITY_STATES)}"
                )
            return value
    raise ValueError(f"{team_id}: legality, mc_legality, or mb_legality is required")


def _normalized_member(mon: Any) -> dict[str, Any]:
    species = to_id_str(mon.species or mon.nickname)
    if not species:
        raise ValueError("A team member is missing its species")
    return {
        "species": species,
        "item": to_id_str(mon.item or ""),
        "ability": to_id_str(mon.ability or ""),
        "nature": to_id_str(mon.nature or ""),
        "gender": str(mon.gender or ""),
        "level": int(mon.level or 100),
        "happiness": mon.happiness,
        "shiny": mon.shiny,
        "tera_type": to_id_str(mon.tera_type or ""),
        "evs": list(mon.evs),
        "ivs": list(mon.ivs),
        "moves": [to_id_str(move) for move in mon.moves],
    }


def analyze_team_export(
    export: str,
    *,
    team_id: str = "in_memory_team",
) -> tuple[tuple[str, ...], str]:
    """Return the roster and canonical fingerprint for a Showdown export."""

    try:
        mons = Teambuilder.parse_showdown_team(export)
    except Exception as exc:
        raise ValueError(f"{team_id}: invalid Showdown export: {exc}") from exc
    if len(mons) != 6:
        raise ValueError(f"{team_id}: expected exactly 6 Pokemon, got {len(mons)}")

    normalized = [_normalized_member(mon) for mon in mons]
    roster = tuple(sorted(member["species"] for member in normalized))
    if len(set(roster)) != len(roster):
        raise ValueError(f"{team_id}: duplicate species are not allowed")

    items = [member["item"] for member in normalized if member["item"]]
    if len(set(items)) != len(items):
        raise ValueError(f"{team_id}: duplicate held items are not allowed")

    # Team order and nicknames are presentation details, so they do not make a
    # distinct team. Move order remains significant because it is part of the
    # policy/action contract.
    canonical = json.dumps(
        sorted(normalized, key=lambda member: json.dumps(member, sort_keys=True)),
        sort_keys=True,
        separators=(",", ":"),
    )
    fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return roster, fingerprint


def _parse_team(path: Path, *, team_id: str) -> tuple[tuple[str, ...], str]:
    return analyze_team_export(path.read_text(encoding="utf-8"), team_id=team_id)


def load_team_corpus(
    manifest_path: Path | str,
    *,
    require_nonempty: bool = False,
    require_showdown_verified: bool = False,
) -> TeamCorpus:
    """Load and strictly validate a general-team manifest for the current regulation."""

    manifest_path = Path(manifest_path).resolve()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    schema_version = int(data.get("schema_version", 0))
    if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported team-corpus schema_version: {data.get('schema_version')}"
        )
    if not is_authoritative_regulation(data.get("authoritative_regulation")):
        raise ValueError(f"Team corpus must declare {REGULATION} as authoritative")
    if data.get("battle_format") != BATTLE_FORMAT:
        raise ValueError(f"Team corpus must use battle format {BATTLE_FORMAT}")
    if data.get("role_policy") != "symmetric":
        raise ValueError("General team corpus must use symmetric role assignment")
    split_policy = data.get("split_policy")
    if not isinstance(split_policy, dict) or split_policy.get("group_key") != "family_id":
        raise ValueError("Team corpus must group splits by family_id")
    if schema_version >= 2:
        if split_policy.get("family_first_sampling") is not True:
            raise ValueError("schema 2 team corpus must declare family_first_sampling")
        for key in ("target_team_counts", "target_family_counts", "achieved_team_counts", "achieved_family_counts"):
            values = split_policy.get(key)
            if not isinstance(values, dict) or any(split not in values for split in SPLITS):
                raise ValueError(f"schema 2 team corpus split_policy is missing {key}")
            if any(
                not isinstance(values[split], int) or isinstance(values[split], bool)
                or values[split] < 0
                for split in SPLITS
            ):
                raise ValueError(
                    f"schema 2 team corpus split_policy {key} must contain non-negative integers"
                )

    corpus_id = data.get("corpus_id")
    if not isinstance(corpus_id, str) or not _ID_PATTERN.fullmatch(corpus_id):
        raise ValueError("corpus_id must be a lowercase stable identifier")
    rows = data.get("teams")
    if not isinstance(rows, list):
        raise ValueError("teams must be a list")
    if require_nonempty and not rows:
        raise ValueError("Team corpus is empty")

    root = manifest_path.parent
    entries: list[TeamCorpusEntry] = []
    seen_ids: set[str] = set()
    family_splits: dict[str, set[str]] = defaultdict(set)
    roster_splits: dict[tuple[str, ...], set[str]] = defaultdict(set)
    fingerprints: dict[str, str] = {}

    for index, raw in enumerate(rows):
        if not isinstance(raw, dict):
            raise ValueError(f"teams[{index}] must be an object")
        provisional_id = str(raw.get("team_id") or f"teams[{index}]")
        team_id = _require_string(raw, "team_id", team_id=provisional_id)
        family_id = _require_string(raw, "family_id", team_id=team_id)
        if not _ID_PATTERN.fullmatch(team_id):
            raise ValueError(f"{team_id}: team_id is not a stable lowercase ID")
        if not _ID_PATTERN.fullmatch(family_id):
            raise ValueError(f"{team_id}: family_id is not a stable lowercase ID")
        if team_id in seen_ids:
            raise ValueError(f"Duplicate team_id: {team_id}")
        seen_ids.add(team_id)

        split = _require_string(raw, "split", team_id=team_id)
        if split not in SPLITS:
            raise ValueError(f"{team_id}: unsupported split {split}")
        relative = Path(_require_string(raw, "file", team_id=team_id))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"{team_id}: file must remain inside the corpus")
        if relative.suffix.lower() != ".txt" or relative.parts[0] != split:
            raise ValueError(f"{team_id}: file must be a .txt export below {split}/")
        path = (root / relative).resolve()
        if root not in path.parents:
            raise ValueError(f"{team_id}: file resolves outside the corpus")
        if not path.is_file():
            raise FileNotFoundError(f"{team_id}: team file not found: {path}")

        expected_hash = _require_string(raw, "sha256", team_id=team_id).lower()
        if not _SHA256_PATTERN.fullmatch(expected_hash):
            raise ValueError(f"{team_id}: sha256 must contain 64 lowercase hex digits")
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(
                f"{team_id}: sha256 mismatch; expected {expected_hash}, got {actual_hash}"
            )

        legality = _legality_value(raw, team_id=team_id)
        if require_showdown_verified and legality != "showdown_verified":
            raise ValueError(f"{team_id}: Regulation {REGULATION} legality is not verified")

        source = raw.get("source")
        if not isinstance(source, dict) or not str(source.get("name") or "").strip():
            raise ValueError(f"{team_id}: source.name must be recorded")
        tags = raw.get("tags", [])
        if not isinstance(tags, list) or not all(
            isinstance(tag, str) and _ID_PATTERN.fullmatch(tag) for tag in tags
        ):
            raise ValueError(f"{team_id}: tags must be stable lowercase IDs")

        roster, fingerprint = _parse_team(path, team_id=team_id)
        duplicate_id = fingerprints.get(fingerprint)
        if duplicate_id is not None:
            raise ValueError(f"{team_id}: exact duplicate of team {duplicate_id}")
        fingerprints[fingerprint] = team_id
        family_splits[family_id].add(split)
        roster_splits[roster].add(split)
        entries.append(
            TeamCorpusEntry(
                team_id=team_id,
                family_id=family_id,
                split=split,  # type: ignore[arg-type]
                path=path,
                sha256=actual_hash,
                legality=legality,
                source=dict(source),
                tags=tuple(tags),
                roster=roster,
                canonical_fingerprint=fingerprint,
            )
        )

    leaked_families = {
        family: sorted(splits)
        for family, splits in family_splits.items()
        if len(splits) > 1
    }
    if leaked_families:
        raise ValueError(f"Team families cross data splits: {leaked_families}")
    leaked_rosters = {
        ",".join(roster): sorted(splits)
        for roster, splits in roster_splits.items()
        if len(splits) > 1
    }
    if leaked_rosters:
        raise ValueError(f"Six-species rosters cross data splits: {leaked_rosters}")

    if schema_version >= 2:
        # The v2 split is a frozen experimental input.  Do not merely trust the
        # recorded counts: verify that the manifest rows still realize the
        # family/team allocation that was used to plan the experiment.
        actual_team_counts = {
            split: sum(entry.split == split for entry in entries)
            for split in SPLITS
        }
        actual_family_counts = {
            split: len(
                {entry.family_id for entry in entries if entry.split == split}
            )
            for split in SPLITS
        }
        if dict(split_policy["achieved_team_counts"]) != actual_team_counts:
            raise ValueError(
                "schema 2 team counts drift from split_policy: "
                f"recorded={split_policy['achieved_team_counts']}, actual={actual_team_counts}"
            )
        if dict(split_policy["achieved_family_counts"]) != actual_family_counts:
            raise ValueError(
                "schema 2 family counts drift from split_policy: "
                f"recorded={split_policy['achieved_family_counts']}, actual={actual_family_counts}"
            )

    return TeamCorpus(
        manifest_path=manifest_path,
        corpus_id=corpus_id,
        entries=tuple(entries),
        family_first_sampling=(
            schema_version >= 2 and split_policy.get("family_first_sampling") is True
        ),
    )
