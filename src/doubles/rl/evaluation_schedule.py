"""Materialized, replayable league evaluation schedules.

Static member lists are not enough for paired comparisons: pool teambuilders and
random guardrails can still draw different teams between two arms.  This module
materializes those choices once and binds them to a seed, member manifest, and
orientation sequence.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config.settings import OPPONENT_POOL_DIR
from src.doubles.rl.league import LeagueManifest
from src.doubles.teams.team_pool import materialize_pool_schedule

SCHEMA_VERSION = 1


def _member_seed(seed: int, member_id: str) -> int:
    digest = hashlib.sha256(f"{int(seed)}:{member_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**32)


def schedule_digest(schedule: dict[str, Any]) -> str:
    payload = {key: value for key, value in schedule.items() if key != "sha256"}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def build_evaluation_schedule(
    manifest: LeagueManifest,
    *,
    battles_per_member: int,
    seed: int,
    pool_dir: Path | None = None,
) -> dict[str, Any]:
    if battles_per_member <= 0:
        raise ValueError("battles_per_member must be positive")
    manifest.validate()
    pool_root = (pool_dir or OPPONENT_POOL_DIR).resolve()
    # The first battle is candidate-as-challenger and then roles alternate,
    # matching both direct evaluation and the training bridge's protocol.
    orientations = [
        "candidate_challenges" if index % 2 == 0 else "opponent_challenges"
        for index in range(battles_per_member)
    ]
    team_schedule: dict[str, list[str]] = {}
    policy_seeds: dict[str, int] = {}
    for member in manifest.members:
        policy_seeds[member.member_id] = _member_seed(seed, member.member_id)
        if member.team_mode == "pool":
            team_schedule[member.member_id] = materialize_pool_schedule(
                pool_root,
                battles_per_member,
                seed=policy_seeds[member.member_id],
                use_curriculum=False,
            )
    schedule: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": int(seed),
        "battles_per_member": int(battles_per_member),
        "member_ids": [member.member_id for member in manifest.members],
        "orientations": orientations,
        "team_schedule": team_schedule,
        "policy_seeds": policy_seeds,
        "pool_dir": str(pool_root),
        "pool_manifest_sha256": (
            hashlib.sha256((pool_root / "manifest.json").read_bytes()).hexdigest()
            if (pool_root / "manifest.json").is_file()
            else None
        ),
    }
    schedule["sha256"] = schedule_digest(schedule)
    return schedule


def save_evaluation_schedule(schedule: dict[str, Any], path: Path) -> str:
    expected = schedule_digest(schedule)
    payload = dict(schedule)
    payload["sha256"] = expected
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return expected


def load_evaluation_schedule(
    path: Path,
    manifest: LeagueManifest,
    *,
    battles_per_member: int | None = None,
) -> dict[str, Any]:
    schedule = json.loads(path.read_text(encoding="utf-8"))
    if int(schedule.get("schema_version", 0)) != SCHEMA_VERSION:
        raise ValueError(f"Unsupported evaluation schedule schema: {path}")
    if schedule.get("sha256") != schedule_digest(schedule):
        raise ValueError(f"Evaluation schedule hash mismatch: {path}")
    expected_members = [member.member_id for member in manifest.members]
    if list(schedule.get("member_ids") or []) != expected_members:
        raise ValueError("Evaluation schedule member list does not match manifest")
    count = int(schedule.get("battles_per_member", 0))
    if battles_per_member is not None and count != int(battles_per_member):
        raise ValueError(
            f"Evaluation schedule has {count} battles/member, requested {battles_per_member}"
        )
    orientations = list(schedule.get("orientations") or [])
    if len(orientations) != count or any(
        side not in {"candidate_challenges", "opponent_challenges"}
        for side in orientations
    ):
        raise ValueError("Evaluation schedule has invalid orientation sequence")
    team_schedule = schedule.get("team_schedule") or {}
    policy_seeds = schedule.get("policy_seeds") or {}
    for member in manifest.members:
        if member.team_mode == "pool":
            teams = team_schedule.get(member.member_id)
            if not isinstance(teams, list) or len(teams) != count:
                raise ValueError(
                    f"Evaluation schedule is missing teams for {member.member_id}"
                )
        if member.member_id not in policy_seeds:
            raise ValueError(f"Evaluation schedule is missing seed for {member.member_id}")
    return schedule
