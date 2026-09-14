"""Random opponent team selection from a downloaded meta pool."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Union

from poke_env.teambuilder import Teambuilder

from config.settings import (
    LOGS_DIR,
    OPPONENT_POOL_CURRICULUM,
    OPPONENT_POOL_DIR,
    OPPONENT_POOL_START_TEAMS,
    ROOT_DIR,
    SHUFFLE_TEAM_ORDER,
    TEAM_PATH,
)
from src.core.teams.roster import shuffle_showdown_team

POOL_SIZE_PATH = LOGS_DIR / "opponent_pool_size.json"


def read_pool_team_limit(default: int = OPPONENT_POOL_START_TEAMS) -> int:
    if not POOL_SIZE_PATH.is_file():
        return default
    try:
        data = json.loads(POOL_SIZE_PATH.read_text(encoding="utf-8"))
        return int(data.get("team_limit", default))
    except (json.JSONDecodeError, TypeError, ValueError):
        return default


def load_team_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def load_pool_manifest(pool_dir: Path) -> dict:
    manifest_path = pool_dir / "manifest.json"
    if manifest_path.is_file():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    files = sorted(pool_dir.glob("*.txt"))
    return {
        "count": len(files),
        "teams": [f.name for f in files],
    }


def _packed_team(showdown_export: str) -> str:
    mons = Teambuilder.parse_showdown_team(showdown_export)
    if len(mons) != 6:
        raise ValueError(f"Expected 6 Pokémon, got {len(mons)}")
    return Teambuilder.join_team(mons)


class PoolTeambuilder(Teambuilder):
    """Yield a random packed team from a pool of Showdown exports."""

    def __init__(
        self,
        team_exports: list[str],
        *,
        use_curriculum: bool | None = None,
        rng: random.Random | None = None,
    ):
        self._exports = team_exports
        self._rng = rng or random.Random()
        if use_curriculum is None:
            self._use_curriculum = OPPONENT_POOL_CURRICULUM
        else:
            self._use_curriculum = use_curriculum

    @property
    def team_count(self) -> int:
        return len(self._active_exports())

    @property
    def pool_size(self) -> int:
        return len(self._exports)

    def _active_exports(self) -> list[str]:
        if not self._use_curriculum:
            return self._exports
        limit = read_pool_team_limit(len(self._exports))
        return self._exports[:limit]

    def yield_team(self) -> str:
        pool = self._active_exports()
        if not pool:
            raise ValueError("Opponent team pool is empty")
        export = self._rng.choice(pool)
        if SHUFFLE_TEAM_ORDER:
            export = shuffle_showdown_team(export, rng=self._rng)
        return _packed_team(export)

    @classmethod
    def from_directory(
        cls,
        pool_dir: Path,
        *,
        use_curriculum: bool | None = None,
        rng: random.Random | None = None,
    ) -> PoolTeambuilder:
        exports = []
        for path in sorted(pool_dir.glob("*.txt")):
            text = load_team_text(path)
            if text:
                exports.append(text)
        if not exports:
            raise FileNotFoundError(f"No .txt teams in {pool_dir}")
        return cls(exports, use_curriculum=use_curriculum, rng=rng)


class ScheduledTeambuilder(Teambuilder):
    """Replay a materialized sequence of packed teams deterministically."""

    def __init__(self, teams: list[str], *, cycle: bool = True):
        if not teams:
            raise ValueError("A team schedule must contain at least one team")
        self._teams = [str(team).strip() for team in teams if str(team).strip()]
        if not self._teams:
            raise ValueError("A team schedule must contain at least one non-empty team")
        self._cycle = bool(cycle)
        self._cursor = 0

    @property
    def team_count(self) -> int:
        return len(self._teams)

    @property
    def cursor(self) -> int:
        return self._cursor

    def yield_team(self) -> str:
        if self._cursor >= len(self._teams) and not self._cycle:
            raise IndexError("Team schedule exhausted")
        team = self._teams[self._cursor % len(self._teams)]
        self._cursor += 1
        return team


def materialize_pool_schedule(
    pool_dir: Path,
    count: int,
    *,
    seed: int,
    use_curriculum: bool = False,
) -> list[str]:
    """Materialize the exact pool teams consumed by a paired evaluation."""
    if count <= 0:
        raise ValueError("count must be positive")
    exports: list[str] = []
    for path in sorted(pool_dir.glob("*.txt")):
        text = load_team_text(path)
        if text:
            exports.append(text)
    if not exports:
        raise FileNotFoundError(f"No .txt teams in {pool_dir}")
    rng = random.Random(seed)
    if use_curriculum:
        exports = exports[: max(1, min(len(exports), read_pool_team_limit(len(exports))))]
    result: list[str] = []
    for _ in range(count):
        export = rng.choice(exports)
        if SHUFFLE_TEAM_ORDER:
            export = shuffle_showdown_team(export, rng=rng)
        result.append(_packed_team(export))
    return result


def load_opponent_team_builder(
    *,
    use_pool: bool = True,
    pool_dir: Path | None = None,
    use_curriculum: bool | None = None,
    rng: random.Random | None = None,
) -> Union[str, PoolTeambuilder]:
    """Agent uses fixed team; opponents sample from pool when available."""
    pool_dir = pool_dir or OPPONENT_POOL_DIR
    if use_pool and pool_dir.is_dir():
        try:
            return PoolTeambuilder.from_directory(
                pool_dir,
                use_curriculum=use_curriculum,
                rng=rng,
            )
        except FileNotFoundError:
            pass
    return load_team_text(TEAM_PATH)


def load_agent_team(team_path: Path | None = None) -> str:
    """Load the learner's fixed Showdown team, with an explicit per-run override."""
    return load_team_text(team_path or TEAM_PATH)


def candidate_team_path(
    checkpoint: Path,
    explicit: Path | None = None,
) -> Path:
    """Resolve a candidate-bound team, falling back for legacy checkpoints."""
    if explicit is not None:
        return explicit
    metadata_paths = (
        checkpoint.with_suffix(".metadata.json"),
        checkpoint.with_suffix(".json"),
    )
    for metadata_path in metadata_paths:
        if not metadata_path.is_file():
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            contract = metadata.get("behavior_contract", {})
            recorded = contract.get("team")
            if recorded:
                resolved = Path(recorded)
                resolved = resolved if resolved.is_absolute() else ROOT_DIR / resolved
                expected_hash = contract.get("team_sha256")
                if expected_hash and resolved.is_file():
                    actual_hash = hashlib.sha256(resolved.read_bytes()).hexdigest()
                    if actual_hash != expected_hash:
                        raise ValueError(
                            f"Candidate team hash mismatch for {resolved}: "
                            f"expected {expected_hash}, got {actual_hash}"
                        )
                return resolved
        except (json.JSONDecodeError, TypeError):
            continue
    return TEAM_PATH


def opponent_pool_description(team: Union[str, PoolTeambuilder]) -> dict:
    if isinstance(team, PoolTeambuilder):
        return {
            "mode": "pool",
            "pool_size": team.pool_size,
            "active_teams": team.team_count,
            "use_curriculum": team._use_curriculum,
        }
    return {"mode": "mirror", "pool_size": 0, "active_teams": 1, "use_curriculum": False}
