"""Deterministic, family-first symmetric team scheduling for self-play.

The scheduler is deliberately independent of policy selection.  It chooses two
MB-legal training rosters for each episode, alternates which side challenges,
avoids same-family mirrors by default, and exposes immutable provenance for
rollout logs and evaluation reports.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

from src.doubles.teams.team_corpus import TeamCorpus, TeamCorpusEntry, TeamSplit


Orientation = Literal["candidate_challenges", "opponent_challenges"]


def _derived_seed(seed: int, episode_index: int) -> int:
    digest = hashlib.sha256(f"{int(seed)}:{int(episode_index)}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**32)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class TeamAssignment:
    """One complete symmetric training episode assignment."""

    episode_index: int
    schedule_seed: int
    rollout_seed: int
    candidate_challenges: bool
    learner: TeamCorpusEntry
    opponent: TeamCorpusEntry
    orientation_pair_id: str | None = None

    @property
    def orientation(self) -> Orientation:
        return (
            "candidate_challenges"
            if self.candidate_challenges
            else "opponent_challenges"
        )

    @property
    def learner_team(self) -> str:
        return self.learner.path.read_text(encoding="utf-8").strip()

    @property
    def opponent_team(self) -> str:
        return self.opponent.path.read_text(encoding="utf-8").strip()

    def as_dict(
        self,
        *,
        learner_policy_id: str | None = None,
        learner_policy_kind: str | None = None,
        opponent_policy_id: str | None = None,
        opponent_policy_kind: str | None = None,
    ) -> dict[str, Any]:
        """Serialize all lineage needed to reproduce this rollout."""

        return {
            "episode_index": int(self.episode_index),
            "schedule_seed": int(self.schedule_seed),
            "rollout_seed": int(self.rollout_seed),
            "orientation": self.orientation,
            "candidate_challenges": bool(self.candidate_challenges),
            "orientation_pair_id": self.orientation_pair_id,
            "learner": {
                "team_id": self.learner.team_id,
                "family_id": self.learner.family_id,
                "file": self.learner.path.as_posix(),
                "sha256": self.learner.sha256,
                "split": self.learner.split,
                "policy_id": learner_policy_id,
                "policy_kind": learner_policy_kind,
            },
            "opponent": {
                "team_id": self.opponent.team_id,
                "family_id": self.opponent.family_id,
                "file": self.opponent.path.as_posix(),
                "sha256": self.opponent.sha256,
                "split": self.opponent.split,
                "policy_id": opponent_policy_id,
                "policy_kind": opponent_policy_kind,
            },
            "learner_policy_id": learner_policy_id,
            "learner_policy_kind": learner_policy_kind,
        }


class FamilyBalancedTeamScheduler:
    """Sample two independent teams with balanced family exposure.

    A family is sampled before a variant within that family.  Counts are
    tracked separately for learner and opponent roles, so the same corpus can
    be used without allowing its largest roster families to dominate either
    role.  All choices are deterministic for ``seed``.
    """

    def __init__(
        self,
        corpus: TeamCorpus,
        *,
        split: TeamSplit = "train",
        seed: int = 0,
        avoid_same_family: bool = True,
        family_ids: Sequence[str] | None = None,
    ) -> None:
        if split not in {"train", "validation", "holdout"}:
            raise ValueError(f"Unsupported team split: {split}")
        entries = corpus.entries_for_split(split, require_showdown_verified=True)
        if not entries:
            raise ValueError(f"Team corpus split {split!r} is empty")
        available_families = {entry.family_id for entry in entries}
        if family_ids is not None:
            requested_families = tuple(dict.fromkeys(str(value) for value in family_ids))
            unknown = sorted(set(requested_families) - available_families)
            if unknown:
                raise ValueError(
                    f"family_ids contains families outside {split!r}: {unknown[:5]}"
                )
            if not requested_families:
                raise ValueError("family_ids must contain at least one family")
            entries = tuple(entry for entry in entries if entry.family_id in requested_families)
            if not entries:
                raise ValueError("family_ids selected no verified teams")
        self.corpus = corpus
        self.split = split
        self.seed = int(seed)
        self.avoid_same_family = bool(avoid_same_family)
        self._entries_by_family: dict[str, tuple[TeamCorpusEntry, ...]] = {
            family_id: tuple(
                sorted(
                    family_entries,
                    key=lambda entry: (entry.team_id, entry.sha256),
                )
            )
            for family_id, family_entries in _group_by_family(entries).items()
        }
        self._families = tuple(sorted(self._entries_by_family))
        if self.avoid_same_family and len(self._families) < 2:
            raise ValueError(
                "A same-family-free team schedule requires at least two roster families"
            )
        self._family_counts: dict[str, Counter[str]] = {
            "learner": Counter(),
            "opponent": Counter(),
        }
        self._team_counts: dict[str, Counter[str]] = {
            "learner": Counter(),
            "opponent": Counter(),
        }
        # Keep a globally alternating challenger schedule for compatibility,
        # while tracking orientation per learner family so repeated family
        # appearances are distributed across both p1/p2 roles.
        self._orientation_counts: Counter[str] = Counter()
        self._family_orientation_counts: dict[str, Counter[str]] = {
            family: Counter() for family in self._families
        }
        self._episode_index = 0

    @property
    def episode_index(self) -> int:
        return self._episode_index

    @property
    def family_counts(self) -> dict[str, dict[str, int]]:
        return {
            role: dict(sorted(counter.items()))
            for role, counter in self._family_counts.items()
        }

    @property
    def team_counts(self) -> dict[str, dict[str, int]]:
        return {
            role: dict(sorted(counter.items()))
            for role, counter in self._team_counts.items()
        }

    @property
    def orientation_counts(self) -> dict[str, int]:
        return {
            "candidate_challenges": self._orientation_counts[
                "candidate_challenges"
            ],
            "opponent_challenges": self._orientation_counts[
                "opponent_challenges"
            ],
        }

    @property
    def family_orientation_counts(self) -> dict[str, dict[str, int]]:
        return {
            family: {
                "candidate_challenges": counts["candidate_challenges"],
                "opponent_challenges": counts["opponent_challenges"],
            }
            for family, counts in sorted(self._family_orientation_counts.items())
        }

    def _choose_family(
        self,
        role: str,
        *,
        exclude_family: str | None,
        rng: random.Random,
        preferred_orientation: str | None = None,
    ) -> str:
        counts = self._family_counts[role]
        candidates = [
            family
            for family in self._families
            if not (self.avoid_same_family and exclude_family == family)
        ]
        if not candidates:
            # With the constructor guard this can only happen when the caller
            # explicitly allows same-family mirrors.
            candidates = list(self._families)
        minimum = min(counts[family] for family in candidates)
        candidates = [family for family in candidates if counts[family] == minimum]
        if role == "learner" and preferred_orientation in {
            "candidate_challenges",
            "opponent_challenges",
        }:
            # Among equally exposed families, prefer one with fewer episodes
            # in the orientation assigned to the current global slot.  This
            # preserves global alternation while making each family's own
            # orientation counts as even as the schedule length allows.
            other_orientation = (
                "opponent_challenges"
                if preferred_orientation == "candidate_challenges"
                else "candidate_challenges"
            )
            preferred = [
                family
                for family in candidates
                if self._family_orientation_counts[family][preferred_orientation]
                <= self._family_orientation_counts[family][other_orientation]
            ]
            if preferred:
                candidates = preferred
        return candidates[rng.randrange(len(candidates))]

    def _choose_variant(
        self,
        role: str,
        family_id: str,
        *,
        rng: random.Random,
    ) -> TeamCorpusEntry:
        counts = self._team_counts[role]
        entries = self._entries_by_family[family_id]
        minimum = min(counts[entry.team_id] for entry in entries)
        candidates = [entry for entry in entries if counts[entry.team_id] == minimum]
        return candidates[rng.randrange(len(candidates))]

    def next_assignment(self) -> TeamAssignment:
        episode_index = self._episode_index
        rng = random.Random(_derived_seed(self.seed, episode_index))
        learner_family = self._choose_family(
            "learner",
            exclude_family=None,
            rng=rng,
            preferred_orientation=(
                "candidate_challenges"
                if episode_index % 2 == 0
                else "opponent_challenges"
            ),
        )
        learner = self._choose_variant("learner", learner_family, rng=rng)
        opponent_family = self._choose_family(
            "opponent",
            exclude_family=learner_family,
            rng=rng,
        )
        opponent = self._choose_variant("opponent", opponent_family, rng=rng)
        candidate_challenges = episode_index % 2 == 0
        assignment = TeamAssignment(
            episode_index=episode_index,
            schedule_seed=self.seed,
            rollout_seed=_derived_seed(self.seed ^ 0xA5A5A5A5, episode_index),
            candidate_challenges=candidate_challenges,
            learner=learner,
            opponent=opponent,
        )
        self._record_assignment(assignment)
        self._episode_index += 1
        return assignment

    def _record_assignment(self, assignment: TeamAssignment) -> None:
        """Record one assignment's exposure counts.

        Kept separate from :meth:`next_assignment` so a matched-orientation
        schedule can register the mirrored member of a pair without sampling
        a second, unrelated matchup.
        """
        self._family_counts["learner"][assignment.learner.family_id] += 1
        self._family_counts["opponent"][assignment.opponent.family_id] += 1
        self._team_counts["learner"][assignment.learner.team_id] += 1
        self._team_counts["opponent"][assignment.opponent.team_id] += 1
        self._orientation_counts[assignment.orientation] += 1
        self._family_orientation_counts[assignment.learner.family_id][assignment.orientation] += 1

    def reset(self) -> None:
        """Reset counters so a replay of the same seed is byte-for-byte stable."""

        for counter in (*self._family_counts.values(), *self._team_counts.values()):
            counter.clear()
        self._orientation_counts.clear()
        for counter in self._family_orientation_counts.values():
            counter.clear()
        self._episode_index = 0


def schedule_digest(schedule: dict[str, Any]) -> str:
    """Hash a materialized schedule without including its stored hash."""

    payload = {key: value for key, value in schedule.items() if key != "sha256"}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def materialize_team_schedule(
    corpus: TeamCorpus,
    *,
    split: TeamSplit = "validation",
    battles: int,
    seed: int,
    avoid_same_family: bool = True,
    family_pool_size: int | None = None,
    family_ids: Sequence[str] | None = None,
    matched_orientations: bool = False,
) -> dict[str, Any]:
    """Create a replayable symmetric roster schedule for baseline/eval runs.

    When ``matched_orientations`` is enabled, consecutive assignments reuse
    the exact same learner/opponent team pair with the learner on p1 and p2
    respectively.  This is the paired orientation control; it keeps the
    matchup, team order, and schedule seed fixed while changing only side.
    """

    if battles <= 0:
        raise ValueError("battles must be positive")
    split_entries = corpus.entries_for_split(split, require_showdown_verified=True)
    available_families = tuple(sorted({entry.family_id for entry in split_entries}))
    if family_pool_size is not None:
        if family_pool_size <= 0:
            raise ValueError("family_pool_size must be positive when provided")
        if family_ids is not None:
            raise ValueError("family_pool_size and family_ids are mutually exclusive")
        if family_pool_size > len(available_families):
            raise ValueError(
                f"family_pool_size {family_pool_size} exceeds {len(available_families)} families"
            )
        # Hash-order the pool instead of taking lexical families so a small
        # confirmation sample does not systematically select one roster
        # naming prefix.  The order is deterministic and part of the schedule
        # artifact, so the selected family set is reproducible.
        family_ids = tuple(
            sorted(
                available_families,
                key=lambda family: hashlib.sha256(
                    f"{int(seed)}:{family}".encode("utf-8")
                ).digest(),
            )[: int(family_pool_size)]
        )
    elif family_ids is not None:
        family_ids = tuple(str(value) for value in family_ids)
    scheduler = FamilyBalancedTeamScheduler(
        corpus,
        split=split,
        seed=seed,
        avoid_same_family=avoid_same_family,
        family_ids=family_ids,
    )
    assignments: list[TeamAssignment] = []
    if matched_orientations:
        pair_count = (int(battles) + 1) // 2
        for pair_index in range(pair_count):
            first = scheduler.next_assignment()
            pair_id = f"{int(seed)}:orientation_pair:{pair_index:04d}"
            first = TeamAssignment(
                episode_index=first.episode_index,
                schedule_seed=first.schedule_seed,
                rollout_seed=first.rollout_seed,
                candidate_challenges=True,
                learner=first.learner,
                opponent=first.opponent,
                orientation_pair_id=pair_id,
            )
            assignments.append(first)
            if len(assignments) < int(battles):
                mirrored = TeamAssignment(
                    episode_index=first.episode_index + 1,
                    schedule_seed=int(seed),
                    rollout_seed=_derived_seed(int(seed) ^ 0xA5A5A5A5, first.episode_index + 1),
                    candidate_challenges=False,
                    learner=first.learner,
                    opponent=first.opponent,
                    orientation_pair_id=pair_id,
                )
                assignments.append(mirrored)
                # ``next_assignment`` already recorded the first member.  The
                # mirrored member is deliberately not re-sampled, but it
                # still contributes to exposure counts for a truthful report.
                scheduler._record_assignment(mirrored)
                # Advance the scheduler's episode counter to match the
                # materialized index; the next sampled pair must not reuse it.
                scheduler._episode_index += 1
    else:
        assignments = [scheduler.next_assignment() for _ in range(int(battles))]
    schedule: dict[str, Any] = {
        "schema_version": 1,
        "seed": int(seed),
        "battles": int(battles),
        "split": split,
        "corpus_id": corpus.corpus_id,
        "corpus_manifest": str(corpus.manifest_path),
        "corpus_manifest_sha256": _file_sha256(corpus.manifest_path),
        "avoid_same_family": bool(avoid_same_family),
        "matched_orientations": bool(matched_orientations),
        "family_pool_ids": list(family_ids) if family_ids is not None else list(available_families),
        "family_pool_size": len(family_ids) if family_ids is not None else len(available_families),
        "assignments": [assignment.as_dict() for assignment in assignments],
        "family_counts": scheduler.family_counts,
        "team_counts": scheduler.team_counts,
        "orientation_counts": scheduler.orientation_counts,
        "learner_family_orientation_counts": scheduler.family_orientation_counts,
    }
    schedule["sha256"] = schedule_digest(schedule)
    return schedule


def save_team_schedule(schedule: dict[str, Any], path: Path | str) -> str:
    """Write a materialized schedule atomically and return its digest."""

    path = Path(path)
    payload = dict(schedule)
    payload["sha256"] = schedule_digest(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return str(payload["sha256"])


def load_team_schedule(
    path: Path | str,
    corpus: TeamCorpus,
    *,
    split: TeamSplit | None = None,
) -> dict[str, Any]:
    """Load and verify a schedule before using it for paired evaluation."""

    path = Path(path).resolve()
    schedule = json.loads(path.read_text(encoding="utf-8"))
    if int(schedule.get("schema_version", 0)) != 1:
        raise ValueError(f"Unsupported team schedule schema: {path}")
    if schedule.get("sha256") != schedule_digest(schedule):
        raise ValueError(f"Team schedule hash mismatch: {path}")
    if schedule.get("corpus_id") != corpus.corpus_id:
        raise ValueError("Team schedule corpus_id does not match loaded corpus")
    if schedule.get("corpus_manifest_sha256") != _file_sha256(corpus.manifest_path):
        raise ValueError("Team schedule corpus manifest hash does not match loaded corpus")
    if split is not None and schedule.get("split") != split:
        raise ValueError(f"Team schedule split is {schedule.get('split')!r}, expected {split!r}")
    assignments = schedule.get("assignments")
    if not isinstance(assignments, list) or len(assignments) != int(schedule.get("battles", 0)):
        raise ValueError("Team schedule assignment count is invalid")
    schedule_seed = schedule.get("seed")
    if not isinstance(schedule_seed, int) or isinstance(schedule_seed, bool):
        raise ValueError("Team schedule seed must be an integer")
    if int(schedule.get("battles", 0)) <= 0:
        raise ValueError("Team schedule battles must be positive")
    schedule_split = schedule.get("split")
    if schedule_split not in {"train", "validation", "holdout"}:
        raise ValueError(f"Team schedule has invalid split: {schedule_split!r}")
    entries = {
        entry.team_id: entry
        for entry in corpus.entries_for_split(
            schedule_split, require_showdown_verified=True
        )
    }
    seen_episode_indices: set[int] = set()
    seen_rollout_seeds: set[int] = set()
    observed_family_counts: dict[str, Counter[str]] = {
        "learner": Counter(),
        "opponent": Counter(),
    }
    observed_team_counts: dict[str, Counter[str]] = {
        "learner": Counter(),
        "opponent": Counter(),
    }
    observed_orientation_counts: Counter[str] = Counter()
    observed_family_orientation_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for expected_index, row in enumerate(assignments):
        if not isinstance(row, dict):
            raise ValueError("Team schedule assignment must be an object")
        episode_index = row.get("episode_index")
        if not isinstance(episode_index, int) or isinstance(episode_index, bool):
            raise ValueError("Team schedule episode_index must be an integer")
        if episode_index != expected_index or episode_index in seen_episode_indices:
            raise ValueError("Team schedule episode indices are not contiguous")
        seen_episode_indices.add(episode_index)
        if row.get("schedule_seed") != schedule_seed:
            raise ValueError("Team schedule assignment seed does not match schedule")
        rollout_seed = row.get("rollout_seed")
        if not isinstance(rollout_seed, int) or isinstance(rollout_seed, bool):
            raise ValueError("Team schedule rollout_seed must be an integer")
        if rollout_seed in seen_rollout_seeds:
            # A paired orientation evaluation may intentionally replay the
            # same future RNG seed after swapping sides.  Permit that one
            # duplicate only for the adjacent member of a matched pair; all
            # unrelated schedule entries must retain unique seeds.
            paired_duplicate = False
            if bool(schedule.get("matched_orientations", False)) and expected_index % 2 == 1:
                previous = assignments[expected_index - 1]
                paired_duplicate = (
                    isinstance(previous, dict)
                    and row.get("orientation_pair_id") is not None
                    and row.get("orientation_pair_id") == previous.get("orientation_pair_id")
                    and rollout_seed == previous.get("rollout_seed")
                )
            if not paired_duplicate:
                raise ValueError("Team schedule rollout seeds must be unique outside matched orientation pairs")
        else:
            seen_rollout_seeds.add(rollout_seed)
        expected_orientation = (
            "candidate_challenges" if expected_index % 2 == 0 else "opponent_challenges"
        )
        for role in ("learner", "opponent"):
            record = row.get(role)
            if not isinstance(record, dict) or record.get("team_id") not in entries:
                raise ValueError(f"Team schedule references unknown {role} team")
            entry = entries[record["team_id"]]
            if record.get("sha256") != entry.sha256 or record.get("family_id") != entry.family_id:
                raise ValueError(f"Team schedule {role} lineage mismatch")
            if record.get("split") != entry.split or record.get("file") != entry.path.as_posix():
                raise ValueError(f"Team schedule {role} path/split lineage mismatch")
            observed_family_counts[role][entry.family_id] += 1
            observed_team_counts[role][entry.team_id] += 1
        if row.get("orientation") not in {"candidate_challenges", "opponent_challenges"}:
            raise ValueError("Team schedule has invalid orientation")
        if row["orientation"] != expected_orientation:
            raise ValueError("Team schedule orientation is not the deterministic alternating sequence")
        if bool(row.get("candidate_challenges")) != (row["orientation"] == "candidate_challenges"):
            raise ValueError("Team schedule candidate_challenges disagrees with orientation")
        observed_orientation_counts[row["orientation"]] += 1
        observed_family_orientation_counts[row["learner"]["family_id"]][
            row["orientation"]
        ] += 1
        if not bool(schedule.get("avoid_same_family", True)):
            continue
        if row["learner"].get("family_id") == row["opponent"].get("family_id"):
            raise ValueError("Team schedule contains a same-family mirror")
        if bool(schedule.get("matched_orientations", False)) and expected_index % 2 == 1:
            previous = assignments[expected_index - 1]
            if not isinstance(previous, dict):
                raise ValueError("matched orientation pair predecessor is invalid")
            if row.get("orientation_pair_id") is None or row.get("orientation_pair_id") != previous.get("orientation_pair_id"):
                raise ValueError("matched orientation pair IDs do not match")
            for role in ("learner", "opponent"):
                if row[role].get("team_id") != previous[role].get("team_id"):
                    raise ValueError("matched orientation pair changed a scheduled team")
    for key, observed in (
        ("family_counts", observed_family_counts),
        ("team_counts", observed_team_counts),
    ):
        recorded = schedule.get(key)
        expected = {
            role: dict(sorted(counter.items())) for role, counter in observed.items()
        }
        if recorded != expected:
            raise ValueError(f"Team schedule {key} do not match assignments")
    expected_orientation_counts = {
        "candidate_challenges": observed_orientation_counts["candidate_challenges"],
        "opponent_challenges": observed_orientation_counts["opponent_challenges"],
    }
    if (
        "orientation_counts" in schedule
        and schedule["orientation_counts"] != expected_orientation_counts
    ):
        raise ValueError("Team schedule orientation_counts do not match assignments")
    # ``FamilyBalancedTeamScheduler.family_orientation_counts`` deliberately
    # exposes every family in the selected split, including zero-count
    # families.  Preserve that shape when validating short schedules so a
    # materialized schedule can round-trip before it has covered the full
    # corpus.
    recorded_pool = schedule.get("family_pool_ids")
    if recorded_pool is None:
        split_families = sorted({entry.family_id for entry in corpus.entries_for_split(schedule_split)})
    else:
        if not isinstance(recorded_pool, list) or not recorded_pool:
            raise ValueError("Team schedule family_pool_ids must be a non-empty list")
        split_families = [str(value) for value in recorded_pool]
        available = {entry.family_id for entry in corpus.entries_for_split(schedule_split)}
        unknown_pool = sorted(set(split_families) - available)
        if unknown_pool:
            raise ValueError(f"Team schedule family_pool_ids reference unknown families: {unknown_pool[:3]}")
        assigned_families = {
            row[role].get("family_id")
            for row in assignments
            for role in ("learner", "opponent")
            if isinstance(row.get(role), dict)
        }
        if not assigned_families.issubset(set(split_families)):
            raise ValueError("Team schedule assignment family is outside family_pool_ids")
    expected_family_orientation_counts = {
        family: {
            "candidate_challenges": observed_family_orientation_counts[family][
                "candidate_challenges"
            ],
            "opponent_challenges": observed_family_orientation_counts[family][
                "opponent_challenges"
            ],
        }
        for family in split_families
    }
    if (
        "learner_family_orientation_counts" in schedule
        and schedule["learner_family_orientation_counts"]
        != expected_family_orientation_counts
    ):
        raise ValueError(
            "Team schedule learner_family_orientation_counts do not match assignments"
        )
    return schedule


def _group_by_family(
    entries: tuple[TeamCorpusEntry, ...],
) -> dict[str, list[TeamCorpusEntry]]:
    grouped: dict[str, list[TeamCorpusEntry]] = defaultdict(list)
    for entry in entries:
        grouped[entry.family_id].append(entry)
    return grouped


def load_family_balanced_scheduler(
    manifest_path: Path | str,
    *,
    split: TeamSplit = "train",
    seed: int = 0,
    avoid_same_family: bool = True,
    family_ids: Sequence[str] | None = None,
) -> FamilyBalancedTeamScheduler:
    """Convenience loader used by scripts and external experiment runners."""

    from src.doubles.teams.team_corpus import load_team_corpus

    corpus = load_team_corpus(
        manifest_path,
        require_nonempty=True,
        require_showdown_verified=True,
    )
    return FamilyBalancedTeamScheduler(
        corpus,
        split=split,
        seed=seed,
        avoid_same_family=avoid_same_family,
        family_ids=family_ids,
    )
