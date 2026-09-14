import hashlib
import json
from pathlib import Path

import pytest

from src.doubles.rl.team_scheduler import (
    FamilyBalancedTeamScheduler,
    load_team_schedule,
    materialize_team_schedule,
    save_team_schedule,
)
from src.doubles.teams.team_corpus import load_team_corpus
from config.settings import AUTHORITATIVE_REGULATION, BATTLE_FORMAT


_BASE = """Incineroar @ Safety Goggles
Ability: Intimidate
Level: 50
- Fake Out
- Flare Blitz
- Knock Off
- Protect

Rillaboom @ Assault Vest
Ability: Grassy Surge
Level: 50
- Fake Out
- Grassy Glide
- Wood Hammer
- U-turn

Gholdengo @ Leftovers
Ability: Good as Gold
Level: 50
- Make It Rain
- Shadow Ball
- Nasty Plot
- Protect

Dragonite @ Choice Band
Ability: Inner Focus
Level: 50
- Extreme Speed
- Ice Spinner
- Stomping Tantrum
- Outrage

Farigiraf @ Sitrus Berry
Ability: Armor Tail
Level: 50
- Psychic
- Trick Room
- Helping Hand
- Protect

{last} @ Focus Sash
Ability: {ability}
Level: 50
- {move}
- Close Combat
- Aqua Jet
- Detect
"""


def _write_corpus(root: Path) -> Path:
    variants = [
        ("amoonguss", "Regenerator", "Spore"),
        ("pelipper", "Drizzle", "Weather Ball"),
        ("garchomp", "Rough Skin", "Earthquake"),
        ("gastrodon", "Storm Drain", "Earth Power"),
    ]
    rows = []
    for index, (last, ability, move) in enumerate(variants):
        split = "train"
        relative = Path(split) / f"team_{index}.txt"
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_BASE.format(last=last, ability=ability, move=move), encoding="utf-8")
        rows.append(
            {
                "team_id": f"team_{index}",
                "family_id": f"family_{index}",
                "split": split,
                "file": relative.as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "mb_legality": "showdown_verified",
                "source": {"name": "test"},
                "tags": ["test"],
            }
        )
    manifest = {
        "schema_version": 2,
        "corpus_id": "scheduler_test",
        "authoritative_regulation": AUTHORITATIVE_REGULATION,
        "battle_format": BATTLE_FORMAT,
        "role_policy": "symmetric",
        "split_policy": {
            "group_key": "family_id",
            "family_first_sampling": True,
            "target_team_counts": {"train": 4, "validation": 0, "holdout": 0},
            "target_family_counts": {"train": 4, "validation": 0, "holdout": 0},
            "achieved_team_counts": {"train": 4, "validation": 0, "holdout": 0},
            "achieved_family_counts": {"train": 4, "validation": 0, "holdout": 0},
        },
        "teams": rows,
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_schema_two_manifest_and_scheduler_are_deterministic(tmp_path: Path) -> None:
    corpus = load_team_corpus(_write_corpus(tmp_path), require_nonempty=True, require_showdown_verified=True)
    first = FamilyBalancedTeamScheduler(corpus, seed=42)
    second = FamilyBalancedTeamScheduler(corpus, seed=42)
    assignments_a = [first.next_assignment() for _ in range(12)]
    assignments_b = [second.next_assignment() for _ in range(12)]

    assert [row.as_dict() for row in assignments_a] == [row.as_dict() for row in assignments_b]
    assert [row.orientation for row in assignments_a] == [
        "candidate_challenges",
        "opponent_challenges",
    ] * 6
    assert all(row.learner.family_id != row.opponent.family_id for row in assignments_a)
    assert set(first.family_counts) == {"learner", "opponent"}
    assert sum(first.family_counts["learner"].values()) == 12
    assert first.orientation_counts == {
        "candidate_challenges": 6,
        "opponent_challenges": 6,
    }
    assert all(
        abs(counts["candidate_challenges"] - counts["opponent_challenges"]) <= 1
        for counts in first.family_orientation_counts.values()
    )


def test_validation_length_schedule_covers_each_family_in_both_orientations(
    tmp_path: Path,
) -> None:
    corpus = load_team_corpus(
        _write_corpus(tmp_path),
        require_nonempty=True,
        require_showdown_verified=True,
    )
    scheduler = FamilyBalancedTeamScheduler(corpus, seed=9)
    assignments = [scheduler.next_assignment() for _ in range(8)]
    assert all(
        counts == {"candidate_challenges": 1, "opponent_challenges": 1}
        for counts in scheduler.family_orientation_counts.values()
    )
    assert {row.orientation for row in assignments} == {
        "candidate_challenges",
        "opponent_challenges",
    }


def test_scheduler_can_allow_same_family_diagnostic(tmp_path: Path) -> None:
    corpus = load_team_corpus(_write_corpus(tmp_path), require_nonempty=True, require_showdown_verified=True)
    scheduler = FamilyBalancedTeamScheduler(corpus, seed=3, avoid_same_family=False)
    assignments = [scheduler.next_assignment() for _ in range(20)]
    # The option permits, but does not force, mirrors; all assignments still
    # carry two complete, independently hashed roster records.
    assert all(row.learner.sha256 and row.opponent.sha256 for row in assignments)
    assert any(row.learner.family_id == row.opponent.family_id for row in assignments)


def test_same_family_free_scheduler_requires_two_families(tmp_path: Path) -> None:
    manifest_path = _write_corpus(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["teams"] = [manifest["teams"][0]]
    manifest["split_policy"]["target_team_counts"] = {
        "train": 1,
        "validation": 0,
        "holdout": 0,
    }
    manifest["split_policy"]["target_family_counts"] = {
        "train": 1,
        "validation": 0,
        "holdout": 0,
    }
    manifest["split_policy"]["achieved_team_counts"] = {
        "train": 1,
        "validation": 0,
        "holdout": 0,
    }
    manifest["split_policy"]["achieved_family_counts"] = {
        "train": 1,
        "validation": 0,
        "holdout": 0,
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    corpus = load_team_corpus(manifest_path, require_nonempty=True, require_showdown_verified=True)
    with pytest.raises(ValueError, match="at least two roster families"):
        FamilyBalancedTeamScheduler(corpus, seed=1)


def test_materialized_schedule_round_trips_against_manifest(tmp_path: Path) -> None:
    corpus = load_team_corpus(_write_corpus(tmp_path), require_nonempty=True, require_showdown_verified=True)
    schedule = materialize_team_schedule(corpus, split="train", battles=6, seed=17)
    path = tmp_path / "schedule.json"
    save_team_schedule(schedule, path)
    loaded = load_team_schedule(path, corpus, split="train")
    assert loaded["sha256"] == schedule["sha256"]
    assert len(loaded["assignments"]) == 6
    assert loaded["orientation_counts"] == {
        "candidate_challenges": 3,
        "opponent_challenges": 3,
    }


def test_materialized_family_pool_round_trips_and_balances_orientation(
    tmp_path: Path,
) -> None:
    corpus = load_team_corpus(
        _write_corpus(tmp_path), require_nonempty=True, require_showdown_verified=True
    )
    schedule = materialize_team_schedule(
        corpus,
        split="train",
        battles=4,
        seed=19,
        family_pool_size=2,
    )
    assert schedule["family_pool_size"] == 2
    assert len(schedule["family_pool_ids"]) == 2
    assert all(
        counts == {"candidate_challenges": 1, "opponent_challenges": 1}
        for family, counts in schedule["learner_family_orientation_counts"].items()
        if family in schedule["family_pool_ids"]
    )
    path = tmp_path / "family-pool-schedule.json"
    save_team_schedule(schedule, path)
    loaded = load_team_schedule(path, corpus, split="train")
    assert loaded["family_pool_ids"] == schedule["family_pool_ids"]


def test_matched_orientation_schedule_reuses_exact_matchup(tmp_path: Path) -> None:
    corpus = load_team_corpus(_write_corpus(tmp_path), require_nonempty=True, require_showdown_verified=True)
    schedule = materialize_team_schedule(
        corpus,
        split="train",
        battles=4,
        seed=29,
        family_pool_size=2,
        matched_orientations=True,
    )
    assert schedule["matched_orientations"] is True
    assert schedule["orientation_counts"] == {
        "candidate_challenges": 2,
        "opponent_challenges": 2,
    }
    for first, second in zip(schedule["assignments"][::2], schedule["assignments"][1::2]):
        assert first["orientation_pair_id"] == second["orientation_pair_id"]
        assert first["learner"]["team_id"] == second["learner"]["team_id"]
        assert first["opponent"]["team_id"] == second["opponent"]["team_id"]
    path = tmp_path / "matched.json"
    save_team_schedule(schedule, path)
    loaded = load_team_schedule(path, corpus, split="train")
    assert loaded["matched_orientations"] is True


def test_matched_orientation_schedule_may_share_pair_seed(tmp_path: Path) -> None:
    corpus = load_team_corpus(_write_corpus(tmp_path), require_nonempty=True, require_showdown_verified=True)
    schedule = materialize_team_schedule(
        corpus,
        split="train",
        battles=2,
        seed=31,
        family_pool_size=2,
        matched_orientations=True,
    )
    schedule["assignments"][1]["rollout_seed"] = schedule["assignments"][0]["rollout_seed"]
    from src.doubles.rl.team_scheduler import schedule_digest

    schedule["sha256"] = schedule_digest(schedule)
    path = tmp_path / "matched-shared-seed.json"
    save_team_schedule(schedule, path)
    loaded = load_team_schedule(path, corpus, split="train")
    assert loaded["assignments"][0]["rollout_seed"] == loaded["assignments"][1]["rollout_seed"]
