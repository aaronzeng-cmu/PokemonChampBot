import hashlib
import json
from pathlib import Path

import pytest

from src.doubles.teams.team_corpus import load_team_corpus
from config.settings import AUTHORITATIVE_REGULATION, BATTLE_FORMAT


TEAM_A = """Incineroar @ Safety Goggles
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

Urshifu-Rapid-Strike @ Focus Sash
Ability: Unseen Fist
Level: 50
- Surging Strikes
- Close Combat
- Aqua Jet
- Detect
"""

TEAM_B = TEAM_A.replace("Urshifu-Rapid-Strike", "Pelipper").replace(
    "Ability: Unseen Fist", "Ability: Drizzle"
).replace("Surging Strikes", "Weather Ball")


def _write_manifest(
    root: Path,
    rows: list[dict],
) -> Path:
    payload = {
        "schema_version": 1,
        "corpus_id": "test_mc_corpus",
        "authoritative_regulation": AUTHORITATIVE_REGULATION,
        "battle_format": BATTLE_FORMAT,
        "role_policy": "symmetric",
        "split_policy": {"group_key": "family_id"},
        "teams": rows,
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _add_team(
    root: Path,
    *,
    team_id: str,
    family_id: str,
    split: str,
    export: str,
    legality: str = "showdown_verified",
) -> dict:
    relative = Path(split) / f"{team_id}.txt"
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(export, encoding="utf-8")
    return {
        "team_id": team_id,
        "family_id": family_id,
        "split": split,
        "file": relative.as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "mc_legality": legality,
        "source": {"name": "test fixture"},
        "tags": ["balance"],
    }


def test_empty_scaffold_is_valid_but_can_be_rejected_for_training(tmp_path: Path) -> None:
    manifest = _write_manifest(tmp_path, [])
    corpus = load_team_corpus(manifest)
    assert corpus.summary()["team_count"] == 0
    with pytest.raises(ValueError, match="empty"):
        load_team_corpus(manifest, require_nonempty=True)


def test_role_neutral_manifest_loads_split_entries(tmp_path: Path) -> None:
    row = _add_team(
        tmp_path,
        team_id="balance_001",
        family_id="balance_family",
        split="train",
        export=TEAM_A,
    )
    corpus = load_team_corpus(_write_manifest(tmp_path, [row]))
    entries = corpus.entries_for_split("train", require_showdown_verified=True)
    assert [entry.team_id for entry in entries] == ["balance_001"]
    assert corpus.summary()["split_counts"]["train"] == 1


def test_family_cannot_cross_splits(tmp_path: Path) -> None:
    rows = [
        _add_team(
            tmp_path,
            team_id="family_train",
            family_id="shared_family",
            split="train",
            export=TEAM_A,
        ),
        _add_team(
            tmp_path,
            team_id="family_validation",
            family_id="shared_family",
            split="validation",
            export=TEAM_B,
        ),
    ]
    with pytest.raises(ValueError, match="families cross"):
        load_team_corpus(_write_manifest(tmp_path, rows))


def test_identical_roster_cannot_cross_splits_under_new_family(tmp_path: Path) -> None:
    variant = TEAM_A.replace("Nasty Plot", "Thunderbolt")
    rows = [
        _add_team(
            tmp_path,
            team_id="roster_train",
            family_id="family_one",
            split="train",
            export=TEAM_A,
        ),
        _add_team(
            tmp_path,
            team_id="roster_holdout",
            family_id="family_two",
            split="holdout",
            export=variant,
        ),
    ]
    with pytest.raises(ValueError, match="rosters cross"):
        load_team_corpus(_write_manifest(tmp_path, rows))


def test_hash_and_legality_are_strict(tmp_path: Path) -> None:
    row = _add_team(
        tmp_path,
        team_id="pending_001",
        family_id="pending_family",
        split="train",
        export=TEAM_A,
        legality="pending",
    )
    manifest = _write_manifest(tmp_path, [row])
    with pytest.raises(ValueError, match="legality is not verified"):
        load_team_corpus(manifest, require_showdown_verified=True)

    row["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_team_corpus(_write_manifest(tmp_path, [row]))


def test_schema_two_split_policy_counts_are_checked(tmp_path: Path) -> None:
    row = _add_team(
        tmp_path,
        team_id="v2_team",
        family_id="v2_family",
        split="train",
        export=TEAM_A,
    )
    manifest = json.loads(_write_manifest(tmp_path, [row]).read_text(encoding="utf-8"))
    manifest["schema_version"] = 2
    manifest["split_policy"] = {
        "group_key": "family_id",
        "family_first_sampling": True,
        "target_team_counts": {"train": 1, "validation": 0, "holdout": 0},
        "target_family_counts": {"train": 1, "validation": 0, "holdout": 0},
        "achieved_team_counts": {"train": 1, "validation": 0, "holdout": 0},
        "achieved_family_counts": {"train": 1, "validation": 0, "holdout": 0},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    corpus = load_team_corpus(path, require_nonempty=True)
    assert corpus.summary()["split_family_counts"] == {
        "train": 1,
        "validation": 0,
        "holdout": 0,
    }

    manifest["split_policy"]["achieved_team_counts"]["train"] = 2
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="team counts drift"):
        load_team_corpus(path, require_nonempty=True)
