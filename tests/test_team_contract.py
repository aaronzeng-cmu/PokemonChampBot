import hashlib
import json
from pathlib import Path

import pytest

from config.settings import AUTHORITATIVE_REGULATION
from src.cv_bridge.shadow_loop import ShadowLoop
from src.cv_bridge.team_contract import load_live_team_manifest

PROFILE = {
    "name": "Test",
    "format": "doubles",
    "pokemon": [
        {"species": species, "moves": ["Protect", "Tackle"]}
        for species in ("Pikachu", "Eevee", "Bulbasaur", "Charmander", "Squirtle", "Pidgey")
    ],
}


def _write_manifest(root: Path) -> Path:
    profile = root / "team.json"
    export = root / "team.txt"
    profile.write_text(json.dumps(PROFILE), encoding="utf-8")
    export.write_text(
        "\n\n".join(
            f"{species}\n- Protect\n- Tackle" for species in ("Pikachu", "Eevee", "Bulbasaur", "Charmander", "Squirtle", "Pidgey")
        ),
        encoding="utf-8",
    )
    payload = {
        "schema_version": 1,
        "authoritative_regulation": AUTHORITATIVE_REGULATION,
        "default_team_id": "test_team",
        "entries": [
            {
                "team_id": "test_team",
                "profile": "team.json",
                "showdown_export": "team.txt",
                "profile_sha256": hashlib.sha256(profile.read_bytes()).hexdigest(),
                "showdown_sha256": hashlib.sha256(export.read_bytes()).hexdigest(),
                "species": [mon["species"] for mon in PROFILE["pokemon"]],
                "moves": {mon["species"]: mon["moves"] for mon in PROFILE["pokemon"]},
            }
        ],
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_manifest_binds_profile_export_and_active_checks(tmp_path: Path) -> None:
    contract = load_live_team_manifest(_write_manifest(tmp_path))
    assert contract.team_id == "test_team"
    assert contract.profile_sha256 == hashlib.sha256(contract.profile_path.read_bytes()).hexdigest()
    assert contract.validate_roster(["Pikachu", "Eevee"]).complete is False
    assert contract.validate_active_species(["Pikachu", "Eevee"]).valid is True
    mismatch = contract.validate_roster(["Pikachu", "Eevee", "Bulbasaur", "Charmander", "Squirtle", "Mew"])
    assert mismatch.valid is False
    duplicate = contract.validate_roster(
        ["Pikachu", "Eevee", "Bulbasaur", "Charmander", "Squirtle", "Pikachu"]
    )
    assert duplicate.complete is True
    assert duplicate.valid is False
    assert contract.validate_active_species(["Mew"]).valid is False


def test_shadow_startup_profile_check_binds_roster_and_moves(tmp_path: Path) -> None:
    contract = load_live_team_manifest(_write_manifest(tmp_path))
    loop = ShadowLoop.__new__(ShadowLoop)
    loop.team_contract = contract
    loop.tracker = type(
        "Tracker",
        (),
        {
            "known_team_species": list(contract.ordered_species),
            "_known_team": {
                species: {"moves": list(contract.moves[species])}
                for species in contract.moves
            },
        },
    )()
    result = loop.validate_configured_team()
    assert result["status"] == "ok"


def test_shadow_startup_profile_check_latches_mismatch(tmp_path: Path) -> None:
    contract = load_live_team_manifest(_write_manifest(tmp_path))
    loop = ShadowLoop.__new__(ShadowLoop)
    loop.team_contract = contract
    loop.tracker = type(
        "Tracker",
        (),
        {
            "known_team_species": list(contract.ordered_species),
            "_known_team": {
                species: {"moves": ["wrongmove"]}
                for species in contract.moves
            },
        },
    )()
    loop._team_contract_failed = False
    loop._team_contract_last_error = None
    loop._session_interrupted = False
    loop._stop_after_battles = False
    loop.execute_taps = True
    loop.policy = object()
    loop.preview_policy = object()
    loop._battle_issues = []
    loop.deploy_session = None
    loop.save_battle_log = False
    result = loop.validate_configured_team()
    assert result["status"] == "mismatch"
    assert loop._team_contract_failed is True
    assert loop.execute_taps is False
    assert loop.policy is None


def test_profile_hash_mismatch_fails_closed(tmp_path: Path) -> None:
    path = _write_manifest(tmp_path)
    profile = tmp_path / "team.json"
    profile.write_text(profile.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="profile_sha256 mismatch"):
        load_live_team_manifest(path)
