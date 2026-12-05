"""Clipboard team imports must preserve every Champions spread."""
from __future__ import annotations

import pytest

from config.helper_paths import own_team_file
from config.regulation import REGULATION
from src.battle_helper.spec import SpecError, load_team_paste, parse_team_paste
from src.battle_helper.stats import StatSystem
from src.battle_helper.own_teams import imported_team_file, recent_own_team_pastes
from src.battle_helper.team_import import save_champions_team_paste


PASTE = ("Hippowdon (M) @ Leftovers\n"
         "Ability: Sand Stream\n"
         "EVs: 32 HP / 12 Def / 22 SpD\n"
         "Impish Nature\n"
         "- Earthquake\n"
         "- Yawn\n\n"
         "Indeedee (M) @ Focus Sash\n"
         "Ability: Psychic Surge\n"
         "EVs: 32 SpA / 2 SpD / 32 Spe\n"
         "Modest Nature\n"
         "- Expanding Force\n"
         "- Encore\n")


def test_paste_normalizes_clipboard_variants_without_losing_members():
    pasted = "\ufeff" + PASTE.replace("EVs:", "eVs :").replace("\n\n", "\n  \n").replace("\n", "\r\n")
    members, issues = parse_team_paste(pasted, stat_system="champions_points")
    assert [member.species for member in members] == ["Hippowdon", "Indeedee"]
    assert members[0].spread.values["spd"] == 22
    assert members[1].spread.values["spe"] == 32
    assert not issues


def test_champions_import_saves_exact_points_without_assumption_warning(tmp_path, monkeypatch):
    monkeypatch.setenv("BATTLE_HELPER_STANDALONE", "1")
    monkeypatch.setenv("BATTLE_HELPER_HOME", str(tmp_path))
    members = save_champions_team_paste(PASTE, REGULATION.singles_format)
    assert members == ("Hippowdon", "Indeedee")
    path = own_team_file(REGULATION.singles_format)
    parsed, issues = load_team_paste(path, stat_system="champions_points")
    assert not issues
    assert parsed[0].spread.system is StatSystem.CHAMPIONS_POINTS
    assert parsed[0].spread.values["hp"] == 32


def test_invalid_paste_does_not_replace_existing_team(tmp_path, monkeypatch):
    monkeypatch.setenv("BATTLE_HELPER_STANDALONE", "1")
    monkeypatch.setenv("BATTLE_HELPER_HOME", str(tmp_path))
    save_champions_team_paste(PASTE, REGULATION.singles_format)
    path = own_team_file(REGULATION.singles_format)
    original = path.read_bytes()
    with pytest.raises(SpecError, match="invalid Champions points"):
        save_champions_team_paste(PASTE.replace("32 HP", "252 HP"), REGULATION.singles_format)
    assert path.read_bytes() == original


def test_malformed_species_line_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("BATTLE_HELPER_STANDALONE", "1")
    monkeypatch.setenv("BATTLE_HELPER_HOME", str(tmp_path))
    with pytest.raises(SpecError, match="Unknown Pokémon"):
        save_champions_team_paste(PASTE.replace("Hippowdon", "Not A Pokémon"), REGULATION.singles_format)


def test_unassigned_import_preserves_points_and_is_available_in_both_formats(tmp_path, monkeypatch):
    monkeypatch.setenv("BATTLE_HELPER_STANDALONE", "1")
    monkeypatch.setenv("BATTLE_HELPER_HOME", str(tmp_path))
    assert save_champions_team_paste(PASTE) == ("Hippowdon", "Indeedee")
    path = imported_team_file()
    parsed, issues = load_team_paste(path, stat_system="champions_points")
    assert not issues and parsed[0].spread.values["spd"] == 22
    for format_id in (REGULATION.singles_format, REGULATION.doubles_format):
        assert not own_team_file(format_id).exists()
        assert recent_own_team_pastes(format_id=format_id)[0].path == path
    original = path.read_bytes()
    with pytest.raises(SpecError, match="invalid Champions points"):
        save_champions_team_paste(PASTE.replace("32 HP", "252 HP"))
    assert path.read_bytes() == original


def test_replacing_unassigned_import_keeps_previous_roster_in_shared_history(tmp_path, monkeypatch):
    monkeypatch.setenv("BATTLE_HELPER_STANDALONE", "1")
    monkeypatch.setenv("BATTLE_HELPER_HOME", str(tmp_path))
    save_champions_team_paste(PASTE)
    save_champions_team_paste(PASTE.split("\n\n")[0])
    archived = list((tmp_path / "teams" / "history" / "imported").glob("*.txt"))
    assert len(archived) == 1 and archived[0].read_text(encoding="utf-8") == PASTE
    for format_id in (REGULATION.singles_format, REGULATION.doubles_format):
        assert len(recent_own_team_pastes(format_id=format_id)) == 2


def test_failed_atomic_replace_preserves_live_team(tmp_path, monkeypatch):
    monkeypatch.setenv("BATTLE_HELPER_STANDALONE", "1")
    monkeypatch.setenv("BATTLE_HELPER_HOME", str(tmp_path))
    save_champions_team_paste(PASTE)
    original = imported_team_file().read_bytes()
    def fail_replace(*args):
        raise OSError("replacement failed")
    monkeypatch.setattr("src.battle_helper.team_import.os.replace", fail_replace)
    with pytest.raises(OSError, match="replacement failed"):
        save_champions_team_paste(PASTE.split("\n\n")[0])
    assert imported_team_file().read_bytes() == original
    assert not list(imported_team_file().parent.glob("*.tmp"))
