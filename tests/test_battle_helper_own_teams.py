"""Recent own-team matching before zero-investment defaults."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import pytest

from config.regulation import REGULATION
from src.battle_helper.dex import DexUnavailable, get_dex

from src.battle_helper.observation_adapter import DirectStreamSnapshotAdapter
from src.battle_helper.own_teams import (
    archive_own_team_paste,
    imported_team_file,
    match_recent_own_team,
    recent_own_team_pastes,
)
from src.core.data.roster_profile import roster_species_key

from test_battle_helper_observation import direct_packet

RAIN = """Pelipper @ Focus Sash
Ability: Drizzle
Level: 50
EVs: 32 SpA / 32 Spe
Timid Nature
- Weather Ball
- Hurricane
- Tailwind
- Protect

Basculegion @ Choice Scarf
Ability: Adaptability
Level: 50
EVs: 32 Atk / 32 Spe
Jolly Nature
- Wave Crash
- Last Respects
- Aqua Jet
- Protect
"""

CURRENT = """Metagross @ Metagrossite
Ability: Clear Body
Level: 50
EVs: 32 HP / 32 Atk
Adamant Nature
- Iron Head
- Protect
- Stomping Tantrum
- Psychic Fangs
"""


def _touch(path: Path, when: datetime) -> None:
    stamp = when.timestamp()
    os.utime(path, (stamp, stamp))


def _pool(tmp_path: Path) -> None:
    teams = tmp_path / "teams"
    history = teams / "history"
    history.mkdir(parents=True)
    live = teams / "champions_live_team.txt"
    live.write_text(CURRENT, encoding="utf-8")
    rain = history / "rain.txt"
    rain.write_text(RAIN, encoding="utf-8")
    _touch(rain, datetime(2026, 9, 20, 12, 0))
    _touch(live, datetime(2026, 9, 21, 12, 0))


def test_newest_paste_wins_when_the_party_is_not_named_yet(tmp_path):
    _pool(tmp_path)
    pastes = recent_own_team_pastes(root=tmp_path)
    chosen = match_recent_own_team(set(), pastes)
    assert chosen is not None
    assert chosen.path.name == "champions_live_team.txt"


def test_named_party_matches_an_older_paste_instead_of_the_current_file(tmp_path):
    _pool(tmp_path)
    pastes = recent_own_team_pastes(root=tmp_path, limit=10)
    chosen = match_recent_own_team({"pelipper", "basculegion"}, pastes)
    assert chosen is not None
    assert chosen.path.name == "rain.txt"


def test_unmatched_party_does_not_keep_the_current_paste(tmp_path):
    _pool(tmp_path)
    pastes = recent_own_team_pastes(root=tmp_path)
    assert match_recent_own_team({"snorlax"}, pastes) is None


def test_partial_party_shared_by_two_rosters_does_not_guess(tmp_path):
    _pool(tmp_path)
    shared = tmp_path / "teams" / "history" / "shared.txt"
    shared.write_text(CURRENT + "\n" + RAIN, encoding="utf-8")
    pastes = recent_own_team_pastes(root=tmp_path)
    assert match_recent_own_team({"metagross"}, pastes) is None
    assert match_recent_own_team({"metagross", "pelipper"}, pastes).path == shared


def test_singles_and_doubles_history_are_isolated(tmp_path):
    _pool(tmp_path)
    singles = tmp_path / "teams" / "singles_bss_team.txt"
    singles.write_text(RAIN, encoding="utf-8")
    archived = archive_own_team_paste(singles)
    assert archived is not None and archived.parent.name == "singles"
    singles.write_text(CURRENT, encoding="utf-8")
    single_pool = recent_own_team_pastes(root=tmp_path, format_id=REGULATION.singles_format)
    double_pool = recent_own_team_pastes(root=tmp_path, format_id=REGULATION.doubles_format)
    assert {paste.path for paste in single_pool} == {singles, archived}
    assert archived not in {paste.path for paste in double_pool}


def test_history_collapses_duplicate_rosters_before_the_limit(tmp_path):
    teams = tmp_path / "teams"
    history = teams / "history"
    history.mkdir(parents=True)
    live = teams / "champions_live_team.txt"
    live.write_text(CURRENT, encoding="utf-8")
    _touch(live, datetime(2026, 9, 22, 12, 0))
    for index in range(12):
        path = history / f"team_{index:02d}.txt"
        path.write_text(
            "Pikachu\nAbility: Static\nLevel: 50\nEVs: 32 HP\n"
            "Hardy Nature\n- Thunderbolt\n- Protect\n",
            encoding="utf-8",
        )
        _touch(path, datetime(2026, 9, 1, 12, index))
    pastes = recent_own_team_pastes(root=tmp_path, limit=10)
    assert len(pastes) == 2
    assert pastes[0].path.name == "champions_live_team.txt"


def test_replacing_the_live_paste_archives_the_previous_roster(tmp_path):
    live = tmp_path / "champions_live_team.txt"
    live.write_text(CURRENT, encoding="utf-8")
    archived = archive_own_team_paste(live)
    assert archived is not None
    assert archived.parent.name == "history"
    assert archived.read_text(encoding="utf-8") == CURRENT
    assert archive_own_team_paste(live) == archived


def test_direct_stream_uses_the_matching_history_paste(tmp_path, monkeypatch):
    try:
        dex = get_dex()
    except DexUnavailable as exc:
        pytest.skip(str(exc))
    _pool(tmp_path)
    monkeypatch.setattr(
        "src.battle_helper.observation_adapter.recent_own_team_pastes",
        lambda **kwargs: recent_own_team_pastes(root=tmp_path, **kwargs),
    )
    packet = direct_packet(
        actives={"us": {"A": {"species": "Pelipper", "hp": 135, "max_hp": 135}}, "them": {}},
        player_party=[{"species": "Pelipper"}, {"species": "Basculegion"}],
    )
    adapter = DirectStreamSnapshotAdapter(
        lambda: packet,
        dex,
        clock=lambda: 1_000_500_000,
        attach_default_own_team=True,
    )
    built = adapter.latest()
    assert built is not None
    species = {roster_species_key(member.species) for member in built.members}
    assert species == {"pelipper", "basculegion"}
    pelipper = next(member for member in built.members if roster_species_key(member.species) == "pelipper")
    assert "Weather Ball" in pelipper.moves


def test_direct_stream_leaves_an_unknown_party_on_default_stats(tmp_path, monkeypatch):
    try:
        dex = get_dex()
    except DexUnavailable as exc:
        pytest.skip(str(exc))
    _pool(tmp_path)
    monkeypatch.setattr(
        "src.battle_helper.observation_adapter.recent_own_team_pastes",
        lambda **kwargs: recent_own_team_pastes(root=tmp_path, **kwargs),
    )
    packet = direct_packet(
        actives={"us": {"A": {"species": "Incineroar", "hp": 202, "max_hp": 202}}, "them": {}},
        player_party=[{"species": "Incineroar"}],
    )
    adapter = DirectStreamSnapshotAdapter(
        lambda: packet,
        dex,
        clock=lambda: 1_000_500_000,
        attach_default_own_team=True,
    )
    built = adapter.latest()
    assert built is not None
    assert built.members == ()


def test_singles_team_paste_requires_matching_observed_party(tmp_path, monkeypatch):
    try:
        dex = get_dex()
    except DexUnavailable as exc:
        pytest.skip(str(exc))
    singles_file = tmp_path / "teams" / "singles_bss_team.txt"
    singles_file.parent.mkdir()
    singles_file.write_text(CURRENT, encoding="utf-8")
    monkeypatch.setattr(
        "src.battle_helper.observation_adapter.own_team_file",
        lambda _format_id: singles_file,
    )
    monkeypatch.setattr(
        "src.battle_helper.observation_adapter.recent_own_team_pastes",
        lambda **kwargs: recent_own_team_pastes(root=tmp_path, **kwargs),
    )
    packet = direct_packet(
        format_id=REGULATION.singles_format,
        actives={"us": {"A": {"species": "Hippowdon", "hp": 215, "max_hp": 215}}, "them": {}},
        player_party=[{"species": "Hippowdon"}],
    )
    adapter = DirectStreamSnapshotAdapter(
        lambda: packet, dex, clock=lambda: 1_000_500_000, attach_default_own_team=True,
    )
    built = adapter.latest()
    assert built is not None
    assert built.members == ()


@pytest.mark.parametrize("format_id", [REGULATION.singles_format, REGULATION.doubles_format])
def test_shared_import_waits_for_party_then_supplies_exact_spreads(tmp_path, monkeypatch, format_id):
    path = imported_team_file(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(RAIN, encoding="utf-8")
    monkeypatch.setattr(
        "src.battle_helper.observation_adapter.recent_own_team_pastes",
        lambda **kwargs: recent_own_team_pastes(root=tmp_path, **kwargs),
    )
    packets = [direct_packet(format_id=format_id, actives={"us": {}, "them": {}}),
               direct_packet(format_id=format_id, sequence=11,
                             actives={"us": {"A": {"species": "Pelipper", "hp": 135, "max_hp": 135}},
                                      "them": {}},
                             player_party=[{"species": "Pelipper"}, {"species": "Basculegion"}])]
    adapter = DirectStreamSnapshotAdapter(lambda: packets.pop(0), get_dex(format_id=format_id),
                                         clock=lambda: 1_000_500_000, attach_default_own_team=True)
    waiting = adapter.latest()
    assert waiting.members == ()
    assert "saved_team:pending party" in waiting.snapshot.notes
    built = adapter.latest()
    assert {member.species for member in built.members} == {"Pelipper", "Basculegion"}
    assert built.members[0].spread.values["spa"] == 32
    assert "saved_team:imported" in built.snapshot.notes


def test_partial_party_shared_by_imported_and_format_team_stays_unresolved(tmp_path):
    _pool(tmp_path)
    imported_team_file(tmp_path).write_text(CURRENT + "\n" + RAIN, encoding="utf-8")
    pastes = recent_own_team_pastes(root=tmp_path, format_id=REGULATION.doubles_format)
    assert match_recent_own_team(set(), pastes) is None
    assert match_recent_own_team({"metagross"}, pastes) is None
    assert match_recent_own_team({"metagross", "pelipper"}, pastes).path == imported_team_file(tmp_path)


def test_connected_adapter_uses_replaced_team_on_next_packet(tmp_path, monkeypatch):
    from src.battle_helper.team_import import save_champions_team_paste

    monkeypatch.setenv("BATTLE_HELPER_STANDALONE", "1")
    monkeypatch.setenv("BATTLE_HELPER_HOME", str(tmp_path))
    save_champions_team_paste(RAIN)
    packet = direct_packet(
        actives={"us": {"A": {"species": "Pelipper", "hp": 135, "max_hp": 135}}, "them": {}},
        player_party=[{"species": "Pelipper"}, {"species": "Basculegion"}],
    )
    adapter = DirectStreamSnapshotAdapter(lambda: packet, get_dex(),
        clock=lambda: 1_000_500_000, attach_default_own_team=True)
    original = adapter.latest()
    assert original.members[1].spread.values["atk"] == 32
    save_champions_team_paste(RAIN.replace("32 Atk", "31 Atk"))
    packet["sequence"] += 1
    updated = adapter.latest()
    assert updated.members[1].spread.values["atk"] == 31
    assert updated.snapshot.context_fingerprint() != original.snapshot.context_fingerprint()
    assert "saved_team:imported" in updated.snapshot.notes
