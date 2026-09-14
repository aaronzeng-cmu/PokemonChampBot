from pathlib import Path
from dataclasses import replace

import numpy as np
import pytest

from src.cv_bridge.frame_replay import ReplayBridge, restore_team, snapshot_team
from src.cv_bridge.frame_stream import FramePacket
from src.cv_bridge.shadow_loop import ShadowLoop
from src.cv_bridge.team_contract import load_live_team_pool, match_live_team
from src.core.data.roster_profile import roster_species_key
from config.regulation import REGULATION


MANIFEST = Path("teams/live_team_manifest.json")


def test_pool_matches_registered_team_in_any_row_order_but_never_guesses_variants():
    pool = load_live_team_pool(MANIFEST)
    clams = next(t for t in pool if t.team_id == "champions_live_clams")
    assert match_live_team(pool, list(reversed(clams.ordered_species)))["candidates"] == [clams.team_id]
    assert match_live_team(pool, ["unknown"] + list(clams.ordered_species)[1:])["status"] == "incomplete"
    assert match_live_team(pool, ["sinistcha"] * 6)["status"] == "incomplete"
    assert match_live_team(pool, ["pikachu"] + list(clams.ordered_species)[1:])["status"] == "unmatched"
    camerupt = next(t for t in pool if t.team_id == "mb_current_camerupt_room_v3")
    assert match_live_team(pool, list(camerupt.ordered_species))["candidates"] == [camerupt.team_id]
    duplicate_pool = (*pool, replace(camerupt, team_id="test_same_species_variant"))
    assert match_live_team(duplicate_pool, list(camerupt.ordered_species))["status"] == "ambiguous"


class Preview:
    ocr_enabled = False
    state = "TEAM_PREVIEW"
    def __init__(self, species):
        self.species = list(species)
    def get_current_state(self, _frame):
        return self.state
    def parse_team_preview(self, _frame):
        return {"ally_team": self.species, "enemy_team": ["unknown"] * 6}
    def set_own_team(self, species):
        self.own = species
    def set_enemy_team(self, _species):
        pass
    def reset_log_frame_buffer(self):
        pass


def packet(index):
    return FramePacket(index, index, index, "2026-09-08T00:00:00+00:00", np.zeros((40, 40, 3), dtype=np.uint8))


@pytest.mark.parametrize("execute_taps", [False, True])
def test_loop_waits_for_distinct_frames_and_reloads_clean_team_each_battle(tmp_path, execute_taps):
    pool = load_live_team_pool(MANIFEST)
    clams = pool[0]
    perception = Preview(clams.ordered_species)
    loop = ShadowLoop(bridge=ReplayBridge(), perception=perception, team_pool=pool,
                      execute_taps=execute_taps,
                      save_screenshots=False, save_battle_log=False, screenshot_dir=tmp_path)
    loop.tracker.load_player_team_file(pool[1].profile_path)
    for _ in range(2):
        row = loop.process_packet(packet(1), observed_at_s=1)
        assert row["team_detection"]["status"] == "confirming"
        assert loop.team_contract is None
    row = loop.process_packet(packet(2), observed_at_s=2)
    assert row["team_detection"]["status"] == "ready"
    assert loop.team_contract.team_id == clams.team_id
    roster = loop.tracker.state.team_roster["p1"]
    assert len(roster) == 6
    assert {roster_species_key(s) for s in roster} == set(clams.ordered_species)
    assert loop.tracker._known_team["milotic"]["max_hp"] == 202
    assert loop.tracker._known_team["golisopod"]["moves"][0] == "firstimpression"
    loop._reset_battle_context()
    assert not loop._auto_team_ready
    perception.species = list(pool[1].ordered_species)
    row = loop.process_packet(packet(3), observed_at_s=3)
    assert row["team_detection"]["status"] == "confirming"
    assert loop.team_contract is None
    perception.state = "TURN_DECISION"
    row = loop.process_packet(packet(4), observed_at_s=4)
    assert not row["decided"]
    perception.state = "TEAM_PREVIEW"
    row = loop.process_packet(packet(5), observed_at_s=5)
    assert row["team_detection"]["status"] == "ready"
    assert loop.team_contract.team_id == "mb_current_camerupt_room_v3"
    assert loop.tracker._known_team["farigiraf"]["moves"][0] == "protect"
    assert loop.tracker._known_team["kingambit"]["moves"][2] == "lowkick"


def test_pool_snapshots_restore_without_original_team_files(tmp_path):
    pool = load_live_team_pool(MANIFEST)
    for index, team in enumerate(pool):
        root = tmp_path / str(index)
        root.mkdir()
        snapshot_team(root, team)
        restored = restore_team(root, {"team_contract": team.as_dict()})
        assert restored.profile_fingerprint == team.profile_fingerprint


def test_validator_uses_reconfirmed_manifest_status(monkeypatch, capsys):
    import json
    import sys
    from scripts.validate_live_team_manifest import main
    monkeypatch.setattr(sys, "argv", ["validate", "--team-id", "champions_live_clams"])
    assert main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["execution_status"] == REGULATION.live_execution_status
