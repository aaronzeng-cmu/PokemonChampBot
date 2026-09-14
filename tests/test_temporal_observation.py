import numpy as np

from src.cv_bridge.frame_stream import FramePacket
from src.cv_bridge.temporal_observation import select_evidence


def packet(index, pixel):
    return FramePacket(index, float(index), float(index), "2026-09-07T00:00:00+00:00",
                       np.full((40, 40, 3), pixel, dtype=np.uint8))


def test_only_consecutive_identical_frames_coalesce_and_gaps_are_explicit():
    batch = select_evidence([packet(1, 1), packet(2, 1), packet(3, 2), packet(5, 1)], after_id=0)
    assert [p.frame_id for p in batch.packets] == [2, 3, 5]
    assert batch.coalesced_ids == [1]
    assert batch.lost_ids == [4]
    bounded = select_evidence([packet(i, i) for i in range(1, 6)], after_id=0, limit=2)
    assert bounded.lost_ids == [1, 2, 3]


def test_historical_command_never_decides_but_faint_event_reaches_tracker(tmp_path):
    from src.cv_bridge.shadow_loop import ShadowLoop
    from src.cv_bridge.frame_replay import ReplayBridge
    from src.core.data.perspective import MonPerspective

    class Perception:
        ocr_enabled = False
        def get_current_state(self, frame):
            return "ANIMATION" if frame[0, 0, 0] == 2 else "TURN_DECISION"
        def read_battle_log(self, _frame):
            return "The opposing Oranguru fainted!"
        def parse_battle_outcome(self, _text):
            return None
        def read_battle_outcome(self, _frame):
            return None
        def read_ability_item_popups(self, _frame):
            return []
        def extract_battle_data(self, _frame):
            return {"player_slot_a": {"species_id": "gyarados", "hp": 100, "max_hp": 100,
                                      "hp_bar_present": True}}
        def reset_log_frame_buffer(self):
            pass

    loop = ShadowLoop(bridge=ReplayBridge(), perception=Perception(), temporal_control=True,
                      save_screenshots=False, save_battle_log=False, screenshot_dir=tmp_path)
    loop.tracker.state.mons["p1a"] = MonPerspective(slot="p1a", species="gyarados", hp=100, max_hp=100, active=True)
    loop.tracker.state.mons["p2a"] = MonPerspective(slot="p2a", species="oranguru", hp=100, max_hp=100, active=True)
    loop.tracker.state.active.update(p1a="gyarados", p2a="oranguru")
    loop.tracker.enemy_species = ["oranguru"]
    rows = loop.process_buffered_packets([packet(1, 1), packet(2, 2), packet(3, 3)], after_id=0, observed_at_s=3)
    assert not rows[0]["decided"]
    assert rows[1]["event"]["_applied"]
    assert loop.tracker.state.mons["p2a"].fainted
    assert rows[2]["decided"]
    assert rows[0]["source_frame"]["evidence_only"]


def test_timing_gap_is_explicit_even_without_missing_frame_ids():
    batch = select_evidence([packet(1, 1), packet(5, 2)], after_id=0)
    assert batch.timing_gaps == [{"before_frame_id": 5, "duration_s": 4.0}]


def test_complete_loop_recovers_identity_without_latching_mismatch(tmp_path):
    from src.cv_bridge.shadow_loop import ShadowLoop
    from src.cv_bridge.frame_replay import ReplayBridge
    from src.core.data.perspective import MonPerspective

    class Perception:
        ocr_enabled = False
        def get_current_state(self, _frame):
            return "TURN_DECISION"
        def extract_battle_data(self, _frame):
            return {"player_slot_a": {"species_id": "gyarados", "hp": 100, "max_hp": 100, "hp_bar_present": True},
                    "opp_slot_a": {"species_id": "sinistcha", "hp_percent": 65, "hp_bar_present": True,
                                   "species_confidence": 0.98, "hp_confidence": 0.95}}
        def reset_log_frame_buffer(self):
            pass
    loop = ShadowLoop(bridge=ReplayBridge(), perception=Perception(), temporal_control=True,
                      save_screenshots=False, save_battle_log=False, screenshot_dir=tmp_path)
    for slot, species in (("p1a", "gyarados"), ("p2a", "oranguru")):
        loop.tracker.state.mons[slot] = MonPerspective(slot=slot, species=species, hp=100, max_hp=100, active=True)
        loop.tracker.state.active[slot] = species
        loop.tracker._authoritative_active[slot] = species
    loop.tracker.enemy_species = ["oranguru", "sinistcha"]
    first = loop.process_packet(packet(1, 1), observed_at_s=1)
    assert not first["decided"]
    assert first["reconciliation"]["status"] == "awaiting"
    assert loop.tracker.state.mons["p2a"].species == "oranguru"
    assert loop.tracker.state.mons["p2a"].hp == 100
    second = loop.process_packet(packet(2, 2), observed_at_s=2)
    assert second["decided"]
    assert second["tracked_actives"]["opp_a"]["species"] == "sinistcha"
    assert not loop._board_identity_invalid


def test_historical_results_never_navigate_even_in_live_configuration(tmp_path):
    from src.cv_bridge.shadow_loop import ShadowLoop
    from src.cv_bridge.frame_replay import ReplayBridge
    class Perception:
        ocr_enabled = False
        def get_current_state(self, _frame):
            return "RESULTS"
        def parse_battle_outcome(self, _text):
            return None
        def read_battle_outcome(self, _frame):
            return {"outcome": "win", "message": "You won!", "source": "test"}
        def set_enemy_team(self, _species):
            pass
        def reset_log_frame_buffer(self):
            pass
    loop = ShadowLoop(bridge=ReplayBridge(), perception=Perception(), temporal_control=True,
                      execute_taps=True, save_screenshots=False, save_battle_log=False, screenshot_dir=tmp_path)
    row = loop.process_packet(packet(1, 1), observed_at_s=5, evidence_only=True)
    assert row["results"]["executed"] is False
    assert loop._tap_history == []


def test_frame_that_expires_during_ocr_cannot_decide(tmp_path, monkeypatch):
    from src.cv_bridge.shadow_loop import ShadowLoop
    from src.cv_bridge.frame_replay import ReplayBridge
    now = [100.0]
    class Perception:
        ocr_enabled = False
        def get_current_state(self, _frame):
            return "TURN_DECISION"
        def extract_battle_data(self, _frame):
            now[0] = 103.0
            return {"player_slot_a": {"hp_bar_present": True}}
    loop = ShadowLoop(bridge=ReplayBridge(), perception=Perception(), temporal_control=True,
                      save_screenshots=False, save_battle_log=False, screenshot_dir=tmp_path)
    monkeypatch.setattr("src.cv_bridge.shadow_loop.time.monotonic", lambda: now[0])
    p = FramePacket(1, 100.0, 100.0, "2026-09-07T00:00:00+00:00", packet(1, 1).image)
    row = loop.process_packet(p)
    assert not row["decided"]
    assert row["decision"]["skipped"] == "frame_expired_during_perception"
