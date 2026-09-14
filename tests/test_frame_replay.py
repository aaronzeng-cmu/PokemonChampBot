from __future__ import annotations


import numpy as np
import pytest

from src.cv_bridge.frame_replay import (
    RecordedFrames, ReplayBridge, check_labels, replay,
    restore_encoding, restore_team, snapshot_encoding, snapshot_team,
)
from src.cv_bridge.frame_stream import FrameArchive, FramePacket


def make_recording(tmp_path):
    root = tmp_path / "capture"
    archive = FrameArchive(root, metadata={"capture_interval_s": 0.1, "poll_interval_s": 0})
    for index in range(1, 7):
        p = FramePacket(index, index * 0.1, index * 0.1 + 0.01, "2026-09-07T00:00:00+00:00",
                        np.full((40, 40, 3), index, dtype=np.uint8))
        archive.submit(p)
        if index in {1, 4, 6}:
            archive.record("process_started", frame_id=index, observed_at_s=p.capture_finished_s + 0.01,
                           frame_age_s=0.01)
    archive.close()
    return RecordedFrames(root)


def test_timed_schedules_and_injected_drops(tmp_path):
    recorded = make_recording(tmp_path)
    assert [row["frame_id"] for row, _ in recorded.schedule()] == [1, 2, 3, 4, 5, 6]
    assert [row["frame_id"] for row, _ in recorded.schedule(mode="observed")] == [1, 4, 6]
    assert [row["frame_id"] for row, _ in recorded.schedule(mode="latest", processing_delay_s=0.35)] == [1, 4, 6]
    assert [row["frame_id"] for row, _ in recorded.schedule(drop_every=2)] == [1, 3, 5]
    assert recorded.diagnostics()["saved_but_unprocessed_ids"] == [2, 3, 5]
    with pytest.raises(ValueError, match="only to latest"):
        list(recorded.schedule(mode="all", processing_delay_s=1))


def test_latest_schedule_honors_recorded_freshness_gate(tmp_path):
    recorded = make_recording(tmp_path)
    recorded.metadata["max_frame_age_s"] = 0.15
    assert [row["frame_id"] for row, _ in recorded.schedule(mode="latest", processing_delay_s=0.35)] == [1, 4]


@pytest.mark.parametrize("command_state", ["TURN_DECISION", "MOVE_SELECTION"])
def test_replay_drives_real_loop_and_reports_missed_command_window(tmp_path, command_state):
    from src.cv_bridge.shadow_loop import ShadowLoop

    # Pixel-coded UI isolates scheduling from OCR variability, but executes the
    # actual ShadowLoop decision gate, tracker, masks, and frame-context boundary.
    class PixelPerception:
        ocr_enabled = False

        def parse_battle_outcome(self, _text):
            return None

        def read_battle_outcome(self, _image):
            return None

        def get_current_state(self, image):
            return command_state if image[0, 0, 0] == 2 else "ANIMATION"

        def extract_battle_data(self, _image):
            return {"player_slot_a": {"species_id": "gyarados", "hp": 172,
                                      "max_hp": 172, "hp_text": "172/172", "hp_bar_present": True}}

        def read_battle_log(self, _image):
            return ""

        def read_ability_item_popups(self, _image):
            return []

        def reset_log_frame_buffer(self):
            pass

    recorded = make_recording(tmp_path)
    labels = [{"start_frame_id": 2, "end_frame_id": 2, "decided": True}]
    reports = []
    for mode in ("all", "observed", "buffered"):
        loop = ShadowLoop(bridge=ReplayBridge(), perception=PixelPerception(),
                          save_screenshots=False, save_battle_log=False,
                          shadow_observation=True,
                          screenshot_dir=tmp_path / mode)
        rows, report = replay(recorded, loop, mode=mode, labels=labels,
                              processing_delay_s=0.35 if mode == "buffered" else 0)
        assert all(row["source_frame"]["capture_started_s"] > 0 for row in rows)
        reports.append(report)
    assert reports[0]["decision_opportunities"] == 1
    assert reports[0]["labels"]["status"] == "passed"
    assert reports[1]["labels"]["missed_decision_windows"] == 1
    assert reports[1]["labels"]["status"] == "failed"
    assert reports[2]["historical_evidence_frames"] == 3
    assert reports[2]["labels"]["missed_decision_windows"] == 1
    assert reports[2]["labels"]["status"] == "failed"


def test_observed_replay_restores_history_loss_and_historical_input(tmp_path):
    from src.cv_bridge.shadow_loop import ShadowLoop
    class Perception:
        ocr_enabled = False
        def get_current_state(self, _frame):
            return "TURN_DECISION"
    recorded = make_recording(tmp_path)
    recorded.processed[0]["evidence_only"] = True
    recorded.events.append({"kind": "evidence_batch", "selected_ids": [4, 6], "lost_ids": [3]})
    loop = ShadowLoop(bridge=ReplayBridge(), perception=Perception(), temporal_control=True,
                      save_screenshots=False, save_battle_log=False, screenshot_dir=tmp_path / "out")
    rows, report = replay(recorded, loop, mode="observed",
                          labels=[{"start_frame_id": 4, "end_frame_id": 6, "decided": True}])
    assert rows[0]["decision"]["skipped"] == "historical_evidence_only"
    assert rows[1]["decision"]["skipped"] == "event_history_gap"
    assert report["labels"]["status"] == "failed"


def test_wrong_identity_decisions_fail_even_if_later_frame_is_correct():
    rows = [
        {"source_frame": {"frame_id": 1}, "decided": True,
         "tracked_actives": {"opp_a": {"species": "oranguru", "active": True}}},
        {"source_frame": {"frame_id": 2}, "decided": True,
         "tracked_actives": {"opp_a": {"species": "sinistcha", "active": True}}},
    ]
    report = check_labels(rows, [{"start_frame_id": 1, "end_frame_id": 2,
                                 "actives": {"opp_a": "sinistcha"}, "decided": True}])
    assert report["checks"][0]["passed"]
    assert report["status"] == "failed"
    assert report["wrong_identity_decision_frame_ids"] == [1]
    assert check_labels(rows, [])["status"] == "unlabeled"
    forbidden = check_labels(rows, [{"start_frame_id": 1, "end_frame_id": 2, "decided": False}])
    assert forbidden["status"] == "failed"


def test_replay_refuses_live_or_unsealed_bridge(tmp_path):
    from types import SimpleNamespace
    recorded = make_recording(tmp_path)
    for loop in (SimpleNamespace(execute_taps=True, bridge=ReplayBridge()),
                 SimpleNamespace(execute_taps=False, bridge=object())):
        with pytest.raises(ValueError, match="no-tap"):
            replay(recorded, loop)
    with pytest.raises(RuntimeError, match="cannot send input"):
        ReplayBridge().tap(1, 2)


def test_team_snapshot_survives_original_manifest_changes(tmp_path):
    from pathlib import Path
    from src.cv_bridge.team_contract import load_live_team_manifest
    contract = load_live_team_manifest(Path("teams/live_team_manifest.json"), team_id="mb_current_camerupt_room_v3")
    snapshot_team(tmp_path, contract)
    restored = restore_team(tmp_path, {"team_contract": contract.as_dict()})
    assert restored.profile_fingerprint == contract.profile_fingerprint
    assert restored.profile_path.parent == tmp_path
    (tmp_path / "team_profile.json").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        restore_team(tmp_path, {"team_contract": contract.as_dict()})


def test_real_perception_raw_pixel_smoke(tmp_path):
    from src.cv_bridge.perception import PerceptionModule
    from src.cv_bridge.shadow_loop import ShadowLoop
    recorded = make_recording(tmp_path)
    loop = ShadowLoop(bridge=ReplayBridge(), perception=PerceptionModule(ocr_enabled=False),
                      save_screenshots=False, save_battle_log=False, screenshot_dir=tmp_path / "out")
    observations, report = replay(recorded, loop)
    assert len(observations) == 6
    assert report["labels"]["status"] == "unlabeled"
    assert all(isinstance(row["state"], str) for row in observations)


def test_encoding_snapshot_is_verified_and_independent_of_source(tmp_path, monkeypatch):
    import hashlib
    import os
    source = tmp_path / "original_vocab.json"
    source.write_text('{"fields": {}}', encoding="utf-8")
    root = tmp_path / "recording"
    root.mkdir()
    metadata = {"environment": {"POKEMON_TYPED_VOCAB": str(source), "POKEMON_MECHANICS_ENCODING": "1"},
                "typed_vocab_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    snapshot_encoding(root, metadata)
    source.write_text("changed", encoding="utf-8")
    monkeypatch.setenv("POKEMON_TYPED_VOCAB", "old")
    monkeypatch.setenv("POKEMON_MECHANICS_ENCODING", "0")
    restore_encoding(root, metadata)
    assert os.environ["POKEMON_TYPED_VOCAB"] == str((root / "typed_vocab.json").resolve())
    assert os.environ["POKEMON_MECHANICS_ENCODING"] == "1"
    (root / "typed_vocab.json").write_text("corrupted", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        restore_encoding(root, metadata)


def test_observed_replay_refuses_unsaved_observation(tmp_path):
    recorded = make_recording(tmp_path)
    recorded.by_id.pop(4)
    with pytest.raises(ValueError, match="not archived"):
        list(recorded.schedule(mode="observed"))


def test_cli_inspection_uses_no_perception_or_device(tmp_path, monkeypatch):
    import json
    import sys
    from scripts.replay_raw_frames import main
    recorded = make_recording(tmp_path)
    output = tmp_path / "inspection"
    monkeypatch.setattr(sys, "argv", ["replay_raw_frames", str(recorded.root), "--output", str(output), "--inspect-only"])
    assert main() == 0
    assert json.loads((output / "report.json").read_text())["saved_frames"] == 6


def test_capture_gap_and_truncated_journal_are_not_silently_ignored(tmp_path):
    recorded = make_recording(tmp_path)
    captures = [row for row in recorded.events if row["kind"] == "capture"]
    captures[-1]["capture_started_s"] = 9
    assert recorded.diagnostics()["capture_gaps"][-1]["before_frame_id"] == 6
    with (recorded.root / "frames.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('{"kind":')
    with pytest.raises(ValueError, match="invalid recording journal"):
        RecordedFrames(recorded.root)
