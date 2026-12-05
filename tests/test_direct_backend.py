"""A.5 backend modes stay fail-closed. Direct canary cannot enable taps."""

import json
import time

import pytest

from src.cv_bridge.direct_backend import (
    DIRECT_PRIMARY_NO_INPUT,
    DIRECT_SHADOW,
    OCR,
    DirectJournalTailer,
    conflict_fail_closed,
    failover_reason_from_row,
    is_placeholder_follow_path,
    more_severe_failover,
    persist_direct_state_on_ocr_rollback,
    production_tracker_source,
    resolve_follow_journal_path,
    resolve_perception_backend,
    taps_authorized_for_backend,
)
from src.cv_bridge.shadow_loop import ShadowLoop, should_bind_live_team_manifest
from test_direct_policy_source import _packet


class _FakeBridge:
    def get_screen(self):
        return None


def _loop(backend: str, **kwargs) -> ShadowLoop:
    return ShadowLoop(
        bridge=_FakeBridge(),
        perception=object(),
        execute_taps=False,
        perception_backend=backend,
        save_screenshots=False,
        **kwargs,
    )


def _ui_row(sequence: int = 1) -> dict:
    packet = _packet(sequence=sequence, source_time_ns=100 * sequence)
    return {
        "sequence": sequence,
        "host_monotonic_ns": 100 * sequence,
        "kind": "battle_ui_graph_candidate",
        "payload": packet["ui"],
    }


def test_unknown_backend_rolls_back_to_ocr():
    assert resolve_perception_backend(None) == OCR
    assert resolve_perception_backend("memory-primary") == OCR
    assert resolve_perception_backend(DIRECT_SHADOW) == DIRECT_SHADOW
    assert resolve_perception_backend(DIRECT_PRIMARY_NO_INPUT) == DIRECT_PRIMARY_NO_INPUT


def test_a6_canary_uses_direct_production_source_without_taps():
    assert production_tracker_source(OCR) == OCR
    assert production_tracker_source(DIRECT_SHADOW) == OCR
    assert production_tracker_source(DIRECT_PRIMARY_NO_INPUT) == "direct"
    assert persist_direct_state_on_ocr_rollback(DIRECT_PRIMARY_NO_INPUT) is False
    assert taps_authorized_for_backend(DIRECT_PRIMARY_NO_INPUT) is False


def test_taps_stay_ocr_only():
    assert taps_authorized_for_backend(OCR) is True
    assert taps_authorized_for_backend(DIRECT_SHADOW) is False
    assert taps_authorized_for_backend(DIRECT_PRIMARY_NO_INPUT) is False


def test_direct_ocr_conflicts_are_unavailable_not_blended():
    assert conflict_fail_closed("sandstorm", "sandstorm") == "sandstorm"
    assert conflict_fail_closed("sandstorm", "snowscape") is None
    assert conflict_fail_closed("sandstorm", None) is None


def test_shadow_loop_rejects_taps_on_direct_backends():
    with pytest.raises(ValueError, match="direct perception backends"):
        ShadowLoop(
            bridge=_FakeBridge(),
            perception=object(),
            execute_taps=True,
            perception_backend=DIRECT_SHADOW,
            save_screenshots=False,
        )


def test_shadow_loop_direct_primary_canary_does_not_tap():
    loop = _loop(DIRECT_PRIMARY_NO_INPUT)
    assert loop.perception_backend == DIRECT_PRIMARY_NO_INPUT
    assert loop.production_tracker_source == "direct"
    assert loop.execute_taps is False


def test_failover_reasons_are_reader_death_not_field_gaps():
    assert failover_reason_from_row({"kind": "error"}) == "error"
    assert failover_reason_from_row({"kind": "integrity_failed"}) == "integrity_failed"
    assert failover_reason_from_row({"kind": "finished", "payload": {"failed": True}}) == "finished_failed"
    assert failover_reason_from_row({"kind": "finished", "payload": {}}) == "reader_session_ended"
    assert failover_reason_from_row({"kind": "detached"}) == "unexpected_detach"
    assert failover_reason_from_row({"kind": "detached", "payload": {"expected": True}}) == "reader_session_ended"
    assert failover_reason_from_row({
        "kind": "battle_world_graph_unavailable",
        "payload": {"reason": "ambiguous_battle_user_data"},
    }) is None


def test_follow_journal_path_allows_missing_file(tmp_path):
    session = tmp_path / "not_started_yet"
    assert resolve_follow_journal_path(session) == session / "events.jsonl"
    events = tmp_path / "events.jsonl"
    assert resolve_follow_journal_path(events) == events


def test_journal_tailer_reads_only_new_bytes(tmp_path):
    events = tmp_path / "events.jsonl"
    events.write_text(json.dumps({"kind": "ready", "sequence": 1}) + "\n", encoding="utf-8")
    tailer = DirectJournalTailer(events)
    first, reason = tailer.poll()
    assert reason is None
    assert [row["sequence"] for row in first] == [1]
    with events.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"kind": "ready", "sequence": 2}) + "\n")
    second, reason = tailer.poll()
    assert reason is None
    assert [row["sequence"] for row in second] == [2]


def test_journal_tailer_can_bound_rows_per_poll(tmp_path):
    events = tmp_path / "events.jsonl"
    events.write_text(
        "".join(json.dumps({"kind": "ready", "sequence": index}) + "\n" for index in range(1, 6)),
        encoding="utf-8",
    )
    tailer = DirectJournalTailer(events)
    first, reason = tailer.poll(max_rows=2)
    assert reason is None
    assert [row["sequence"] for row in first] == [1, 2]
    second, reason = tailer.poll(max_rows=2)
    assert reason is None
    assert [row["sequence"] for row in second] == [3, 4]
    third, reason = tailer.poll()
    assert reason is None
    assert [row["sequence"] for row in third] == [5]


def test_journal_tailer_holds_incomplete_utf8_and_skips_bad_lines(tmp_path):
    events = tmp_path / "events.jsonl"
    payload = {"kind": "ui_text_candidate", "sequence": 1, "payload": {"text": "\u30ea\u30b6\u30fc\u30c9\u30f3"}}
    encoded = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    events.write_bytes(encoded[:5])
    tailer = DirectJournalTailer(events)
    rows, reason = tailer.poll()
    assert rows == []
    assert reason is None
    with events.open("ab") as handle:
        handle.write(encoded[5:])
        handle.write(b"{not json}\n")
        handle.write(json.dumps({"kind": "ready", "sequence": 2}).encode("utf-8") + b"\n")
    rows, reason = tailer.poll()
    assert reason is None
    assert [row["sequence"] for row in rows] == [1, 2]


def test_live_follow_starts_at_the_latest_battle(tmp_path):
    from src.cv_bridge.direct_backend import live_follow_start_offset

    events = tmp_path / "events.jsonl"
    events.write_text(
        "\n".join([
            json.dumps({"sequence": 1, "kind": "ui_text_candidate", "payload": {"text": "An opponent has been found!"}}),
            json.dumps({"sequence": 2, "kind": "ui_text_candidate", "payload": {"text": "Go! Pelipper!"}}),
            json.dumps({"sequence": 3, "kind": "ui_text_candidate", "payload": {"text": "Begin Matchmaking"}}),
            json.dumps({"sequence": 4, "kind": "ui_text_candidate", "payload": {"text": "An opponent has been found!\nGet ready"}}),
            json.dumps({"sequence": 5, "kind": "ui_text_candidate", "payload": {"text": "Go! Metagross!"}}),
        ]) + "\n",
        encoding="utf-8",
    )
    offset = live_follow_start_offset(events)
    tailer = DirectJournalTailer(events, start_offset=offset)
    rows, reason = tailer.poll()
    assert reason is None
    assert [row["sequence"] for row in rows] == [4, 5]


def test_ocr_rollback_does_not_copy_clone_species():
    loop = _loop(DIRECT_PRIMARY_NO_INPUT)
    loop.ingest_direct_row(_ui_row())
    assert loop.policy_tracker.state.mons["p1a"].species == "vanilluxe"
    record = loop.rollback_direct_to_ocr("test")
    assert record["copied_to_ocr"] is False
    assert loop.perception_backend == OCR
    assert loop.production_tracker_source == "ocr"
    assert loop.policy_tracker is loop.tracker
    assert loop._direct_source is None
    assert loop.execute_taps is False
    ocr_slot = loop.tracker.state.mons.get("p1a")
    assert ocr_slot is None or not ocr_slot.species
    abandoned = loop._direct_source_abandoned.shadow_tracker.state.mons["p1a"]
    assert abandoned.species == "vanilluxe"


def test_follow_drains_growing_journal_without_reread(tmp_path):
    events = tmp_path / "events.jsonl"
    events.write_text("", encoding="utf-8")
    loop = _loop(DIRECT_PRIMARY_NO_INPUT)
    loop.attach_direct_journal(events, follow=True, clock_mode="replay")
    first = loop.drain_direct_journal()
    assert first["rows"] == 0
    assert first["failover"] is None
    with events.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_ui_row(1)) + "\n")
    second = loop.drain_direct_journal()
    assert second["rows"] == 1
    assert second["applied"] >= 1
    assert loop.policy_tracker.state.mons["p1a"].species == "vanilluxe"
    ocr_slot = loop.tracker.state.mons.get("p1a")
    assert ocr_slot is None or not ocr_slot.species
    with events.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_ui_row(2)) + "\n")
    third = loop.drain_direct_journal()
    assert third["rows"] == 1
    assert loop.perception_backend == DIRECT_PRIMARY_NO_INPUT


def test_integrity_row_failovers_to_ocr_and_latches(tmp_path):
    events = tmp_path / "events.jsonl"
    events.write_text(
        json.dumps({"kind": "integrity_failed", "sequence": 9, "payload": {}}) + "\n",
        encoding="utf-8",
    )
    loop = _loop(DIRECT_PRIMARY_NO_INPUT)
    loop.attach_direct_journal(events, follow=True, clock_mode="replay")
    out = loop.drain_direct_journal()
    assert out["failover"]["reason"] == "integrity_failed"
    assert loop.perception_backend == OCR
    assert loop.policy_tracker is loop.tracker
    assert loop._direct_source is None
    with events.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_ui_row(10)) + "\n")
    later = loop.drain_direct_journal()
    assert later["rows"] == 0
    assert loop._direct_source is None
    sidecar = json.loads((tmp_path / "direct_failover.json").read_text(encoding="utf-8"))
    assert sidecar["reason"] == "integrity_failed"
    assert sidecar["copied_to_ocr"] is False


def test_world_unavailable_does_not_failover(tmp_path):
    events = tmp_path / "events.jsonl"
    events.write_text(
        json.dumps({
            "kind": "battle_world_graph_unavailable",
            "sequence": 3,
            "host_monotonic_ns": 300,
            "payload": {"reason": "ambiguous_battle_user_data"},
        }) + "\n",
        encoding="utf-8",
    )
    loop = _loop(DIRECT_PRIMARY_NO_INPUT)
    loop.attach_direct_journal(events, follow=True, clock_mode="replay")
    out = loop.drain_direct_journal()
    assert out["failover"] is None
    assert loop.perception_backend == DIRECT_PRIMARY_NO_INPUT
    assert loop._direct_source is not None


def test_follow_before_recorder_starts_does_not_failover(tmp_path):
    session = tmp_path / "pending_session"
    loop = _loop(DIRECT_PRIMARY_NO_INPUT)
    loop.attach_direct_journal(session, follow=True)
    out = loop.drain_direct_journal()
    assert out["rows"] == 0
    assert out["failover"] is None
    assert loop.perception_backend == DIRECT_PRIMARY_NO_INPUT


def test_direct_shadow_keeps_ocr_production_while_clone_follows(tmp_path):
    events = tmp_path / "events.jsonl"
    events.write_text(json.dumps(_ui_row()) + "\n", encoding="utf-8")
    loop = _loop(DIRECT_SHADOW)
    loop.attach_direct_journal(events, follow=True, clock_mode="replay")
    out = loop.drain_direct_journal()
    assert out["failover"] is None
    assert loop.policy_tracker is loop.tracker
    assert loop.production_tracker_source == "ocr"
    assert loop._direct_source.shadow_tracker.state.mons["p1a"].species == "vanilluxe"
    ocr_slot = loop.tracker.state.mons.get("p1a")
    assert ocr_slot is None or not ocr_slot.species


def test_follow_stale_after_first_row_failovers(tmp_path):
    events = tmp_path / "events.jsonl"
    events.write_text(json.dumps(_ui_row()) + "\n", encoding="utf-8")
    loop = _loop(DIRECT_PRIMARY_NO_INPUT)
    loop.attach_direct_journal(events, follow=True, clock_mode="replay", stale_s=0.05)
    first = loop.drain_direct_journal()
    assert first["failover"] is None
    loop._direct_tailer.last_progress_s = time.monotonic() - 1.0
    later = loop.drain_direct_journal()
    assert later["failover"]["reason"] == "follow_stale"
    assert loop.perception_backend == OCR


def test_follow_run_iterations_drains_without_adb_frames(tmp_path):
    events = tmp_path / "events.jsonl"
    events.write_text(json.dumps(_ui_row()) + "\n", encoding="utf-8")
    loop = _loop(DIRECT_PRIMARY_NO_INPUT, poll_interval=0)
    loop.attach_direct_journal(events, follow=True, clock_mode="replay")
    loop._run_iterations(max_iterations=1)
    assert loop.policy_tracker.state.mons["p1a"].species == "vanilluxe"
    assert loop.execute_taps is False


def test_attach_follow_rejects_taps():
    loop = _loop(DIRECT_PRIMARY_NO_INPUT)
    loop.execute_taps = True
    with pytest.raises(RuntimeError, match="cannot enable taps"):
        loop.attach_direct_journal("events.jsonl", follow=True)


def test_placeholder_journal_paths_are_rejected():
    assert is_placeholder_follow_path("NEW_SESSION")
    assert is_placeholder_follow_path("logs/direct_reader/SESSION/events.jsonl")
    loop = _loop(DIRECT_PRIMARY_NO_INPUT)
    with pytest.raises(ValueError, match="placeholder"):
        loop.attach_direct_journal("NEW_SESSION", follow=True)


def test_missing_journal_startup_timeout_failovers(tmp_path):
    session = tmp_path / "pending_session"
    loop = _loop(DIRECT_PRIMARY_NO_INPUT)
    loop.attach_direct_journal(session, follow=True, startup_s=0.01)
    loop._direct_tailer.attached_s = time.monotonic() - 1.0
    out = loop.drain_direct_journal()
    assert out["failover"]["reason"] == "follow_startup_timeout"
    assert loop.perception_backend == OCR


def test_drain_keeps_most_severe_terminal_in_batch(tmp_path):
    events = tmp_path / "events.jsonl"
    events.write_text(
        "\n".join([
            json.dumps({"kind": "operator_stop", "sequence": 1, "payload": {}}),
            json.dumps({"kind": "finished", "sequence": 2, "payload": {"failed": True}}),
            json.dumps({"kind": "detached", "sequence": 3, "payload": {"expected": True}}),
        ]) + "\n",
        encoding="utf-8",
    )
    loop = _loop(DIRECT_PRIMARY_NO_INPUT)
    loop.attach_direct_journal(events, follow=True, clock_mode="replay")
    out = loop.drain_direct_journal()
    assert more_severe_failover("operator_stop", "finished_failed") == "finished_failed"
    assert out["failover"]["reason"] == "finished_failed"


def test_live_follow_expires_queued_journal_timestamps(tmp_path):
    events = tmp_path / "events.jsonl"
    events.write_text(json.dumps(_ui_row(1)) + "\n", encoding="utf-8")
    loop = _loop(DIRECT_PRIMARY_NO_INPUT)
    loop.attach_direct_journal(events, follow=True, clock_mode="live")
    out = loop.drain_direct_journal()
    assert out["failover"] is None
    assert out["applied"] == 0
    slot = loop.policy_tracker.state.mons.get("p1a")
    assert slot is None or not slot.species


def test_no_policy_does_not_bind_the_live_team_manifest():
    class Args:
        no_policy = True
        auto_team = False
        team_manifest = "teams/live_team_manifest.json"

    assert should_bind_live_team_manifest(Args()) is False
    Args.no_policy = False
    assert should_bind_live_team_manifest(Args()) is True
    loop = _loop(DIRECT_PRIMARY_NO_INPUT)
    assert loop.team_contract is None
    result = loop._validate_team_roster(["milotic"] * 6, source="preview")
    assert result["status"] == "not_configured"
    assert loop._team_contract_failed is False
