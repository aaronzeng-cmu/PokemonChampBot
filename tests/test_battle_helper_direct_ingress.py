"""A.6.1 helper ingress: journal replay, timestamps required, no tap executor."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from src.battle_helper.dex import DexUnavailable, get_dex
from src.cv_bridge.direct_policy_source import DirectPolicySource

from test_direct_policy_source import _packet

ROOT = Path(__file__).resolve().parents[1]
INGRESS = ROOT / "src" / "battle_helper" / "direct_ingress.py"
_BUILD_FINGERPRINT = "c2fc7164b5009431940fca93e6bcccca00dbb909de00f7eeb055b75a1608ab57"


def _format_evidence(source_time_ns: int) -> str:
    return "".join(json.dumps(row) + "\n" for row in (
        {"sequence": 1, "kind": "metadata", "host_monotonic_ns": source_time_ns,
         "payload": {"sha256": _BUILD_FINGERPRINT}},
        {"sequence": 2, "host_monotonic_ns": source_time_ns,
         "kind": "battle_world_graph_candidate", "payload": {
             "payload_form": "observation", "partial": False, "truncated": False,
             "battle_type_code_candidate": 2,
             "user_battle_rule_code_candidate": 5,
             "world_battle_rule_code_candidate": 5,
             "sides": [], "teams": [],
         }},
    ))


@pytest.fixture(scope="module")
def dex():
    try:
        return get_dex()
    except DexUnavailable as exc:
        pytest.skip(str(exc))


def _journal(tmp_path: Path, sequence: int = 1, source_time_ns: int = 100) -> Path:
    packet = _packet(sequence=sequence + 2, source_time_ns=source_time_ns)
    events = tmp_path / "events.jsonl"
    events.write_text(
        _format_evidence(source_time_ns) + json.dumps({
            "sequence": sequence + 2,
            "host_monotonic_ns": source_time_ns,
            "kind": "battle_ui_graph_candidate",
            "payload": packet["ui"],
        }) + "\n",
        encoding="utf-8",
    )
    return events


def _empty_journal(tmp_path: Path) -> Path:
    events = tmp_path / "events.jsonl"
    events.write_text("", encoding="utf-8")
    return events


def test_ingress_module_does_not_import_action_executor():
    tree = ast.parse(INGRESS.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and "action_executor" in (node.module or ""):
            raise AssertionError("direct helper ingress must not import action_executor")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if "action_executor" in alias.name:
                    raise AssertionError("direct helper ingress must not import action_executor")


def test_native_preview_ingress_has_no_screenshot_matcher_dependency():
    tree = ast.parse(INGRESS.read_text(encoding="utf-8"))
    imports = [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    imports.extend(alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
                   for alias in node.names)
    assert not any(name.endswith("preview_forms") or name in {"cv2", "subprocess"}
                   for name in imports)


def test_replay_helper_source_accepts_recorded_journal(dex, tmp_path):
    from src.battle_helper.direct_ingress import replay_direct_helper_source

    events = _journal(tmp_path)
    source = replay_direct_helper_source(events, dex)
    assert len(source) >= 1
    built = source.seek(len(source) - 1)
    assert built is not None
    health = source.health()
    assert health.connected
    assert health.stale is False
    species = [str(mon.species.value or "").lower() for mon in built.snapshot.mons.values()]
    assert any("vanilluxe" in name for name in species)


def test_replay_helper_source_accepts_archived_session(dex, tmp_path):
    import lzma
    from src.battle_helper.direct_ingress import replay_direct_helper_source

    events = _journal(tmp_path)
    (tmp_path / "events.jsonl.xz").write_bytes(lzma.compress(events.read_bytes()))
    events.unlink()
    source = replay_direct_helper_source(tmp_path, dex)
    assert len(source) >= 1
    assert source.seek(len(source) - 1) is not None
    assert source.health().connected


def test_replay_reports_recording_without_a_verified_battle(dex, tmp_path):
    import lzma
    from src.battle_helper.direct_ingress import replay_direct_helper_source

    rows = [
        {"sequence": 1, "host_monotonic_ns": 100, "kind": "metadata",
         "payload": {"sha256": _BUILD_FINGERPRINT}},
        {"sequence": 2, "host_monotonic_ns": 200, "kind": "ui_text_candidate",
         "payload": {"object": "0x1", "text": "Battle ended!"}},
        {"sequence": 3, "host_monotonic_ns": 300, "kind": "finished",
         "payload": {"ready": True, "failed": False, "exit_code": 0}},
    ]
    (tmp_path / "events.jsonl.xz").write_bytes(lzma.compress(
        "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
    ))
    with pytest.raises(ValueError, match="no usable battle snapshots"):
        replay_direct_helper_source(tmp_path, dex)


def test_replay_prefers_first_verified_battle_packet(dex, tmp_path):
    from src.battle_helper.direct_ingress import replay_direct_helper_source

    events = _journal(tmp_path)
    rows = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
    rows.insert(1, {"host_monotonic_ns": 100, "kind": "ui_text_candidate",
                    "payload": {"object": "0x1", "text": "Waiting for battle"}})
    for sequence, row in enumerate(rows, 1):
        row["sequence"] = sequence
    events.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    source = replay_direct_helper_source(events, dex)
    assert source.preferred_start_index > 0
    assert source.seek(source.preferred_start_index) is not None


def test_replay_compacts_polling_but_keeps_battle_text_and_clean_shutdown(tmp_path):
    from src.battle_helper.direct_ingress import _compact_replay_packets, _replay_marks

    rows = [
        {"sequence": 1, "kind": "ui_text_candidate", "payload": {"phase": "initial", "text": "Waiting"}},
        {"sequence": 2, "kind": "ui_text_candidate", "payload": {"phase": "changed", "text": "Pikachu used Thunderbolt!"}},
        {"sequence": 3, "kind": "operator_stop", "payload": {}},
        {"sequence": 4, "kind": "detached", "payload": {"expected": True}},
        {"sequence": 5, "kind": "finished", "payload": {"ready": True, "failed": False, "exit_code": 0}},
    ]
    (tmp_path / "events.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
    )
    events, terminal, labels = _replay_marks(tmp_path)
    assert events == {2}
    assert terminal == {3, 4, 5}
    assert labels[2] == "Pikachu used Thunderbolt!"
    packets = [{"sequence": sequence, "format_id": "verified"} for sequence in range(1, 6)]
    assert [packet["sequence"] for packet in _compact_replay_packets(
        packets, battle_events=events, normal_shutdown=terminal,
    )] == [1, 2]

    guarded = [
        {"sequence": 6, "format_id": "verified", "fail_closed": []},
        {"sequence": 7, "format_id": "verified", "fail_closed": ["world_graph_unavailable"]},
    ]
    assert [packet["sequence"] for packet in _compact_replay_packets(
        guarded, battle_events=set(), normal_shutdown=set(),
    )] == [6, 7]


def test_replay_bookmarks_use_compact_steps_and_battle_events():
    from src.battle_helper.direct_ingress import _replay_bookmarks

    packets = [
        {"sequence": 10, "match_stage": "waiting"},
        {"sequence": 20, "match_stage": "preview", "battle_identity": "one"},
        {"sequence": 25, "match_stage": "battle", "battle_identity": "one"},
        {"sequence": 1000, "match_stage": "battle", "battle_identity": "one"},
        {"sequence": 1200, "match_stage": "ended", "battle_identity": "one"},
        {"sequence": 1300, "match_stage": "preview", "battle_identity": "two"},
        {"sequence": 1400, "match_stage": "battle", "battle_identity": "two"},
    ]
    marks = _replay_bookmarks(packets, {1000: "Pikachu used Thunderbolt!"})
    assert [(mark.index, mark.label) for mark in marks] == [
        (1, "Match 1: preview"), (2, "Match 1: battle start"),
        (3, "Pikachu used Thunderbolt!"), (4, "Match 1: ended"),
        (5, "Match 2: preview"), (6, "Match 2: battle start"),
    ]


def test_replay_bookmarks_do_not_repeat_battle_start_after_stage_gap():
    from src.battle_helper.direct_ingress import _replay_bookmarks

    packets = [
        {"sequence": 1, "match_stage": "battle", "battle_identity": "one"},
        {"sequence": 2, "match_stage": "waiting", "battle_identity": "one"},
        {"sequence": 3, "match_stage": "battle", "battle_identity": "revised-one"},
    ]
    assert [(mark.index, mark.label) for mark in _replay_bookmarks(packets, {})] == [
        (0, "Match 1: battle start"),
    ]


def test_helper_packet_without_timestamp_is_not_emitted():
    source = DirectPolicySource(clock_mode="replay")
    source.last_eval_ns = None
    assert source.helper_packet({"sequence": 1, "shadow_tracker_applied": True}) is None


def test_follow_helper_source_shows_disconnected_before_rows(dex, tmp_path):
    from src.battle_helper.direct_ingress import DirectFollowSnapshotSource

    session = tmp_path / "pending"
    source = DirectFollowSnapshotSource(session, dex, startup_s=60.0)
    assert source.latest() is None
    health = source.health()
    assert health.connected is False


def test_follow_helper_source_rejects_placeholder(dex):
    from src.battle_helper.direct_ingress import DirectFollowSnapshotSource

    with pytest.raises(ValueError, match="placeholder"):
        DirectFollowSnapshotSource("NEW_SESSION", dex)


def test_follow_helper_source_accepts_current_journal_packet(dex, tmp_path):
    from src.battle_helper.direct_ingress import DirectFollowSnapshotSource

    events = _empty_journal(tmp_path)
    source = DirectFollowSnapshotSource(events, dex, stale_s=60.0, startup_s=60.0)
    source._last_packet = {
        "schema_version": 1,
        "sequence": 1,
        "lifecycle_epoch": 0,
        "source_time_ns": 100,
        "integrity_failed": False,
        "blockers": [],
        "state_authority": False,
        "battle_identity": "direct",
        "phase": "TURN_DECISION",
        "actives": {"us": {"A": {"species": "Vanilluxe", "hp": 178, "max_hp": 178}}, "them": {}},
        "field": {},
        "preview": {"them": []},
    }
    built = source.latest()
    assert built is not None
    names = [str(mon.species.value or "").lower() for mon in built.snapshot.actives_for("us")]
    assert any("vanilluxe" in name for name in names)
    assert source.health().connected is True


def test_follow_helper_source_drops_a_board_when_the_party_changes(dex, tmp_path):
    import time

    from src.battle_helper.direct_ingress import DirectFollowSnapshotSource
    from src.core.data.roster_profile import roster_species_key

    events = _empty_journal(tmp_path)
    source = DirectFollowSnapshotSource(events, dex, stale_s=60.0, startup_s=60.0)
    try:
        now = time.monotonic_ns()
        first = {
            "schema_version": 1,
            "sequence": 4,
            "lifecycle_epoch": 1,
            "source_time_ns": now,
            "integrity_failed": False,
            "blockers": [],
            "state_authority": False,
            "battle_identity": "direct",
            "phase": "TURN_DECISION",
            "actives": {"us": {"A": {"species": "Vanilluxe", "hp": 178, "max_hp": 178}}, "them": {}},
            "field": {},
            "preview": {"them": []},
        }
        source._last_packet = first
        built = source.latest()
        assert built is not None
        source._last_packet = {
            **first,
            "sequence": 5,
            "actives": {"us": {}, "them": {}},
            "player_party": [{"species": "Pelipper"}, {"species": "Basculegion"}],
        }
        updated = source.latest()
        assert updated is not None
        assert updated is not built
        species = {roster_species_key(member.species) for member in updated.members}
        assert {"pelipper", "basculegion"} <= species
        shown = [str(mon.species.value or "").lower() for mon in updated.snapshot.actives_for("us")]
        assert not any("vanilluxe" in name for name in shown)
    finally:
        source.close()


def test_player_party_stays_latched_until_the_roster_changes():
    source = DirectPolicySource(clock_mode="replay")
    source.last_eval_ns = 1
    source.last_snapshot = {
        "ui": {
            "native_pokemon": [
                {"identity": {"name": "Pelipper", "side": "player", "team_index": 0}, "current": {}},
                {"identity": {"name": "Basculegion", "side": "player", "team_index": 1}, "current": {}},
            ]
        }
    }
    first = source.helper_packet({"sequence": 1, "shadow_tracker_applied": False})
    assert first is not None
    assert {row["species"] for row in first["player_party"]} == {"Pelipper", "Basculegion"}
    source.last_snapshot = {"ui": {}}
    held = source.helper_packet({"sequence": 2, "shadow_tracker_applied": False})
    assert held is not None
    assert {row["species"] for row in held["player_party"]} == {"Pelipper", "Basculegion"}
    source.last_snapshot = {
        "ui": {
            "native_pokemon": [
                {"identity": {"name": name, "side": "player", "team_index": index}, "current": {}}
                for index, name in enumerate(
                    ("Metagross", "Garchomp", "Incineroar", "Volcarona", "Rillaboom", "Sneasler")
                )
            ]
        }
    }
    switched = source.helper_packet({"sequence": 3, "shadow_tracker_applied": False})
    assert switched is not None
    assert {row["species"] for row in switched["player_party"]} == {
        "Metagross", "Garchomp", "Incineroar", "Volcarona", "Rillaboom", "Sneasler",
    }


def test_follow_helper_source_keeps_last_board_when_later_packet_is_stale(dex, tmp_path):
    import time

    from src.battle_helper.direct_ingress import DirectFollowSnapshotSource

    events = _empty_journal(tmp_path)
    source = DirectFollowSnapshotSource(events, dex, stale_s=60.0, startup_s=60.0)
    now = time.monotonic_ns()
    first = {
        "schema_version": 1,
        "sequence": 4,
        "lifecycle_epoch": 1,
        "source_time_ns": now,
        "integrity_failed": False,
        "blockers": [],
        "state_authority": False,
        "battle_identity": "direct",
        "phase": "TURN_DECISION",
        "actives": {"us": {"A": {"species": "Vanilluxe", "hp": 178, "max_hp": 178}}, "them": {}},
        "field": {},
        "preview": {"them": []},
    }
    source._last_packet = first
    built = source.latest()
    assert built is not None
    source._last_packet = dict(first, sequence=5, source_time_ns=100)
    kept = source.latest()
    assert kept is not None
    names = [str(mon.species.value or "").lower() for mon in kept.snapshot.actives_for("us")]
    assert any("vanilluxe" in name for name in names)


def test_follow_helper_source_keeps_last_board_on_integrity_packet(dex, tmp_path):
    import time

    from src.battle_helper.direct_ingress import DirectFollowSnapshotSource

    events = _empty_journal(tmp_path)
    source = DirectFollowSnapshotSource(events, dex, stale_s=60.0, startup_s=60.0)
    now = time.monotonic_ns()
    first = {
        "schema_version": 1,
        "sequence": 4,
        "lifecycle_epoch": 1,
        "source_time_ns": now,
        "integrity_failed": False,
        "blockers": [],
        "state_authority": False,
        "battle_identity": "direct",
        "phase": "TURN_DECISION",
        "actives": {"us": {"A": {"species": "Vanilluxe", "hp": 178, "max_hp": 178}}, "them": {}},
        "field": {},
        "preview": {"them": []},
    }
    source._last_packet = first
    built = source.latest()
    assert built is not None
    source._last_packet = dict(first, sequence=6, integrity_failed=True, blockers=["integrity_failed"])
    kept = source.latest()
    assert kept is built
    assert source.health().integrity_ok is False


def test_follow_helper_source_keeps_sparse_helper_packet(dex, tmp_path):
    import time

    from src.battle_helper.direct_ingress import DirectFollowSnapshotSource

    events = _empty_journal(tmp_path)
    source = DirectFollowSnapshotSource(events, dex, stale_s=60.0, startup_s=60.0)
    now = time.monotonic_ns()
    first = {
        "schema_version": 1,
        "sequence": 4,
        "lifecycle_epoch": 1,
        "source_time_ns": now,
        "integrity_failed": False,
        "blockers": [],
        "state_authority": False,
        "battle_identity": "direct",
        "phase": "TURN_DECISION",
        "actives": {"us": {"A": {"species": "Vanilluxe", "hp": 178, "max_hp": 178}}, "them": {}},
        "field": {},
        "preview": {"them": []},
    }
    source._last_packet = first
    built = source.latest()
    assert built is not None
    source._last_packet = dict(first, source_time_ns=100)
    kept = source.latest()
    assert kept is built
    assert source.health().connected is True
    assert source.health().stale is False


def test_follow_helper_source_skips_sequence_regression_keeps_board(dex, tmp_path):
    import time

    from src.battle_helper.direct_ingress import DirectFollowSnapshotSource

    events = _empty_journal(tmp_path)
    source = DirectFollowSnapshotSource(events, dex, stale_s=60.0, startup_s=60.0)
    now = time.monotonic_ns()
    source._last_packet = {
        "schema_version": 1,
        "sequence": 8,
        "lifecycle_epoch": 1,
        "source_time_ns": now,
        "integrity_failed": False,
        "blockers": [],
        "state_authority": False,
        "battle_identity": "direct",
        "phase": "TURN_DECISION",
        "actives": {"us": {"A": {"species": "Vanilluxe", "hp": 178, "max_hp": 178}}, "them": {}},
        "field": {},
        "preview": {"them": []},
    }
    built = source.latest()
    assert built is not None
    source._last_packet = {
        "schema_version": 1,
        "sequence": 3,
        "lifecycle_epoch": 1,
        "source_time_ns": now,
        "integrity_failed": False,
        "blockers": [],
        "state_authority": False,
        "battle_identity": "direct",
        "phase": "TURN_DECISION",
        "actives": {"us": {"A": {"species": "Vanilluxe", "hp": 178, "max_hp": 178}}, "them": {}},
        "field": {},
        "preview": {"them": []},
    }
    kept = source.latest()
    assert kept is built
    assert source._disconnected is None
    assert source.health().connected is True
    source.close()


def test_follow_helper_source_keeps_tailing_after_idle_gap(dex, tmp_path):
    import time

    from src.battle_helper.direct_ingress import DirectFollowSnapshotSource

    events = _journal(tmp_path)
    source = DirectFollowSnapshotSource(events, dex, stale_s=0.01, startup_s=60.0)
    built = source.latest()
    assert built is not None
    source._tailer.last_progress_s = time.monotonic() - 30.0
    kept = source.latest()
    assert source._disconnected is None
    assert kept is not None
    assert source.health().connected is True
    assert source.health().stale is True


def test_follow_existing_reader_recovers_metadata_before_latest_battle(dex, tmp_path):
    from src.battle_helper.direct_ingress import DirectFollowSnapshotSource

    events = _journal(tmp_path)
    packet = _packet(sequence=6, source_time_ns=600)
    with events.open("a", encoding="utf-8") as handle:
        for row in (
            {"sequence": 4, "host_monotonic_ns": 400,
             "kind": "ui_text_candidate", "payload": {"text": "Begin Matchmaking"}},
            {"sequence": 5, "host_monotonic_ns": 500,
             "kind": "battle_world_graph_candidate", "payload": {
                 "payload_form": "observation", "partial": False, "truncated": False,
                 "battle_type_code_candidate": 2,
                 "user_battle_rule_code_candidate": 5,
                 "world_battle_rule_code_candidate": 5,
                 "sides": [], "teams": [],
             }},
            {"sequence": 6, "host_monotonic_ns": 600,
             "kind": "battle_ui_graph_candidate", "payload": packet["ui"]},
        ):
            handle.write(json.dumps(row) + "\n")
    source = DirectFollowSnapshotSource(events, dex, startup_s=60.0)
    try:
        assert source._follow_start_offset > 0
        built = source.latest()
        assert built is not None
        assert built.snapshot.format_id == dex.format_id
        assert source._last_packet["format_id"] == dex.format_id
        assert source._source._metadata_fingerprint == _BUILD_FINGERPRINT
        assert source.health().integrity_ok
    finally:
        source.close()


def test_follow_helper_source_keeps_board_on_operator_stop(dex, tmp_path):
    from src.battle_helper.direct_ingress import DirectFollowSnapshotSource

    events = _journal(tmp_path)
    source = DirectFollowSnapshotSource(events, dex, stale_s=60.0, startup_s=60.0)
    built = source.latest()
    assert built is not None
    before = [str(mon.species.value or "").lower() for mon in built.snapshot.mons.values()]
    assert before
    with events.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"kind": "operator_stop", "sequence": 99, "payload": {}}) + "\n")
    kept = source.latest()
    assert kept is not None
    after = [str(mon.species.value or "").lower() for mon in kept.snapshot.mons.values()]
    assert after == before
    assert source.health().detail == "operator_stop"
    assert source.health().connected is False


def test_follow_helper_source_builds_board_when_stop_is_in_same_batch(dex, tmp_path):
    from src.battle_helper.direct_ingress import DirectFollowSnapshotSource

    events = _journal(tmp_path)
    with events.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"kind": "operator_stop", "sequence": 99, "payload": {}}) + "\n")
    source = DirectFollowSnapshotSource(events, dex, stale_s=60.0, startup_s=60.0)
    built = source.latest()
    assert built is not None
    assert built.snapshot.mons
    assert source.health().detail == "operator_stop"


def test_follow_helper_source_catchup_stays_connected(dex, tmp_path):
    from src.battle_helper.direct_ingress import DirectFollowSnapshotSource

    packet = _packet(sequence=1, source_time_ns=100)
    events = tmp_path / "events.jsonl"
    events.write_text(
        _format_evidence(100) + "".join(
            json.dumps({
                "sequence": index,
                "host_monotonic_ns": 100 * index,
                "kind": "battle_ui_graph_candidate",
                "payload": packet["ui"],
            }) + "\n"
            for index in range(3, 252)
        ),
        encoding="utf-8",
    )
    source = DirectFollowSnapshotSource(events, dex, stale_s=0.01, startup_s=60.0, max_rows=32)
    first = source.latest()
    assert source._disconnected is None
    assert first is not None
    for _ in range(12):
        source.latest()
    assert source._disconnected is None
    assert source.latest() is not None
    assert source.health().connected is True


def test_follow_helper_source_survives_sequence_gap(dex, tmp_path):
    from src.battle_helper.direct_ingress import DirectFollowSnapshotSource

    events = _journal(tmp_path, sequence=1, source_time_ns=100)
    source = DirectFollowSnapshotSource(events, dex, stale_s=60.0, startup_s=60.0)
    first = source.latest()
    assert first is not None
    later_packet = _packet(sequence=3, source_time_ns=300)
    with events.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "kind": "sequence_gap",
            "sequence": 2,
            "payload": {"expected": 2, "actual": 3},
        }) + "\n")
        handle.write(json.dumps({
            "sequence": 3,
            "host_monotonic_ns": 300,
            "kind": "battle_ui_graph_candidate",
            "payload": later_packet["ui"],
        }) + "\n")
    later = source.latest()
    assert source._disconnected is None
    assert later is not None
    assert source.health().connected is True
    source.close()


def test_follow_helper_source_survives_torn_utf8_line(dex, tmp_path):
    from src.battle_helper.direct_ingress import DirectFollowSnapshotSource

    events = _journal(tmp_path, sequence=1, source_time_ns=100)
    source = DirectFollowSnapshotSource(events, dex, stale_s=60.0, startup_s=60.0)
    first = source.latest()
    assert first is not None
    payload = {
        "schema_version": 1,
        "sequence": 2,
        "host_monotonic_ns": 200,
        "kind": "ui_text_candidate",
        "payload": {"text": "\u30ea\u30b6\u30fc\u30c9\u30f3"},
    }
    encoded = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    with events.open("ab") as handle:
        handle.write(encoded[:6])
    kept = source.latest()
    assert source._disconnected is None
    assert kept is not None
    with events.open("ab") as handle:
        handle.write(encoded[6:])
    later = source.latest()
    assert source._disconnected is None
    assert later is not None
    assert source.health().connected is True
    source.close()


def test_follow_helper_source_emits_one_packet_per_poll(dex, tmp_path, monkeypatch):
    from src.battle_helper.direct_ingress import DirectFollowSnapshotSource
    from src.cv_bridge.direct_policy_source import DirectPolicySource

    calls = {"n": 0}
    original = DirectPolicySource.helper_packet

    def wrapped(self, ingest_result, *args, **kwargs):
        calls["n"] += 1
        return original(self, ingest_result, *args, **kwargs)

    monkeypatch.setattr(DirectPolicySource, "helper_packet", wrapped)
    events = tmp_path / "events.jsonl"
    packet = _packet(sequence=1, source_time_ns=100)
    events.write_text(
        _format_evidence(100) + "".join(
            json.dumps({
                "sequence": index,
                "host_monotonic_ns": 100 * index,
                "kind": "battle_ui_graph_candidate",
                "payload": packet["ui"],
            }) + "\n"
            for index in range(3, 82)
        ),
        encoding="utf-8",
    )
    source = DirectFollowSnapshotSource(events, dex, stale_s=60.0, startup_s=60.0, max_rows=256)
    built = source.latest()
    assert built is not None
    assert calls["n"] >= 1
    assert source._disconnected is None
    source.close()
