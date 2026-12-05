"""A.6 Frida policy source: private clone, OCR diagnostics, fail-closed blockers."""

import json
from copy import deepcopy
from pathlib import Path

from src.cv_bridge.direct_backend import DIRECT_PRIMARY_NO_INPUT, DIRECT_SHADOW, OCR
from src.cv_bridge.direct_observation import DirectObservationAdapter
from src.cv_bridge.direct_policy_source import (
    CLONE_INVALIDATED,
    DirectPolicySource,
    OCR_DIRECT_CONFLICT,
    TEXT_EVENT_STREAM_INCOMPLETE,
    WORLD_GRAPH_UNAVAILABLE,
    _ObservedSpeedOrder,
    _join_text_opponent_slots,
    _prefer_native_terrain_duration,
    fail_closed_blockers,
    ocr_direct_conflicts,
    stale_active_faint_blockers,
)
from src.cv_bridge.direct_tracker_ingest import DirectBattleIdentity, DirectTrackerShadowAdapter
from src.cv_bridge.shadow_loop import ShadowLoop
from src.cv_bridge.state_tracker import LiveBattleTracker


class _FakeBridge:
    def get_screen(self):
        return None


def _loop(backend: str) -> ShadowLoop:
    return ShadowLoop(
        bridge=_FakeBridge(),
        perception=object(),
        execute_taps=False,
        perception_backend=backend,
        save_screenshots=False,
    )


def _packet(*, sequence: int, source_time_ns: int, hp=None, phase: str = "target") -> dict:
    names = ["Vanilluxe", "Farigiraf", "Camerupt", "Staraptor", "Kingambit", "Blastoise"]
    max_hp = [178, 195, 177, 192, 207, 186]
    hp = hp or tuple(max_hp)
    objects = tuple(f"0x{100 + index:x}" for index in range(6))
    native = []
    for index in range(6):
        native.append({
            "object": objects[index],
            "identity": {
                "pokemon_object": objects[index],
                "name": names[index],
                "team_index": index,
                "side": "player",
                "basis": "test_group_index",
                "battle_slot": None,
            },
            "current": {
                "hp": hp[index],
                "max_hp": max_hp[index],
                "fainting": hp[index] == 0,
                "status": "none",
                "status_code_candidate": 0,
                "status_mapping_basis": "screen_reviewed_native_no_status",
                "status_enum_complete": False,
                "mega_mode": False,
                "types": ["ice"],
                "stat_stages": {
                    "attack": 0, "defense": 0, "special_attack": 0,
                    "special_defense": 0, "speed": 0, "accuracy": 0, "evasion": 0,
                },
            },
        })
    active_rows = {
        slot: {
            "pokemon_object": objects[index],
            "name": names[index],
            "team_index": index,
            "side": "player",
            "battle_slot": slot,
        }
        for slot, index in zip(("a", "b"), (0, 1))
    }
    if phase == "target":
        native[0]["identity"]["battle_slot"] = "a"
        native[1]["identity"]["battle_slot"] = "b"
    return {
        "sequence": sequence,
        "host_monotonic_ns": source_time_ns,
        "source_times_ns": {"ui": source_time_ns},
        "scene_generation": 0,
        "integrity_failed": False,
        "ui": {
            "snapshot_root": "0x100",
            "truncated": False,
            "payload_form": "observation",
            "native_pokemon": native,
            "target_selection": {"active_player_slots": active_rows} if phase == "target" else None,
            "moves": [],
            "command_phase_candidate": phase,
        },
    }


def test_world_unavailable_stays_on_snapshot():
    adapter = DirectObservationAdapter()
    adapter.consume({
        "sequence": 1,
        "host_monotonic_ns": 100,
        "kind": "battle_world_graph_unavailable",
        "payload": {"reason": "ambiguous_battle_user_data"},
    })
    snap = adapter.snapshot(100)
    assert snap["world"] is None
    assert snap["world_unavailable"]["reason"] == "ambiguous_battle_user_data"
    assert WORLD_GRAPH_UNAVAILABLE in fail_closed_blockers(
        tracker=LiveBattleTracker(battle_format="doubles"),
        snapshot=snap,
    )


def test_stale_active_faint_is_fail_closed():
    tracker = LiveBattleTracker(battle_format="doubles")
    living = tracker._ensure_mon("p1a")
    living.species = "golisopod"
    living.hp = 163
    living.max_hp = 163
    living.active = True
    living.fainted = False
    dead = deepcopy(living)
    dead.hp = 0
    dead.fainted = True
    tracker._mon_memory[tracker._mem_key("p1", "golisopod")] = dead
    assert "stale_active_faint:a" in stale_active_faint_blockers(tracker)


def test_idle_native_faint_vacates_slot_instead_of_stale_active():
    adapter = DirectTrackerShadowAdapter(clock_mode="replay")
    adapter.consume(_packet(sequence=1, source_time_ns=100), now_ns=100)
    adapter.consume(
        _packet(sequence=2, source_time_ns=200, hp=(0, 195, 177, 192, 207, 186), phase="idle"),
        now_ns=200,
    )
    adapter.comparison_snapshot()
    slot_a = adapter.shadow_tracker.state.mons["p1a"]
    assert slot_a.species == ""
    assert slot_a.active is False
    assert "stale_active_faint:a" not in stale_active_faint_blockers(adapter.shadow_tracker)


def test_direct_primary_policy_tracker_is_the_clone_not_ocr():
    loop = _loop(DIRECT_PRIMARY_NO_INPUT)
    assert loop.production_tracker_source == "direct"
    assert loop.policy_tracker is loop._direct_source.shadow_tracker
    assert loop.policy_tracker is not loop.tracker
    assert loop.execute_taps is False


def test_direct_shadow_keeps_ocr_as_production():
    loop = _loop(DIRECT_SHADOW)
    assert loop.production_tracker_source == OCR
    assert loop.policy_tracker is loop.tracker
    assert loop._direct_source is not None


def test_ocr_backend_has_no_direct_source():
    loop = _loop(OCR)
    assert loop._direct_source is None
    assert loop.policy_tracker is loop.tracker


def test_ingest_direct_row_does_not_mutate_ocr_tracker():
    loop = _loop(DIRECT_PRIMARY_NO_INPUT)
    packet = _packet(sequence=1, source_time_ns=100)
    result = loop.ingest_direct_row({
        "sequence": 1,
        "host_monotonic_ns": 100,
        "kind": "battle_ui_graph_candidate",
        "payload": packet["ui"],
    })
    assert result is not None
    assert result["taps_enabled"] is False
    assert result["command_ready"] is False
    assert loop.policy_tracker.state.mons["p1a"].species == "vanilluxe"
    ocr_slot = loop.tracker.state.mons.get("p1a")
    assert ocr_slot is None or not ocr_slot.species


def test_world_unavailable_row_blocks_direct_primary():
    loop = _loop(DIRECT_PRIMARY_NO_INPUT)
    loop.ingest_direct_row({
        "sequence": 10,
        "host_monotonic_ns": 100,
        "kind": "battle_world_graph_unavailable",
        "payload": {"reason": "ambiguous_battle_user_data"},
    })
    assert WORLD_GRAPH_UNAVAILABLE in loop.direct_fail_closed_blockers()


def test_ocr_direct_conflicts_are_not_blended():
    ocr = LiveBattleTracker(battle_format="doubles")
    ocr._ensure_mon("p1a").species = "milotic"
    direct = LiveBattleTracker(battle_format="doubles")
    direct._ensure_mon("p1a").species = "rillaboom"
    conflicts = ocr_direct_conflicts(ocr, direct)
    assert conflicts == [{"slot": "p1a", "ocr": "milotic", "direct": "rillaboom"}]


def test_policy_source_journal_replay_does_not_tap(tmp_path):
    events = tmp_path / "events.jsonl"
    packet = _packet(sequence=1, source_time_ns=100)
    events.write_text(
        json.dumps({
            "sequence": 1,
            "host_monotonic_ns": 100,
            "kind": "battle_ui_graph_candidate",
            "payload": packet["ui"],
        }) + "\n",
        encoding="utf-8",
    )
    source = DirectPolicySource(clock_mode="replay")
    summary = source.ingest_journal(events)
    assert summary["taps_enabled"] is False
    assert summary["packets"] == 1


def test_shadowloop_journal_replay_logs_policy_without_taps(tmp_path):
    from src.cv_bridge.shadow_loop import run_shadowloop_direct_journal

    events = tmp_path / "events.jsonl"
    packet = _packet(sequence=1, source_time_ns=100)
    events.write_text(
        json.dumps({
            "sequence": 1,
            "host_monotonic_ns": 100,
            "kind": "battle_ui_graph_candidate",
            "payload": packet["ui"],
        }) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "shadowloop_direct_policy.jsonl"
    summary = run_shadowloop_direct_journal(tmp_path, output=output)
    assert summary["taps_enabled"] is False
    assert summary["command_ready"] is False
    assert summary["state_authority"] is False
    assert summary["production_tracker_source"] == "direct"
    assert summary["applied"] >= 1
    assert summary["policy_rows"] >= 1
    assert summary["fail_closed_rows"] == 0
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line]
    policy_row = next(row for row in rows if row.get("policy"))
    assert policy_row["taps_enabled"] is False
    assert policy_row["policy"]["observation_sha256"]
    assert policy_row["mons"]["p1a"]["species"] == "vanilluxe"
    assert "skipped" not in policy_row


def test_shadowloop_journal_replay_skips_world_unavailable(tmp_path):
    from src.cv_bridge.shadow_loop import run_shadowloop_direct_journal

    events = tmp_path / "events.jsonl"
    events.write_text(
        json.dumps({
            "sequence": 1,
            "host_monotonic_ns": 100,
            "kind": "battle_world_graph_unavailable",
            "payload": {"reason": "ambiguous_battle_user_data"},
        }) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "shadowloop_direct_policy.jsonl"
    summary = run_shadowloop_direct_journal(events, output=output)
    assert summary["taps_enabled"] is False
    assert summary["fail_closed_rows"] >= 1
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line]
    assert any(
        row.get("skipped") == "direct_fail_closed"
        and WORLD_GRAPH_UNAVAILABLE in row.get("fail_closed", [])
        for row in rows
    )
    assert all(row.get("policy") is None for row in rows if row.get("skipped"))


def test_shadowloop_journal_replay_rejects_ocr_backend():
    loop = _loop(OCR)
    try:
        loop.replay_direct_journal(Path("missing.jsonl"))
    except RuntimeError as exc:
        assert "direct journal ingest" in str(exc)
    else:
        raise AssertionError("ocr backend must not replay a direct journal")


def test_direct_journal_cli_rejects_live():
    from src.cv_bridge.shadow_loop import (
        direct_journal_cli_error,
        follow_direct_journal_cli_error,
    )

    assert direct_journal_cli_error(live=True, perception_backend=DIRECT_PRIMARY_NO_INPUT)
    assert direct_journal_cli_error(live=False, perception_backend=OCR)
    assert direct_journal_cli_error(live=False, perception_backend=DIRECT_PRIMARY_NO_INPUT) is None
    assert follow_direct_journal_cli_error(live=True, perception_backend=DIRECT_PRIMARY_NO_INPUT)
    assert follow_direct_journal_cli_error(live=False, perception_backend=OCR)
    assert follow_direct_journal_cli_error(live=False, perception_backend=DIRECT_PRIMARY_NO_INPUT) is None
    assert follow_direct_journal_cli_error(live=False, perception_backend=DIRECT_SHADOW) is None


def _ui_journal_row(sequence: int = 1, source_time_ns: int = 100) -> dict:
    packet = _packet(sequence=sequence, source_time_ns=source_time_ns)
    return {
        "sequence": sequence,
        "host_monotonic_ns": source_time_ns,
        "kind": "battle_ui_graph_candidate",
        "payload": packet["ui"],
    }


def test_live_policy_source_expires_queued_timestamps():
    live = DirectPolicySource(clock_mode="live")
    result = live.consume_row(_ui_journal_row(source_time_ns=100))
    assert result is not None
    assert result["shadow_tracker_applied"] is False
    slot = live.shadow_tracker.state.mons.get("p1a")
    assert slot is None or not slot.species

    replay = DirectPolicySource(clock_mode="replay")
    applied = replay.consume_row(_ui_journal_row(source_time_ns=100))
    assert applied["shadow_tracker_applied"] is True
    assert replay.shadow_tracker.state.mons["p1a"].species == "vanilluxe"


def test_live_helper_packet_survives_follow_lag(monkeypatch):
    captured = 10_000_000_000
    monkeypatch.setattr(
        "src.cv_bridge.direct_policy_source.time.monotonic_ns",
        lambda: captured + 3_500_000_000,
    )
    source = DirectPolicySource(clock_mode="live")
    hud = {
        "visibility": "display_flag_only",
        "slotMapping": "collection_index_unverified",
        "items": [
            {
                "side": "player",
                "collectionIndex": 0,
                "object": "0x100",
                "cached": "0x100",
                "displayFlag": True,
                "hpAnimating": False,
                "labels": {
                    "Name": {"text": "Milotic"},
                    "CurrentHitPoint": {"text": "202"},
                    "MaxHitPoint": {"text": "/202"},
                    "CurrentHitRate": {"text": "100%"},
                },
            },
            {
                "side": "enemy",
                "collectionIndex": 0,
                "object": "0x200",
                "cached": "0x200",
                "displayFlag": True,
                "hpAnimating": False,
                "labels": {
                    "Name": {"text": "Sneasler"},
                    "CurrentHitPoint": {"text": "1"},
                    "MaxHitPoint": {"text": "/1"},
                    "CurrentHitRate": {"text": "74%"},
                },
            },
        ],
    }
    hud_result = source.consume_row({
        "sequence": 1,
        "host_monotonic_ns": captured,
        "kind": "hud_snapshot_candidate",
        "payload": hud,
    })
    assert hud_result is not None
    ui_result = source.consume_row(_ui_journal_row(sequence=2, source_time_ns=captured + 200_000_000))
    assert ui_result is not None
    assert ui_result["shadow_tracker_applied"] is False
    packet = source.helper_packet(ui_result)
    assert packet is not None
    assert [row["species"] for row in packet["observed_opponent"]] == ["Sneasler"]
    assert packet["observed_opponent"][0]["hp_percent"] == 74


def test_integrity_poison_invalidates_clone_and_skips_tensors():
    source = DirectPolicySource(clock_mode="replay")
    first = source.consume_row(_ui_journal_row())
    assert first["shadow_tracker_applied"] is True
    assert source.shadow_tracker.state.mons["p1a"].species == "vanilluxe"
    poisoned = source.consume_row({
        "sequence": 2,
        "host_monotonic_ns": 200,
        "kind": "integrity_failed",
        "payload": {},
    })
    assert poisoned is not None
    assert CLONE_INVALIDATED in source.last_blockers or "integrity_failed" in source.last_blockers
    slot = source.shadow_tracker.state.mons.get("p1a")
    assert slot is None or not slot.species
    sample = source.policy_sample(poisoned)
    assert sample is None or sample.get("policy") is None
    later = source.consume_row(_ui_journal_row(sequence=3, source_time_ns=300))
    assert later["shadow_tracker_applied"] is False
    sample = source.policy_sample(later)
    assert sample is None or sample.get("skipped") == "direct_fail_closed"


def test_helper_packet_requires_source_time_and_matches_stream_envelope():
    source = DirectPolicySource(clock_mode="replay")
    result = source.consume_row(_ui_journal_row())
    packet = source.helper_packet(result)
    assert packet is not None
    assert packet["schema_version"] == 1
    assert isinstance(packet["source_time_ns"], int)
    assert packet["taps_enabled"] is False
    assert packet["actives"]["us"]["A"]["species"] == "vanilluxe"


def test_helper_packet_resets_mega_usage_when_battle_identity_changes():
    source = DirectPolicySource(clock_mode="replay")
    source.last_eval_ns = 100

    def identity(key: str) -> DirectBattleIdentity:
        return DirectBattleIdentity(
            session_id=None, lifecycle_epoch=1, scene_generation=1,
            battle_generation=1, roster_fingerprint="same-roster",
            identity_key=key, basis="test",
        )

    source._shadow.resolver._identity = identity("battle-one")
    first = source.helper_packet({"sequence": 1}, update_latches=False)
    assert first is not None and first["mega_used_sides"] == []
    source._mega_used_sides.add("us")
    same = source.helper_packet({"sequence": 2}, update_latches=False)
    assert same is not None and same["mega_used_sides"] == ["us"]
    source._shadow.resolver._identity = identity("battle-two")
    next_battle = source.helper_packet({"sequence": 3}, update_latches=False)
    assert next_battle is not None and next_battle["mega_used_sides"] == []


def test_helper_packet_emits_unapplied_observed_player_hp():
    source = DirectPolicySource(clock_mode="replay")
    source.last_eval_ns = 100
    source.last_snapshot = {
        "ui": {
            "native_pokemon": [
                {
                    "object": "0x1",
                    "identity": None,
                    "current": {
                        "hp": 202,
                        "max_hp": 202,
                        "fainting": False,
                        "types": ["Water"],
                        "enter_field": True,
                    },
                },
                {
                    "object": "0x2",
                    "identity": None,
                    "current": {
                        "hp": 160,
                        "max_hp": 160,
                        "fainting": False,
                        "types": ["Electric"],
                        "enter_field": True,
                    },
                },
            ],
            "hud_player_pokemon_candidates": [
                {"pokemon_object": "0x1", "hud_index": 0, "battle_slot": None},
                {"pokemon_object": "0x2", "hud_index": 1, "battle_slot": None},
            ],
        }
    }
    packet = source.helper_packet({"sequence": 12, "shadow_tracker_applied": False})
    assert packet is not None
    assert packet["actives"]["us"] == {}
    assert packet["actives"]["them"] == {}
    assert [row["max_hp"] for row in packet["observed_player"]] == [202, 160]
    assert packet["world_player_slots"] == {}
    assert packet["observed_opponent"] == []


def test_helper_packet_forwards_world_slots_and_enemy_hud():
    source = DirectPolicySource(clock_mode="replay")
    source.last_eval_ns = 100
    snapshot = _world_field_snapshot()
    snapshot["hud"] = {
        "items": [
            {"side": "enemy", "status": "candidate", "name": "Metagross", "hp_percent": 100},
        ]
    }
    source.last_snapshot = snapshot
    packet = source.helper_packet({"sequence": 9, "shadow_tracker_applied": False})
    assert packet is not None
    assert packet["actives"]["them"] == {}
    assert packet["world_player_slots"]["A"]["object"] == "0xaaa"
    assert packet["world_player_slots"]["B"]["object"] == "0xbbb"
    assert packet["observed_opponent"] == [
        {"species": "Metagross", "label": "Metagross", "hp_percent": 100, "fainted": False}
    ]
    assert packet.get("text_opponent_slots") == {}


def _world_field_snapshot(
    *,
    swap_last=False,
    occupy_index0=False,
    both_sides_local=False,
    names=("", ""),
    player_objects=("0xaaa", "0xbbb"),
):
    obj_a, obj_b = player_objects
    last_a = obj_b if swap_last else obj_a
    opponent_objects = ["0xccc", "0xddd"]
    if both_sides_local:
        opponent_objects = [obj_a, "0xeee"]
    index0 = obj_a if occupy_index0 else None
    return {
        "ui": {
            "native_world_candidate": {
                "partial": False,
                "truncated": False,
                "sides": [
                    {
                        "positions": [
                            {
                                "array_index": 0,
                                "validation": "current" if occupy_index0 else "empty",
                                "registered_pokemon_object": index0,
                            },
                            {
                                "array_index": 1,
                                "validation": "current",
                                "registered_pokemon_object": obj_a,
                                "last_registered_pokemon_object": last_a,
                            },
                            {
                                "array_index": 2,
                                "validation": "current",
                                "registered_pokemon_object": obj_b,
                                "last_registered_pokemon_object": obj_b,
                            },
                        ]
                    },
                    {
                        "positions": [
                            {"array_index": 0, "validation": "empty", "registered_pokemon_object": None},
                            {
                                "array_index": 1,
                                "validation": "current",
                                "registered_pokemon_object": opponent_objects[0],
                            },
                            {
                                "array_index": 2,
                                "validation": "current",
                                "registered_pokemon_object": opponent_objects[1],
                            },
                        ]
                    },
                ],
                "teams": [
                    {
                        "local_player_candidate": True,
                        "pokemon": [
                            {"expanded": True, "object": obj_a},
                            {"expanded": True, "object": obj_b},
                        ],
                    },
                    {
                        "local_player_candidate": False,
                        "pokemon": [{"expanded": True, "object": "0xccc"}],
                    },
                ],
            },
            "native_pokemon": [
                {
                    "object": obj_a,
                    "identity": {"name": names[0]},
                    "current": {"hp": 202, "max_hp": 202, "types": ["Water"], "fainting": False},
                },
                {
                    "object": obj_b,
                    "identity": {"name": names[1]},
                    "current": {"hp": 160, "max_hp": 160, "types": ["Electric"], "fainting": False},
                },
            ],
            "hud_player_pokemon_candidates": [
                {"pokemon_object": obj_b, "hud_index": 0, "battle_slot": None},
                {"pokemon_object": obj_a, "hud_index": 1, "battle_slot": None},
            ],
        }
    }


def test_world_player_slots_use_array_index_not_hud_order():
    from src.cv_bridge.direct_policy_source import _world_player_slots_from_snapshot

    slots = _world_player_slots_from_snapshot(_world_field_snapshot())
    assert set(slots) == {"A", "B"}
    assert slots["A"]["object"] == "0xaaa"
    assert slots["B"]["object"] == "0xbbb"
    assert slots["A"]["max_hp"] == 202
    assert slots["B"]["max_hp"] == 160


def test_world_player_slots_reject_last_registered_mismatch_and_index0():
    from src.cv_bridge.direct_policy_source import _world_player_slots_from_snapshot

    switching = _world_player_slots_from_snapshot(_world_field_snapshot(swap_last=True))
    assert set(switching) == {"B"}
    assert switching["B"]["object"] == "0xbbb"
    assert _world_player_slots_from_snapshot(_world_field_snapshot(occupy_index0=True)) == {}
    assert _world_player_slots_from_snapshot(_world_field_snapshot(both_sides_local=True)) == {}


def test_singles_world_player_slot_uses_only_index_zero():
    from config.regulation import REGULATION
    from src.cv_bridge.direct_policy_source import _world_player_slots_from_snapshot

    snapshot = _world_field_snapshot(names=("Hippowdon", "Metagross"))
    local = snapshot["ui"]["native_world_candidate"]["sides"][0]["positions"]
    local[0].update(validation="current", registered_pokemon_object="0xaaa",
                    last_registered_pokemon_object="0xaaa")
    for row in local[1:]:
        row.update(validation="empty", registered_pokemon_object=None,
                   last_registered_pokemon_object=None)
    slots = _world_player_slots_from_snapshot(snapshot, format_id=REGULATION.singles_format)
    assert set(slots) == {"A"}
    assert slots["A"]["species"] == "Hippowdon"
    assert slots["A"]["hp"] == 202
    assert _world_player_slots_from_snapshot(snapshot) == {}


def test_world_rule_format_transition_resets_display_and_blocks_unknown():
    from config.regulation import REGULATION

    fingerprint = "c2fc7164b5009431940fca93e6bcccca00dbb909de00f7eeb055b75a1608ab57"
    source = DirectPolicySource(clock_mode="replay")
    source.last_eval_ns = 100
    initial = source.helper_packet({"sequence": 1, "shadow_tracker_applied": False})
    assert initial is not None
    assert "format_unverified" in initial["blockers"]

    source.consume_row({"sequence": 2, "host_monotonic_ns": 200,
                        "kind": "metadata", "payload": {"sha256": fingerprint}})

    def observe(rule):
        source._observe_world_format({"world": {
            "battle_type_code_candidate": 2,
            "user_battle_rule_code_candidate": rule,
            "world_battle_rule_code_candidate": rule,
            "partial": False, "truncated": False,
        }})

    observe(2)
    assert source._format_id == REGULATION.singles_format
    source._latched_world_player_slots = {"A": {"species": "Hippowdon"}}
    observe(5)
    assert source._format_id == REGULATION.doubles_format
    assert source._latched_world_player_slots == {}
    source._latched_world_player_slots = {"A": {"species": "Metagross"}}
    observe(4)
    assert source._format_id is None
    assert source._latched_world_player_slots == {}
    blocked = source.helper_packet({"sequence": 3, "shadow_tracker_applied": False})
    assert blocked is not None
    assert "format_unverified" in blocked["blockers"]


def test_observed_opponent_uses_enemy_hud_and_unique_battle_info():
    from src.cv_bridge.direct_policy_source import _observed_opponent_from_snapshot

    snapshot = {
        "hud": {
            "items": [
                {"side": "player", "status": "candidate", "name": "Milotic", "hp_percent": 100, "hud_index": 0},
                {"side": "enemy", "status": "candidate", "name": "Metagross", "hp_percent": 100, "hud_index": 1},
                {"side": "enemy", "status": "candidate", "name": "Sneasler", "hp_percent": 74, "hud_index": 0},
            ]
        },
        "info": [
            {
                "status": "candidate",
                "name": "Metagross",
                "types": ["steel", "psychic"],
                "ability_text": "Clear Body",
                "item_text": "Metagrossite",
            },
            {
                "status": "candidate",
                "name": "Metagross",
                "types": ["steel"],
                "ability_text": "Clear Body",
            },
        ],
    }
    observed = _observed_opponent_from_snapshot(snapshot)
    assert [row["species"] for row in observed] == ["Metagross", "Sneasler"]
    assert "A" not in observed and "B" not in observed
    assert observed[0]["hp_percent"] == 100
    assert observed[1]["hp_percent"] == 74
    assert "types" not in observed[0]
    assert "types" not in observed[1]

    snapshot["info"] = [snapshot["info"][0]]
    observed = _observed_opponent_from_snapshot(snapshot)
    assert observed[0]["types"] == ["steel", "psychic"]
    assert observed[0]["ability"] == "Clear Body"
    assert observed[0]["item"] == "Metagrossite"
    assert "types" not in observed[1]


def test_helper_packet_slots_opponent_from_native_sent_out():
    source = DirectPolicySource(clock_mode="replay")
    result = source.consume_row({
        "sequence": 8,
        "host_monotonic_ns": 800,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0xabc",
            "phase": "changed",
            "text": "Matt sent out Pelipper and Grimmsnarl the Sleepy!",
        },
    })
    assert result is not None
    source.last_snapshot = {
        "hud": {
            "items": [
                {"side": "enemy", "status": "candidate", "name": "Pelipper", "hp_percent": 100},
                {"side": "enemy", "status": "candidate", "name": "Grimmsnarl", "hp_percent": 81},
            ]
        },
        "info": [
            {
                "status": "candidate",
                "name": "Pelipper",
                "types": ["water", "flying"],
                "ability_text": "Drizzle",
                "item_text": "Damp Rock",
            }
        ],
    }
    packet = source.helper_packet(result)
    assert packet is not None
    assert packet["actives"]["them"] == {}
    slots = packet["text_opponent_slots"]
    assert slots["A"]["species"] == "pelipper"
    assert slots["A"]["hp_percent"] == 100
    assert slots["A"]["types"] == ["water", "flying"]
    assert slots["A"]["ability"] == "Drizzle"
    assert slots["B"]["species"] == "grimmsnarl"
    assert slots["B"]["hp_percent"] == 81
    assert slots["B"].get("types") is None


def test_helper_packet_keeps_world_slots_when_snapshot_drops():
    source = DirectPolicySource(clock_mode="replay")
    source.last_eval_ns = 100
    source.last_snapshot = _world_field_snapshot(names=("Milotic", "Incineroar"))
    first = source.helper_packet({"sequence": 1, "shadow_tracker_applied": False})
    assert first is not None
    assert first["world_player_slots"]["A"]["species"] == "Milotic"
    assert first["world_player_slots"]["B"]["species"] == "Incineroar"
    source.last_snapshot = {}
    later = source.helper_packet({"sequence": 2, "shadow_tracker_applied": False})
    assert later is not None
    assert later["world_player_slots"]["A"]["species"] == "Milotic"
    assert later["world_player_slots"]["B"]["species"] == "Incineroar"
    # A named latched pair still authorizes helper calculations after the
    # current snapshot drops. Incomplete joins no longer blank damage.
    assert later["world_pending"] is False


def _replacement_menu_graph(timing, *, active=True, animating=False,
                            names=("Pelipper", "Basculegion")):
    """Bounded native fields used by the October 1 forced-switch menus."""
    nodes = [
        {"object": "change", "type": "PKB.Battle.UserInterface.ChangePokemonManager",
         "fields": {
             "C.<IsActiveController>k__BackingField": {"value": active},
             "C._animModule": {"reference": {"object": "animation"}},
             "C._changeTiming": {"opaque": True, "prefixHex": timing.to_bytes(4, "little").hex()},
             # Same native value occurred with the outgoing Pokémon in A and B.
             "C.<PlayerPokePos>k__BackingField": {"opaque": True, "prefixHex": "01000000"},
             "C._playerPokePlates": {"reference": {"object": "plates"}},
             "C._changeOverView": {"reference": {"object": "overview"}},
         }},
        {"object": "animation", "fields": {"A.<IsPlayAnimation>k__BackingField": {"value": animating}}},
        {"object": "overview", "fields": {"O.<IsOpen>k__BackingField": {"value": True}}},
        {"object": "plates", "elements": [{"object": "plate0"}, {"object": "plate1"}]},
    ]
    for index, name in enumerate(names):
        nodes.extend([
            {"object": f"plate{index}", "type": "PKB.Battle.UserInterface.PlayerPokePlate", "fields": {
                "P.Name": {"reference": {"object": f"name{index}"}},
                "P.<Index>k__BackingField": {"value": index},
                "P.<BattlePokemon>k__BackingField": {"reference": {"object": f"poke{index}"}},
            }},
            {"object": f"name{index}", "text": {"text": name}},
            {"object": f"poke{index}", "type": ".PokemonData", "fields": {
                "D.<GroupIndex>k__BackingField": {"value": index},
                "D.<SelectionOrder>k__BackingField": {"value": index},
            }},
        ])
    return {"nodes": nodes, "truncated": False, "capturePolicy": "focused_ui_native_v4"}


def test_native_pivot_menu_selects_outgoing_slot_and_closes_on_sendout():
    source = DirectPolicySource(clock_mode="replay")
    source.consume_row({"sequence": 1, "host_monotonic_ns": 100, "kind": "metadata", "payload": {}})
    source.last_eval_ns = 100
    source.last_snapshot = _world_field_snapshot(names=("Pelipper", "Basculegion"))
    initial = source.helper_packet({"sequence": 1, "shadow_tracker_applied": False})
    assert initial["replacement_slots"] == []

    def consume(sequence, kind, payload):
        result = source.consume_row({"sequence": sequence, "host_monotonic_ns": sequence * 100,
                                     "kind": kind, "payload": payload})
        return source.helper_packet(result)

    # Unreviewed timing 3 alone cannot establish a pivot replacement.
    assert consume(2, "battle_ui_graph_candidate", _replacement_menu_graph(3))["replacement_slots"] == []
    consume(3, "ui_text_candidate", {"phase": "changed", "text": "Basculegion used Flip Turn!"})
    pivot = consume(4, "battle_ui_graph_candidate", _replacement_menu_graph(3))
    assert pivot["phase"] == "FORCE_SWITCH"
    assert pivot["replacement_slots"] == ["B"]
    assert not pivot["state_authority"] and not pivot["taps_enabled"]
    # A non-menu observation does not lose an open menu when UI TTL expires.
    source.last_snapshot = {}
    assert source.helper_packet({"sequence": 5})["replacement_slots"] == ["B"]
    entered = consume(6, "ui_text_candidate", {"phase": "changed", "text": "Go! Archaludon!"})
    assert entered["replacement_slots"] == []


def test_native_ko_menu_requires_active_settled_forced_view():
    source = DirectPolicySource(clock_mode="replay")
    source.consume_row({"sequence": 1, "host_monotonic_ns": 100, "kind": "metadata", "payload": {}})
    source.last_eval_ns = 100
    source.last_snapshot = _world_field_snapshot(names=("Salamence", "Archaludon"))
    source.last_snapshot["ui"]["native_pokemon"][0]["current"].update(hp=0, fainting=True)
    before_menu = source.helper_packet({"sequence": 1, "shadow_tracker_applied": False})
    assert before_menu["replacement_slots"] == []
    for sequence, graph, slots in (
        (2, _replacement_menu_graph(2, names=("Salamence", "Archaludon")), ["A"]),
        (3, _replacement_menu_graph(0, names=("Salamence", "Archaludon")), []),
        (4, _replacement_menu_graph(2, active=False, names=("Salamence", "Archaludon")), []),
        (5, _replacement_menu_graph(2, animating=True, names=("Salamence", "Archaludon")), []),
        (6, _replacement_menu_graph(2, names=("Salamence", "Archaludon")), ["A"]),
    ):
        result = source.consume_row({"sequence": sequence, "host_monotonic_ns": sequence * 100,
                                     "kind": "battle_ui_graph_candidate", "payload": graph})
        packet = source.helper_packet(result)
        assert packet["replacement_slots"] == slots
        if slots:
            assert packet["phase"] == "FORCE_SWITCH"
    source.consume_row({"sequence": 7, "host_monotonic_ns": 700,
                        "kind": "battle_ui_graph_unavailable", "payload": {}})
    assert source.helper_packet({"sequence": 7})["replacement_slots"] == []


def test_helper_packet_keeps_names_when_world_identity_goes_blank():
    source = DirectPolicySource(clock_mode="replay")
    source.last_eval_ns = 100
    source.last_snapshot = _world_field_snapshot(names=("Milotic", "Incineroar"))
    source.helper_packet({"sequence": 1, "shadow_tracker_applied": False})
    source.last_snapshot = _world_field_snapshot()
    later = source.helper_packet({"sequence": 2, "shadow_tracker_applied": False})
    assert later is not None
    assert later["world_player_slots"]["A"]["species"] == "Milotic"
    assert later["world_player_slots"]["B"]["species"] == "Incineroar"
    assert later["world_player_slots"]["A"]["hp"] == 202
    assert later["world_pending"] is False


def test_helper_packet_keeps_board_when_one_slot_is_switching():
    source = DirectPolicySource(clock_mode="replay")
    source.last_eval_ns = 100
    source.last_snapshot = _world_field_snapshot(names=("Milotic", "Incineroar"))
    source.helper_packet({"sequence": 1, "shadow_tracker_applied": False})
    source.last_snapshot = _world_field_snapshot(swap_last=True, names=("Milotic", "Incineroar"))
    later = source.helper_packet({"sequence": 2, "shadow_tracker_applied": False})
    assert later is not None
    assert later["world_pending"] is False
    assert later["world_player_slots"]["A"]["species"] == "Milotic"
    assert later["world_player_slots"]["B"]["species"] == "Incineroar"


def test_new_world_objects_do_not_keep_previous_species():
    source = DirectPolicySource(clock_mode="replay")
    source.last_eval_ns = 100
    source.last_snapshot = _world_field_snapshot(names=("Milotic", "Incineroar"))
    first = source.helper_packet({"sequence": 1, "shadow_tracker_applied": False})
    assert first is not None
    assert first["world_player_slots"]["A"]["species"] == "Milotic"
    source.last_snapshot = _world_field_snapshot(
        names=("", ""),
        player_objects=("0x111", "0x222"),
    )
    later = source.helper_packet({"sequence": 2, "shadow_tracker_applied": False})
    assert later is not None
    assert later["world_player_slots"]["A"]["object"] == "0x111"
    assert later["world_player_slots"]["B"]["object"] == "0x222"
    assert later["world_player_slots"]["A"].get("species") in {"", None}
    assert later["world_player_slots"]["B"].get("species") in {"", None}


def test_helper_packet_freezes_after_battle_end_ignores_hub_world():
    source = DirectPolicySource(clock_mode="replay")
    source.last_eval_ns = 100
    source.last_snapshot = _world_field_snapshot(names=("Milotic", "Incineroar"))
    source.helper_packet({"sequence": 1, "shadow_tracker_applied": False})
    ended = source.consume_row({
        "sequence": 2,
        "host_monotonic_ns": 200,
        "kind": "ui_text_candidate",
        "payload": {"object": "0xabc", "phase": "changed", "text": "Matt won the battle!"},
    })
    frozen = source.helper_packet(ended)
    assert frozen is not None
    assert frozen["world_player_slots"]["A"]["species"] == "Milotic"
    source.last_snapshot = _world_field_snapshot(
        names=("Pikachu", "Charizard"),
        player_objects=("0x111", "0x222"),
    )
    hub = source.helper_packet({"sequence": 3, "shadow_tracker_applied": False})
    assert hub is not None
    assert hub["world_player_slots"]["A"]["species"] == "Milotic"
    assert hub["world_player_slots"]["B"]["species"] == "Incineroar"
    assert hub["actives"]["us"] == frozen["actives"]["us"]
    assert hub["phase"] == frozen["phase"]


def test_concede_dialog_keeps_live_board_until_result():
    source = DirectPolicySource(clock_mode="replay")
    source.last_eval_ns = 100
    source.last_snapshot = _world_field_snapshot(names=("Milotic", "Incineroar"))
    source.helper_packet({"sequence": 1, "shadow_tracker_applied": False})
    for sequence, text, expected in (
        (2, "If you forfeit, this battle will be counted as a loss.\nAre you sure you wish to forfeit?", "battle"),
        (3, "The battle has ended due to a forfeit.", "ended"),
    ):
        result = source.consume_row({"sequence": sequence, "host_monotonic_ns": sequence * 100,
            "kind": "ui_text_candidate", "payload": {
                "object": "0xabc", "phase": "changed", "text": text}})
        assert source.helper_packet(result)["match_stage"] == expected


def test_entered_match_without_ui_does_not_imply_a_result():
    source = DirectPolicySource(clock_mode="replay")
    source._match_entered = True
    source.last_snapshot = {}
    assert source._compute_match_stage() == "battle"


def test_helper_packet_unfreezes_on_next_send_out():
    source = DirectPolicySource(clock_mode="replay")
    source.last_eval_ns = 100
    source.last_snapshot = _world_field_snapshot(names=("Milotic", "Incineroar"))
    source.helper_packet({"sequence": 1, "shadow_tracker_applied": False})
    source.consume_row({
        "sequence": 2,
        "host_monotonic_ns": 200,
        "kind": "ui_text_candidate",
        "payload": {"object": "0xabc", "phase": "changed", "text": "Matt won the battle!"},
    })
    source.helper_packet({"sequence": 2, "shadow_tracker_applied": False})
    lead = source.consume_row({
        "sequence": 3,
        "host_monotonic_ns": 300,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0xabc",
            "phase": "changed",
            "text": "Go! Garchomp and Togekiss!",
        },
    })
    source.last_snapshot = _world_field_snapshot(
        names=("Garchomp", "Togekiss"),
        player_objects=("0x111", "0x222"),
    )
    later = source.helper_packet(lead)
    assert later is not None
    assert later["world_player_slots"]["A"]["species"] == "Garchomp"
    assert later["world_player_slots"]["B"]["species"] == "Togekiss"
    assert {row.get("species") for row in later["observed_player"]} == {"Garchomp", "Togekiss"}


def test_player_go_names_survive_unnamed_new_world_objects():
    source = DirectPolicySource(clock_mode="replay")
    source.last_eval_ns = 100
    source.last_snapshot = _world_field_snapshot(names=("Milotic", "Incineroar"))
    source.helper_packet({"sequence": 1, "shadow_tracker_applied": False})
    source.consume_row({
        "sequence": 2,
        "host_monotonic_ns": 200,
        "kind": "ui_text_candidate",
        "payload": {"object": "0xabc", "phase": "changed", "text": "Matt won the battle!"},
    })
    source.helper_packet({"sequence": 2, "shadow_tracker_applied": False})
    lead = source.consume_row({
        "sequence": 3,
        "host_monotonic_ns": 300,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0xabc",
            "phase": "changed",
            "text": "Go! Garchomp and Togekiss!",
        },
    })
    source.last_snapshot = _world_field_snapshot(
        names=("", ""),
        player_objects=("0x111", "0x222"),
    )
    later = source.helper_packet(lead)
    assert later is not None
    assert {row.get("species") for row in later["observed_player"]} == {"Garchomp", "Togekiss"}
    assert later["world_player_slots"]["A"].get("species") == "Garchomp"
    assert later["world_player_slots"]["B"].get("species") == "Togekiss"


def test_helper_packet_reports_preview_when_battle_ui_has_no_leads():
    source = DirectPolicySource(clock_mode="replay")
    result = source.consume_row({
        "sequence": 1,
        "host_monotonic_ns": 100,
        "kind": "battle_ui_graph_candidate",
        "payload": {"nodes": [], "truncated": False},
    })
    packet = source.helper_packet(result or {"sequence": 1, "shadow_tracker_applied": False})
    assert packet is not None
    assert packet["match_stage"] == "preview"
    assert packet["phase"] == "TEAM_PREVIEW"


def test_helper_packet_stays_ended_when_battle_ui_returns_after_gap():
    source = DirectPolicySource(clock_mode="replay")
    source.last_eval_ns = 100
    source.last_snapshot = _world_field_snapshot(names=("Milotic", "Incineroar"))
    source.helper_packet({"sequence": 1, "shadow_tracker_applied": False})
    source.consume_row({
        "sequence": 2,
        "host_monotonic_ns": 200,
        "kind": "battle_ui_graph_candidate",
        "payload": {"nodes": [], "truncated": False},
    })
    source.consume_row({
        "sequence": 3,
        "host_monotonic_ns": 300,
        "kind": "ui_text_candidate",
        "payload": {"object": "0xabc", "phase": "changed", "text": "Matt won the battle!"},
    })
    frozen = source.helper_packet({"sequence": 3, "shadow_tracker_applied": False})
    assert frozen is not None
    assert frozen["match_stage"] == "ended"
    source.consume_row({
        "sequence": 4,
        "host_monotonic_ns": 400,
        "kind": "battle_ui_graph_unavailable",
        "payload": {"reason": "hub gone"},
    })
    later = source.consume_row({
        "sequence": 5,
        "host_monotonic_ns": 500,
        "kind": "battle_ui_graph_candidate",
        "payload": {"nodes": [], "truncated": False},
    })
    packet = source.helper_packet(later or {"sequence": 5, "shadow_tracker_applied": False})
    assert packet is not None
    assert packet["match_stage"] == "ended"


def test_helper_packet_keeps_ended_on_post_battle_results_ui():
    source = DirectPolicySource(clock_mode="replay")
    source.last_eval_ns = 100
    source.last_snapshot = _world_field_snapshot(names=("Milotic", "Incineroar"))
    live = source.helper_packet({"sequence": 1, "shadow_tracker_applied": False})
    assert live is not None
    assert live["match_stage"] == "battle"
    source.consume_row({
        "sequence": 2,
        "host_monotonic_ns": 200,
        "kind": "battle_ui_graph_candidate",
        "payload": {"nodes": [], "truncated": False},
    })
    source.consume_row({
        "sequence": 3,
        "host_monotonic_ns": 300,
        "kind": "ui_text_candidate",
        "payload": {"object": "0xabc", "phase": "changed", "text": "Matt won the battle!"},
    })
    source.last_snapshot = {"ui": {}, "world": {}}
    source._latched_world_player_slots = {}
    source._opponent_field.reset()
    ended = source.helper_packet({"sequence": 3, "shadow_tracker_applied": False})
    assert ended is not None
    assert ended["match_stage"] == "ended"


def test_text_capture_gap_clears_stale_slots_and_speed_evidence():
    source = DirectPolicySource(clock_mode="replay")
    lead = source.consume_row({
        "sequence": 8,
        "host_monotonic_ns": 800,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0xabc",
            "phase": "changed",
            "text": "Matt sent out Pelipper and Grimmsnarl!",
        },
    })
    assert lead is not None
    first = source.helper_packet(lead)
    assert first is not None
    assert set(first["text_opponent_slots"]) == {"A", "B"}

    gap = source.consume_row({
        "sequence": 9,
        "host_monotonic_ns": 900,
        "kind": "sequence_gap",
        "payload": {"expected": 9, "actual": 11},
    })
    assert gap is not None
    later = source.helper_packet(gap)
    assert later is not None
    assert later["text_opponent_slots"] == {}
    assert later["observed_speed_order"] == []
    assert later["text_capture"]["capture_continuous"] is False
    assert later["text_capture"]["gap_reason"] == "sequence_gap"
    assert TEXT_EVENT_STREAM_INCOMPLETE in later["blockers"]


def test_player_item_loss_survives_fresh_world_latch_without_stale_refill():
    source = DirectPolicySource(clock_mode="replay")
    source.last_eval_ns = 100
    source.last_snapshot = _world_field_snapshot(names=("Milotic", "Incineroar"))
    source.helper_packet({"sequence": 1, "shadow_tracker_applied": False})

    reveal = source.consume_row({
        "sequence": 2,
        "host_monotonic_ns": 200,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0xitem",
            "phase": "changed",
            "text": "Milotic's Leftovers",
        },
    })
    assert reveal is not None
    source.last_snapshot = _world_field_snapshot(names=("Milotic", "Incineroar"))
    shown = source.helper_packet(reveal)
    assert shown is not None
    assert shown["world_player_slots"]["A"]["item"] == "leftovers"

    lost = source.consume_row({
        "sequence": 3,
        "host_monotonic_ns": 300,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0xlost",
            "phase": "changed",
            "text": "The opposing Tyranitar knocked off Milotic's Leftovers!",
        },
    })
    assert lost is not None
    source.last_snapshot = _world_field_snapshot(names=("Milotic", "Incineroar"))
    packet = source.helper_packet(lost)
    assert packet is not None
    assert "item" not in packet["world_player_slots"]["A"]
    assert packet["world_player_slots"]["A"]["item_absent"] is True
    assert "item" not in packet["actives"]["us"]["A"]


def test_helper_packet_keeps_opponent_hud_and_text_slots_across_empty_snapshot():
    source = DirectPolicySource(clock_mode="replay")
    result = source.consume_row({
        "sequence": 8,
        "host_monotonic_ns": 800,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0xabc",
            "phase": "changed",
            "text": "Matt sent out Pelipper and Grimmsnarl the Sleepy!",
        },
    })
    source.last_snapshot = {
        "hud": {
            "items": [
                {"side": "enemy", "status": "candidate", "name": "Pelipper", "hp_percent": 100},
                {"side": "enemy", "status": "candidate", "name": "Grimmsnarl", "hp_percent": 81},
            ]
        }
    }
    source.helper_packet(result)
    source.last_snapshot = {}
    later = source.helper_packet({"sequence": 9, "shadow_tracker_applied": False})
    assert later is not None
    assert [row["species"] for row in later["observed_opponent"]] == ["Pelipper", "Grimmsnarl"]
    assert later["text_opponent_slots"]["A"]["hp_percent"] == 100
    assert later["text_opponent_slots"]["B"]["hp_percent"] == 81


def test_integrity_clears_latched_helper_display():
    source = DirectPolicySource(clock_mode="replay")
    source.last_eval_ns = 100
    source.last_snapshot = _world_field_snapshot(names=("Milotic", "Incineroar"))
    source.helper_packet({"sequence": 1, "shadow_tracker_applied": False})
    poisoned = source.consume_row({
        "sequence": 2,
        "host_monotonic_ns": 200,
        "kind": "integrity_failed",
        "payload": {},
    })
    packet = source.helper_packet(poisoned)
    assert packet is not None
    assert packet["world_player_slots"] == {}
    assert packet["observed_opponent"] == []
    assert packet["text_opponent_slots"] == {}


def test_helper_remembers_mega_after_active_slot_changes():
    source = DirectPolicySource(clock_mode="replay")
    source.last_eval_ns = 100
    source._latched_world_player_slots = {
        "A": {"species": "Golisopod", "mega": True, "hp": 180, "max_hp": 180},
    }
    first = source.helper_packet({"sequence": 1, "shadow_tracker_applied": False}, update_latches=False)
    assert first is not None and first["mega_used_sides"] == ["us"]
    source._latched_world_player_slots = {
        "A": {"species": "Pelipper", "hp": 135, "max_hp": 135},
    }
    later = source.helper_packet({"sequence": 2, "shadow_tracker_applied": False}, update_latches=False)
    assert later is not None and later["mega_used_sides"] == ["us"]


def test_observed_player_does_not_use_full_roster_as_field():
    from src.cv_bridge.direct_policy_source import _observed_player_from_snapshot

    snapshot = {
        "ui": {
            "native_pokemon": [
                {
                    "object": f"0x{index}",
                    "identity": {"name": name, "team_index": index},
                    "current": {"hp": 100 + index, "max_hp": 200, "fainting": False, "types": ["Water"]},
                }
                for index, name in enumerate(
                    ["Vanilluxe", "Farigiraf", "Camerupt", "Staraptor", "Kingambit", "Blastoise"]
                )
            ]
        }
    }
def test_world_player_slots_include_nonzero_boosts():
    from src.cv_bridge.direct_policy_source import _world_player_slots_from_snapshot

    snapshot = _world_field_snapshot(names=("Milotic", "Incineroar"))
    snapshot["ui"]["native_pokemon"][0]["current"]["stat_stages"] = {
        "attack": 2, "defense": 0, "special_attack": 0,
        "special_defense": 0, "speed": 1, "accuracy": 0, "evasion": 0,
    }
    slots = _world_player_slots_from_snapshot(snapshot)
    assert slots["A"]["boosts"] == {"atk": 2, "spe": 1}
    assert "boosts" not in slots["B"]


def test_helper_packet_uses_subtitle_weather_when_native_empty():
    source = DirectPolicySource(clock_mode="replay")
    source.consume_row(_ui_journal_row(sequence=1, source_time_ns=100))
    source.last_snapshot = _world_field_snapshot(names=("Milotic", "Incineroar"))
    source.helper_packet({"sequence": 1, "shadow_tracker_applied": True})
    result = source.consume_row({
        "sequence": 2,
        "host_monotonic_ns": 200,
        "kind": "ui_text_candidate",
        "payload": {"object": "0xabc", "phase": "changed", "text": "It started to snow!"},
    })
    # Keep the test focused on text weather inference. In production the
    # observation adapter carries a still-fresh world snapshot alongside the
    # subtitle packet; this test injects that snapshot manually.
    source.last_snapshot = _world_field_snapshot(names=("Milotic", "Incineroar"))
    packet = source.helper_packet(result)
    assert packet is not None
    assert packet["field"]["weather"]["id"] == "snowscape"


def test_helper_packet_keeps_opponent_slots_after_battle_end_text():
    source = DirectPolicySource(clock_mode="replay")
    result = source.consume_row({
        "sequence": 8,
        "host_monotonic_ns": 800,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0xabc",
            "phase": "changed",
            "text": "Matt sent out Pelipper and Grimmsnarl the Sleepy!",
        },
    })
    source.last_snapshot = {
        "hud": {
            "items": [
                {"side": "enemy", "status": "candidate", "name": "Pelipper", "hp_percent": 100},
                {"side": "enemy", "status": "candidate", "name": "Grimmsnarl", "hp_percent": 81},
            ]
        }
    }
    source.helper_packet(result)
    ended = source.consume_row({
        "sequence": 9,
        "host_monotonic_ns": 900,
        "kind": "ui_text_candidate",
        "payload": {"object": "0xabc", "phase": "changed", "text": "Matt won the battle!"},
    })
    later = source.helper_packet(ended)
    assert later is not None
    assert later["text_opponent_slots"]["A"]["species"] == "pelipper"
    assert later["text_opponent_slots"]["B"]["species"] == "grimmsnarl"


def test_root_invalidated_keeps_latched_helper_display():
    source = DirectPolicySource(clock_mode="replay")
    source.last_eval_ns = 100
    source.last_snapshot = _world_field_snapshot(names=("Milotic", "Incineroar"))
    source.helper_packet({"sequence": 1, "shadow_tracker_applied": False})
    source.consume_row({
        "sequence": 2,
        "host_monotonic_ns": 200,
        "kind": "battle_world_graph_root_invalidated",
        "payload": {},
    })
    packet = source.helper_packet({"sequence": 2, "shadow_tracker_applied": False})
    assert packet is not None
    assert packet["world_player_slots"]["A"]["species"] == "Milotic"
    assert packet["world_player_slots"]["B"]["species"] == "Incineroar"


def test_unprefixed_ability_banner_reaches_helper_packet():
    source = DirectPolicySource(clock_mode="replay")
    source.consume_row({
        "sequence": 1,
        "host_monotonic_ns": 100,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x1",
            "phase": "changed",
            "text": "Surmon sent out Indeedee and Sneasler!",
        },
    })
    result = source.consume_row({
        "sequence": 2,
        "host_monotonic_ns": 200,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x2",
            "phase": "changed",
            "text": "Indeedee’s\nPsychic Surge",
        },
    })
    packet = source.helper_packet(result)
    assert packet is not None
    assert packet["text_opponent_slots"]["A"]["ability"] == "psychicsurge"


def test_psychic_seed_banner_marks_sneasler_unburden():
    source = DirectPolicySource(clock_mode="replay")
    source.consume_row({
        "sequence": 1,
        "host_monotonic_ns": 100,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x1",
            "phase": "changed",
            "text": "Surmon sent out Indeedee and Sneasler!",
        },
    })
    result = source.consume_row({
        "sequence": 2,
        "host_monotonic_ns": 200,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x2",
            "phase": "changed",
            "text": "Sneasler’s\nPsychic Seed",
        },
    })
    packet = source.helper_packet(result)
    assert packet is not None
    sneasler = packet["text_opponent_slots"]["B"]
    assert "item" not in sneasler
    assert sneasler["item_absent"] is True
    assert sneasler["revealed_items"] == ["psychicseed"]
    assert sneasler["ability"] == "unburden"
    assert sneasler["volatiles"] == ["unburden"]


def test_player_faint_remains_after_the_ally_leaves():
    source = DirectPolicySource(clock_mode="replay")

    def text_row(sequence: int, text: str) -> dict:
        return {
            "sequence": sequence,
            "host_monotonic_ns": 100 * sequence,
            "kind": "ui_text_candidate",
            "payload": {"object": f"0x{sequence}", "phase": "changed", "text": text},
        }

    source.consume_row(text_row(1, "Pelipper fainted!"))
    source.consume_row(text_row(2, "Pelipper fainted!"))
    result = source.consume_row(text_row(3, "The opposing Volcarona fainted!"))
    packet = source.helper_packet(result)
    assert packet is not None
    assert packet["fainted_species"]["us"] == ["pelipper"]
    assert packet["fainted_species"]["them"] == ["volcarona"]


def test_popup_heartbeat_applies_ability_once():
    source = DirectPolicySource(clock_mode="replay")
    source.consume_row({
        "sequence": 1,
        "host_monotonic_ns": 100,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x1",
            "phase": "changed",
            "text": "mell sent out Tyranitar and Sneasler!",
        },
    })

    def popup_row(sequence: int, text: str) -> dict:
        return {
            "sequence": sequence,
            "host_monotonic_ns": 100 * sequence,
            "kind": "popup_snapshot_candidate",
            "payload": {
                "items": [
                    {
                        "object": "0xpopup",
                        "description": {"text": text},
                        "afterDescription": {"text": ""},
                        "animationPlaying": True,
                    }
                ]
            },
        }

    source.last_eval_ns = 100
    for index in range(2, 8):
        assert source.consume_row(popup_row(index, "Tyranitar’s\nSand Stream")) is None
    packet = source.helper_packet({"sequence": 8, "shadow_tracker_applied": False})
    assert packet is not None
    abilities = [
        (packet.get("text_opponent_slots") or {}).get(label, {}).get("ability")
        for label in ("A", "B")
    ]
    assert abilities.count("sandstream") == 1
    assert len(source._seen_popup_texts) == 1


def test_opponent_popup_carries_native_identity_candidate_without_promoting_form():
    source = DirectPolicySource(clock_mode="replay")
    source.consume_row({
        "sequence": 1,
        "host_monotonic_ns": 100,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x1", "phase": "changed",
            "text": "mell sent out Indeedee and Sneasler!",
        },
    })
    icon = {
        "number": {"typeCode": 7, "value": 876},
        "form": {"typeCode": 7, "value": 1},
        "gender": {"typeCode": 17, "prefixHex": "01000000", "prefixBytes": 4},
        "shiny": {"typeCode": 2, "value": False},
        "evidenceBasis": "subannounceitem_inline_pokemonicon_twice_equal",
        "stateAuthority": False,
    }
    source.consume_row({
        "sequence": 2,
        "host_monotonic_ns": 200,
        "kind": "popup_snapshot_candidate",
        "payload": {"items": [{
            "object": "0xpopup", "collectionIndex": 2,
            "description": {"text": "Indeedee’s\nPsychic Surge"},
            "afterDescription": {"text": ""},
            "animationPlaying": True, "animationState": 2,
            "pokemonIconCandidate": icon,
        }]},
    })
    source.last_snapshot = {
        "ui": {"history": {
            "entries_complete_candidate": True,
            "entries": [{
                "native_order": 0,
                "subject_candidate": {
                    "side": "opponent", "species_no": 876,
                    "form_id": 1, "gender_code": 1, "is_shiny": False,
                },
            }],
        }},
    }
    source.last_eval_ns = 200
    packet = source.helper_packet({"sequence": 2, "shadow_tracker_applied": False})
    indeedee = packet["text_opponent_slots"]["A"]
    assert indeedee["species"] == "indeedee"
    assert indeedee["species_candidates"] == ["indeedee", "indeedeef"]
    assert indeedee["native_identity_candidate"]["species_no_candidate"] == 876
    assert indeedee["native_identity_candidate"]["identity_authority"] is False
    assert indeedee["native_identity_candidate"]["corroborating_evidence"] == [
        "persistent_history_content_public_identity",
        "subannounceitem_inline_pokemonicon_twice_equal",
    ]


def test_helper_packet_keeps_send_out_slots_when_hud_order_is_reversed():
    source = DirectPolicySource(clock_mode="replay")
    result = source.consume_row({
        "sequence": 8,
        "host_monotonic_ns": 800,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0xabc",
            "phase": "changed",
            "text": "Matt sent out Indeedee and Sneasler!",
        },
    })
    source.last_snapshot = {
        "hud": {
            "items": [
                {"side": "enemy", "status": "candidate", "name": "Sneasler", "hp_percent": 81},
                {"side": "enemy", "status": "candidate", "name": "Indeedee", "hp_percent": 100},
            ]
        }
    }
    packet = source.helper_packet(result)
    assert packet is not None
    slots = packet["text_opponent_slots"]
    assert slots["A"]["species"] == "indeedee"
    assert slots["A"]["hp_percent"] == 100
    assert slots["B"]["species"] == "sneasler"
    assert slots["B"]["hp_percent"] == 81


def test_join_hud_matches_gender_forme_by_roster_key():
    slots = {
        "A": {"species": "indeedeef", "label": "Indeedee", "ability": "psychicsurge"},
        "B": {"species": "sneasler", "label": "Sneasler"},
    }
    snapshot = {
        "hud": {
            "items": [
                {"side": "enemy", "status": "candidate", "name": "Sneasler", "hp_percent": 70},
                {"side": "enemy", "status": "candidate", "name": "Indeedee", "hp_percent": 100},
            ]
        }
    }
    joined = _join_text_opponent_slots(slots, snapshot)
    assert joined["A"]["species"] == "indeedeef"
    assert joined["A"]["hp_percent"] == 100
    assert joined["A"]["ability"] == "psychicsurge"
    assert joined["B"]["species"] == "sneasler"
    assert joined["B"]["hp_percent"] == 70


def test_join_hud_matches_hisuian_goodra_by_public_name():
    slots = {"A": {"species": "goodrahisui", "label": "Goodra"}}
    snapshot = {"hud": {"items": [
        {"side": "enemy", "status": "candidate", "name": "Goodra", "hp_percent": 63},
    ]}}
    joined = _join_text_opponent_slots(slots, snapshot)
    assert joined["A"]["species"] == "goodrahisui"
    assert joined["A"]["hp_percent"] == 63


def test_public_battle_info_types_resolve_hisuian_goodra():
    slots = {"A": {
        "species": "goodra", "label": "Goodra",
        "species_candidates": ["goodra", "goodrahisui"],
    }}
    snapshot = {
        "hud": {"items": [
            {"side": "enemy", "status": "candidate", "name": "Goodra", "hp_percent": 63},
        ]},
        "info": [{
            "status": "candidate", "name": "Goodra", "types": ["Steel", "Dragon"],
        }],
    }
    joined = _join_text_opponent_slots(slots, snapshot)
    assert joined["A"]["species"] == "goodrahisui"
    assert joined["A"]["types"] == ["Steel", "Dragon"]
    assert "species_candidates" not in joined["A"]

    snapshot["info"][0]["types"] = ["Dragon"]
    incomplete = _join_text_opponent_slots(slots, snapshot)
    assert incomplete["A"]["species_candidates"] == ["goodra", "goodrahisui"]


def test_public_battle_info_unique_ability_resolves_goodra_form():
    slots = {"A": {
        "species": "goodra", "label": "Goodra",
        "species_candidates": ["goodra", "goodrahisui"],
    }}
    snapshot = {"info": [{
        "status": "candidate", "name": "Goodra", "ability_text": "Shell Armor",
    }]}
    joined = _join_text_opponent_slots(slots, snapshot)
    assert joined["A"]["species"] == "goodrahisui"
    assert "species_candidates" not in joined["A"]


def test_reviewed_psychic_world_effect_supplies_actual_remaining_turns():
    world = {"world_effects": [{
        "effect_md_id_candidate": 30,
        "life_span_turn_candidate": 5,
        "elapsed_turn_candidate": 2,
    }]}
    inferred = {"terrain_seen": True, "terrain": "psychicterrain"}
    field = {"terrain": {"id": "psychicterrain", "turns": 5}}
    result = _prefer_native_terrain_duration(field, world, inferred)
    assert result["terrain"] == {
        "id": "psychicterrain", "turns": 3,
        "notes": ("native_world_effect",),
    }
    stopped = _prefer_native_terrain_duration(field, world, {"terrain_seen": True, "terrain": None})
    assert stopped == field


def test_ability_banner_survives_reversed_hud_order():
    source = DirectPolicySource(clock_mode="replay")
    source.consume_row({
        "sequence": 1,
        "host_monotonic_ns": 100,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x1",
            "phase": "changed",
            "text": "Surmon sent out Indeedee and Sneasler!",
        },
    })
    result = source.consume_row({
        "sequence": 2,
        "host_monotonic_ns": 200,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x2",
            "phase": "changed",
            "text": "Indeedee’s\nPsychic Surge",
        },
    })
    source.last_snapshot = {
        "hud": {
            "items": [
                {"side": "enemy", "status": "candidate", "name": "Sneasler", "hp_percent": 81},
                {"side": "enemy", "status": "candidate", "name": "Indeedee", "hp_percent": 100},
            ]
        }
    }
    packet = source.helper_packet(result)
    assert packet is not None
    assert packet["text_opponent_slots"]["A"]["species"] == "indeedee"
    assert packet["text_opponent_slots"]["A"]["ability"] == "psychicsurge"
    assert packet["text_opponent_slots"]["B"].get("ability") in (None, "")


def test_equal_priority_moves_record_speed_order():
    source = DirectPolicySource(clock_mode="replay")
    source.consume_row({
        "sequence": 1,
        "host_monotonic_ns": 100,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x1",
            "phase": "changed",
            "text": "The opposing Armarouge used Armor Cannon!",
        },
    })
    result = source.consume_row({
        "sequence": 2,
        "host_monotonic_ns": 200,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x2",
            "phase": "changed",
            "text": "Milotic used Muddy Water!",
        },
    })
    packet = source.helper_packet(result)
    assert packet is not None
    assert any(
        row.get("faster") == "armarouge"
        and row.get("slower") == "milotic"
        and row.get("trick_room") is False
        for row in packet["observed_speed_order"]
    )
    row = packet["observed_speed_order"][0]
    assert row["trusted"] is False
    assert row["confounders"] == ["turn_boundary_unverified"]


def test_world_turn_anchors_move_order_as_hard_speed_evidence():
    order = _ObservedSpeedOrder()
    order.observe_move(
        {"type": "move", "user_name": "Armarouge", "move": "Armor Cannon"},
        trick_room=False,
        turn=3,
    )
    order.observe_move(
        {"type": "move", "user_name": "Milotic", "move": "Muddy Water"},
        trick_room=False,
        turn=3,
    )
    assert len(order.facts) == 1
    assert order.facts[0]["trusted"] is True
    assert order.facts[0]["confounders"] == []
    assert order.facts[0]["evidence_id"].startswith("world_turn:3:")


def test_world_turn_change_prevents_cross_turn_speed_fact():
    order = _ObservedSpeedOrder()
    order.observe_move(
        {"type": "move", "user_name": "Armarouge", "move": "Armor Cannon"},
        trick_room=False,
        turn=3,
    )
    order.observe_move(
        {"type": "move", "user_name": "Milotic", "move": "Muddy Water"},
        trick_room=False,
        turn=4,
    )
    assert order.facts == []


def test_faint_between_equal_priority_moves_keeps_speed_order():
    source = DirectPolicySource(clock_mode="replay")
    source.consume_row({
        "sequence": 1,
        "host_monotonic_ns": 100,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x1",
            "phase": "changed",
            "text": "The opposing Armarouge used Armor Cannon!",
        },
    })
    source.consume_row({
        "sequence": 2,
        "host_monotonic_ns": 150,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x2",
            "phase": "changed",
            "text": "The opposing Indeedee fainted!",
        },
    })
    result = source.consume_row({
        "sequence": 3,
        "host_monotonic_ns": 200,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x3",
            "phase": "changed",
            "text": "Milotic used Muddy Water!",
        },
    })
    packet = source.helper_packet(result)
    assert packet is not None
    assert any(
        row.get("faster") == "armarouge" and row.get("slower") == "milotic"
        for row in packet["observed_speed_order"]
    )


def test_tailwind_is_stored_on_speed_order_fact():
    source = DirectPolicySource(clock_mode="replay")
    source.consume_row({
        "sequence": 1,
        "host_monotonic_ns": 100,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x1",
            "phase": "changed",
            "text": "Matt sent out Armarouge and Sneasler!",
        },
    })
    source._latched_field = {"them_side": {"tailwind": 3}}
    source.consume_row({
        "sequence": 2,
        "host_monotonic_ns": 200,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x2",
            "phase": "changed",
            "text": "The opposing Armarouge used Armor Cannon!",
        },
    })
    result = source.consume_row({
        "sequence": 3,
        "host_monotonic_ns": 300,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x3",
            "phase": "changed",
            "text": "Milotic used Muddy Water!",
        },
    })
    packet = source.helper_packet(result)
    assert packet is not None
    matching = [
        row
        for row in packet["observed_speed_order"]
        if row.get("faster") == "armarouge" and row.get("slower") == "milotic"
    ]
    assert matching
    assert matching[0]["faster_tailwind"] is True
    assert matching[0]["slower_tailwind"] is False


def test_opposing_indeedee_does_not_inherit_player_tailwind():
    source = DirectPolicySource(clock_mode="replay")
    source.consume_row({
        "sequence": 1,
        "host_monotonic_ns": 100,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x1",
            "phase": "changed",
            "text": "Matt sent out Indeedee and Sneasler!",
        },
    })
    source._latched_field = {"us_side": {"tailwind": 4}}
    source._latched_world_player_slots = {
        "A": {"species": "Milotic", "hp": 202, "max_hp": 202},
        "B": {"species": "Indeedee", "hp": 160, "max_hp": 160},
    }
    source.consume_row({
        "sequence": 2,
        "host_monotonic_ns": 200,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x2",
            "phase": "changed",
            "text": "The opposing Indeedee used Psychic!",
        },
    })
    result = source.consume_row({
        "sequence": 3,
        "host_monotonic_ns": 300,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x3",
            "phase": "changed",
            "text": "Milotic used Muddy Water!",
        },
    })
    packet = source.helper_packet(result)
    assert packet is not None
    matching = [
        row
        for row in packet["observed_speed_order"]
        if row.get("faster") == "indeedee" and row.get("slower") == "milotic"
    ]
    assert matching
    assert matching[0]["faster_tailwind"] is False
    assert matching[0]["slower_tailwind"] is True


def test_trick_room_move_order_records_the_higher_speed_mon():
    source = DirectPolicySource(clock_mode="replay")
    source._latched_field = {"trick_room": {"id": "trickroom"}}
    source.consume_row({
        "sequence": 1,
        "host_monotonic_ns": 100,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x1",
            "phase": "changed",
            "text": "Milotic used Muddy Water!",
        },
    })
    result = source.consume_row({
        "sequence": 2,
        "host_monotonic_ns": 200,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x2",
            "phase": "changed",
            "text": "The opposing Armarouge used Armor Cannon!",
        },
    })
    packet = source.helper_packet(result)
    assert packet is not None
    assert any(
        row.get("faster") == "armarouge"
        and row.get("slower") == "milotic"
        and row.get("trick_room") is True
        for row in packet["observed_speed_order"]
    )


def test_priority_move_does_not_record_speed_order():
    source = DirectPolicySource(clock_mode="replay")
    source.consume_row({
        "sequence": 1,
        "host_monotonic_ns": 100,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x1",
            "phase": "changed",
            "text": "The opposing Indeedee used Helping Hand!",
        },
    })
    result = source.consume_row({
        "sequence": 2,
        "host_monotonic_ns": 200,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x2",
            "phase": "changed",
            "text": "Milotic used Coil!",
        },
    })
    packet = source.helper_packet(result)
    assert packet is not None
    assert packet["observed_speed_order"] == []


def test_dynamic_priority_move_does_not_become_speed_evidence():
    source = DirectPolicySource(clock_mode="replay")
    source.consume_row({
        "sequence": 1,
        "host_monotonic_ns": 100,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x1",
            "phase": "changed",
            "text": "The opposing Rillaboom used Grassy Glide!",
        },
    })
    result = source.consume_row({
        "sequence": 2,
        "host_monotonic_ns": 200,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x2",
            "phase": "changed",
            "text": "Milotic used Muddy Water!",
        },
    })
    packet = source.helper_packet(result)
    assert packet is not None
    assert packet["observed_speed_order"] == []


def test_ocr_direct_conflict_skips_follow_tensors(tmp_path):
    events = tmp_path / "events.jsonl"
    events.write_text(json.dumps(_ui_journal_row()) + "\n", encoding="utf-8")
    loop = _loop(DIRECT_PRIMARY_NO_INPUT)
    loop.tracker._ensure_mon("p1a").species = "milotic"
    loop.attach_direct_journal(events, follow=True, clock_mode="replay")
    loop.drain_direct_journal()
    log_path = tmp_path / "shadowloop_direct_follow.jsonl"
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
    assert rows
    assert all(row.get("policy") is None for row in rows)
    assert any(
        row.get("skipped") == "direct_fail_closed" and OCR_DIRECT_CONFLICT in row.get("fail_closed", [])
        for row in rows
    )
