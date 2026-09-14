"""Typed direct-reader -> tracker shadow contract tests."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

from src.cv_bridge.direct_tracker_ingest import (
    A2_FIELD_POLICY_VERSION,
    A3_FIELD_POLICY_VERSION,
    DirectBattleIdentityResolver,
    DirectTrackerShadowAdapter,
    EvidenceStatus,
)
from src.cv_bridge.state_tracker import LiveBattleTracker
from scripts.compare_direct_tracker_shadow import build_report as build_tracker_report
from scripts.replay_direct_observations import _REPLAY_LIFECYCLE_KINDS, replay


REPLAY = Path("logs/direct_reader/20260912_020931_e7ffb2dc/observations_v5.jsonl")
TRACKER_REVIEW = Path(
    "tests/fixtures/direct_reader/tracker_shadow_review_v1.json"
)


def _packet(
    *,
    sequence: int | None,
    source_time_ns: int,
    scene_generation: int = 0,
    root: str = "0x100",
    active: tuple[int, int] = (0, 1),
    objects: tuple[str, ...] | None = None,
    hp: tuple[int, ...] | None = None,
    mega: tuple[bool, ...] | None = None,
    types: tuple[list[str], ...] | None = None,
    names: tuple[str, ...] | None = None,
    phase: str = "target",
    metadata_fingerprint: str | None = None,
) -> dict:
    names = list(names or (
        "Vanilluxe", "Farigiraf", "Camerupt", "Staraptor", "Kingambit", "Blastoise"
    ))
    max_hp = [178, 195, 177, 192, 207, 186]
    objects = objects or tuple(f"0x{100 + index:x}" for index in range(6))
    hp = hp or tuple(max_hp)
    mega = mega or (False,) * 6
    types = types or (
        ["ice"], ["normal", "psychic"], ["fire", "ground"],
        ["normal", "flying"], ["dark", "steel"], ["water"],
    )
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
                "types": types[index],
                "status": "none",
                "status_code_candidate": 0,
                "status_mapping_basis": "screen_reviewed_native_no_status",
                "status_enum_complete": False,
                "mega_mode": mega[index],
                "fainting": hp[index] == 0,
                "stat_stages": {
                    "attack": 0,
                    "defense": 0,
                    "special_attack": 0,
                    "special_defense": 0,
                    "speed": 0,
                    "accuracy": 0,
                    "evasion": 0,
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
        for slot, index in zip(("a", "b"), active)
    }
    for slot, index in zip(("a", "b"), active):
        native[index]["identity"]["battle_slot"] = slot
    packet = {
        "sequence": sequence,
        "host_monotonic_ns": source_time_ns,
        "source_times_ns": {"ui": source_time_ns},
        "scene_generation": scene_generation,
        "integrity_failed": False,
        "ui": {
            "snapshot_root": root,
            "truncated": False,
            "native_pokemon": native,
            "target_selection": {
                "active_player_slots": active_rows,
            } if phase == "target" else None,
            "moves": [],
            "command_phase_candidate": phase,
        },
    }
    if metadata_fingerprint is not None:
        packet["metadata_fingerprint"] = metadata_fingerprint
    return packet


def _replay_rows() -> list[dict]:
    return [json.loads(line) for line in REPLAY.open(encoding="utf-8") if line.strip()]


def _write_replay_session(root: Path, name: str, events: list[dict]) -> Path:
    session = root / name
    session.mkdir()
    (session / "events.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events),
        encoding="utf-8",
    )
    return session


def _journal_event(sequence: int, timestamp_ns: int, kind: str, payload=None) -> dict:
    return {
        "sequence": sequence,
        "host_monotonic_ns": timestamp_ns,
        "kind": kind,
        "payload": payload,
    }


def test_typed_contract_resolves_reviewed_replay_and_switch_transition():
    resolver = DirectBattleIdentityResolver(session_id="offline-review")
    contracts = [resolver.resolve(row, now_ns=row["host_monotonic_ns"]) for row in _replay_rows()]
    usable = [contract for contract in contracts if contract.tracker_update_candidate is not None]

    assert usable
    assert all(not contract.tracker_apply_authorized for contract in contracts)
    assert all(not contract.state_authority and not contract.command_ready for contract in contracts)
    assert all(contract.battle_identity is not None for contract in usable)
    assert all(contract.source_time_ns is not None for contract in usable)
    assert all(contract.expires_at_ns > contract.source_time_ns for contract in usable)

    first = next(contract for contract in contracts
                 if contract.raw.packet.get("frame") == "frames\\000028.png")
    switched = next(contract for contract in contracts
                    if contract.raw.packet.get("frame") == "frames\\000153.png")
    assert {slot: owner.team_index for slot, owner in first.active_slots.items()} == {"a": 0, "b": 1}
    assert {slot: owner.team_index for slot, owner in switched.active_slots.items()} == {"a": 2, "b": 1}
    assert "active_occupant_changed:a" in switched.transitions

    move = next(contract for contract in contracts
                if contract.raw.packet.get("frame") == "frames\\000031.png")
    assert {slot: owner.team_index for slot, owner in move.active_slots.items()} == {"a": 0, "b": 1}
    assert "battle_slot_mapping_carried_same_scene_and_roster" in move.transitions
    assert move.field("roster[0].hp").status is EvidenceStatus.AVAILABLE
    assert move.field("roster[0].hp").owner.battle_slot == "a"


def test_shadow_adapter_updates_only_a_private_tracker_clone():
    production = LiveBattleTracker(battle_format="doubles", player_side="p1")
    before_active = deepcopy(production.state.active)
    before_ui = production.last_ui_state
    adapter = DirectTrackerShadowAdapter(production, clock_mode="replay")

    contract = adapter.consume(_packet(sequence=1, source_time_ns=100))

    assert contract.shadow_tracker_applied
    assert not contract.tracker_apply_authorized
    assert production.last_ui_state == before_ui
    assert production.state.active == before_active
    assert adapter.shadow_tracker.last_ui_state == "TARGET_SELECTION"
    assert adapter.shadow_tracker.state.active.get("p1a") == "vanilluxe"
    assert adapter.shadow_tracker.state.active.get("p1b") == "farigiraf"


def test_a2_shadow_policy_applies_only_reviewed_identity_and_hp_fields():
    adapter = DirectTrackerShadowAdapter(clock_mode="replay")
    packet = _packet(sequence=1, source_time_ns=100)
    for row in packet["ui"]["native_pokemon"]:
        row["current"]["status"] = "psn"

    contract = adapter.consume(packet, now_ns=100)

    assert contract.shadow_tracker_applied
    assert contract.shadow_field_policy_version == A2_FIELD_POLICY_VERSION
    assert set(contract.shadow_applied_fields) == {
        "roster[0].species_id",
        "roster[0].hp",
        "roster[0].max_hp",
        "roster[1].species_id",
        "roster[1].hp",
        "roster[1].max_hp",
    }
    assert contract.shadow_withheld_fields == ()
    assert adapter.shadow_tracker.state.mons["p1a"].status == ""
    assert adapter.shadow_tracker.state.mons["p1b"].status == ""


def test_a2_shadow_policy_withholds_complete_update_when_one_field_is_stale():
    resolver = DirectBattleIdentityResolver(
        session_id="field-freshness-test",
        clock_mode="replay",
    )
    contract = resolver.resolve(
        _packet(sequence=1, source_time_ns=100),
        now_ns=100,
    )
    fields = tuple(
        replace(field, expires_at_ns=99)
        if field.path == "roster[0].hp"
        else field
        for field in contract.fields
    )
    contract = replace(contract, fields=fields)

    candidate, applied, withheld = (
        DirectTrackerShadowAdapter._approved_tracker_candidate(
            contract,
            now_ns=100,
        )
    )

    assert candidate is None
    assert applied == ()
    assert [(issue.code, issue.path) for issue in withheld] == [
        ("approved_field_not_fresh", "roster[0].hp"),
    ]


def test_a3_reviewed_status_stages_and_mega_reach_private_policy_tensor():
    adapter = DirectTrackerShadowAdapter(
        clock_mode="replay",
        apply_a3_reviewed_fields=True,
    )
    packet = _packet(sequence=1, source_time_ns=100)
    current = packet["ui"]["native_pokemon"][0]["current"]
    current.update(
        status="psn",
        status_code_candidate=4,
        status_mapping_basis="screen_reviewed_native_v4_regular_poison",
        mega_mode=True,
        types=["bug", "steel"],
        stat_stages={
            "attack": 2,
            "defense": 0,
            "special_attack": 0,
            "special_defense": -1,
            "speed": 0,
            "accuracy": 0,
            "evasion": 0,
        },
    )

    contract = adapter.consume(packet, now_ns=100)
    mon = adapter.shadow_tracker.state.mons["p1a"]
    tensor = adapter.shadow_tracker.encode_snapshot()

    assert contract.shadow_field_policy_version == A3_FIELD_POLICY_VERSION
    assert contract.shadow_tracker_applied
    assert contract.shadow_withheld_fields == ()
    assert mon.status == "psn"
    assert mon.boosts == {
        "atk": 2,
        "def": 0,
        "spa": 0,
        "spd": -1,
        "spe": 0,
        "accuracy": 0,
        "evasion": 0,
    }
    assert mon.mega is True
    assert tensor[1, 5] == 5
    assert list(tensor[1, 6:13]) == [8, 6, 6, 5, 6, 6, 6]
    assert tensor[1, 21] & 1
    assert "roster[0].types" not in contract.shadow_applied_fields


def test_a3_unknown_status_is_withheld_without_blocking_reviewed_fields():
    adapter = DirectTrackerShadowAdapter(
        clock_mode="replay",
        apply_a3_reviewed_fields=True,
    )
    packet = _packet(sequence=1, source_time_ns=100)
    current = packet["ui"]["native_pokemon"][0]["current"]
    current.update(
        status="psn",
        status_code_candidate=99,
        status_mapping_basis="screen_reviewed_native_v4_regular_poison",
    )

    contract = adapter.consume(packet, now_ns=100)

    assert contract.shadow_tracker_applied
    assert adapter.shadow_tracker.state.mons["p1a"].status == ""
    assert (
        "approved_field_unavailable",
        "roster[0].status",
    ) in {
        (issue.code, issue.path)
        for issue in contract.shadow_withheld_fields
    }
    assert "roster[0].status" not in contract.shadow_applied_fields
    assert "roster[0].stat_stages" in contract.shadow_applied_fields
    assert "roster[0].mega_mode" in contract.shadow_applied_fields


def test_a3_unreviewed_stage_values_are_withheld_without_state_contamination():
    adapter = DirectTrackerShadowAdapter(
        clock_mode="replay",
        apply_a3_reviewed_fields=True,
    )
    packet = _packet(sequence=1, source_time_ns=100)
    packet["ui"]["native_pokemon"][0]["current"]["stat_stages"]["attack"] = 7

    contract = adapter.consume(packet, now_ns=100)

    assert contract.shadow_tracker_applied
    assert adapter.shadow_tracker.state.mons["p1a"].boosts == {}
    assert (
        "approved_field_unavailable",
        "roster[0].stat_stages",
    ) in {
        (issue.code, issue.path)
        for issue in contract.shadow_withheld_fields
    }


def test_a3_history_popup_and_subtitle_candidates_never_mutate_private_state():
    adapter = DirectTrackerShadowAdapter(
        clock_mode="replay",
        apply_a3_reviewed_fields=True,
    )
    adapter.consume(_packet(sequence=1, source_time_ns=100), now_ns=100)
    packet = _packet(sequence=2, source_time_ns=200, phase="top")
    packet.update(
        event={
            "type": "weather",
            "weather": "rain",
            "visibility": "unverified",
        },
        popup_events=[{
            "type": "ability_item_popup",
            "holder_text": "Vanilluxe",
            "revealed_name": "Snow Warning",
            "activation_verified": False,
            "battle_slot": None,
        }],
    )
    packet["ui"]["history"] = {
        "entries_complete_candidate": True,
        "event_authority": False,
        "entries": [{"event_type_code_candidate": 1}],
    }

    contract = adapter.consume(packet, now_ns=200)
    mon = adapter.shadow_tracker.state.mons["p1a"]

    assert contract.shadow_tracker_applied
    assert adapter.shadow_tracker.state.field.weather == ""
    assert mon.ability == ""
    assert mon.item == ""
    assert mon.ability_revealed is False
    assert mon.item_revealed is False


def test_scene_reset_accepts_address_reuse_only_after_new_scene_identity():
    resolver = DirectBattleIdentityResolver(session_id="scene-test")
    first = resolver.resolve(_packet(sequence=1, source_time_ns=100), now_ns=100)
    assert first.battle_identity is not None

    changed_scene = resolver.resolve(
        _packet(
            sequence=2,
            source_time_ns=200,
            scene_generation=1,
            root="0x200",
            objects=tuple(f"0x{1000 + index:x}" for index in range(6)),
        ),
        now_ns=200,
    )
    assert changed_scene.battle_identity is not None
    assert changed_scene.battle_identity.identity_key != first.battle_identity.identity_key
    assert "battle_identity_established" in changed_scene.transitions
    assert not changed_scene.contradictory


def test_shadow_tracker_resets_all_private_battle_state_at_identity_boundary():
    resolver = DirectBattleIdentityResolver(
        session_id="shadow-boundary-test", clock_mode="replay"
    )
    adapter = DirectTrackerShadowAdapter(resolver=resolver)
    adapter.shadow_tracker.state.field.weather = "sunny"
    adapter.shadow_tracker.state.active["p2a"] = "staleopponent"
    first = adapter.consume(_packet(sequence=1, source_time_ns=100), now_ns=100)
    assert first.shadow_tracker_applied
    assert adapter.shadow_tracker.state.field.weather != "sunny"
    assert "p2a" not in adapter.shadow_tracker.state.active

    adapter.shadow_tracker.state.field.weather = "rain"
    adapter.shadow_tracker.state.active["p2a"] = "gengar"
    adapter.shadow_tracker.enemy_species.append("gengar")
    adapter.shadow_tracker._history.append(object())

    changed_scene = adapter.consume(
        _packet(
            sequence=2,
            source_time_ns=200,
            scene_generation=1,
            root="0x200",
            objects=tuple(f"0x{1000 + index:x}" for index in range(6)),
        ),
        now_ns=200,
    )

    assert changed_scene.battle_identity.identity_key != first.battle_identity.identity_key
    assert changed_scene.shadow_tracker_applied
    assert adapter.shadow_tracker.state.field.weather != "rain"
    assert "p2a" not in adapter.shadow_tracker.state.active
    assert "gengar" not in adapter.shadow_tracker.enemy_species
    assert adapter.shadow_tracker._history == []


def test_incomplete_active_candidate_cannot_leak_slot_mapping_to_followup():
    resolver = DirectBattleIdentityResolver(session_id="active-closure-test")
    first = resolver.resolve(_packet(sequence=1, source_time_ns=100), now_ns=100)
    assert first.tracker_update_candidate is not None

    fainting = resolver.resolve(
        _packet(
            sequence=2,
            source_time_ns=200,
            active=(2, 1),
            hp=(178, 195, 0, 192, 207, 186),
        ),
        now_ns=200,
    )
    assert fainting.tracker_update_candidate is None
    assert "active_slot_fainted_or_fainting:a" in fainting.blockers
    assert {slot: owner.team_index for slot, owner in resolver._active_by_slot.items()} == {
        "a": 0, "b": 1
    }

    followup = _packet(sequence=3, source_time_ns=300, phase="top")
    for row in followup["ui"]["native_pokemon"]:
        row["identity"]["battle_slot"] = None
    carried = resolver.resolve(followup, now_ns=300)
    assert carried.tracker_update_candidate is not None
    assert {slot: owner.team_index for slot, owner in carried.active_slots.items()} == {
        "a": 0, "b": 1
    }


def test_roster_corroboration_requires_strictly_newer_sequence_and_source_time():
    resolver = DirectBattleIdentityResolver(session_id="strict-corroboration-test")
    first = resolver.resolve(_packet(sequence=1, source_time_ns=100), now_ns=100)
    changed_names = (
        "Pikachu", "Farigiraf", "Camerupt", "Staraptor", "Kingambit", "Blastoise"
    )

    pending = resolver.resolve(
        _packet(sequence=4, source_time_ns=400, names=changed_names), now_ns=400
    )
    assert pending.tracker_update_candidate is None
    assert pending.battle_identity.identity_key == first.battle_identity.identity_key

    out_of_order_sequence = resolver.resolve(
        _packet(sequence=3, source_time_ns=500, names=changed_names), now_ns=500
    )
    assert out_of_order_sequence.tracker_update_candidate is None
    assert out_of_order_sequence.battle_identity.identity_key == first.battle_identity.identity_key

    out_of_order_source = resolver.resolve(
        _packet(sequence=5, source_time_ns=300, names=changed_names), now_ns=300
    )
    assert out_of_order_source.tracker_update_candidate is None
    assert out_of_order_source.battle_identity.identity_key == first.battle_identity.identity_key

    recovered = resolver.resolve(_packet(sequence=6, source_time_ns=600), now_ns=600)
    assert recovered.tracker_update_candidate is not None
    assert recovered.battle_identity.identity_key == first.battle_identity.identity_key


def test_simultaneous_scene_and_root_change_is_one_generation_boundary():
    resolver = DirectBattleIdentityResolver(session_id="boundary-coalesce-test")
    first = resolver.resolve(_packet(sequence=1, source_time_ns=100), now_ns=100)
    new_objects = tuple(f"0x{1000 + index:x}" for index in range(6))

    changed_scene = resolver.resolve(
        _packet(
            sequence=2,
            source_time_ns=200,
            scene_generation=1,
            root="0x200",
            objects=new_objects,
        ),
        now_ns=200,
    )
    assert changed_scene.tracker_update_candidate is not None
    assert changed_scene.battle_identity.battle_generation == first.battle_identity.battle_generation + 1

    changed_root = resolver.resolve(
        _packet(
            sequence=3,
            source_time_ns=300,
            scene_generation=1,
            root="0x300",
            objects=new_objects,
        ),
        now_ns=300,
    )
    assert changed_root.tracker_update_candidate is not None
    assert changed_root.battle_identity.battle_generation == changed_scene.battle_identity.battle_generation + 1


def test_rejected_contradictory_packet_cannot_contaminate_active_mapping():
    resolver = DirectBattleIdentityResolver(session_id="transaction-test")
    first = resolver.resolve(_packet(sequence=1, source_time_ns=100), now_ns=100)
    assert first.tracker_update_candidate is not None

    contradictory = _packet(sequence=2, source_time_ns=200)
    target_a = contradictory["ui"]["target_selection"]["active_player_slots"]["a"]
    target_a.update(
        team_index=2,
        name="Camerupt",
        pokemon_object=contradictory["ui"]["native_pokemon"][2]["object"],
    )
    rejected = resolver.resolve(contradictory, now_ns=200)

    assert rejected.tracker_update_candidate is None
    assert "contradictory_battle_slot_evidence" in rejected.blockers
    assert "transaction_rolled_back" in rejected.blockers
    assert {slot: owner.team_index for slot, owner in resolver._active_by_slot.items()} == {
        "a": 0, "b": 1
    }

    recovered = resolver.resolve(_packet(sequence=3, source_time_ns=300), now_ns=300)
    assert recovered.tracker_update_candidate is not None
    assert {slot: owner.team_index for slot, owner in recovered.active_slots.items()} == {
        "a": 0, "b": 1
    }
    assert recovered.battle_identity.identity_key == first.battle_identity.identity_key


def test_single_same_scene_roster_corruption_is_quarantined_until_recovered():
    resolver = DirectBattleIdentityResolver(session_id="roster-quarantine-test")
    first = resolver.resolve(_packet(sequence=1, source_time_ns=100), now_ns=100)
    assert first.tracker_update_candidate is not None

    corrupted_names = (
        "Pikachu", "Farigiraf", "Camerupt", "Staraptor", "Kingambit", "Blastoise"
    )
    corrupted = resolver.resolve(
        _packet(sequence=2, source_time_ns=200, names=corrupted_names), now_ns=200
    )

    assert corrupted.tracker_update_candidate is None
    assert "uncorroborated_roster_fingerprint" in corrupted.blockers
    assert "transaction_rolled_back" in corrupted.blockers
    assert corrupted.battle_identity.identity_key == first.battle_identity.identity_key
    assert resolver.battle_identity.identity_key == first.battle_identity.identity_key

    recovered = resolver.resolve(_packet(sequence=3, source_time_ns=300), now_ns=300)
    assert recovered.tracker_update_candidate is not None
    assert recovered.battle_identity.identity_key == first.battle_identity.identity_key
    assert resolver._pending_roster_fingerprint is None
    assert resolver._pending_roster_sequence is None
    assert resolver._pending_roster_source_time_ns is None


def test_sequence_rollback_cannot_lower_roster_quarantine_high_water_mark():
    resolver = DirectBattleIdentityResolver(session_id="sequence-high-water-test")
    first = resolver.resolve(_packet(sequence=1, source_time_ns=100), now_ns=100)
    changed_names = (
        "Pikachu", "Farigiraf", "Camerupt", "Staraptor", "Kingambit", "Blastoise"
    )

    resolver.resolve(
        _packet(sequence=10, source_time_ns=1000, names=changed_names), now_ns=1000
    )
    sequence_rollback = resolver.resolve(
        _packet(sequence=9, source_time_ns=1100, names=changed_names), now_ns=1100
    )
    assert sequence_rollback.tracker_update_candidate is None
    assert "roster_fingerprint_out_of_order" in sequence_rollback.blockers
    assert resolver._pending_roster_sequence == 10
    assert resolver._pending_roster_source_time_ns == 1000

    equal_original_sequence = resolver.resolve(
        _packet(sequence=10, source_time_ns=1101, names=changed_names), now_ns=1101
    )
    assert equal_original_sequence.tracker_update_candidate is None
    assert equal_original_sequence.battle_identity.identity_key == first.battle_identity.identity_key

    committed = resolver.resolve(
        _packet(sequence=11, source_time_ns=1102, names=changed_names), now_ns=1102
    )
    assert committed.tracker_update_candidate is not None
    assert committed.battle_identity.identity_key != first.battle_identity.identity_key


def test_timestamp_rollback_cannot_lower_roster_quarantine_high_water_mark():
    resolver = DirectBattleIdentityResolver(session_id="timestamp-high-water-test")
    first = resolver.resolve(_packet(sequence=1, source_time_ns=100), now_ns=100)
    changed_names = (
        "Pikachu", "Farigiraf", "Camerupt", "Staraptor", "Kingambit", "Blastoise"
    )

    resolver.resolve(
        _packet(sequence=10, source_time_ns=1000, names=changed_names), now_ns=1000
    )
    timestamp_rollback = resolver.resolve(
        _packet(sequence=11, source_time_ns=900, names=changed_names), now_ns=900
    )
    assert timestamp_rollback.tracker_update_candidate is None
    assert "roster_fingerprint_out_of_order" in timestamp_rollback.blockers
    assert resolver._pending_roster_sequence == 10
    assert resolver._pending_roster_source_time_ns == 1000

    below_original_timestamp = resolver.resolve(
        _packet(sequence=12, source_time_ns=950, names=changed_names), now_ns=950
    )
    assert below_original_timestamp.tracker_update_candidate is None
    assert below_original_timestamp.battle_identity.identity_key == first.battle_identity.identity_key

    committed = resolver.resolve(
        _packet(sequence=13, source_time_ns=1001, names=changed_names), now_ns=1001
    )
    assert committed.tracker_update_candidate is not None
    assert committed.battle_identity.identity_key != first.battle_identity.identity_key


def test_mixed_order_roster_packets_cannot_commit_against_original_candidate():
    resolver = DirectBattleIdentityResolver(session_id="mixed-high-water-test")
    first = resolver.resolve(_packet(sequence=1, source_time_ns=100), now_ns=100)
    changed_names = (
        "Pikachu", "Farigiraf", "Camerupt", "Staraptor", "Kingambit", "Blastoise"
    )

    resolver.resolve(
        _packet(sequence=10, source_time_ns=1000, names=changed_names), now_ns=1000
    )
    sequence_new_time_old = resolver.resolve(
        _packet(sequence=11, source_time_ns=900, names=changed_names), now_ns=1100
    )
    assert sequence_new_time_old.tracker_update_candidate is None
    assert "roster_fingerprint_out_of_order" in sequence_new_time_old.blockers
    assert resolver._pending_roster_sequence == 10
    assert resolver._pending_roster_source_time_ns == 1000

    sequence_old_time_new = resolver.resolve(
        _packet(sequence=9, source_time_ns=1100, names=changed_names), now_ns=1100
    )
    assert sequence_old_time_new.tracker_update_candidate is None
    assert "roster_fingerprint_out_of_order" in sequence_old_time_new.blockers
    assert resolver._pending_roster_sequence == 10
    assert resolver._pending_roster_source_time_ns == 1000

    equal_original_sequence = resolver.resolve(
        _packet(sequence=10, source_time_ns=1101, names=changed_names), now_ns=1101
    )
    assert equal_original_sequence.tracker_update_candidate is None
    assert equal_original_sequence.battle_identity.identity_key == first.battle_identity.identity_key

    committed = resolver.resolve(
        _packet(sequence=11, source_time_ns=1102, names=changed_names), now_ns=1102
    )
    assert committed.tracker_update_candidate is not None
    assert committed.battle_identity.identity_key != first.battle_identity.identity_key


def test_stale_established_roster_cannot_clear_pending_quarantine():
    resolver = DirectBattleIdentityResolver(session_id="stale-recovery-test")
    first = resolver.resolve(_packet(sequence=1, source_time_ns=100), now_ns=100)
    changed_names = (
        "Pikachu", "Farigiraf", "Camerupt", "Staraptor", "Kingambit", "Blastoise"
    )
    resolver.resolve(
        _packet(sequence=2, source_time_ns=200, names=changed_names), now_ns=200
    )

    stale_recovery = resolver.resolve(
        _packet(sequence=3, source_time_ns=150), now_ns=150
    )
    assert stale_recovery.tracker_update_candidate is None
    assert "roster_fingerprint_out_of_order" in stale_recovery.blockers
    assert resolver.battle_identity.identity_key == first.battle_identity.identity_key
    assert resolver._pending_roster_sequence == 2
    assert resolver._pending_roster_source_time_ns == 200

    contradictory = _packet(
        sequence=4, source_time_ns=201, names=changed_names
    )
    contradictory["ui"]["target_selection"]["active_player_slots"]["a"].update(
        team_index=2,
        name="Camerupt",
        pokemon_object=contradictory["ui"]["native_pokemon"][2]["object"],
    )
    rejected = resolver.resolve(contradictory, now_ns=201)
    assert rejected.tracker_update_candidate is None
    assert "contradictory_battle_slot_evidence" in rejected.blockers
    assert resolver.battle_identity.identity_key == first.battle_identity.identity_key
    assert resolver._pending_roster_sequence == 2
    assert resolver._pending_roster_source_time_ns == 200


def test_valid_recovery_without_tracker_candidate_commits_quarantine_clear():
    resolver = DirectBattleIdentityResolver(session_id="candidate-gap-recovery-test")
    first = resolver.resolve(_packet(sequence=1, source_time_ns=100), now_ns=100)
    changed_names = (
        "Pikachu", "Farigiraf", "Camerupt", "Staraptor", "Kingambit", "Blastoise"
    )
    resolver.resolve(
        _packet(sequence=2, source_time_ns=200, names=changed_names), now_ns=200
    )

    recovery = resolver.resolve(
        _packet(sequence=3, source_time_ns=300, phase="unknown"), now_ns=300
    )
    assert recovery.tracker_update_candidate is None
    assert recovery.resolver_state_valid
    assert recovery.resolver_state_committed
    assert resolver.battle_identity.identity_key == first.battle_identity.identity_key
    assert resolver._pending_roster_fingerprint is None
    assert resolver._last_sequence == 3
    assert resolver._last_source_time_ns == 300

    contradictory = _packet(
        sequence=4, source_time_ns=400, names=changed_names
    )
    contradictory["ui"]["target_selection"]["active_player_slots"]["a"].update(
        team_index=2,
        name="Camerupt",
        pokemon_object=contradictory["ui"]["native_pokemon"][2]["object"],
    )
    rejected = resolver.resolve(contradictory, now_ns=400)
    assert rejected.tracker_update_candidate is None
    assert "contradictory_battle_slot_evidence" in rejected.blockers
    assert resolver.battle_identity.identity_key == first.battle_identity.identity_key


def test_decreasing_scene_generation_cannot_commit_or_poison_current_identity():
    resolver = DirectBattleIdentityResolver(session_id="scene-order-test")
    first = resolver.resolve(_packet(sequence=1, source_time_ns=100), now_ns=100)
    new_objects = tuple(f"0x{1000 + index:x}" for index in range(6))
    committed_scene = resolver.resolve(
        _packet(
            sequence=2,
            source_time_ns=200,
            scene_generation=1,
            root="0x200",
            objects=new_objects,
        ),
        now_ns=200,
    )
    assert committed_scene.tracker_update_candidate is not None
    assert committed_scene.battle_identity.battle_generation == first.battle_identity.battle_generation + 1

    decreasing = resolver.resolve(
        _packet(sequence=3, source_time_ns=300, scene_generation=0, root="0x100"),
        now_ns=300,
    )
    assert decreasing.tracker_update_candidate is None
    assert "scene_generation_regression" in decreasing.blockers
    assert resolver.battle_identity.identity_key == committed_scene.battle_identity.identity_key
    assert resolver._scene_generation == 1

    contradictory = _packet(
        sequence=4,
        source_time_ns=400,
        scene_generation=0,
        root="0x100",
        names=("Pikachu", "Farigiraf", "Camerupt", "Staraptor", "Kingambit", "Blastoise"),
    )
    rejected = resolver.resolve(contradictory, now_ns=400)
    assert rejected.tracker_update_candidate is None
    assert "scene_generation_regression" in rejected.blockers
    assert resolver.battle_identity.identity_key == committed_scene.battle_identity.identity_key


def test_same_scene_roster_change_needs_two_matching_packets_before_replacement():
    resolver = DirectBattleIdentityResolver(session_id="roster-corroboration-test")
    first = resolver.resolve(_packet(sequence=1, source_time_ns=100), now_ns=100)
    changed_names = (
        "Pikachu", "Farigiraf", "Camerupt", "Staraptor", "Kingambit", "Blastoise"
    )

    first_observation = resolver.resolve(
        _packet(sequence=2, source_time_ns=200, names=changed_names), now_ns=200
    )
    assert first_observation.battle_identity.identity_key == first.battle_identity.identity_key
    assert first_observation.tracker_update_candidate is None

    duplicate_observation = resolver.resolve(
        _packet(sequence=2, source_time_ns=200, names=changed_names), now_ns=200
    )
    assert duplicate_observation.tracker_update_candidate is None
    assert duplicate_observation.battle_identity.identity_key == first.battle_identity.identity_key

    corroborated = resolver.resolve(
        _packet(sequence=3, source_time_ns=300, names=changed_names), now_ns=300
    )
    assert corroborated.tracker_update_candidate is not None
    assert corroborated.battle_identity.identity_key != first.battle_identity.identity_key
    assert "battle_identity_replaced_by_canonical_roster" in corroborated.transitions


def test_live_ingest_uses_current_clock_and_replay_mode_is_explicit():
    live = DirectBattleIdentityResolver(session_id="live-clock-test")
    delayed = live.resolve(_packet(sequence=1, source_time_ns=100))
    assert delayed.clock_mode == "live"
    assert delayed.tracker_update_candidate is None
    assert "ui_stale" in delayed.blockers

    replay_resolver = DirectBattleIdentityResolver(
        session_id="replay-clock-test", clock_mode="replay"
    )
    replayed = replay_resolver.resolve(_packet(sequence=1, source_time_ns=100))
    assert replayed.clock_mode == "replay"
    assert replayed.tracker_update_candidate is not None


def test_native_address_reuse_for_another_roster_index_fails_closed():
    resolver = DirectBattleIdentityResolver(session_id="reuse-test")
    resolver.resolve(_packet(sequence=1, source_time_ns=100), now_ns=100)
    reused_objects = ("0x65", "0x65", "0x66", "0x67", "0x68", "0x69")
    reused = resolver.resolve(
        _packet(sequence=2, source_time_ns=200, objects=reused_objects), now_ns=200
    )

    assert reused.tracker_update_candidate is None
    assert "native_object_reuse_or_conflict" in reused.blockers
    assert any(issue.code == "native_object_reused_for_different_team_index"
               for issue in reused.contradictory)


def test_faint_replacement_and_mega_form_change_keep_canonical_roster_identity():
    resolver = DirectBattleIdentityResolver(session_id="transition-test")
    first = resolver.resolve(_packet(sequence=1, source_time_ns=100), now_ns=100)
    replaced = resolver.resolve(
        _packet(
            sequence=2,
            source_time_ns=200,
            active=(2, 1),
            hp=(0, 195, 177, 192, 207, 186),
        ),
        now_ns=200,
    )
    assert first.battle_identity.identity_key == replaced.battle_identity.identity_key
    assert {slot: owner.team_index for slot, owner in replaced.active_slots.items()} == {"a": 2, "b": 1}
    assert "faint_observed_before_replacement:a" in replaced.transitions

    mega = resolver.resolve(
        _packet(
            sequence=3,
            source_time_ns=300,
            active=(2, 1),
            hp=(0, 195, 177, 192, 207, 186),
            mega=(False, False, True, False, False, False),
            types=(
                ["ice"], ["normal", "psychic"], ["fire", "steel"],
                ["normal", "flying"], ["dark", "steel"], ["water"],
            ),
        ),
        now_ns=300,
    )
    assert mega.battle_identity.identity_key == first.battle_identity.identity_key
    assert "form_or_type_change_preserved_slot:a" in mega.transitions
    assert mega.active_slots["a"].team_index == 2


def test_stale_and_metadata_mismatch_never_emit_a_tracker_candidate():
    stale_resolver = DirectBattleIdentityResolver(session_id="stale-test")
    row = _packet(sequence=1, source_time_ns=100)
    stale = stale_resolver.resolve(row, now_ns=100 + 2_500_000_001)
    assert stale.tracker_update_candidate is None
    assert "ui_stale" in stale.blockers

    metadata_resolver = DirectBattleIdentityResolver(
        session_id="metadata-test", expected_metadata_fingerprint="expected"
    )
    mismatch = metadata_resolver.resolve(
        _packet(sequence=1, source_time_ns=100, metadata_fingerprint="other"), now_ns=100
    )
    assert mismatch.tracker_update_candidate is None
    assert mismatch.unavailable[0].status is EvidenceStatus.CONTRADICTORY
    assert "metadata_fingerprint_mismatch" in mismatch.blockers


def test_metadata_mismatch_poisons_until_reset_before_same_sequence_retry():
    resolver = DirectBattleIdentityResolver(
        session_id="metadata-poison-test",
        expected_metadata_fingerprint="expected",
    )
    first = resolver.resolve(
        _packet(sequence=1, source_time_ns=100, metadata_fingerprint="expected"),
        now_ns=100,
    )
    mismatch = resolver.resolve(
        _packet(sequence=2, source_time_ns=200, metadata_fingerprint="other"),
        now_ns=200,
    )
    assert mismatch.tracker_update_candidate is None
    assert "metadata_fingerprint_mismatch" in mismatch.blockers
    assert resolver.battle_identity is None
    assert resolver._poisoned

    same_sequence_retry = resolver.resolve(
        _packet(sequence=2, source_time_ns=200, metadata_fingerprint="expected"),
        now_ns=200,
    )
    assert same_sequence_retry.tracker_update_candidate is None
    assert "resolver_requires_reset" in same_sequence_retry.blockers
    assert resolver.battle_identity is None

    resolver.reset()
    recovered = resolver.resolve(
        _packet(sequence=1, source_time_ns=300, metadata_fingerprint="expected"),
        now_ns=300,
    )
    assert recovered.tracker_update_candidate is not None
    assert recovered.battle_identity.identity_key != first.battle_identity.identity_key
    assert recovered.battle_identity.lifecycle_epoch == first.battle_identity.lifecycle_epoch + 1


def test_stale_detach_cannot_poison_pending_roster_quarantine():
    resolver = DirectBattleIdentityResolver(session_id="pending-lifecycle-test")
    first = resolver.resolve(_packet(sequence=1, source_time_ns=100), now_ns=100)
    changed_names = (
        "Pikachu", "Farigiraf", "Camerupt", "Staraptor", "Kingambit", "Blastoise"
    )
    resolver.resolve(
        _packet(sequence=2, source_time_ns=200, names=changed_names), now_ns=200
    )

    stale_detached_packet = _packet(sequence=3, source_time_ns=150)
    stale_detached_packet["journal_kind"] = "detached"
    stale_detached = resolver.resolve(stale_detached_packet, now_ns=200)
    assert stale_detached.tracker_update_candidate is None
    assert "roster_fingerprint_out_of_order" in stale_detached.blockers
    assert "transport_terminal" not in stale_detached.blockers
    assert not resolver._poisoned
    assert resolver.battle_identity.identity_key == first.battle_identity.identity_key
    assert resolver._pending_roster_sequence == 2
    assert resolver._pending_roster_source_time_ns == 200

    corroborated = resolver.resolve(
        _packet(sequence=4, source_time_ns=300, names=changed_names), now_ns=300
    )
    assert corroborated.tracker_update_candidate is not None
    assert corroborated.battle_identity.identity_key != first.battle_identity.identity_key


def test_equal_time_newer_sequence_detach_poison_pending_roster_quarantine():
    resolver = DirectBattleIdentityResolver(session_id="equal-time-terminal-test")
    first = resolver.resolve(_packet(sequence=1, source_time_ns=100), now_ns=100)
    changed_names = (
        "Pikachu", "Farigiraf", "Camerupt", "Staraptor", "Kingambit", "Blastoise"
    )
    resolver.resolve(
        _packet(sequence=2, source_time_ns=200, names=changed_names), now_ns=200
    )

    same_time_detached_packet = _packet(sequence=3, source_time_ns=200)
    same_time_detached_packet["journal_kind"] = "detached"
    detached = resolver.resolve(same_time_detached_packet, now_ns=200)
    assert detached.tracker_update_candidate is None
    assert "transport_terminal" in detached.blockers
    assert "roster_fingerprint_out_of_order" not in detached.blockers
    assert resolver._poisoned
    assert resolver.battle_identity.identity_key == first.battle_identity.identity_key

    after_detach = resolver.resolve(_packet(sequence=4, source_time_ns=300), now_ns=300)
    assert after_detach.tracker_update_candidate is None
    assert "resolver_requires_reset" in after_detach.blockers


def test_equal_time_newer_sequence_metadata_mismatch_poison_pending_roster_quarantine():
    resolver = DirectBattleIdentityResolver(
        session_id="equal-time-metadata-test",
        expected_metadata_fingerprint="expected",
    )
    first = resolver.resolve(
        _packet(sequence=1, source_time_ns=100, metadata_fingerprint="expected"),
        now_ns=100,
    )
    changed_names = (
        "Pikachu", "Farigiraf", "Camerupt", "Staraptor", "Kingambit", "Blastoise"
    )
    resolver.resolve(
        _packet(
            sequence=2,
            source_time_ns=200,
            names=changed_names,
            metadata_fingerprint="expected",
        ),
        now_ns=200,
    )

    mismatch = resolver.resolve(
        _packet(sequence=3, source_time_ns=200, metadata_fingerprint="other"),
        now_ns=200,
    )
    assert mismatch.tracker_update_candidate is None
    assert "metadata_fingerprint_mismatch" in mismatch.blockers
    assert "roster_fingerprint_out_of_order" not in mismatch.blockers
    assert resolver._poisoned
    assert resolver.battle_identity is None

    after_mismatch = resolver.resolve(
        _packet(sequence=4, source_time_ns=300, metadata_fingerprint="expected"),
        now_ns=300,
    )
    assert "resolver_requires_reset" in after_mismatch.blockers


def test_dedicated_integrity_poison_ignores_corrupt_ordering_after_commit():
    resolver = DirectBattleIdentityResolver(session_id="dedicated-poison-test")
    shadow = DirectTrackerShadowAdapter(resolver=resolver)
    first = shadow.consume(_packet(sequence=1, source_time_ns=100), now_ns=100)
    assert first.tracker_update_candidate is not None
    assert first.shadow_tracker_applied

    corrupt = _packet(sequence=1, source_time_ns=50)
    corrupt["synthetic_integrity_boundary"] = True
    poisoned = shadow.poison_integrity(
        corrupt,
        reason="adapter_integrity:battle_ui_graph_candidate",
        detail="sequence gap detected before parser output",
        now_ns=50,
    )
    assert poisoned.tracker_update_candidate is None
    assert "integrity_failed" in poisoned.blockers
    assert poisoned.raw.sequence == 1
    assert poisoned.raw.source_time_ns == 50
    assert resolver._last_sequence == 1
    assert resolver._last_causal_time_ns == 100
    assert resolver._poisoned

    after_poison = shadow.consume(_packet(sequence=2, source_time_ns=200), now_ns=200)
    assert "resolver_requires_reset" in after_poison.blockers


def test_resolver_integrity_root_cause_is_immutable_within_epoch():
    resolver = DirectBattleIdentityResolver(session_id="immutable-poison-test")
    first = resolver.poison_integrity(
        _packet(sequence=1, source_time_ns=100),
        reason="adapter_integrity:battle_ui_graph_candidate",
        now_ns=100,
    )
    second = resolver.poison_integrity(
        _packet(sequence=2, source_time_ns=200),
        reason="integrity_failed",
        now_ns=200,
    )

    assert first.integrity_failure_reason == "adapter_integrity:battle_ui_graph_candidate"
    assert second.integrity_failure_reason == first.integrity_failure_reason
    resolver.reset()
    next_epoch = resolver.poison_integrity(
        _packet(sequence=1, source_time_ns=100),
        reason="integrity_failed",
        now_ns=100,
    )
    assert next_epoch.integrity_failure_reason == "integrity_failed"


def test_stale_lifecycle_packets_cannot_poison_newer_state():
    resolver = DirectBattleIdentityResolver(session_id="lifecycle-order-test")
    first = resolver.resolve(_packet(sequence=2, source_time_ns=200), now_ns=200)
    first_identity = first.battle_identity.identity_key
    first_active = {
        slot: owner.team_index for slot, owner in resolver._active_by_slot.items()
    }

    stale_detached_packet = _packet(sequence=1, source_time_ns=100)
    stale_detached_packet["journal_kind"] = "detached"
    stale_detached = resolver.resolve(stale_detached_packet, now_ns=200)
    assert stale_detached.tracker_update_candidate is None
    assert "sequence_regression" in stale_detached.blockers
    assert "transport_terminal" not in stale_detached.blockers
    assert not resolver._poisoned
    assert resolver.battle_identity.identity_key == first_identity
    assert {
        slot: owner.team_index for slot, owner in resolver._active_by_slot.items()
    } == first_active

    stale_integrity_packet = _packet(sequence=3, source_time_ns=150)
    stale_integrity_packet["integrity_failed"] = True
    stale_integrity = resolver.resolve(stale_integrity_packet, now_ns=200)
    assert stale_integrity.tracker_update_candidate is None
    assert "source_time_regression" in stale_integrity.blockers
    assert "integrity_failed" not in stale_integrity.blockers
    assert not resolver._poisoned
    assert resolver.battle_identity.identity_key == first_identity

    recovered = resolver.resolve(_packet(sequence=3, source_time_ns=300), now_ns=300)
    assert recovered.tracker_update_candidate is not None
    assert recovered.battle_identity.identity_key == first_identity


def test_sequence_less_roster_and_terminal_packets_cannot_mutate_state():
    resolver = DirectBattleIdentityResolver(session_id="sequence-required-test")
    first = resolver.resolve(_packet(sequence=1, source_time_ns=100), now_ns=100)
    first_identity = first.battle_identity.identity_key
    first_generation = resolver._battle_generation

    changed_objects = tuple(f"0x{2000 + index:x}" for index in range(6))
    sequence_less_roster = _packet(
        sequence=None,
        source_time_ns=200,
        scene_generation=1,
        root="0x200",
        objects=changed_objects,
    )
    blocked_roster = resolver.resolve(sequence_less_roster, now_ns=200)
    assert blocked_roster.tracker_update_candidate is None
    assert "sequence_unavailable" in blocked_roster.blockers
    assert resolver.battle_identity.identity_key == first_identity
    assert resolver._battle_generation == first_generation
    assert resolver._scene_generation == 0
    assert resolver._last_sequence == 1
    assert resolver._last_causal_time_ns == 100
    assert not resolver._poisoned

    sequence_less_terminal = _packet(sequence=None, source_time_ns=300)
    sequence_less_terminal["journal_kind"] = "detached"
    blocked_terminal = resolver.resolve(sequence_less_terminal, now_ns=300)
    assert blocked_terminal.tracker_update_candidate is None
    assert "sequence_unavailable" in blocked_terminal.blockers
    assert "transport_terminal" not in blocked_terminal.blockers
    assert resolver.battle_identity.identity_key == first_identity
    assert resolver._last_sequence == 1
    assert resolver._last_causal_time_ns == 100
    assert not resolver._poisoned

    recovered = resolver.resolve(_packet(sequence=2, source_time_ns=400), now_ns=400)
    assert recovered.tracker_update_candidate is not None
    assert recovered.battle_identity.identity_key == first_identity


def test_reset_advances_lifecycle_epoch_and_prevents_identity_collision():
    resolver = DirectBattleIdentityResolver(session_id="epoch-test")
    first = resolver.resolve(_packet(sequence=1, source_time_ns=100), now_ns=100)
    first_epoch = resolver.lifecycle_epoch
    assert first.lifecycle_epoch == first_epoch
    assert first.raw.lifecycle_epoch == first_epoch
    assert first.battle_identity.lifecycle_epoch == first_epoch
    assert first.tracker_update_candidate["lifecycle_epoch"] == first_epoch

    resolver.reset()
    assert resolver.lifecycle_epoch == first_epoch + 1

    second = resolver.resolve(_packet(sequence=1, source_time_ns=100), now_ns=100)
    assert second.tracker_update_candidate is not None
    assert second.lifecycle_epoch == first_epoch + 1
    assert second.raw.lifecycle_epoch == first_epoch + 1
    assert second.battle_identity.lifecycle_epoch == first_epoch + 1
    assert second.tracker_update_candidate["lifecycle_epoch"] == first_epoch + 1
    assert second.battle_identity.identity_key != first.battle_identity.identity_key


def test_terminal_disconnect_and_corruption_poison_the_resolver_until_reset():
    resolver = DirectBattleIdentityResolver(session_id="lifecycle-test")
    first = resolver.resolve(_packet(sequence=1, source_time_ns=100), now_ns=100)
    assert first.tracker_update_candidate is not None

    detached_packet = _packet(sequence=2, source_time_ns=200)
    detached_packet["journal_kind"] = "detached"
    detached = resolver.resolve(detached_packet, now_ns=200)
    assert "transport_terminal" in detached.blockers
    after_detach = resolver.resolve(_packet(sequence=3, source_time_ns=300), now_ns=300)
    assert "resolver_requires_reset" in after_detach.blockers
    assert after_detach.tracker_update_candidate is None

    resolver.reset()
    failed_packet = _packet(sequence=1, source_time_ns=400)
    failed_packet["integrity_failed"] = True
    failed = resolver.resolve(failed_packet, now_ns=400)
    assert "integrity_failed" in failed.blockers
    assert resolver.resolve(_packet(sequence=2, source_time_ns=500), now_ns=500).tracker_update_candidate is None


def test_truncated_graph_is_a_recoverable_unavailable_snapshot():
    resolver = DirectBattleIdentityResolver(session_id="truncated-test")
    first = resolver.resolve(_packet(sequence=1, source_time_ns=100), now_ns=100)
    assert first.tracker_update_candidate is not None
    truncated = _packet(sequence=2, source_time_ns=200)
    truncated["ui"]["truncated"] = True
    blocked = resolver.resolve(truncated, now_ns=200)
    assert blocked.tracker_update_candidate is None
    assert "ui_graph_truncated_or_unknown" in blocked.blockers
    recovered = resolver.resolve(_packet(sequence=3, source_time_ns=300), now_ns=300)
    assert recovered.tracker_update_candidate is not None


def test_replay_marks_truncated_detach_or_error_as_not_healthy(tmp_path):
    cases = (
        (
            "detach_tail",
            [_journal_event(1, 100, "detached", {"expected": True})],
            False,
            "incomplete",
            "detached",
        ),
        (
            "error_tail",
            [_journal_event(1, 100, "error", {"message": "probe failed"})],
            True,
            "integrity_lost",
            "integrity_failed",
        ),
    )
    for name, events, expected_integrity, expected_health, expected_kind in cases:
        session = _write_replay_session(tmp_path, name, events)
        output = tmp_path / f"{name}.jsonl"
        summary = replay(session, output)
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        assert [row["journal_kind"] for row in rows] == [expected_kind]
        assert summary["counts"]["lifecycle_records_replayed"] == 1
        assert summary["integrity_failed"] is expected_integrity
        assert summary["finished"] is False
        assert summary["terminal_health"] == expected_health
        assert summary["counts"]["tracker_packets"] == 1


def test_replay_preserves_clean_operator_stop_and_finish(tmp_path):
    events = [
        _journal_event(1, 100, "operator_stop"),
        _journal_event(2, 200, "detached", {"expected": True}),
        _journal_event(3, 300, "finished", {"ready": True, "failed": False, "exit_code": 0}),
    ]
    session = _write_replay_session(tmp_path, "clean_stop", events)
    output = tmp_path / "clean_stop.jsonl"
    summary = replay(session, output)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert [row["journal_kind"] for row in rows] == [
        "operator_stop", "detached", "finished"
    ]
    assert summary["counts"]["lifecycle_records_replayed"] == 3
    assert summary["finished"] is True
    assert summary["integrity_failed"] is False
    assert summary["terminal_health"] == "clean_shutdown"
    assert summary["last_journal_kind"] == "finished"


def test_replay_finish_then_detach_is_not_clean(tmp_path):
    events = [
        _journal_event(1, 100, "finished", {"ready": True, "failed": False, "exit_code": 0}),
        _journal_event(2, 200, "detached", {"expected": True}),
    ]
    session = _write_replay_session(tmp_path, "finish_then_detach", events)
    output = tmp_path / "finish_then_detach.jsonl"
    summary = replay(session, output)

    assert summary["finished"] is True
    assert summary["successful_finish"] is True
    assert summary["integrity_failed"] is False
    assert summary["terminal_health"] == "incomplete"
    assert summary["terminal_outcome"] == "detached_after_finish"
    assert summary["post_finish_violation"] is True


def test_replay_unsuccessful_finish_is_integrity_lost(tmp_path):
    events = [
        _journal_event(1, 100, "finished", {"ready": False, "failed": True, "exit_code": 1}),
    ]
    session = _write_replay_session(tmp_path, "failed_finish", events)
    output = tmp_path / "failed_finish.jsonl"
    summary = replay(session, output)

    assert summary["finished"] is True
    assert summary["successful_finish"] is False
    assert summary["integrity_failed"] is True
    assert summary["terminal_health"] == "integrity_lost"
    assert summary["terminal_outcome"] == "integrity_lost"


def test_replay_ready_false_finish_is_not_clean(tmp_path):
    events = [
        _journal_event(1, 100, "finished", {"ready": False, "failed": False, "exit_code": 0}),
    ]
    session = _write_replay_session(tmp_path, "not_ready_finish", events)
    output = tmp_path / "not_ready_finish.jsonl"
    summary = replay(session, output)

    assert summary["finished"] is True
    assert summary["successful_finish"] is False
    assert summary["integrity_failed"] is True
    assert summary["integrity_failure_reason"] == "unsuccessful_finish"
    assert summary["terminal_health"] == "integrity_lost"


def test_replay_integrity_failure_absorbs_expected_shutdown_tail(tmp_path):
    events = [
        _journal_event(1, 100, "error", {"message": "parser failed"}),
        _journal_event(2, 200, "detached", {"expected": True}),
        _journal_event(3, 300, "finished", {"ready": True, "failed": False, "exit_code": 0}),
    ]
    session = _write_replay_session(tmp_path, "integrity_then_shutdown", events)
    output = tmp_path / "integrity_then_shutdown.jsonl"
    summary = replay(session, output)

    assert summary["finished"] is True
    assert summary["successful_finish"] is False
    assert summary["integrity_failed"] is True
    assert summary["integrity_failure_reason"] == "error"
    assert summary["terminal_health"] == "integrity_lost"
    assert summary["terminal_outcome"] == "integrity_lost"
    assert summary["last_journal_kind"] == "finished"


def test_replay_parser_corruption_unconditionally_poisons_every_lifecycle_kind(tmp_path):
    for index, kind in enumerate(sorted(_REPLAY_LIFECYCLE_KINDS)):
        payload = (
            {"expected": True}
            if kind == "detached"
            else {"ready": True, "failed": False, "exit_code": 0}
            if kind == "finished"
            else {}
        )
        events = [
            _journal_event(1, 100, "metadata", {}),
            _journal_event(1, 200, kind, payload),
        ]
        session = _write_replay_session(tmp_path, f"corrupt_lifecycle_{index}", events)
        output = tmp_path / f"corrupt_lifecycle_{index}.jsonl"
        summary = replay(session, output)
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

        assert summary["integrity_failed"] is True
        assert summary["terminal_health"] == "integrity_lost"
        assert summary["counts"]["synthetic_integrity_boundaries"] == 1
        assert len(rows) == 1
        assert rows[0]["journal_kind"] == "integrity_failed"
        assert rows[0]["source_journal_kind"] == kind
        assert "integrity_failed" in rows[0]["tracker_ingest"]["blockers"]
        assert "duplicate_sequence" not in rows[0]["tracker_ingest"]["blockers"]
        assert "transport_terminal" not in rows[0]["tracker_ingest"]["blockers"]


def test_replay_preserves_unexpected_detach_as_initiating_failure(tmp_path):
    events = [
        _journal_event(1, 100, "detached", {"expected": False}),
        _journal_event(2, 200, "error", {"message": "later parser failure"}),
    ]
    session = _write_replay_session(tmp_path, "detach_then_integrity", events)
    output = tmp_path / "detach_then_integrity.jsonl"
    summary = replay(session, output)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert summary["integrity_failure_reason"] == "unexpected_detach"
    assert summary["integrity_failure_observations"] == [
        "unexpected_detach",
        "error",
    ]
    assert rows[0]["tracker_ingest"]["integrity_failure_reason"] == "unexpected_detach"
    assert rows[1]["tracker_ingest"]["integrity_failure_reason"] == "unexpected_detach"


def test_replay_rejects_boolean_and_floating_point_zero_exit_codes(tmp_path):
    for index, exit_code in enumerate((False, 0.0)):
        events = [
            _journal_event(
                1,
                100,
                "finished",
                {"ready": True, "failed": False, "exit_code": exit_code},
            ),
        ]
        session = _write_replay_session(tmp_path, f"invalid_zero_exit_{index}", events)
        output = tmp_path / f"invalid_zero_exit_{index}.jsonl"
        summary = replay(session, output)

        assert summary["finished"] is True
        assert summary["successful_finish"] is False
        assert summary["integrity_failed"] is True
        assert summary["integrity_failure_reason"] == "unsuccessful_finish"
        assert summary["terminal_health"] == "integrity_lost"


def test_replay_ordinary_corruption_emits_typed_synthetic_poison_boundary(tmp_path):
    events = [
        _journal_event(2, 200, "battle_ui_graph_candidate", {"nodes": [], "truncated": False}),
    ]
    session = _write_replay_session(tmp_path, "ordinary_corruption", events)
    output = tmp_path / "ordinary_corruption.jsonl"
    summary = replay(session, output)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert summary["integrity_failed"] is True
    assert summary["terminal_health"] == "integrity_lost"
    assert summary["counts"]["synthetic_integrity_boundaries"] == 1
    assert [row["journal_kind"] for row in rows] == ["integrity_failed"]
    assert rows[0]["synthetic_integrity_boundary"] is True
    assert rows[0]["source_journal_kind"] == "battle_ui_graph_candidate"
    assert "integrity_failed" in rows[0]["tracker_ingest"]["blockers"]


def test_offline_replay_contract_is_deterministic_and_shadow_only(tmp_path):
    first_path = tmp_path / "first.jsonl"
    second_path = tmp_path / "second.jsonl"
    first_summary = replay(REPLAY.parent, first_path)
    second_summary = replay(REPLAY.parent, second_path)

    assert first_summary == second_summary
    assert first_summary["finished"]
    assert not first_summary["integrity_failed"]
    assert not first_summary["tracker_apply_authorized"]
    assert first_summary["tracker_shadow_only"]
    assert first_summary["counts"]["tracker_shadow_applied"] > 0
    assert first_summary["counts"]["tracker_candidates"] == 23
    assert first_summary["counts"]["tracker_shadow_applied"] == 23
    assert first_path.read_bytes() == second_path.read_bytes()
    row = json.loads(first_path.read_text(encoding="utf-8").splitlines()[-1])
    assert row["tracker_ingest"]["tracker_apply_authorized"] is False
    assert row["tracker_ingest"]["state_authority"] is False


def test_a2_tracker_and_policy_comparison_matches_reviewed_truth(tmp_path):
    observations = tmp_path / "a2_observations.jsonl"
    summary = replay(REPLAY.parent, observations)
    report = build_tracker_report(
        REPLAY.parent,
        observations,
        TRACKER_REVIEW,
        run_ocr=False,
    )

    assert summary["counts"]["tracker_shadow_applied"] == 23
    assert report["direct_summary"] == {
        "cases": 3,
        "state_checks": 21,
        "state_passed": 21,
        "state_failed": 0,
        "policy_tensors_exact": 3,
        "policy_tensors_failed": 0,
        "all_passed": True,
    }
    assert all(
        case["direct"]["policy_tensor"]["shape"] == [39, 25]
        for case in report["cases"]
    )
    assert report["application_coverage"] == {
        "applied_packets": 23,
        "applied_field_counts": {
            "hp": 46,
            "max_hp": 46,
            "species_id": 46,
        },
        "withheld_counts": {},
    }
    assert report["tracker_apply_authorized"] is False
    assert report["state_authority"] is False


def test_a2_ocr_disagreement_stays_diagnostic_and_cannot_blend(tmp_path):
    observations = tmp_path / "a2_observations.jsonl"
    replay(REPLAY.parent, observations)

    def wrong_ocr(_case):
        return {
            "player_slot_a": {
                "species_id": "staraptor",
                "name": "Staraptor",
                "hp": 1,
                "max_hp": 192,
                "hp_bar_present": True,
            },
            "player_slot_b": {
                "species_id": "kingambit",
                "name": "Kingambit",
                "hp": 1,
                "max_hp": 207,
                "hp_bar_present": True,
            },
        }

    report = build_tracker_report(
        REPLAY.parent,
        observations,
        TRACKER_REVIEW,
        run_ocr=True,
        ocr_reader=wrong_ocr,
    )

    assert report["direct_summary"]["all_passed"] is True
    assert report["legacy_ocr_summary"]["state_failed"] > 0
    assert report["tracker_apply_authorized"] is False
    assert report["state_authority"] is False
