import json
from pathlib import Path

from src.cv_bridge.direct_observation import DirectObservationAdapter
from src.cv_bridge.direct_world_root import (
    CLASS_REDISCOVERY_MAX,
    CLASS_REDISCOVERY_MS,
    HEAP_FALLBACK_MS,
    INIT_WINDOW_MS,
    LEGACY_AMBIGUOUS,
    LOCK_CONSISTENT_READS,
    OPTIONAL_BATTLE_CLASS_NAMES,
    OWNED_POLL_MS,
    REASON_AMBIGUOUS,
    REASON_CONFLICT,
    REASON_IMPLAUSIBLE,
    REASON_MOVED,
    REASON_OWNED_UNAVAILABLE,
    REASON_PENDING,
    REASON_WORLD_NOT_FOUND,
    SOURCE_HEAP_USER,
    SOURCE_OWNED,
    SOURCE_SCENE,
    SOURCE_UNIQUE_WORLD,
    STATE_CANDIDATE,
    STATE_LOCKED,
    AcquisitionMachine,
    HeapScanCounts,
    RootPointer,
    arbitrate_world_root,
    classify_heap_scan,
    migrate_legacy_reason,
    sticky_world_unavailable,
)
from src.cv_bridge.direct_ui_policy import CAPTURE_FIELDS
from src.cv_bridge.il2cpp_metadata import inspect_metadata


NEGATIVE_SESSION = Path(
    "tests/fixtures/direct_reader/world_root_session_20260915_223323_32f3584b_v1.json"
)


def test_legacy_session_classifies_as_implausible_not_ambiguous():
    payload = json.loads(NEGATIVE_SESSION.read_text(encoding="utf-8"))
    assert payload["session"] == "20260915_223323_32f3584b"
    reasons = [migrate_legacy_reason(row) for row in payload["unavailable"]]
    assert reasons
    assert all(reason == REASON_IMPLAUSIBLE for reason in reasons)
    assert payload["unavailable"][0]["instanceCount"] >= 245
    assert payload["unavailable"][0]["filteredInstanceCount"] == 0
    assert payload["unavailable"][0]["worldInstanceCount"] == 0


def test_live_session_documents_missing_classes_at_attach():
    payload = json.loads(Path(
        "tests/fixtures/direct_reader/world_root_session_20260916_162655_075e9856_v1.json"
    ).read_text(encoding="utf-8"))
    assert payload["session"] == "20260916_162655_075e9856"
    assert payload["failed"] is False
    assert payload["control_enabled"] is False
    assert "PKB.Battle.BattleLocalUserData" in payload["optional_class_unavailable"]
    assert ".WorldData" in payload["optional_class_unavailable"]
    assert payload["owned_pointee_events"] == 0
    assert payload["root_locked"] == 0
    assert payload["world_graph_candidates"] == 0
    assert payload["unavailable_reasons"]["battle_user_candidates_implausible"] >= 1000


def test_live_session_locks_owned_root_after_class_rediscovery():
    payload = json.loads(Path(
        "tests/fixtures/direct_reader/world_root_session_20260917_143313_db9c015c_v1.json"
    ).read_text(encoding="utf-8"))
    assert payload["session"] == "20260917_143313_db9c015c"
    assert payload["failed"] is False
    assert payload["control_enabled"] is False
    assert payload["taps_enabled"] is False
    assert payload["root_source"] == SOURCE_OWNED
    assert payload["root_partial"] is False
    assert payload["root_locked"] == 1
    assert payload["owned_pointee_type"] == "PKB.Battle.BattleUserData"
    assert "PKB.Battle.BattleLocalUserData" in payload["rediscovered"]
    assert ".WorldData" in payload["rediscovered"]
    assert payload["rediscovery_attempt"] == 1
    assert payload["lock_ms_after_rediscovery"] < 2000
    assert payload["world_graph_candidates"] >= 1
    assert payload["world_graph_unavailable_after_lock"] == 0
    assert payload["heap_while_retained"]["instance_count_min"] >= 245
    assert payload["heap_while_retained"]["live_world_instance_count_min"] >= 1
    grassy = [row for row in payload["native_id_review"]["world_effects"] if row["md_id"] == 28]
    assert grassy and grassy[0]["name"] == "grassyterrain"


def test_live_session_consecutive_owned_lock_recovers_after_stale_root():
    previous = json.loads(Path(
        "tests/fixtures/direct_reader/world_root_session_20260917_143313_db9c015c_v1.json"
    ).read_text(encoding="utf-8"))
    payload = json.loads(Path(
        "tests/fixtures/direct_reader/world_root_session_20260917_145057_7177e17d_v1.json"
    ).read_text(encoding="utf-8"))
    assert payload["session"] == "20260917_145057_7177e17d"
    assert payload["previous_session"] == previous["session"]
    assert payload["failed"] is False
    assert payload["taps_enabled"] is False
    assert payload["optional_class_unavailable"] == []
    assert payload["rediscovered"] == []
    assert "PKB.Battle.BattleLocalUserData" in payload["validated_at_attach"]
    assert ".WorldData" in payload["validated_at_attach"]
    assert payload["root_locked"] == 2
    assert payload["locks"][0]["source"] == SOURCE_OWNED
    assert payload["locks"][1]["source"] == SOURCE_OWNED
    assert payload["stale_previous_root"]["matches_previous_session_root"] is True
    assert payload["stale_previous_root"]["graphs"] == 18
    assert payload["live_root"]["user"] != previous["root_user"]
    assert payload["live_root"]["graphs"] >= 1
    assert payload["unavailable_reasons"]["battle_user_candidates_ambiguous"] == 20
    assert payload["unavailable_after_second_lock"] == 0


def test_classify_heap_splits_legacy_ambiguous_bucket():
    implausible = HeapScanCounts(instance_count=250, filtered_instance_count=0)
    assert classify_heap_scan(implausible, None, None) == REASON_IMPLAUSIBLE
    ambiguous = HeapScanCounts(
        instance_count=250,
        filtered_instance_count=4,
        world_instance_count=55,
        live_world_instance_count=7,
    )
    assert classify_heap_scan(ambiguous, None, None) == REASON_AMBIGUOUS
    no_world = HeapScanCounts(
        instance_count=12,
        filtered_instance_count=3,
        world_instance_count=0,
        live_world_instance_count=0,
    )
    assert classify_heap_scan(no_world, None, None) == REASON_WORLD_NOT_FOUND


def test_owned_root_wins_over_250_implausible_heap_hits():
    decision = arbitrate_world_root(
        owned=RootPointer(SOURCE_OWNED, user="0xuser", world="0xworld"),
        heap_counts=HeapScanCounts(instance_count=250, filtered_instance_count=0),
        ui_ready=True,
        elapsed_since_ui_ready_ms=400,
    )
    assert decision.state == STATE_CANDIDATE
    assert decision.source == SOURCE_OWNED
    assert decision.user == "0xuser"
    assert not decision.sticky


def test_owned_pending_before_init_window_is_not_sticky():
    decision = arbitrate_world_root(
        ui_ready=True,
        elapsed_since_ui_ready_ms=200,
        heap_counts=HeapScanCounts(),
    )
    assert decision.reason == REASON_PENDING
    assert decision.state == "pending_initialization"
    assert not sticky_world_unavailable(decision.reason)


def test_owned_and_heap_agreement_locks_same_pointer():
    owned = RootPointer(SOURCE_OWNED, user="0xuser", world="0xworld")
    heap = RootPointer(SOURCE_HEAP_USER, user="0xuser", world="0xworld")
    decision = arbitrate_world_root(owned=owned, heap_user=heap, ui_ready=True)
    assert decision.user == "0xuser"
    assert decision.reason is None


def test_owned_and_heap_conflict_fail_closed():
    decision = arbitrate_world_root(
        owned=RootPointer(SOURCE_OWNED, user="0xowned", world="0xworld"),
        heap_user=RootPointer(SOURCE_HEAP_USER, user="0xheap", world="0xother"),
        ui_ready=True,
    )
    assert decision.reason == REASON_CONFLICT
    assert decision.sticky
    assert decision.user is None


def test_scene_and_owned_must_agree():
    decision = arbitrate_world_root(
        owned=RootPointer(SOURCE_OWNED, user="0xowned", world="0xw"),
        scene=RootPointer(SOURCE_SCENE, user="0xscene", world="0xw"),
        ui_ready=True,
    )
    assert decision.reason == REASON_CONFLICT


def test_unique_world_is_partial_without_user():
    decision = arbitrate_world_root(
        unique_world=RootPointer(SOURCE_UNIQUE_WORLD, world="0xworld", partial=True),
        ui_ready=True,
        elapsed_since_ui_ready_ms=3000,
    )
    assert decision.partial
    assert decision.world == "0xworld"
    assert decision.user is None
    assert decision.source == SOURCE_UNIQUE_WORLD


def test_two_consistent_owned_reads_lock_and_scene_change_clears():
    machine = AcquisitionMachine()
    first = arbitrate_world_root(
        owned=RootPointer(SOURCE_OWNED, user="0xuser", world="0xworld"),
        ui_ready=True,
        elapsed_since_ui_ready_ms=400,
    )
    assert machine.consider(first).state == STATE_CANDIDATE
    second = machine.consider(first)
    assert second.state == STATE_LOCKED
    assert LOCK_CONSISTENT_READS == 2
    machine.observe_generation("hub-a", now_ms=0)
    machine.observe_generation("hub-b", now_ms=10)
    assert machine.state == "invalidated"
    assert machine.locked is None


def test_destroyed_owned_pointer_invalidates_lock():
    machine = AcquisitionMachine()
    decision = arbitrate_world_root(
        owned=RootPointer(SOURCE_OWNED, user="0xuser", world="0xworld"),
        ui_ready=True,
        elapsed_since_ui_ready_ms=400,
    )
    machine.consider(decision)
    machine.consider(decision)
    assert machine.state == STATE_LOCKED
    machine.validate_locked(False)
    assert machine.state == "invalidated"


def test_replacement_root_locks_after_two_new_owned_reads():
    machine = AcquisitionMachine()
    first = arbitrate_world_root(
        owned=RootPointer(SOURCE_OWNED, user="0xold", world="0xw1"),
        ui_ready=True,
        elapsed_since_ui_ready_ms=400,
    )
    machine.consider(first)
    machine.consider(first)
    replacement = arbitrate_world_root(
        owned=RootPointer(SOURCE_OWNED, user="0xnew", world="0xw2"),
        ui_ready=True,
        elapsed_since_ui_ready_ms=800,
    )
    result = machine.consider(replacement)
    assert result.state == STATE_CANDIDATE
    assert result.user == "0xnew"
    assert result.reason != REASON_CONFLICT
    locked = machine.consider(replacement)
    assert locked.state == STATE_LOCKED
    assert locked.user == "0xnew"


def test_shared_world_users_are_heap_ambiguous_without_owned_root():
    counts = HeapScanCounts(
        instance_count=8,
        filtered_instance_count=2,
        world_instance_count=1,
        live_world_instance_count=1,
    )
    # Two plausible users sharing one world is uniqueness in the live JS chooser,
    # but without an owned pointer arbitration still needs that chooser result.
    decision = arbitrate_world_root(
        heap_user=RootPointer(SOURCE_HEAP_USER, user="0xuser", world="0xworld"),
        heap_counts=counts,
        ui_ready=True,
        elapsed_since_ui_ready_ms=3000,
    )
    assert decision.user == "0xuser"
    assert classify_heap_scan(counts, None, None) == REASON_AMBIGUOUS


def test_observation_pending_reason_is_not_sticky():
    adapter = DirectObservationAdapter()
    adapter.consume({
        "kind": "battle_world_graph_unavailable",
        "sequence": 1,
        "host_monotonic_ns": 1,
        "payload": {"reason": REASON_PENDING},
    })
    snap = adapter.snapshot(1)
    assert snap["world_unavailable"]["reason"] == REASON_PENDING
    assert snap["world_unavailable"].get("sticky") is False


def test_observation_implausible_reason_is_sticky():
    adapter = DirectObservationAdapter()
    adapter.consume({
        "kind": "battle_world_graph_unavailable",
        "sequence": 1,
        "host_monotonic_ns": 1,
        "payload": {"reason": REASON_IMPLAUSIBLE, "instanceCount": 250},
    })
    snap = adapter.snapshot(1)
    assert snap["world_unavailable"]["reason"] == REASON_IMPLAUSIBLE


def test_observation_owned_pointer_moved_is_not_sticky():
    adapter = DirectObservationAdapter()
    adapter.consume({
        "kind": "battle_world_graph_root_invalidated",
        "sequence": 1,
        "host_monotonic_ns": 1,
        "payload": {"reason": REASON_MOVED, "previousUser": "0xold", "nextUser": "0xnew"},
    })
    snap = adapter.snapshot(1)
    assert snap["world_unavailable"]["reason"] == REASON_MOVED
    assert snap["world_unavailable"].get("sticky") is False
    assert not sticky_world_unavailable(REASON_MOVED)


def test_partial_native_field_skips_side_orientation():
    from types import SimpleNamespace

    from src.cv_bridge.direct_field_review import apply_native_field_to_tracker

    field = SimpleNamespace(
        weather="", terrain="", tailwind_p1=0, tailwind_p2=0,
        light_screen_p1=0, light_screen_p2=0, reflect_p1=0, reflect_p2=0,
    )
    tracker = SimpleNamespace(state=SimpleNamespace(field=field))
    applied = apply_native_field_to_tracker(tracker, {
        "weather_id_candidate": 1,
        "partial": True,
        "local_player_team_index_candidate": 0,
        "world_effects": [],
        "sides": [{
            "side_index_candidate": 0,
            "effects": [{
                "effect_md_id_candidate": 2,
                "life_span_turn_candidate": 5,
                "elapsed_turn_candidate": 1,
            }],
        }],
        "state_authority": False,
    })
    assert "field.weather" in applied
    assert not any(
        name.startswith("field.tailwind") or name.startswith("field.light_screen")
        for name in applied
    )


def test_partial_world_graph_withholds_sides():
    adapter = DirectObservationAdapter()
    adapter.consume({
        "kind": "battle_world_graph_partial",
        "sequence": 1,
        "host_monotonic_ns": 1,
        "payload": {
            "capturePolicy": "focused_world_native_v1",
            "partial": True,
            "root": {"object": "0x1"},
            "nodes": [{
                "object": "0x1",
                "type": ".WorldData",
                "fields": {
                    ".WorldData.<GameElapsedTurns>k__BackingField": {"value": 3},
                    ".WorldData.<CurrentWeatherId>k__BackingField": {"value": 1},
                    ".WorldData._arraySide": {"reference": {"object": "0xsides"}},
                },
            }],
            "truncated": False,
        },
    })
    snap = adapter.snapshot(1)
    world = snap["world"]
    assert world["weather_id_candidate"] == 1
    assert world["sides"] == []
    assert world["partial"] is True
    assert snap.get("world_unavailable") is None


def test_capture_policy_includes_owned_local_user_static():
    assert CAPTURE_FIELDS["PKB.Battle.BattleLocalUserData"] == ["_battleLocalUserData"]
    assert "DuplicateBattleUserData" not in CAPTURE_FIELDS.get("PKB.Battle.CmdProductManager", [])
    assert "<BattleScene>k__BackingField" in CAPTURE_FIELDS["PKB.Battle.CmdProductManager"]


def test_reader_js_uses_owned_pointer_before_heap():
    source = Path("src/cv_bridge/direct_reader_memory.js").read_text(encoding="utf-8")
    assert "BattleLocalUserData" in source
    assert "_battleLocalUserData" in source
    assert "readOwnedLocalUser" in source
    assert "scheduleClassRediscovery" in source
    assert "rediscovered: true" in source
    assert "battle_class_rediscovery" in source
    assert "after_battle_ui_ready" in source
    assert 'optionalHudNames = ["PokemonIcon"]' not in source
    assert 'pokemonIconCandidate:' not in source
    assert str(CLASS_REDISCOVERY_MS) in source
    assert str(CLASS_REDISCOVERY_MAX) in source
    for name in OPTIONAL_BATTLE_CLASS_NAMES:
        assert name in source
    assert "inheritsBattleUserClass" in source
    assert "try {" in source[source.index("function inheritsBattleUserClass"):source.index("function inheritsBattleUserClass") + 800]
    assert "candidates.filter(plausibleUser)" in source
    assert "owned_local_user" in source
    assert REASON_IMPLAUSIBLE in source
    assert REASON_AMBIGUOUS in source
    assert REASON_PENDING in source
    assert REASON_CONFLICT in source
    assert REASON_MOVED in source
    assert "battle_world_graph_root_invalidated" in source
    assert "ownedAgreesWithLock" in source
    assert "invalidateMovedOwned" in source
    assert "if (sameUser && sameWorld) return \"locked\"" not in source
    assert "battle_world_graph_partial" in source
    assert str(OWNED_POLL_MS) in source
    assert str(HEAP_FALLBACK_MS) in source
    assert "Get()" not in source or source.count(".Get(") == 0
    assert "get__userData(" not in source


def test_installed_metadata_has_owned_world_root_types():
    path = Path("vendor/direct_reader/global-metadata.dat")
    if not path.exists():
        return
    metadata = inspect_metadata(path)
    names = {(row["namespace"], row["name"]) for row in metadata["types"]}
    assert ("PKB.Battle", "BattleLocalUserData") in names
    local = next(row for row in metadata["types"] if row["name"] == "BattleLocalUserData")
    assert any(entry["name"] == "_battleLocalUserData" for entry in local["fields"])
    assert ("PKB.Battle", "BattleScene") in names
    assert ("PKB.Battle", "CmdProductManager") in names
    cmd = next(row for row in metadata["types"] if row["name"] == "CmdProductManager")
    assert any(entry["name"] == "DuplicateBattleUserData" for entry in cmd["fields"])
    assert any(entry["name"] == "<BattleScene>k__BackingField" for entry in cmd["fields"])
    assert INIT_WINDOW_MS == 2000
