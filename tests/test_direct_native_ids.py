import json

from src.cv_bridge.direct_native_ids import DirectNativeIdInventory
from src.cv_bridge.direct_reader import EvidenceJournal


def test_inventory_keeps_unknown_ids_for_offline_joins(tmp_path):
    inventory = DirectNativeIdInventory(
        tmp_path / "native_ids.jsonl",
        tmp_path / "native_id_review.json",
        tmp_path / "unnamed_volatiles.jsonl",
    )
    inventory.consume_row({
        "sequence": 10,
        "kind": "ui_text_candidate",
        "payload": {
            "phase": "changed",
            "text": "Raichu has Mega Evolved into Mega Raichu!",
        },
    })
    inventory.consume_row({
        "sequence": 11,
        "kind": "battle_ui_graph_candidate",
        "payload": {
            "payload_form": "observation",
            "truncated": False,
            "native_pokemon": [{
                "object": "0xraichu",
                "identity": {"name": "Raichu"},
                "current": {
                    "ability_md_id_candidate": 99,
                    "last_ability_md_id_candidate": -1,
                    "item_md_id_candidate": 2636,
                    "mega_mode": True,
                    "status_code_candidate": 0,
                },
            }],
        },
    })
    inventory.consume_row({
        "sequence": 12,
        "kind": "battle_world_graph_candidate",
        "payload": {
            "payload_form": "observation",
            "truncated": False,
            "weather_id_candidate": 1,
            "world_effects": [],
            "sides": [],
            "teams": [{
                "local_player_candidate": True,
                "pokemon": [{
                    "object": "0xraichu",
                    "expanded": True,
                    "volatile_effects": [{
                        "effect_md_id_candidate": 49,
                        "ex_kind_id_candidate": 7,
                        "life_span_turn_candidate": 0,
                        "elapsed_turn_candidate": 0,
                    }],
                    "pokemon_field_effects": [],
                }],
                "entry_pokemon": [],
            }],
        },
    })
    inventory.close()
    rows = [
        json.loads(line)
        for line in (tmp_path / "native_ids.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    kinds = {(row["kind"], row["md_id"], row["unknown"]) for row in rows}
    assert ("ability", 99, False) in kinds
    assert ("item", 2636, False) in kinds
    assert ("player_volatile", 49, True) in kinds
    volatile = next(row for row in rows if row["md_id"] == 49)
    assert volatile["pokemon"] == "Raichu"
    assert "Mega Evolved" in (volatile["subtitle"] or "")
    assert volatile["ex_kind_id_candidate"] == 7
    assert volatile["recent_subtitles"]
    unnamed = [
        json.loads(line)
        for line in (tmp_path / "unnamed_volatiles.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert unnamed[0]["md_id"] == 49
    assert unnamed[0]["ex_kind_id_candidate"] == 7
    assert "Mega Evolved" in (unnamed[0]["subtitle"] or "")
    summary = json.loads((tmp_path / "native_id_review.json").read_text(encoding="utf-8"))
    assert summary["unknown_ids"][0]["md_id"] == 49
    assert summary["unknown_ids"][0]["pokemon"] == ["Raichu"]
    assert summary["unknown_ids"][0]["ex_kind_ids"] == {"7": 1}
    assert summary["unnamed_volatile_context_count"] == 1
    assert any(row["md_id"] == 49 and row["ex_kind_ids"] == {"7": 1}
               for row in summary["player_volatiles"])
    assert summary["sentinel_ids"] == [
        {"kind": "ability", "md_id": -1, "count": 1},
    ]
    assert all(row["md_id"] >= 0 for row in summary["unknown_ids"])


def test_unnamed_volatiles_skip_clock_subtitles_but_keep_effect_text(tmp_path):
    inventory = DirectNativeIdInventory(
        tmp_path / "native_ids.jsonl",
        unnamed_volatiles_path=tmp_path / "unnamed_volatiles.jsonl",
        exclusive=False,
    )
    world = {
        "payload_form": "observation",
        "truncated": False,
        "weather_id_candidate": 0,
        "world_effects": [],
        "sides": [],
        "teams": [{
            "local_player_candidate": True,
            "pokemon": [{
                "object": "0xking",
                "expanded": True,
                "volatile_effects": [{
                    "effect_md_id_candidate": 66,
                    "ex_kind_id_candidate": 182,
                    "life_span_turn_candidate": 0,
                    "elapsed_turn_candidate": 0,
                }],
                "pokemon_field_effects": [],
            }],
            "entry_pokemon": [],
        }],
    }
    inventory.consume_row({
        "sequence": 1,
        "kind": "ui_text_candidate",
        "payload": {"phase": "changed", "text": "04:29"},
    })
    inventory.consume_row({
        "sequence": 2,
        "kind": "battle_world_graph_candidate",
        "payload": world,
    })
    inventory.consume_row({
        "sequence": 3,
        "kind": "ui_text_candidate",
        "payload": {"phase": "changed", "text": "04:28"},
    })
    inventory.consume_row({
        "sequence": 4,
        "kind": "battle_world_graph_candidate",
        "payload": world,
    })
    inventory.consume_row({
        "sequence": 5,
        "kind": "ui_text_candidate",
        "payload": {"phase": "changed", "text": "Golisopod protected itself!"},
    })
    inventory.consume_row({
        "sequence": 6,
        "kind": "battle_world_graph_candidate",
        "payload": world,
    })
    inventory.close()
    unnamed = [
        json.loads(line)
        for line in (tmp_path / "unnamed_volatiles.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert len(unnamed) == 2
    assert unnamed[0]["md_id"] == 66
    assert unnamed[1]["subtitle"] == "Golisopod protected itself!"


def test_live_journal_writes_native_id_sidecar(tmp_path):
    inventory = DirectNativeIdInventory(tmp_path / "native_ids.jsonl", tmp_path / "native_id_review.json")
    journal = EvidenceJournal(
        tmp_path / "events.jsonl",
        compact_journal=True,
        native_ids=inventory,
    )
    journal.on_message({
        "type": "send",
        "payload": {
            "sequence": 1,
            "kind": "battle_ui_graph_candidate",
            "payload_form": "observation",
            "truncated": False,
            "native_pokemon": [{
                "object": "0xincin",
                "identity": {"name": "Incineroar"},
                "current": {"ability_md_id_candidate": 22, "item_md_id_candidate": 158},
            }],
        },
    }, None)
    journal.close()
    text = (tmp_path / "native_ids.jsonl").read_text(encoding="utf-8")
    assert '"md_id": 22' in text
    assert '"md_id": 158' in text


def test_live_canary_logs_without_taps(tmp_path):
    from src.cv_bridge.direct_live_canary import DirectLiveCanary

    canary = DirectLiveCanary(tmp_path / "a6_canary.jsonl")
    journal = EvidenceJournal(
        tmp_path / "events.jsonl",
        compact_journal=True,
        canary=canary,
    )
    journal.on_message({
        "type": "send",
        "payload": {
            "sequence": 1,
            "kind": "battle_ui_graph_candidate",
            "payload_form": "observation",
            "truncated": False,
            "native_pokemon": [],
        },
    }, None)
    journal.close()
    assert canary.packets >= 1
    assert (tmp_path / "a6_canary.jsonl").is_file()


def test_a6_canary_replay_is_byte_identical(tmp_path):
    from src.cv_bridge.direct_live_canary import replay_journal

    events = tmp_path / "events.jsonl"
    events.write_text(
        json.dumps({
            "sequence": 1,
            "host_monotonic_ns": 100,
            "kind": "battle_ui_graph_candidate",
            "payload": {
                "payload_form": "observation",
                "truncated": False,
                "native_pokemon": [],
            },
        }) + "\n",
        encoding="utf-8",
    )
    first = replay_journal(events, tmp_path / "a.jsonl", clock_mode="replay")
    second = replay_journal(events, tmp_path / "b.jsonl", clock_mode="replay")
    assert first.clock_mode == "replay"
    assert first.packets == second.packets
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()


def test_canary_policy_digest_helpers():
    from src.cv_bridge.direct_live_canary import _digest, _mask_true_counts

    assert _digest([1, 0, 1]) == _digest([1, 0, 1])
    assert _digest([1, 0, 1]) != _digest([0, 1, 1])
    assert _mask_true_counts({"a": [True, False, True], "b": [False]}) == {"a": 2, "b": 0}