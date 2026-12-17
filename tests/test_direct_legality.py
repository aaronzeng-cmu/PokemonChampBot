"""A.4 is a fail-closed negative sketch. It never marks command_ready."""

from src.cv_bridge.direct_field_review import unknown_native_state
from src.cv_bridge.direct_legality import legality_snapshot


def _reviewed_world():
    return {
        "truncated": False,
        "weather_id_candidate": 4,
        "world_effects": [{"effect_md_id_candidate": 28}],
        "sides": [
            {"side_index_candidate": 0, "effects": [{"effect_md_id_candidate": 8}]},
            {"side_index_candidate": 1, "effects": []},
        ],
        "teams": [{
            "local_player_candidate": True,
            "pokemon": [{
                "expanded": True,
                "volatile_effects": [],
                "pokemon_field_effects": [],
            }],
        }],
    }


def test_unknown_native_state_ignores_reviewed_field_ids():
    state = unknown_native_state(_reviewed_world())
    assert state["blockers"] == []
    assert state["weather_ids"] == []
    assert state["world_effect_md_ids"] == []
    assert state["side_effect_md_ids"] == []


def test_unknown_player_volatiles_and_weather_block_affected_decisions():
    world = _reviewed_world()
    world["weather_id_candidate"] = 99
    world["teams"][0]["pokemon"][0]["volatile_effects"] = [
        {"effect_md_id_candidate": 49},
        {"effect_md_id_candidate": 56},
        {"effect_md_id_candidate": 66},
    ]
    world["teams"].append({
        "local_player_candidate": False,
        "pokemon": [{
            "expanded": False,
            "withheld": "not_proven_player_owned",
        }],
    })
    snapshot = legality_snapshot({
        "truncated": False,
        "native_world_candidate": world,
        "moves": [{
            "name": "Protect",
            "game_legal": None,
            "interactable_candidate": True,
            "legality_evidence": [],
        }],
    })
    assert snapshot["command_ready"] is False
    assert snapshot["complete"] is False
    assert snapshot["move_positives"] == []
    assert "unknown_weather_id" in snapshot["blockers"]
    assert "unknown_player_volatile_effects" in snapshot["blockers"]
    assert snapshot["unknown_native"]["weather_ids"] == [99]
    assert snapshot["unknown_native"]["player_volatile_md_ids"] == [49, 56, 66]


def test_choice_lock_and_zero_pp_do_not_persist_across_packets():
    locked = legality_snapshot(
        {
            "truncated": False,
            "moves": [
                {"name": "Flare Blitz", "game_legal": None, "legality_evidence": []},
                {
                    "name": "Knock Off",
                    "game_legal": False,
                    "legality_evidence": ["zero_pp"],
                },
            ],
        },
        restriction={
            "reason": "choice_lock",
            "persistent": False,
            "move_legality": [
                {"name": "Flare Blitz", "legal": False, "reason": "choice_lock"},
                {"name": "Knock Off", "legal": False, "reason": "choice_lock"},
            ],
        },
    )
    assert locked["reset_scope"] == "packet"
    assert locked["persistent"] is False
    assert {row["reason"] for row in locked["move_negatives"]} == {
        "choice_lock",
        "zero_pp",
    }

    later = legality_snapshot({
        "truncated": False,
        "moves": [
            {"name": "Flare Blitz", "game_legal": None, "legality_evidence": []},
            {"name": "Knock Off", "game_legal": None, "legality_evidence": []},
        ],
    })
    assert later["move_negatives"] == []
    assert later["command_ready"] is False
    assert later["complete"] is False


def test_fainted_owner_is_a_packet_local_negative():
    snapshot = legality_snapshot({
        "truncated": False,
        "native_pokemon": [{
            "identity": {"name": "Golisopod"},
            "current": {"hp": 0, "fainting": True},
        }],
        "moves": [{
            "name": "First Impression",
            "owner": {"name": "Golisopod"},
            "game_legal": None,
            "legality_evidence": [],
        }],
    })
    assert snapshot["command_ready"] is False
    assert snapshot["persistent"] is False
    assert snapshot["reset_scope"] == "packet"
    assert snapshot["move_negatives"] == [
        {"name": "First Impression", "reason": "fainted"},
    ]


def test_fainted_switch_row_is_a_packet_local_negative():
    snapshot = legality_snapshot({
        "truncated": False,
        "native_pokemon": [{
            "object": "0xincin",
            "identity": {"name": "Incineroar"},
            "current": {"hp": 0, "fainting": True},
        }],
        "native_world_candidate": {
            "truncated": False,
            "teams": [{
                "local_player_candidate": True,
                "pokemon": [{
                    "object": "0xincin",
                    "expanded": True,
                    "fainting": True,
                }],
            }],
        },
        "switch_selection": {
            "options": [
                {
                    "owner": {"name": "Incineroar"},
                    "select_error_code_candidate": 9,
                    "game_legal": None,
                },
                {
                    "owner": {"name": "Milotic"},
                    "select_error_code_candidate": 1,
                    "select_error_semantic_candidate": "legal_bench",
                    "game_legal": True,
                },
            ],
        },
    })
    assert snapshot["command_ready"] is False
    assert snapshot["persistent"] is False
    assert snapshot["reset_scope"] == "packet"
    assert snapshot["switch_negatives"] == [
        {"name": "Incineroar", "reason": "fainted"},
    ]
    assert snapshot["switch_positives"] == []
    assert "unknown_switch_error_code" in snapshot["blockers"]


def test_interactable_and_legal_bench_are_not_positive_authority():
    snapshot = legality_snapshot({
        "truncated": False,
        "moves": [{
            "name": "Protect",
            "game_legal": None,
            "interactable_candidate": True,
        }],
        "switch_selection": {
            "options": [
                {
                    "name": "Farigiraf",
                    "select_error_code_candidate": 1,
                    "select_error_semantic_candidate": "legal_bench",
                    "game_legal": True,
                    "interactable_candidate": True,
                },
                {
                    "name": "Incineroar",
                    "select_error_code_candidate": 3,
                    "select_error_semantic_candidate": "fainted",
                    "game_legal": False,
                    "legality_evidence": [
                        "screen_reviewed_native_v4_timed_replacement_error_code",
                    ],
                },
                {
                    "name": "Unknown",
                    "select_error_code_candidate": 0,
                    "game_legal": None,
                },
            ],
        },
    })
    assert snapshot["move_positives"] == []
    assert snapshot["switch_positives"] == []
    assert snapshot["switch_negatives"] == [{
        "name": "Incineroar",
        "reason": "screen_reviewed_native_v4_timed_replacement_error_code",
    }]
    assert "unknown_switch_error_code" in snapshot["blockers"]
    assert snapshot["command_ready"] is False
