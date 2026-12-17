"""Subtitle field inference stays evidence-first and fail-closed."""

import json
from pathlib import Path

from src.cv_bridge.battle_log_parser import parse_string
from src.cv_bridge.direct_field_inference import (
    DEFAULT_FIELD_SPANS,
    ITEM_EXTENSION_TURNS,
    InferredFieldEffectTracker,
    apply_inferred_field_to_tracker,
)
from src.cv_bridge.direct_legality import legality_snapshot
from src.cv_bridge.state_tracker import LiveBattleTracker


def test_inferred_snow_starts_and_stops_from_subtitle():
    tracker = InferredFieldEffectTracker()
    start = parse_string("It started to snow!")
    assert start == {"type": "weather", "weather": "snowscape"}

    after_start = tracker.consume(event={"candidate": start})
    assert after_start["weather"] == "snowscape"
    assert after_start["weather_remaining_turns"] == 5
    assert after_start["native_duration_rows"] is False
    assert after_start["state_authority"] is False
    assert after_start["history_turn_decrement"] is True

    after_stop = tracker.consume(
        event={"candidate": parse_string("The snow stopped.")},
    )
    assert after_stop["weather"] is None
    assert after_stop["weather_remaining_turns"] is None


def test_inferred_snow_ticks_on_high_water_turn_not_history_browse():
    tracker = InferredFieldEffectTracker()
    tracker.consume(
        event={"candidate": {"type": "weather", "weather": "snowscape"}},
        history={"selected_turn_candidate": 5},
    )
    browsed_back = tracker.consume(history={"selected_turn_candidate": 4})
    assert browsed_back["weather_remaining_turns"] == 5
    assert browsed_back["turn_clock_high_water"] == 5
    assert browsed_back["turn_clock_basis"] == "history_selected_turn_high_water_browse_ignored"

    returned = tracker.consume(history={"selected_turn_candidate": 5})
    assert returned["weather_remaining_turns"] == 5

    advanced = tracker.consume(history={"selected_turn_candidate": 6})
    assert advanced["weather_remaining_turns"] == 4
    assert advanced["turn_clock_high_water"] == 6


def test_inferred_snow_can_disable_tick_down():
    tracker = InferredFieldEffectTracker(advance_on_turn_clock=False)
    tracker.consume(
        event={"candidate": {"type": "weather", "weather": "snowscape"}},
        history={"selected_turn_candidate": 1},
    )
    later = tracker.consume(history={"selected_turn_candidate": 3})
    assert later["weather_remaining_turns"] == 5


def test_inferred_snow_uses_world_elapsed_turns_when_present():
    tracker = InferredFieldEffectTracker()
    tracker.consume(
        event={"candidate": {"type": "weather", "weather": "snowscape"}},
        game_elapsed_turns=2,
    )
    later = tracker.consume(game_elapsed_turns=4)
    assert later["weather_remaining_turns"] == 3
    assert later["turn_clock_basis"] == "world_game_elapsed_turns"


def test_inferred_snow_adds_three_turns_once_if_it_does_not_end():
    tracker = InferredFieldEffectTracker()
    tracker.consume(
        event={"candidate": {"type": "weather", "weather": "snowscape"}},
        history={"selected_turn_candidate": 1},
    )
    tracker.consume(history={"selected_turn_candidate": 6})
    assert tracker.snapshot()["weather_remaining_turns"] == 0
    assert tracker.snapshot()["weather_item_extension_applied"] is False

    extended = tracker.consume(history={"selected_turn_candidate": 7})
    assert extended["weather"] == "snowscape"
    assert extended["weather_remaining_turns"] == ITEM_EXTENSION_TURNS - 1
    assert extended["weather_item_extension_applied"] is True

    tracker.consume(history={"selected_turn_candidate": 9})
    exhausted = tracker.consume(history={"selected_turn_candidate": 10})
    assert exhausted["weather"] == "snowscape"
    assert exhausted["weather_remaining_turns"] == 0
    assert exhausted["exhausted_without_stop"] == ["weather"]


def test_inferred_field_resets_across_battle_identity():
    tracker = InferredFieldEffectTracker()
    tracker.consume(
        event={"candidate": {"type": "weather", "weather": "snowscape"}},
        identity_key="battle-a",
    )
    later = tracker.consume(identity_key="battle-b")
    assert later["weather"] is None


def test_inferred_weather_survives_first_identity_commit():
    tracker = InferredFieldEffectTracker()
    tracker.consume(event={"candidate": {"type": "weather", "weather": "snowscape"}})
    later = tracker.consume(identity_key="battle-a")
    assert later["weather"] == "snowscape"


def test_inferred_tailwind_and_trick_room_start_at_default_spans():
    tracker = InferredFieldEffectTracker()
    tracker.consume(event={"candidate": {
        "type": "side_condition",
        "condition": "tailwind",
        "is_opponent": False,
        "active": True,
    }})
    snapshot = tracker.consume(event={"candidate": {
        "type": "field_effect",
        "effect": "trick_room",
        "active": True,
    }})
    assert snapshot["trick_room"] is True
    assert snapshot["trick_room_remaining_turns"] == 5
    assert snapshot["side_conditions"][0]["remaining_turns"] == 4


def test_apply_inferred_field_copies_presence_not_authority():
    tracker = LiveBattleTracker(battle_format="doubles", player_side="p1")
    snapshot = InferredFieldEffectTracker().consume(
        event={"candidate": {"type": "weather", "weather": "snowscape"}},
    )
    applied = apply_inferred_field_to_tracker(tracker, snapshot)
    assert applied == ("field.weather",)
    assert tracker.state.field.weather == "snowscape"
    assert snapshot["state_authority"] is False


def test_inferred_field_fixture_stays_accumulate_only_and_matches_code_spans():
    table = json.loads((
        Path(__file__).parent / "fixtures/direct_reader/inferred_field_effects_v1.json"
    ).read_text(encoding="utf-8"))
    assert table["promotion"] is False
    assert table["native_duration_rows"] is False
    assert table["history_turn_decrement_default"] is True
    assert table["apply_to_private_tracker_default"] is False
    assert table["item_extension_turns"] == ITEM_EXTENSION_TURNS
    assert table["default_spans"] == DEFAULT_FIELD_SPANS


def test_worlddata_duration_fields_are_documented_as_found_not_wired():
    table = json.loads((
        Path(__file__).parent / "fixtures/direct_reader/worlddata_duration_fields_v1.json"
    ).read_text(encoding="utf-8"))
    source = table["native_duration_source"]
    assert source["type"] == "WorldData"
    assert source["reachable_from_battle_ui_hub"] is False
    assert source["capture_status"] == "wired_for_recording"
    assert source["capture_policy"] == "focused_world_native_v1"
    assert "<CurrentWeatherIifeSpanTurn>k__BackingField" in source["fields"]
    assert "<GameElapsedTurns>k__BackingField" in source["fields"]
    assert "SourcePokemonData" in source["related"]["EffectData"]
    assert source["source_pokemon_data"] == "reference_only_never_player_owned"
    assert "_arrayPoke" in source["related"]["TeamData"]
    assert "<RegistedPokemon>k__BackingField" in source["related"]["PositionData"]


def test_world_graph_session_c763ef63_documents_ambiguous_battle_user():
    table = json.loads((
        Path(__file__).parent / "fixtures/direct_reader/world_graph_session_20260914_c763ef63_v1.json"
    ).read_text(encoding="utf-8"))
    assert table["promotion"] is False
    assert table["world_graph_candidates"] == 0
    assert table["world_graph_unavailable"] == {
        "reason": "ambiguous_battle_user_data",
        "instanceCount": 245,
    }
    assert "sandstorm" in table["visible_field_events"]
    assert table["player_effect_lists_observed"] == "all_empty_size_0"


def test_world_graph_session_ac3150b6_recorded_user_root_but_opaque_effects():
    table = json.loads((
        Path(__file__).parent / "fixtures/direct_reader/world_graph_session_20260914_ac3150b6_v1.json"
    ).read_text(encoding="utf-8"))
    assert table["promotion"] is False
    assert table["world_graph_candidates"] == 64
    assert table["local_player_team_index"] == 1
    assert table["weather_id_observed"] == [0]
    assert "grassy_terrain" in table["visible_field_events"]
    assert table["world_root"] == "PKB.Battle.BattleUserData"


def test_world_graph_session_89966d2d_joins_reviewed_native_field_ids():
    table = json.loads((
        Path(__file__).parent / "fixtures/direct_reader/world_graph_session_20260914_89966d2d_v1.json"
    ).read_text(encoding="utf-8"))
    assert table["promotion"] is False
    assert table["world_graph_candidates"] == 203
    assert table["effect_data_opaque"] is False
    assert table["position_data_opaque"] is False
    assert table["reviewed_field_joins"]["weather_id_4"] == "sandstorm"
    assert table["reviewed_field_joins"]["effect_md_id_28"] == "grassyterrain"
    assert table["reviewed_field_joins"]["effect_md_id_8"] == "tailwind_opponent_side_0"
    assert table["reviewed_ability_joins"]["ability_md_id_22"] == "Intimidate"
    assert table["a3_replay"]["shadow_field_sandstorm"] == 326
    assert 49 in table["unreviewed_pokemon_effect_md_ids"]


def test_reviewed_native_field_ids_map_from_accumulate_only_table():
    from src.cv_bridge.direct_field_review import (
        remaining_turns_candidate,
        reviewed_field_table,
        weather_name_candidate,
        effect_review,
    )
    reviewed_field_table.cache_clear()
    table = json.loads((
        Path(__file__).parent / "fixtures/direct_reader/champions_field_effect_review_v1.json"
    ).read_text(encoding="utf-8"))
    assert table["promotion"] is False
    assert weather_name_candidate(4) == "sandstorm"
    assert weather_name_candidate(1) == "sunnyday"
    assert weather_name_candidate(0) == ""
    assert weather_name_candidate(99) is None
    assert effect_review(28)["name"] == "grassyterrain"
    assert effect_review(8)["kind"] == "side"
    assert effect_review(2)["name"] == "lightscreen"
    assert effect_review(49) is None
    assert remaining_turns_candidate(5, 1) == 4
    assert remaining_turns_candidate(4, 3) == 1
    assert remaining_turns_candidate(0, 0) is None


def test_world_graph_session_3553ba26_joins_native_sun():
    table = json.loads((
        Path(__file__).parent / "fixtures/direct_reader/world_graph_session_20260914_3553ba26_v1.json"
    ).read_text(encoding="utf-8"))
    assert table["session"] == "20260914_133006_3553ba26"
    assert table["reviewed_field_joins"]["weather_id_1"] == "sunnyday"
    assert table["weather_id_observed"] == [0, 1]
    assert 5 in table["unreviewed_pokemon_effect_md_ids"]
    assert 15 in table["unreviewed_pokemon_effect_md_ids"]


def test_world_graph_session_ee586b33_validates_compact_log_and_team_screen_mdids():
    table = json.loads((
        Path(__file__).parent / "fixtures/direct_reader/world_graph_session_20260914_ee586b33_v1.json"
    ).read_text(encoding="utf-8"))
    assert table["session"] == "20260914_140140_ee586b33"
    assert table["record_screens"] is False
    assert table["battle_log"] is True
    assert table["frames"] == 0
    assert table["world_graph_candidates"] == 186
    assert table["reviewed_field_joins"]["weather_id_1"] == "sunnyday"
    assert table["reviewed_ability_joins"]["ability_md_id_99"] == "No Guard"
    assert table["reviewed_item_joins"]["item_md_id_158"] == "Sitrus Berry"
    assert table["player_volatiles_observed"] == []
    assert table["protect_subtitle_sequence"] > table["last_world_graph_sequence"]


def test_legality_snapshot_choice_lock_negatives_stay_not_ready():
    snapshot = legality_snapshot(
        {
            "truncated": False,
            "moves": [
                {"name": "Flare Blitz", "game_legal": None, "legality_evidence": []},
                {"name": "Knock Off", "game_legal": None, "legality_evidence": []},
            ],
        },
        restriction={
            "reason": "choice_lock",
            "move_legality": [
                {"name": "Flare Blitz", "legal": None},
                {"name": "Knock Off", "legal": False, "reason": "choice_lock"},
            ],
        },
    )
    assert snapshot["command_ready"] is False
    assert snapshot["complete"] is False
    assert snapshot["persistent"] is False
    assert snapshot["reset_scope"] == "packet"
    assert snapshot["move_positives"] == []
    assert snapshot["move_negatives"] == [
        {"name": "Knock Off", "reason": "choice_lock"},
    ]
