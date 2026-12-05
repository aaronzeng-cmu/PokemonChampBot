"""Validate battle-log text -> event-dict parsing (incl. OCR-noise leniency)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.cv_bridge.battle_log_parser import parse_ability_item_popup, parse_string
from src.cv_bridge.direct_battle_log import parse_direct_log_event


@pytest.mark.parametrize("text", [
    "If you forfeit, this battle will be counted as a loss.\nAre you sure you wish to forfeit?",
    "Are you sure you wish to forfeit?",
])
def test_forfeit_confirmation_is_not_a_battle_result(text):
    event = parse_direct_log_event(text)
    assert event is None or event.get("kind") != "battle_end"


def test_confirmed_forfeit_is_a_battle_result():
    assert parse_direct_log_event("The battle has ended due to a forfeit.") == {
        "type": "flavor", "kind": "battle_end"}


def test_single_stat_rose():
    ev = parse_string("Garchomp's Attack rose!")
    assert ev == {
        "type": "stat_boost",
        "target": "garchomp",
        "target_name": "Garchomp",
        "is_opponent": False,
        "stats": ["atk"],
        "amount": 1,
    }


def test_multi_stat_split_by_and():
    ev = parse_string("Gyarados's Attack and Speed rose!")
    assert ev["type"] == "stat_boost"
    assert ev["stats"] == ["atk", "spe"]
    assert ev["amount"] == 1
    assert ev["target"] == "gyarados"


def test_copied_stat_changes_preserves_target_and_source():
    ev = parse_string(
        "The opposing Sylveon copied Sinistcha's stat changes!",
        species_hints=["sylveon", "sinistcha"],
    )
    assert ev == {
        "type": "stat_copy",
        "target": "sylveon",
        "target_name": "Sylveon",
        "is_opponent": True,
        "source": "sinistcha",
        "source_name": "Sinistcha",
        "source_is_opponent": False,
    }


def test_live_recharge_and_mostly_ineffective_are_acknowledged():
    recharge = parse_string("The opposing Swampert must rechargel")
    ineffective = parse_string("It's mostly ineffective on the opposing Dragonite.")
    assert recharge == {"type": "flavor", "kind": "recharge"}
    assert ineffective == {"type": "flavor", "kind": "effectiveness"}


@pytest.mark.parametrize(
    "text",
    [
        "'he opposing Raichu was frozen solidl",
        "ne opposing Raichu is frozen solidl",
    ],
)
def test_damaged_opposing_prefix_preserves_side(text):
    event = parse_string(text, species_hints=["raichu"])
    assert event["type"] == "status"
    assert event["target"] == "raichu"
    assert event["is_opponent"] is True


def test_live_faint_verb_ocr_damage_is_repaired():
    ev = parse_string(
        "Ninetale_ alntedl",
        species_hints=["ninetalesalola", "ceruledge"],
    )
    assert ev["type"] == "faint"
    assert ev["target"] == "ninetalesalola"


def test_multi_stat_ocr_ad_separator():
    ev = parse_string("Ceruledge's Attack ad Defense rosel")
    assert ev["type"] == "stat_boost"
    assert ev["stats"] == ["atk", "def"]


def test_stat_fell():
    ev = parse_string("Garchomp's Attack fell!")
    assert ev["stats"] == ["atk"]
    assert ev["amount"] == -1


def test_rose_drastically_is_plus_three():
    ev = parse_string("Azumarill's Defense rose drastically!")
    assert ev["stats"] == ["def"]
    assert ev["amount"] == 3


def test_sharply_rose_is_plus_two():
    ev = parse_string("Pikachu's Speed sharply rose!")
    assert ev["stats"] == ["spe"]
    assert ev["amount"] == 2


def test_harshly_fell_is_minus_two():
    ev = parse_string("Heracross's Special Attack harshly fell!")
    assert ev["stats"] == ["spa"]
    assert ev["amount"] == -2


def test_opponent_prefix_resolution():
    ev = parse_string("The opposing Glimmora's Speed fell!")
    assert ev["is_opponent"] is True
    assert ev["target"] == "glimmora"
    assert ev["stats"] == ["spe"]


def test_faint_player():
    ev = parse_string("Kingambit fainted!")
    assert ev == {
        "type": "faint",
        "target": "kingambit",
        "target_name": "Kingambit",
        "is_opponent": False,
    }


def test_faint_opponent():
    ev = parse_string("The opposing Glimmora fainted!")
    assert ev["type"] == "faint"
    assert ev["is_opponent"] is True
    assert ev["target"] == "glimmora"


def test_move_usage():
    ev = parse_string("Whimsicott used Tailwind!")
    assert ev == {
        "type": "move",
        "user": "whimsicott",
        "user_name": "Whimsicott",
        "is_opponent": False,
        "move": "tailwind",
        "move_name": "Tailwind",
    }


def test_move_opponent_multiword():
    ev = parse_string("The opposing Gardevoir used Dazzling Gleam!")
    assert ev["type"] == "move"
    assert ev["is_opponent"] is True
    assert ev["user"] == "gardevoir"
    assert ev["move"] == "dazzlinggleam"


def test_blocked_move_is_not_parsed_as_successful_move():
    ev = parse_string(
        "Farigiraf can't use Fake Out!",
        species_hints=["farigiraf"],
        move_hints=["fakeout"],
    )
    assert ev == {
        "type": "move_failure",
        "user": "farigiraf",
        "user_name": "Farigiraf",
        "is_opponent": False,
        "move": "fakeout",
        "move_name": "Fake Out",
    }
    with_reason = parse_string(
        "Farigiraf cannot use Fake Out because it is disabled!",
        species_hints=["farigiraf"],
        move_hints=["fakeout"],
    )
    assert with_reason["type"] == "move_failure"
    assert with_reason["move"] == "fakeout"


def test_confusion_is_tracked_as_a_volatile():
    started = parse_string("Farigiraf became confused!", species_hints=["farigiraf"])
    assert started["type"] == "volatile"
    assert started["volatile"] == "confusion"
    assert started["active"] is True

    ended = parse_string("Farigiraf snapped out of its confusion!", species_hints=["farigiraf"])
    assert ended["type"] == "volatile"
    assert ended["volatile"] == "confusion"
    assert ended["active"] is False


def test_simultaneous_faint_preserves_each_species_identity():
    event = parse_string(
        "The opposing Pelipper and Garchomp fainted!",
        species_hints=["pelipper", "garchomp"],
    )
    assert event["type"] == "faint"
    assert [row["target"] for row in event["targets"]] == ["pelipper", "garchomp"]
    assert all(row["is_opponent"] for row in event["targets"])


def test_ile_opposing_prefix_preserves_opponent_side():
    ev = parse_string(
        "Ile opposing Snorlax used Resty",
        species_hints=["snorlax"],
        move_hints=["rest"],
    )
    assert ev is not None
    assert ev["type"] == "move"
    assert ev["user"] == "snorlax"
    assert ev["move"] == "rest"
    assert ev["is_opponent"] is True


def test_move_ocr_missing_final_d_in_used():
    ev = parse_string(
        "The opposing Corviknight use Steel Wingl",
        species_hints=["corviknight"],
    )
    assert ev["type"] == "move"
    assert ev["user"] == "corviknight"
    assert ev["move"] == "steelwing"
    assert ev["is_opponent"] is True


def test_move_subject_prefers_unique_contextual_form():
    ev = parse_string(
        "The opposing Slowking used Trick Room!",
        species_hints=["slowkinggalar", "ceruledge"],
    )
    assert ev["user"] == "slowkinggalar"


def test_weather_sun():
    assert parse_string("The sunlight turned harsh!") == {"type": "weather", "weather": "sunnyday"}


def test_weather_rain_and_sand_and_snow():
    assert parse_string("It started to rain!")["weather"] == "raindance"
    assert parse_string("A sandstorm kicked up!")["weather"] == "sandstorm"
    assert parse_string("It started to snow!")["weather"] == "snowscape"
    assert parse_string("It started to Snow!")["weather"] == "snowscape"
    assert parse_string("It tarted to snowl")["weather"] == "snowscape"


def test_weather_clear_and_side_safeguard():
    assert parse_string("The effects of the weather disappeared.") == {
        "type": "weather",
        "weather": "",
    }
    assert parse_string("The snow stopped.") == {"type": "weather", "weather": ""}
    assert parse_string("The snow stoppedl") == {"type": "weather", "weather": ""}
    ev = parse_string("The opposing side became cloaked in a mystical veill")
    assert ev == {
        "type": "side_condition",
        "condition": "safeguard",
        "is_opponent": True,
        "active": True,
    }
    ended = parse_string(
        "The opposing side is no protected by the mystical veill longer"
    )
    assert ended == {
        "type": "side_condition",
        "condition": "safeguard",
        "is_opponent": True,
        "active": False,
    }


def test_latest_live_accuracy_reflect_and_truncated_faint_ocr():
    accuracy = parse_string("he opposing Drampa's acquracy felll")
    assert accuracy is not None
    assert accuracy["type"] == "stat_boost"
    assert accuracy["target"] == "drampa"
    assert accuracy["stats"] == ["accuracy"]
    assert accuracy["amount"] == -1

    reflect = parse_string(
        "eflect made the opposing side stronger physical moves! against"
    )
    assert reflect == {
        "type": "side_condition",
        "condition": "reflect",
        "is_opponent": True,
        "active": True,
    }

    faint = parse_string("The opposing Whimsicott fainte")
    assert faint is not None
    assert faint["type"] == "faint"
    assert faint["target"] == "whimsicott"


def test_status_paralysis():
    ev = parse_string("The opposing Azumarill was paralyzed!")
    assert ev["type"] == "status"
    assert ev["status"] == "par"
    assert ev["is_opponent"] is True


def test_status_recovery_clears_existing_status():
    ev = parse_string("Sinistcha thawed outl")
    assert ev["type"] == "status"
    assert ev["target"] == "sinistcha"
    assert ev["status"] == ""


def test_ocr_leniency_missing_punctuation_and_apostrophe():
    # No "!" and dropped apostrophe in possessive.
    ev = parse_string("Gyarados Attack and Speed rose")
    assert ev is not None
    assert ev["type"] == "stat_boost"
    assert ev["stats"] == ["atk", "spe"]
    assert ev["amount"] == 1


# --- Regression: exact strings captured from the live shadow-loop run where OCR
# misread the trailing "!" as "l" (faints + stat drops were silently dropped). ---


def test_ocr_faint_opponent_trailing_l_snorlax():
    ev = parse_string("The opposing Snorlax faintedl")
    assert ev["type"] == "faint"
    assert ev["target"] == "snorlax"
    assert ev["is_opponent"] is True


def test_ocr_faint_opponent_trailing_l_hydreigon():
    ev = parse_string("The opposing Hydreigon faintedl")
    assert ev["type"] == "faint"
    assert ev["target"] == "hydreigon"
    assert ev["is_opponent"] is True


def test_ocr_faint_opponent_trailing_l_hawlucha():
    ev = parse_string("The opposing Hawlucha faintedl")
    assert ev["type"] == "faint"
    assert ev["target"] == "hawlucha"
    assert ev["is_opponent"] is True


def test_ocr_move_trailing_l_reflect():
    ev = parse_string("Grimmsnarl used Reflectl")
    assert ev["type"] == "move"
    assert ev["user"] == "grimmsnarl"
    assert ev["move"] == "reflect"
    assert ev["move_name"] == "Reflect"
    assert ev["is_opponent"] is False


def test_ocr_move_opponent_trailing_l_screech():
    ev = parse_string("The opposing Snorlax used Screechl")
    assert ev["type"] == "move"
    assert ev["user"] == "snorlax"
    assert ev["move"] == "screech"
    assert ev["move_name"] == "Screech"
    assert ev["is_opponent"] is True


def test_ocr_stat_drop_double_l_verb_harshly():
    # "felll" must become "fell!" (not "fel!") and harshly => -2.
    ev = parse_string("Grimmsnarl's Defense harshly felll")
    assert ev["type"] == "stat_boost"
    assert ev["stats"] == ["def"]
    assert ev["amount"] == -2
    assert ev["is_opponent"] is False


def test_ocr_stat_drop_multi_with_sp_colon_typo():
    # "Sp: Atk" colon typo + "felll" trailing artifact, two stats at -1.
    ev = parse_string("The opposing Snorlax's Attack and Sp: Atk felll")
    assert ev["type"] == "stat_boost"
    assert ev["stats"] == ["atk", "spa"]
    assert ev["amount"] == -1
    assert ev["is_opponent"] is True
    assert ev["target"] == "snorlax"


def test_ocr_mega_evolution_trailing_l():
    ev = parse_string("Staraptor has Mega Evolved into Mega Staraptorl")
    assert ev["type"] == "mega_evolve"
    assert ev["target"] == "staraptor"
    assert ev["target_name"] == "Staraptor"
    assert ev["is_opponent"] is False


def test_reordered_champions_mega_evolution_line():
    ev = parse_string(
        "Floette has Evolved into Mega Floettel Mega",
        species_hints=["floetteeternal"],
    )
    assert ev is not None
    assert ev["type"] == "mega_evolve"
    assert ev["target"] == "floetteeternal"


def test_champions_omni_ring_mega_activation():
    """Champions prints the mega-stone 'reacting to Omni Ring' line during the anim."""
    ev = parse_string(
        "The opposing Raichu's Raichunite Y is reacting to Logoo's Omni Ring!",
        species_hints=["raichu"],
    )
    assert ev is not None
    assert ev["type"] == "mega_evolve"
    assert ev["target"] == "raichu"
    assert ev["is_opponent"] is True
    assert ev["stone_id"] == "raichunitey"


def test_lucarionite_z_reacting_line_with_curly_apostrophe():
    ev = parse_direct_log_event(
        "The opposing Lucario’s Lucarionite Z is reacting to SinNed’s Omni Ring!"
    )
    assert ev is not None
    assert ev["type"] == "mega_evolve"
    assert ev["target"] == "lucario"
    assert ev["is_opponent"] is True
    assert ev["stone_id"] == "lucarionitez"


def test_flavor_effectiveness_and_recoil():
    assert parse_string("It's super effective on Ceruledge!") == {
        "type": "flavor",
        "kind": "effectiveness",
    }
    assert parse_string("Its not very effective on the opposing Arcanine:") == {
        "type": "flavor",
        "kind": "effectiveness",
    }
    assert parse_string("Incineroar was damaged by the recoill") == {
        "type": "flavor",
        "kind": "recoil",
    }


def test_its_super_effective_not_species_fuzzy():
    """Regression: 'It' must not latch a species containing 'it' (tyranitar)."""
    from src.cv_bridge.battle_log_parser import refine_ocr_log_text

    text = "It's super effective on Ceruledgel"
    refined = refine_ocr_log_text(
        text, species_hints=["tyranitar", "ceruledge", "incineroar"]
    )
    assert refined.lower().startswith("it's super effective")
    assert "tyranitar" not in refined.lower()


def test_ability_popup_ocr_possessive_noise():
    from src.cv_bridge.battle_log_parser import parse_ability_item_popup

    for text in (
        "Incineroar's Intimidate",
        "Incineroar' $ Intimidate",
        "Arcanine' s Intimidate",
        "Tyranitar's Sand Stream",
    ):
        ev = parse_ability_item_popup(text)
        assert ev is not None, text
        assert ev["subtype"] == "ability"
        assert ev["name_id"] in {"intimidate", "sandstream"}


def test_ability_popup_missing_apostrophe_and_side_hint():
    from src.cv_bridge.battle_log_parser import parse_ability_item_popup

    ev = parse_ability_item_popup("Kingambits Pressure", banner_side="right")
    assert ev is not None
    assert ev["name_id"] == "pressure"
    assert ev["holder"] == "kingambit"
    assert ev["is_opponent"] is True

    ev = parse_ability_item_popup("Ninetales's Snow Warning", banner_side="left")
    assert ev is not None
    assert ev["name_id"] == "snowwarning"
    assert ev["is_opponent"] is False

    ev = parse_ability_item_popup("= Ninetales's Snow Warning", banner_side="left")
    assert ev is not None
    assert ev["name_id"] == "snowwarning"


def test_sent_out_doubles_lead():
    ev = parse_string(
        "Logoo sent out Kommo-o and Raichu!",
        species_hints=["kommoo", "raichu", "tyranitar"],
    )
    assert ev is not None
    assert ev["type"] == "sent_out"
    assert ev["is_opponent"] is True
    assert ev["species"] == ["kommoo", "raichu"]


def test_sent_out_ocr_from_live_screenshot():
    # Exact EasyOCR (new pipeline) from 20260703_223709_animation.png.
    ev = parse_string(
        "Logoo sent out Kommo-0 and Raichul",
        species_hints=["kommoo", "raichu"],
    )
    assert ev is not None
    assert ev["type"] == "sent_out"
    assert ev["species"] == ["kommoo", "raichu"]
    assert ev["is_opponent"] is True


def test_go_player_lead():
    ev = parse_string("Go! Ninetales and Sinistcha!", species_hints=["ninetalesalola", "sinistcha"])
    assert ev is not None
    assert ev["type"] == "sent_out"
    assert ev["is_opponent"] is False
    assert "sinistcha" in ev["species"]


def test_go_prefix_ocr_fix_is_species_agnostic():
    ev = parse_string(
        "Gol Sinistcha and Ceruledgel",
        species_hints=["sinistcha", "ceruledge"],
    )
    assert ev["type"] == "sent_out"
    assert ev["is_opponent"] is False
    assert ev["species"] == ["sinistcha", "ceruledge"]

    ampersand_noise = parse_string(
        "Gol Sinistcha &nd Ceruledgel",
        species_hints=["sinistcha", "ceruledge"],
    )
    assert ampersand_noise["species"] == ["sinistcha", "ceruledge"]

    regional_form = parse_string(
        "Gol Ninetalesl",
        species_hints=["ninetalesalola", "ceruledge"],
    )
    assert regional_form["species"] == ["ninetalesalola"]


def test_sent_out_single_replacement():
    ev = parse_string("Logoo sent out Drampa!")
    assert ev is not None
    assert ev["type"] == "sent_out"
    assert ev["species"] == ["drampa"]


def test_noisy_prefix_glued_to_sent_out_template():
    ev = parse_string("E+]sent out Drampa and Whimsicottl")
    assert ev is not None
    assert ev["type"] == "sent_out"
    assert ev["species"] == ["drampa", "whimsicott"]


def test_player_come_back_is_switch_out():
    ev = parse_string("Sinistcha, come backl")
    assert ev == {
        "type": "switch_out",
        "target": "sinistcha",
        "target_name": "Sinistcha",
        "is_opponent": False,
    }


def test_white_herb_stat_restore():
    ev = parse_string(
        "The opposing Incineroar returned its stats to normal using its White Herbl"
    )
    assert ev == {
        "type": "stat_restore",
        "target": "incineroar",
        "target_name": "Incineroar",
        "is_opponent": True,
        "item": "whiteherb",
        "item_name": "White Herb",
    }


def test_ended_its_encore_clears_volatile():
    ev = parse_string("Ceruledge ended its encorel")
    assert ev is not None
    assert ev["type"] == "volatile"
    assert ev["target"] == "ceruledge"
    assert ev["volatile"] == "encore"
    assert ev["active"] is False


@pytest.mark.parametrize(
    ("text", "event_type"),
    [
        ("AYandstorm kicked upl", "weather"),
        ("Incineroar' $ Passho lessened the damage it tookl Berry", "flavor"),
        ("The opposing Aggron is overflows with space pow", "flavor"),
    ],
)
def test_live_ocr_informational_noise_is_recognized(text, event_type):
    ev = parse_string(text)
    assert ev is not None
    assert ev["type"] == event_type


@pytest.mark.parametrize(
    ("text", "event_type"),
    [
        ("Sinist ne the center of attentionl", "flavor"),
        ("It's ective on the opposing Gyarados or Venusaur", "flavor"),
        ("It's sup on Ninetalesl", "flavor"),
        ("Milotic addy Waterl", "move"),
        ("The opposing side's Reflect vore off!", "side_condition"),
        ("Yker sent ut Pelipper!", "sent_out"),
    ],
)
def test_latest_live_ocr_phrase_noise_is_recognized(text, event_type):
    ev = parse_string(text)
    assert ev is not None
    assert ev["type"] == event_type


def test_focus_sash_activation_consumes_item():
    ev = parse_string("The opposing Gengar hung on using its Focus Sashl")
    assert ev == {
        "type": "item_lost",
        "target": "gengar",
        "target_name": "Gengar",
        "is_opponent": True,
        "item": "focussash",
        "item_name": "Focus Sash",
    }


def test_reordered_focus_sash_activation_consumes_item():
    ev = parse_string("The opposing Greninja on its Focus Sashl hung using")
    assert ev is not None
    assert ev["type"] == "item_lost"
    assert ev["target"] == "greninja"
    assert ev["item"] == "focussash"


def test_live_reordered_focus_sash_activation_consumes_item():
    ev = parse_string("The opposing Meowscarada on using its Focus Sashl hung")
    assert ev is not None
    assert ev["type"] == "item_lost"
    assert ev["target"] == "meowscarada"
    assert ev["item"] == "focussash"


def test_candy_dee_transform_wide_guard_and_focus_sash_fixtures():
    fixture_path = Path(__file__).parent / "fixtures" / "live_identity" / "reconciliation_cases.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))["candy_dee_parser_lines"]
    hints = ["ditto", "camerupt", "staraptor", "gallade", "excadrill", "venusaur"]

    transforms = [parse_string(line, species_hints=hints) for line in fixture["transform"]]
    assert [event["type"] for event in transforms] == ["transform", "transform"]
    assert [event["transformed_species"] for event in transforms] == ["camerupt", "staraptor"]
    assert all(event["is_opponent"] for event in transforms)

    wide_guard = [parse_string(line, species_hints=hints) for line in fixture["wide_guard"]]
    assert [event["kind"] for event in wide_guard] == [
        "wide_guard_protected",
        "wide_guard_protected",
    ]
    assert [event["target"] for event in wide_guard] == ["gallade", "excadrill"]

    sash = [parse_string(line, species_hints=hints) for line in fixture["focus_sash_reordered"]]
    assert [event["item"] for event in sash] == ["focussash", "focussash"]
    assert [event["target"] for event in sash] == ["excadrill", "excadrill"]

    # A trailing OCR digit is not a held-item id and must fail closed.
    assert parse_ability_item_popup(fixture["invalid_item_popup"]) is None


def test_transform_is_not_terastallize():
    event = parse_string("The opposing Greninja transformed into the Grass type!")
    assert event is not None
    assert event["type"] == "flavor"
    assert event["kind"] == "terastallize"


def test_confusion_self_damage_is_explicit_interruption_flavor():
    ev = parse_string("Whimsicott hurt itself in its confusion!")
    assert ev == {
        "type": "flavor",
        "kind": "confusion_self_damage",
        "target": "whimsicott",
        "target_name": "Whimsicott",
        "is_opponent": False,
    }


def test_possessive_move_name_does_not_corrupt_move_user():
    ev = parse_string(
        "The opposing Aegislash used King's Shieldl",
        species_hints=["aegislash"],
    )
    assert ev is not None
    assert ev["type"] == "move"
    assert ev["user"] == "aegislash"
    assert ev["move"] == "kingsshield"


def test_latest_live_send_out_and_faint_noise():
    sent = parse_string(
        "Got Sinistcha and Ninetalesl",
        species_hints=["sinistcha", "ninetalesalola"],
    )
    faint = parse_string("Ninetal_ ralntedl", species_hints=["ninetalesalola"])
    assert sent is not None
    assert sent["type"] == "sent_out"
    assert sent["is_opponent"] is False
    assert sent["species"] == ["sinistcha", "ninetalesalola"]
    assert faint is not None
    assert faint["type"] == "faint"
    assert faint["target"] == "ninetalesalola"


def test_disguise_busted_is_explicitly_acknowledged():
    ev = parse_string("The opposing Mimikyu's disguise was bustedl")
    assert ev == {"type": "flavor", "kind": "disguise_broken"}


def test_partial_compound_move_prefers_unique_context_hint():
    ev = parse_string("Sinistcha used Powderl", move_hints=["ragepowder"])
    assert ev is not None
    assert ev["move"] == "ragepowder"


def test_champions_omni_ring_mega_ocr_trailing_l():
    # Exact EasyOCR output from 20260703_223758_animation.png.
    ev = parse_string(
        "The opposing Raichu's Raichunite Y is reacting to Logoo's Omni Ringl",
        species_hints=["raichu"],
    )
    assert ev is not None
    assert ev["type"] == "mega_evolve"
    assert ev["target"] == "raichu"
    assert ev["is_opponent"] is True


def test_whirlpool_move_name_not_corrupted():
    # Guard against naive rstrip('l') eating double-l move names.
    ev = parse_string("Gyarados used Whirlpool!")
    assert ev["type"] == "move"
    assert ev["move"] == "whirlpool"
    assert ev["move_name"] == "Whirlpool"


def test_noop_message_is_acknowledged_without_state_mutation():
    assert parse_string("Gyarados's Attack won't go any higher!") == {
        "type": "flavor",
        "kind": "stat_noop",
    }


def test_unrelated_text_returns_none():
    assert parse_string("You defeated Kazumasa!") is None
    assert parse_string("") is None
    assert parse_string(None) is None


def test_ocr_opposic_beedrill_x_scissor():
    ev = parse_string(
        "The opposic Beedrill used Scissc",
        species_hints=["beedrill"],
    )
    assert ev is not None
    assert ev["type"] == "move"
    assert ev["is_opponent"] is True
    assert ev["user"] == "beedrill"
    assert ev["move"] == "xscissor"


def test_ocr_trailing_l_snow_weather():
    ev = parse_string("It started to snowl")
    assert ev is not None
    assert ev["type"] == "weather"
    assert ev["weather"] == "snowscape"


def test_ocr_trailing_l_pin_missile():
    ev = parse_string("Beedrill used Pin Missilel", species_hints=["beedrill"])
    assert ev is not None
    assert ev["type"] == "move"
    assert ev["move"] == "pinmissile"


def test_frozen_solid_is_phrasing_from_live_screenshot():
    """Champions prints 'is frozen solid' (not only 'was frozen')."""
    ev = parse_string(
        "The opposing Kommo-o is frozen solid!",
        species_hints=["kommoo", "raichu", "sinistcha", "ninetalesalola"],
    )
    assert ev is not None
    assert ev["type"] == "status"
    assert ev["status"] == "frz"
    assert ev["is_opponent"] is True
    assert ev["target"] == "kommoo"


def test_frozen_solid_ocr_kommo_zero_and_trailing_l():
    """EasyOCR variants seen on 20260703_223827_animation.png."""
    for text in (
        "The opposing Kommo-0 is frozen solid!",
        "The opposing Kommo-o is frozen solidl",
    ):
        ev = parse_string(text, species_hints=["kommoo"])
        assert ev is not None, text
        assert ev["type"] == "status"
        assert ev["status"] == "frz"
        assert ev["target"] == "kommoo"
        assert ev["is_opponent"] is True


def test_taunt_shook_off_ocr():
    ev = parse_string("Sinistcha shook off the tauntl")
    assert ev is not None
    assert ev["type"] == "volatile"
    assert ev["volatile"] == "taunt"
    assert ev["active"] is False
    assert ev["target"] == "sinistcha"


def test_disable_start_end_and_no_usable_moves():
    start = parse_string(
        "Ninetales' s Blizzard was disabledl",
        species_hints=["ninetalesalola"],
        move_hints=["blizzard"],
    )
    assert start is not None
    assert start["type"] == "volatile"
    assert start["volatile"] == "disable"
    assert start["target"] == "ninetalesalola"
    assert start["move"] == "blizzard"
    assert start["active"] is True

    ended = parse_string(
        "Milotic' s move is no longer disabledl",
        species_hints=["milotic"],
    )
    assert ended is not None
    assert ended["type"] == "volatile"
    assert ended["volatile"] == "disable"
    assert ended["target"] == "milotic"
    assert ended["active"] is False

    fallback = parse_string("Ninetales has no moves left that it can usel")
    assert fallback is not None
    assert fallback == {"type": "flavor", "kind": "no_usable_moves"}


def test_input_timeout_notice_is_distinct_from_automatic_struggle():
    timeout = parse_string(
        "The server did not receive your input, so a move was automatically chosen."
    )
    assert timeout == {"type": "flavor", "kind": "input_timeout"}

    struggle = parse_string("Ninetales used Struggle!")
    assert struggle["type"] == "move"
    assert struggle["move"] == "struggle"


def test_infestation_start_tick_and_end():
    start = parse_string(
        "Ninetales has been afflicted with an infestation by the opposing Toxapexl"
    )
    assert start is not None
    assert start["type"] == "volatile"
    assert start["volatile"] == "infestation"
    assert start["target"] == "ninetales"
    assert start["active"] is True

    tick = parse_string("Ninetales is hurt by Infestation!")
    assert tick == {"type": "flavor", "kind": "infestation_damage"}

    ended = parse_string("Incineroar was freed from Infestationl")
    assert ended is not None
    assert ended["type"] == "volatile"
    assert ended["volatile"] == "infestation"
    assert ended["target"] == "incineroar"
    assert ended["active"] is False


def test_got_burned_status():
    ev = parse_string("Victreebel got burned!")
    assert ev is not None
    assert ev["type"] == "status"
    assert ev["status"] == "brn"
    assert ev["target"] == "victreebel"


def test_flash_fire_activation_log_line():
    ev = parse_string("Ceruledge's Flash Fire boosted the power of its move!")
    assert ev is not None
    assert ev["type"] == "ability_item"
    assert ev["subtype"] == "ability"
    assert ev["name_id"] == "flashfire"
    assert ev["holder"] == "ceruledge"


def test_flash_fire_fire_type_moves_rose_line():
    ev = parse_string("The power of Ceruledge's Fire-type moves rose!")
    assert ev is not None
    assert ev["type"] == "ability_item"
    assert ev["name_id"] == "flashfire"
    assert ev["holder"] == "ceruledge"
    # Live OCR from the champions run.
    ev2 = parse_string("The pover of Ceruledge's Fire-type moves rosel")
    assert ev2 is not None
    assert ev2["name_id"] == "flashfire"
    assert ev2["holder"] == "ceruledge"

    ev3 = parse_string(
        "The pover of Ceruledge's Fire-type moves rosel",
        species_hints=["ceruledge", "sinistcha"],
    )
    assert ev3 is not None
    assert ev3["name_id"] == "flashfire"


def test_generic_exerting_ability_template():
    ev = parse_string(
        "The opposing Corviknight is exerting its pressurel",
        species_hints=["corviknight"],
    )
    assert ev is not None
    assert ev["type"] == "ability_item"
    assert ev["holder"] == "corviknight"
    assert ev["name_id"] == "pressure"
    assert ev["is_opponent"] is True


def test_fairy_aura_activation_with_live_ocr_word_reordering():
    ev = parse_string(
        "Floette is radiating a aural fairy",
        species_hints=["floetteeternal"],
    )
    assert ev is not None
    assert ev["type"] == "ability_item"
    assert ev["subtype"] == "ability"
    assert ev["holder"] == "floette"
    assert ev["name_id"] == "fairyaura"


def test_prebattle_team_instruction_is_informational():
    ev = parse_string("Check your battle Ieam, then stant")
    assert ev == {"type": "flavor", "kind": "prebattle_instruction"}


def test_reordered_move_line_recovers_subject_and_move():
    ev = parse_string("Camerupt Heat Wavel used")
    assert ev is not None
    assert ev["type"] == "move"
    assert ev["user"] == "camerupt"
    assert ev["move"] == "heatwave"
    assert ev["move_name"] == "Heatwave"


def test_instruct_follow_line_preserves_both_identities():
    ev = parse_string(
        "The opposing Primarina followed the opposing Oranguru's instructions!"
    )
    assert ev == {
        "type": "flavor",
        "kind": "instruct_followed",
        "target": "primarina",
        "target_name": "Primarina",
        "source": "oranguru",
        "source_name": "Oranguru",
        "is_opponent": True,
        "source_is_opponent": True,
    }


def test_ocr_stat_drop_adverb_after_verb():
    # OCR reorders adverb after the verb and triples the "l" in "fell".
    ev = parse_string("Ceruledge's Speed felll harshly")
    assert ev is not None
    assert ev["type"] == "stat_boost"
    assert ev["stats"] == ["spe"]
    assert ev["amount"] == -2
    assert ev["target"] == "ceruledge"


def test_encore_must_do_line():
    ev = parse_string("Ceruledge must do an encorel")
    assert ev is not None
    assert ev["type"] == "volatile"
    assert ev["volatile"] == "encore"
    assert ev["active"] is True
    assert ev["target"] == "ceruledge"


def test_poison_tick_flavor():
    ev = parse_string("Ceruledge was hurt by its poisoningl")
    assert ev is not None
    assert ev["type"] == "flavor"
    assert ev["kind"] == "status_damage"


def test_toxic_spikes_side_condition():
    ev = parse_string(
        "Toxic Spikes were scattered on the ground around the opposing team!"
    )
    assert ev is not None
    assert ev["type"] == "side_condition"
    assert ev["condition"] == "toxicspikes"
    assert ev["is_opponent"] is True
    assert ev["active"] is True

    noisy = parse_string(
        "Toxic spikes were scattered on the ground all around your sidel"
    )
    assert noisy is not None
    assert noisy["condition"] == "toxicspikes"
    assert noisy["is_opponent"] is False


def test_trick_room_field_effect():
    ev = parse_string("The opposing Chesnaught twisted the dimensions!")
    assert ev is not None
    assert ev["type"] == "field_effect"
    assert ev["effect"] == "trick_room"
    assert ev["active"] is True


def test_sentout_ocr_line():
    ev = parse_string("Veggie sentout Chesnaught", species_hints=["chesnaught"])
    assert ev is not None
    assert ev["type"] == "sent_out"
    assert ev["species"][0] == "chesnaught"


def test_burn_tick_scrambled_ocr():
    ev = parse_string("The opposing Politoed was by its burn! hurt")
    assert ev is not None
    assert ev["type"] == "flavor"
    assert ev["kind"] == "status_damage"
    assert ev["target"] == "politoed"
    assert ev["is_opponent"] is True


def test_burn_tick_ze_opposing():
    ev = parse_string("Ze opposing Politoed was hurt by its burn!")
    assert ev is not None
    assert ev["kind"] == "status_damage"
    assert ev["target"] == "politoed"


def test_fly_vanished_instantly():
    ev = parse_string("The opposing Dragapult vanished instantlyl")
    assert ev is not None
    assert ev["type"] == "volatile"
    assert ev["volatile"] == "fly"
    assert ev["target"] == "dragapult"


def test_sent_out_missing_trainer_prefix():
    ev = parse_string(
        "sent out Charizard the Teenyl pierre",
        species_hints=["charizard", "toucannon"],
    )
    assert ev is not None
    assert ev["type"] == "sent_out"
    assert ev["species"] == ["charizard"]
    assert ev["is_opponent"] is True


def test_trace_ability_copy():
    ev = parse_string(
        "The opposing Gardevoir traced Sinistcha's Hospitality!",
        species_hints=["gardevoir", "sinistcha"],
    )
    assert ev is not None
    assert ev["type"] == "ability_item"
    assert ev["name_id"] == "hospitality"
    assert ev["holder"] == "gardevoir"


def test_live_belly_drum_result_sets_attack_to_maximum():
    ev = parse_string(
        "The opposing Snorlax cut its own HP and maximized its Attack!"
    )
    assert ev == {
        "type": "stat_boost",
        "target": "snorlax",
        "target_name": "Snorlax",
        "is_opponent": True,
        "stats": ["atk"],
        "amount": 0,
        "set_to": 6,
        "source": "belly_drum",
    }


def test_live_noop_self_thaw_protect_and_battle_timer_noise():
    asleep = parse_string("The opposing Snorlax is already asleepk")
    assert asleep == {"type": "flavor", "kind": "status_noop"}

    thaw = parse_string("Incineroar' s Flare Blitz melted the icel")
    assert thaw is not None
    assert thaw["type"] == "status"
    assert thaw["target"] == "incineroar"
    assert thaw["status"] == ""

    protected = parse_string(
        "The opposing rarigiraf protetted itselfV",
        species_hints=["farigiraf"],
    )
    assert protected is not None
    assert protected["type"] == "protect"
    assert protected["target"] == "farigiraf"

    expired = parse_string("Your time has run outl")
    assert expired == {"type": "flavor", "kind": "battle_time_expired"}


def test_hospitality_heal_flavor():
    ev = parse_string("Sinistcha's Hospitality restored Ceruledge's HP!")
    assert ev is not None
    assert ev["type"] == "flavor"
    assert ev["kind"] == "hospitality"


def test_avoid_attack_flavor():
    ev = parse_string("The opposing Dragapult avoided the attack!")
    assert ev is not None
    assert ev["type"] == "flavor"
    assert ev["kind"] == "avoid"
    assert ev["target"] == "dragapult"


def test_berry_lessened_damage_flavor():
    ev = parse_string("Ceruledge's Colbur Berry lessened the damage it tookl")
    assert ev is not None
    assert ev["type"] == "flavor"
    assert ev["kind"] == "item_reduce"
    assert ev["target"] == "ceruledge"
    assert ev["item_name"] == "Colbur Berry"
    assert ev["item"] == "colburberry"


def test_protect_fail_bare_and_subject():
    assert parse_string("But it failed!") == {"type": "protect_fail"}
    assert parse_string("But it failedl") == {"type": "protect_fail"}
    ev = parse_string("Ceruledge couldn't protect itself!")
    assert ev == {
        "type": "protect_fail",
        "target": "ceruledge",
        "target_name": "Ceruledge",
        "is_opponent": False,
    }
    ev2 = parse_string("The opposing Azumarill failed to protect!")
    assert ev2["type"] == "protect_fail"
    assert ev2["target"] == "azumarill"
    assert ev2["is_opponent"] is True


def test_live_capture_spaced_possessive_and_reordered_special_stat():
    drop = parse_string(
        "Ninetales' s Attack fell!",
        species_hints=["ninetalesalola"],
    )
    assert drop is not None
    assert drop["type"] == "stat_boost"
    assert drop["target"] == "ninetalesalola"
    assert drop["stats"] == ["atk"]
    assert drop["amount"] == -1

    competitive = parse_string(
        "Milotic' s Atk rose sharplyl Sp",
        species_hints=["milotic"],
    )
    assert competitive is not None
    assert competitive["type"] == "stat_boost"
    assert competitive["target"] == "milotic"
    assert competitive["stats"] == ["spa"]
    assert competitive["amount"] == 2


def test_live_capture_switch_out_templates():
    withdrew = parse_string("elpanadero withdrew Blastoise!")
    assert withdrew == {
        "type": "switch_out",
        "target": "blastoise",
        "target_name": "Blastoise",
        "is_opponent": True,
    }

    reordered = parse_string(
        "withdrew Pelipperl chanty",
        species_hints=["pelipper"],
    )
    assert reordered == {
        "type": "switch_out",
        "target": "pelipper",
        "target_name": "Pelipper",
        "is_opponent": True,
    }

    returned = parse_string("The opposing Basculegion went back to Trainer!")
    assert returned["type"] == "switch_out"
    assert returned["target"] == "basculegion"
    assert returned["is_opponent"] is True

    dragged = parse_string("The opposing Garchomp was dragged outl")
    assert dragged == {
        "type": "switch_out",
        "target": "garchomp",
        "target_name": "Garchomp",
        "is_opponent": True,
        "forced": True,
    }

    knocked = parse_string(
        "The opposing Tyranitar knocked off Sinistcha's Kasib Berryl"
    )
    assert knocked["type"] == "item_lost"
    assert knocked["target"] == "sinistcha"
    assert knocked["is_opponent"] is False
    assert knocked["item"] == "kasibberry"


def test_live_capture_persistent_field_and_status_messages():
    tailwind = parse_string("A tailwind started on the opposing sidel blowing")
    assert tailwind == {
        "type": "side_condition",
        "condition": "tailwind",
        "is_opponent": True,
        "active": True,
    }
    assert parse_string("The sandstorm subsided.") == {
        "type": "weather",
        "weather": "",
    }
    sleep = parse_string("The opposing Machamp is fast asleep.")
    assert sleep["type"] == "status"
    assert sleep["target"] == "machamp"
    assert sleep["status"] == "slp"


def test_live_capture_informational_messages_are_acknowledged():
    cases = (
        "Sinistcha became the center of attention!",
        "Ceruledge is buffeted by the sandstorm!",
        "The opposing Incineroar had its energy drained!",
        "The opposing Incineroar flinched and couldn't move!",
        "The opposing Aggron is overflowing with space power!",
        "Milotic's HP is full!",
        "It's extremely effective on Ninetales!",
        "Pointed stones float in the air on your sidel",
        "Milotic was seededl",
        "Ceruledge's health is sapped by Leech Seedl",
        "Wide Guard now protects the opposing sidel",
        "The opposing Greninja transformed into the Grass typel",
        "Milotic drank down all the matcha that Sinistcha madel",
    )
    for text in cases:
        event = parse_string(text)
        assert event is not None, text
        assert event["type"] == "flavor", text


def test_latest_capture_mold_breaker_and_stat_drop_ocr():
    ability = parse_string("The opposing Basculegion breaks the moldl")
    assert ability == {
        "type": "ability_item",
        "subtype": "ability",
        "holder": "basculegion",
        "holder_name": "Basculegion",
        "is_opponent": True,
        "name": "Mold Breaker",
        "name_id": "moldbreaker",
    }
    drop = parse_string(
        "eruledge's Sp Def telll",
        species_hints=["ceruledge"],
    )
    assert drop is not None
    assert drop["type"] == "stat_boost"
    assert drop["target"] == "ceruledge"
    assert drop["stats"] == ["spd"]
    assert drop["amount"] == -1


def test_latest_capture_spread_stat_changes_keep_every_target():
    allies = parse_string(
        "Sinistcha and Milotic' s Attack felll",
        species_hints=["sinistcha", "milotic"],
    )
    assert allies is not None
    assert [target["target"] for target in allies["targets"]] == ["sinistcha", "milotic"]
    assert all(target["is_opponent"] is False for target in allies["targets"])

    opponents = parse_string(
        "The opposing Garchomp and the opposing Scovillain's accuracy felll",
        species_hints=["garchomp", "scovillain"],
    )
    assert opponents is not None
    assert [target["target"] for target in opponents["targets"]] == [
        "garchomp",
        "scovillain",
    ]
    assert all(target["is_opponent"] is True for target in opponents["targets"])


def test_shadow_capture_spread_attack_yell_is_fell():
    event = parse_string(
        "Floette and Milotic's Attack Yelll",
        species_hints=["floetteeternal", "milotic"],
    )
    assert event is not None
    assert event["type"] == "stat_boost"
    assert event["stats"] == ["atk"]
    assert event["amount"] == -1
    assert [target["target"] for target in event["targets"]] == [
        "floetteeternal",
        "milotic",
    ]


def test_shadow_capture_omni_diag_is_mega_stone_activation():
    event = parse_string(
        "Floette's Floettite is reacting to Clams's Omni Diagl",
        species_hints=["floetteeternal"],
    )
    assert event is not None
    assert event["type"] == "mega_evolve"
    assert event["target"] == "floetteeternal"
    assert event["stone_id"] == "floettite"


def test_battle_info_status_label_is_informational():
    assert parse_string("Poisoned") == {
        "type": "flavor",
        "kind": "status_ui_label",
    }


def test_latest_live_capture_noisy_faint_and_reordered_spa_drop():
    faint = parse_string(
        "Ninetale_Aalintedl",
        species_hints=["ninetalesalola"],
    )
    assert faint is not None
    assert faint["type"] == "faint"
    assert faint["target"] == "ninetalesalola"

    drop = parse_string(
        "The opposing Gholdengo's Atk harshly felll Sp:",
        species_hints=["gholdengo"],
    )
    assert drop is not None
    assert drop["type"] == "stat_boost"
    assert drop["target"] == "gholdengo"
    assert drop["is_opponent"] is True
    assert drop["stats"] == ["spa"]
    assert drop["amount"] == -2


def test_latest_live_capture_mechanic_flavor_lines_are_acknowledged():
    assert parse_string("Your side is too nervous to eat Berries!") == {
        "type": "flavor",
        "kind": "ability_effect",
    }
    assert parse_string(
        "The opposing Ceruledge is hoping to take its attacker down with it!"
    ) == {"type": "flavor", "kind": "battle_message"}


def test_latest_live_capture_noisy_omni_ring_activation():
    event = parse_string(
        "The opposing Greninja's Greninjite is reacting to Omni Ringl gamre' s",
        species_hints=["greninja"],
    )
    assert event is not None
    assert event["type"] == "mega_evolve"
    assert event["target"] == "greninja"
    assert event["is_opponent"] is True


def test_live_canary_ninetales_move_subject_typo():
    event = parse_string(
        "NineraTes used Icy Wind",
        species_hints=["ninetalesalola"],
        move_hints=["icywind"],
    )
    assert event is not None
    assert event["type"] == "move"
    assert event["user"] == "ninetalesalola"
    assert event["move"] == "icywind"


def test_latest_live_canary_faint_and_protect_typos():
    faint = parse_string("Incineroar fantedl", species_hints=["incineroar"])
    assert faint is not None
    assert faint["type"] == "faint"
    assert faint["target"] == "incineroar"

    protect = parse_string(
        "The opposing Gardevoir protected itsem",
        species_hints=["gardevoir"],
    )
    assert protect is not None
    assert protect["type"] == "protect"
    assert protect["target"] == "gardevoir"
    assert protect["is_opponent"] is True


def test_live_capture_popup_holder_snaps_leading_icon_junk():
    from src.cv_bridge.battle_log_parser import parse_ability_item_popup

    event = parse_ability_item_popup(
        "Y Ninetales's Snow Warning",
        banner_side="left",
        species_hints=["ninetalesalola"],
    )
    assert event is not None
    assert event["holder"] == "ninetalesalola"
    assert event["name_id"] == "snowwarning"
    assert event["is_opponent"] is False


def test_latest_live_capture_terrain_and_rest_state_messages():
    assert parse_string("The battlefield got weird!") == {
        "type": "terrain",
        "terrain": "psychicterrain",
    }
    assert parse_string("The weirdness disappeared from the battlefieldl") == {
        "type": "terrain",
        "terrain": "",
    }
    assert parse_string("An electric current ran across the battlefieldl") == {
        "type": "terrain",
        "terrain": "electricterrain",
    }
    assert parse_string("Psychic Terrain") is None
    assert parse_string("Indeedee is protected by the Psychic Terrain!") is None
    assert parse_string("If the user is under the effect of Psychic Terrain, this move's power is boosted.") is None
    sleep = parse_string("The opposing Snorlax slept and restored its HPI")
    assert sleep is not None
    assert sleep["type"] == "status"
    assert sleep["target"] == "snorlax"
    assert sleep["is_opponent"] is True
    assert sleep["status"] == "slp"


def test_latest_live_capture_informational_messages_are_acknowledged():
    expected = {
        "Milotic couldn't move because it's paralyzedl": "fully_paralyzed",
        "It's a one-hit KO!": "one_hit_ko",
        "The opposing Raichu can act faster than normal,": "ability_effect",
        "Ceruledge is about to be attacked by its Colbur Berryl": "item_activation",
        "Sinistcha is about to be attacked by its Kasib Berryl": "item_activation",
    }
    for text, kind in expected.items():
        event = parse_string(
            text,
            species_hints=["milotic", "raichu", "ceruledge", "sinistcha"],
        )
        assert event is not None, text
        assert event["type"] == "flavor", text
        assert event["kind"] == kind, text


def test_live_shadow_helping_hand_and_interruption_subjects_are_resolved():
    helping = parse_string("Farigiraf is ready to help Blastoise!")
    assert helping == {
        "type": "flavor",
        "kind": "helping_hand_target",
        "user": "farigiraf",
        "user_name": "Farigiraf",
        "is_opponent": False,
        "target": "blastoise",
        "target_name": "Blastoise",
        "target_is_opponent": False,
    }

    flinch = parse_string("The opposing Scovillain flinched and couldn't move!")
    assert flinch["kind"] == "flinch"
    assert flinch["target"] == "scovillain"
    assert flinch["is_opponent"] is True

    paralysis = parse_string("Milotic couldn't move because it's paralyzed!")
    assert paralysis["kind"] == "fully_paralyzed"
    assert paralysis["target"] == "milotic"
    assert paralysis["is_opponent"] is False
