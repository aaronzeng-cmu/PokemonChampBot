"""Validate battle-log text -> event-dict parsing (incl. OCR-noise leniency)."""

from __future__ import annotations

import pytest

from src.cv_bridge.battle_log_parser import parse_string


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


def test_weather_sun():
    assert parse_string("The sunlight turned harsh!") == {"type": "weather", "weather": "sunnyday"}


def test_weather_rain_and_sand_and_snow():
    assert parse_string("It started to rain!")["weather"] == "raindance"
    assert parse_string("A sandstorm kicked up!")["weather"] == "sandstorm"
    assert parse_string("It started to snow!")["weather"] == "snowscape"
    assert parse_string("It started to Snow!")["weather"] == "snowscape"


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


def test_status_paralysis():
    ev = parse_string("The opposing Azumarill was paralyzed!")
    assert ev["type"] == "status"
    assert ev["status"] == "par"
    assert ev["is_opponent"] is True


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


def test_sent_out_single_replacement():
    ev = parse_string("Logoo sent out Drampa!")
    assert ev is not None
    assert ev["type"] == "sent_out"
    assert ev["species"] == ["drampa"]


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


def test_noop_message_returns_none():
    assert parse_string("Gyarados's Attack won't go any higher!") is None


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
