"""Unit tests for the Nintendo Switch 1.3.0 live shadow advisor."""
from __future__ import annotations

import json
from pathlib import Path

from src.cv_bridge.switch_live_advisor import (
    DEFAULT_DEX_PATH,
    DEFAULT_TEAM_PATH,
    SwitchBattleMemory,
    SwitchPolicyAdvisor,
    load_own_team_from_export,
)
from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro


def test_load_own_team_matches_showdown_and_pikapro():
    specs, packed = load_own_team_from_export(DEFAULT_TEAM_PATH, DEFAULT_DEX_PATH)
    assert len(specs) == 6
    by_id = {m.species_id: m for m in specs}
    assert by_id["regice"].max_hp == 187 and by_id["regice"].is_choice_item is True
    assert by_id["rillaboom"].max_hp == 199
    assert by_id["heatran"].max_hp == 197
    assert by_id["sneasler"].max_hp == 176
    assert by_id["primarina"].max_hp == 187
    assert by_id["froslass"].max_hp == 151 and by_id["froslass"].can_mega is True

    pk = load_pikapro()
    assert pk.validate(packed, FORMAT) == []


def test_battle_memory_tracks_mega_field_and_top3_recommendations():
    specs, packed = load_own_team_from_export(DEFAULT_TEAM_PATH, DEFAULT_DEX_PATH)
    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))
    mem = SwitchBattleMemory(specs, dex)

    mem.update_teampreview(10.0, ["scizor", "froslass", "basculegion", "garchomp", "incineroar", "rillaboom"])
    mem.update_teampreview(11.0, ["scizor", "froslass", "basculegion", "garchomp", "incineroar", "rillaboom"])

    advisor = SwitchPolicyAdvisor()
    tp_rec = advisor.recommend(mem, packed, "TEAM_PREVIEW", top_k=3)
    assert tp_rec["ok"] is True
    assert len(tp_rec["candidates"]) == 3
    assert tp_rec["candidates"][0]["human"].startswith("Leads:")

    # Turn 1: Mega available
    mem.update_active_slots(
        20.0,
        "TURN_DECISION",
        {
            "player_slot_a": {"species_id": "froslass", "raw_species_id": "froslass", "hp": 151, "max_hp": 151},
            "player_slot_b": {"species_id": "sneasler", "raw_species_id": "sneasler", "hp": 176, "max_hp": 176},
            "opp_slot_a": {"species_id": "garchomp", "raw_species_id": "garchomp", "hp_percent": 100.0},
            "opp_slot_b": {"species_id": "incineroar", "raw_species_id": "incineroar", "hp_percent": 100.0},
        },
    )
    t1_rec = advisor.recommend(mem, packed, "TURN_DECISION", top_k=3)
    assert t1_rec["ok"] is True
    assert len(t1_rec["candidates"]) == 3

    # Mega Evolution detected via Froslass Snow Warning popup -> Mega locked on Turn 2
    mem.update_log_and_popups(
        25.0,
        "It started to snow!",
        [{"text": "Froslass's Snow Warning", "is_opponent": False, "key": "left:fsw"}],
    )
    assert mem.own_mega_used is True
    assert mem.weather == "Snow"

    t2_rec = advisor.recommend(mem, packed, "TURN_DECISION", top_k=3)
    assert t2_rec["ok"] is True
    assert all("mega" not in c["command"] for c in t2_rec["candidates"])


def test_field_banner_grassy_terrain_never_matches_rain():
    import numpy as np
    from src.cv_bridge.switch_live_advisor import read_switch_field_banner

    class _StubPerc:
        ocr_enabled = True
        def _ocr_crop(self, crop):
            return "Grassv Terrain" if crop.shape[1] > 200 else "5/5"

    out = read_switch_field_banner(_StubPerc(), np.zeros((1080, 1920, 3), dtype=np.uint8))
    assert out is not None
    assert out["kind"] == "terrain"
    assert out["name"] == "Grassy Terrain"
    assert out["turns_left"] == 5 and out["turns_total"] == 5


def test_fake_out_disabled_after_turn1_and_force_switch_maps_canonical_slots():
    specs, packed = load_own_team_from_export(DEFAULT_TEAM_PATH, DEFAULT_DEX_PATH)
    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))
    mem = SwitchBattleMemory(specs, dex)
    advisor = SwitchPolicyAdvisor()
    mem.update_teampreview(1.0, ["terrakion", "charizard", "regidrago", "rillaboom", "basculegion", "whimsicott"])
    mem.update_teampreview(2.0, ["terrakion", "charizard", "regidrago", "rillaboom", "basculegion", "whimsicott"])
    mem.own_brought = ["froslass", "rillaboom", "heatran", "regice"]

    # Turn 1 active -> animation -> Turn 2 active: Rillaboom stays on field -> Fake Out disabled!
    mem.prev_state = "TEAM_PREVIEW"
    mem.update_active_slots(10.0, "TURN_DECISION", {
        "player_slot_a": {"species_id": "rillaboom", "raw_species_id": "rillaboom", "hp": 199, "max_hp": 199},
        "player_slot_b": {"species_id": "heatran", "raw_species_id": "heatran", "hp": 197, "max_hp": 197},
        "opp_slot_a": {"species_id": "whimsicott", "raw_species_id": "whimsicott", "hp_percent": 100.0},
        "opp_slot_b": {"species_id": "charizard", "raw_species_id": "charizard", "hp_percent": 100.0},
    })
    assert mem.own_turns_on_field["rillaboom"] == 0
    mem.prev_state = "ANIMATION"
    mem.update_active_slots(20.0, "TURN_DECISION", {
        "player_slot_a": {"species_id": "rillaboom", "raw_species_id": "rillaboom", "hp": 163, "max_hp": 199},
        "player_slot_b": {"species_id": "heatran", "raw_species_id": "heatran", "hp": 197, "max_hp": 197},
        "opp_slot_a": {"species_id": "regidrago", "raw_species_id": "regidrago", "hp_percent": 100.0},
        "opp_slot_b": {"species_id": "charizard", "raw_species_id": "charizard", "hp_percent": 100.0},
    })
    assert mem.own_turns_on_field["rillaboom"] == 1
    t2_rec = advisor.recommend(mem, packed, "TURN_DECISION", top_k=3)
    assert t2_rec["ok"] is True
    assert all("Fake Out" not in c["human"] for c in t2_rec["candidates"])

    # Force switch with Froslass & Rillaboom fainted -> ONLY legal replacement is Regice (switch 1)!
    mem.own_fainted.update({"froslass", "rillaboom"})
    mem.own_hp["froslass"] = (0, 151)
    mem.own_hp["rillaboom"] = (0, 199)
    fs_rec = advisor.recommend(mem, packed, "FORCE_SWITCH", top_k=3)
    assert fs_rec["ok"] is True
    assert fs_rec["candidates"][0]["human"] == "Switch in: Regice"


def test_fainted_opponents_propagate_to_critic_win_estimate():
    specs, packed = load_own_team_from_export(DEFAULT_TEAM_PATH, DEFAULT_DEX_PATH)
    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))
    advisor = SwitchPolicyAdvisor()

    def _eval(fainted: set[str]) -> dict:
        mem = SwitchBattleMemory(specs, dex)
        mem.update_teampreview(1.0, ["simisear", "simipour", "simisage", "annihilape", "oranguru", "passimian"])
        mem.update_teampreview_own_selections(2.0, ["regice", "froslass", "rillaboom", "primarina"])
        mem.turn = 2
        mem.own_actives = ["regice", "froslass"]
        mem.opp_actives = ["simipour", "simisear"]
        mem.own_hp["regice"] = (168, 187)
        mem.own_hp["froslass"] = (131, 151)
        mem.own_mega_used = True
        mem.own_mega_species = "froslassmega"
        mem.weather = "Snow"
        mem.opp_fainted.update(fainted)
        for sp in fainted:
            mem.opp_hp[sp] = 0
        return advisor.recommend(mem, packed, "TURN_DECISION", top_k=3)

    rec_4v4 = _eval(set())
    rec_4v2 = _eval({"simisage", "passimian"})
    assert rec_4v4["ok"] is True and rec_4v2["ok"] is True
    # Being up 4-to-2 must substantially raise critic win estimate (matches VecEnv foe_side.fainted=0.50)
    assert rec_4v2["win_prob_pct"] > 85.0
    assert rec_4v2["win_prob_pct"] - rec_4v4["win_prob_pct"] > 35.0


def test_choice_specs_lock_disables_other_moves_until_switch_out():
    specs, packed = load_own_team_from_export(DEFAULT_TEAM_PATH, DEFAULT_DEX_PATH)
    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))
    mem = SwitchBattleMemory(specs, dex)
    advisor = SwitchPolicyAdvisor()

    mem.update_teampreview(1.0, ["simisear", "simipour", "simisage", "annihilape", "oranguru", "passimian"])
    mem.update_teampreview_own_selections(2.0, ["regice", "froslass", "rillaboom", "primarina"])
    mem.prev_state = "TEAM_PREVIEW"
    mem.update_active_slots(10.0, "TURN_DECISION", {
        "player_slot_a": {"species_id": "regice", "raw_species_id": "regice", "hp": 187, "max_hp": 187},
        "player_slot_b": {"species_id": "froslass", "raw_species_id": "froslass", "hp": 151, "max_hp": 151},
        "opp_slot_a": {"species_id": "simipour", "raw_species_id": "simipour", "hp_percent": 100.0},
        "opp_slot_b": {"species_id": "simisear", "raw_species_id": "simisear", "hp_percent": 100.0},
    })
    # EasyOCR reads trailing '!' as 'l' ("Regice used Blizzardl")
    mem.update_log_and_popups(15.0, "Regice used Blizzardl", [])
    assert mem.own_choice_locked_move.get("regice") == "blizzard"

    rec = advisor.recommend(mem, packed, "TURN_DECISION", top_k=10)
    assert rec["ok"] is True
    for c in rec["candidates"]:
        regice_part = c["human"].split("|")[0]
        assert "Ice Beam" not in regice_part
        assert "Thunderbolt" not in regice_part
        assert "Focus Blast" not in regice_part

    # Switching Regice off the field clears the Choice Specs lock
    mem.prev_state = "ANIMATION"
    mem.update_active_slots(30.0, "TURN_DECISION", {
        "player_slot_a": {"species_id": "primarina", "raw_species_id": "primarina", "hp": 187, "max_hp": 187},
        "player_slot_b": {"species_id": "froslass", "raw_species_id": "froslass", "hp": 131, "max_hp": 151},
        "opp_slot_a": {"species_id": "simipour", "raw_species_id": "simipour", "hp_percent": 100.0},
        "opp_slot_b": {"species_id": "simisear", "raw_species_id": "simisear", "hp_percent": 100.0},
    })
    assert "regice" not in mem.own_choice_locked_move


def test_own_slot_max_hp_disambiguates_mega_froslass_and_blocks_stray_mega():
    specs, _ = load_own_team_from_export(DEFAULT_TEAM_PATH, DEFAULT_DEX_PATH)
    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))
    mem = SwitchBattleMemory(specs, dex)

    mem.prev_state = "TEAM_PREVIEW"
    mem.update_active_slots(10.0, "TURN_DECISION", {
        "player_slot_a": {"species_id": "regice", "raw_species_id": "froslassmega", "hp": 187, "max_hp": 187, "name": "regice"},
        "player_slot_b": {"species_id": "primarina", "raw_species_id": "primarina", "hp": 17, "max_hp": 151, "name": "froslass"},
        "opp_slot_a": {"species_id": "simipour", "raw_species_id": "simipour", "hp_percent": 44.0},
        "opp_slot_b": {"species_id": "simisear", "raw_species_id": "simisear", "hp_percent": 48.0},
    })
    assert mem.own_actives == ["regice", "froslass"]
    assert "primarina" not in mem.own_brought
    assert mem.own_hp["froslass"] == (17, 151)
    # Stray raw_species_id='froslassmega' on Regice's slot must NOT falsely trigger own_mega_used
    assert mem.own_mega_used is False


def test_teampreview_selections_and_no_midturn_target_overlay_jump():
    import numpy as np
    from src.cv_bridge.switch_live_advisor import read_switch_teampreview_selections

    specs, _ = load_own_team_from_export(DEFAULT_TEAM_PATH, DEFAULT_DEX_PATH)
    frame = np.full((1080, 1920, 3), 80, dtype=np.uint8)
    # Paint bright white left-edge ribbons on rows 0 (Regice='1'), 1 (Rillaboom='3'), 4 (Primarina='4'), 5 (Froslass='2')
    row_digits = {0: "1", 1: "3", 4: "4", 5: "2"}
    row_ys = [(160, 265), (285, 390), (410, 515), (535, 640), (660, 765), (785, 890)]
    for r in row_digits:
        y1, y2 = row_ys[r]
        frame[y1:y2, 82:142] = 245

    call_idx = {"i": 0}
    ordered_selected = [0, 1, 4, 5]

    class _StubPerc:
        ocr_enabled = True
        def _ocr_crop(self, crop):
            r = ordered_selected[call_idx["i"]]
            call_idx["i"] += 1
            return row_digits[r]

    picked = read_switch_teampreview_selections(_StubPerc(), frame, specs)
    assert picked == ["regice", "froslass", "rillaboom", "primarina"]


def test_late_game_bring4_rejects_unbrought_altaria_ghost_and_2v1_targets_only_survivor():
    specs, packed = load_own_team_from_export(DEFAULT_TEAM_PATH, DEFAULT_DEX_PATH)
    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))
    mem = SwitchBattleMemory(specs, dex)
    advisor = SwitchPolicyAdvisor()

    mem.update_teampreview(1.0, ["maushold", "altaria", "espeon", "vaporeon", "glaceon", "quaquaval"])
    mem.update_teampreview_own_selections(2.0, ["regice", "froslass", "rillaboom", "primarina"])
    # Opponent sends out Espeon, Vaporeon, Glaceon, Quaquaval (all 4 brought slots confirmed!)
    mem.update_log_and_popups(10.0, "Malenea sent out Espeon and Vaporeon!", [])
    mem.update_log_and_popups(40.0, "The opposing Espeon fainted!", [])
    mem.update_log_and_popups(45.0, "The opposing Vaporeon fainted!", [])
    mem.update_log_and_popups(55.0, "Malenea sent out Quaquaval!", [])
    mem.update_log_and_popups(58.0, "Malenea sent out Glaceon!", [])
    mem.update_log_and_popups(90.0, "The opposing Glaceon fainted!", [])
    assert set(mem.opp_confirmed_brought) == {"espeon", "vaporeon", "glaceon", "quaquaval"}
    assert mem.opp_fainted == {"espeon", "vaporeon", "glaceon"}

    # Turn 5 (2v1): empty opp_slot_a falsely guesses Altaria via bar geometry + weak pHash,
    # while opp_slot_b is real Quaquaval 76% -> Altaria must be rejected, only Quaquaval kept!
    mem.prev_state = "ANIMATION"
    mem.update_active_slots(100.0, "TURN_DECISION", {
        "player_slot_a": {"species_id": "regice", "raw_species_id": "regice", "hp": 117, "max_hp": 187, "name": "regice"},
        "player_slot_b": {"species_id": "primarina", "raw_species_id": "primarina", "hp": 25, "max_hp": 187, "name": "primarina"},
        "opp_slot_a": {
            "species_id": "altaria",
            "raw_species_id": "altaria",
            "species_confidence": 0.33,
            "species_confidence_kind": "phash_1_minus_distance",
            "name": None,
            "hp_percent": 75.0,
            "hp_source": "enemy_bar_geometry",
        },
        "opp_slot_b": {
            "species_id": "quaquaval",
            "raw_species_id": "quaquaval",
            "species_confidence": 0.95,
            "species_confidence_kind": "cnn_probability",
            "name": "quaquaval",
            "hp_percent": 76.0,
            "hp_source": "enemy_percent_ocr",
        },
    })
    assert mem.opp_actives == ["quaquaval"]
    assert "altaria" not in mem.opp_seen_in_battle

    # Even if a bogus TURN_DECISION frame arrives with ZERO own HUD slots, opp_actives must not change
    mem.update_active_slots(105.0, "TURN_DECISION", {
        "player_slot_a": {"species_id": "unknown"},
        "player_slot_b": {"species_id": "unknown"},
        "opp_slot_a": {"species_id": "maushold", "hp_percent": 70.0},
        "opp_slot_b": {"species_id": "unknown"},
    })
    assert mem.opp_actives == ["quaquaval"]

    # 2v1 recommendation must target Quaquaval (never Altaria) with high win estimate
    mem.own_choice_locked_move["regice"] = "focusblast"
    rec = advisor.recommend(mem, packed, "TURN_DECISION", top_k=3)
    assert rec["ok"] is True
    assert rec["win_prob_pct"] > 92.0
    assert all("Altaria" not in c["human"] for c in rec["candidates"])
    assert any("Quaquaval" in c["human"] for c in rec["candidates"])

    # Battle outcome marks battle_over so post-win screens stop mutating battle state
    mem.update_log_and_popups(130.0, "You defeated Malenea!", [])
    assert mem.battle_over is True


def test_starting_on_previous_results_screen_never_blocks_next_battle_and_vivillon_canonicalizes():
    import numpy as np
    from scripts.run_switch_live_advisor import process_frame
    from src.cv_bridge.perception import PerceptionResult

    specs, packed = load_own_team_from_export(DEFAULT_TEAM_PATH, DEFAULT_DEX_PATH)
    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))
    mem = SwitchBattleMemory(specs, dex)
    advisor = SwitchPolicyAdvisor()
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)

    class _SeqPerc:
        ocr_enabled = False
        def __init__(self):
            self.step = 0
        def perceive(self, _frame):
            self.step += 1
            if self.step == 1:
                return PerceptionResult("RESULTS", 0.999, "unknown", "results_continue_switch", {}, [])
            if self.step in (2, 3):
                return PerceptionResult("TEAM_PREVIEW", 0.992, "unknown", "teampreview_done_switch", {"teampreview": {"selected": 0}}, [])
            return PerceptionResult(
                "TURN_DECISION",
                0.999,
                "doubles",
                "fight_button_switch",
                {
                    "player_slot_a": {"species_id": "rillaboom", "raw_species_id": "rillaboom", "hp": 199, "max_hp": 199},
                    "player_slot_b": {"species_id": "froslass", "raw_species_id": "froslass", "hp": 151, "max_hp": 151},
                    "opp_slot_a": {"species_id": "tyranitar", "raw_species_id": "tyranitar", "hp_percent": 100.0},
                    "opp_slot_b": {"species_id": "vivillonfancy", "raw_species_id": "vivillonfancy", "hp_percent": 100.0},
                },
                [],
            )
        def parse_team_preview(self, _frame):
            return {"enemy_team": ["tyranitar", "vivillonhighplains" if self.step == 2 else "vivillonfancy", "staraptor", "excadrill", "milotic", "gholdengo"]}
        def set_enemy_team(self, _enemies):
            pass

    perc = _SeqPerc()
    last_rk = None
    last_kf = ""
    # Step 1: Advisor launches on prior battle's RESULTS screen -> must NOT set battle_over!
    st, rec, last_rk, last_kf, _ = process_frame(blank, 0.0, perc, mem, advisor, packed, None, last_rk, last_kf)
    assert st == "RESULTS" and mem.battle_over is False
    # Steps 2-3: TEAM_PREVIEW canonicalizes Vivillon cosmetic variants cleanly
    st, rec, last_rk, last_kf, _ = process_frame(blank, 20.0, perc, mem, advisor, packed, None, last_rk, last_kf)
    st, rec, last_rk, last_kf, _ = process_frame(blank, 21.0, perc, mem, advisor, packed, None, last_rk, last_kf)
    assert mem.enemy_team == ["tyranitar", "vivillon", "staraptor", "excadrill", "milotic", "gholdengo"]
    assert rec is not None and rec["ok"] is True and rec["phase"] == "TEAM_PREVIEW"
    # Step 4: Turn 1 TURN_DECISION must emit a live recommendation (never stuck after preview!)
    st, rec, last_rk, last_kf, _ = process_frame(blank, 80.0, perc, mem, advisor, packed, None, last_rk, last_kf)
    assert st == "TURN_DECISION" and rec is not None and rec["ok"] is True
    assert mem.opp_actives == ["tyranitar", "vivillon"]

    # Also verify update_teampreview resets battle_over even if set explicitly from a finished battle
    mem.battle_over = True
    mem.update_teampreview(200.0, ["tyranitar", "vivillonfancy", "staraptor", "excadrill", "milotic", "gholdengo"])
    assert mem.battle_over is False


def test_weakness_policy_weak_armor_boosts_indeedee_faint_and_field_banner_counter_guard():
    import numpy as np
    from src.cv_bridge.switch_live_advisor import read_switch_field_banner

    # Field banner without X/5 turn counter must be rejected (prevents phantom SunnyDay None/None)
    class _NoTurnPerc:
        ocr_enabled = True
        def _ocr_crop(self, crop):
            return "Sun" if crop.shape[1] > 200 else ""

    assert read_switch_field_banner(_NoTurnPerc(), np.zeros((1080, 1920, 3), dtype=np.uint8)) is None

    specs, packed = load_own_team_from_export(DEFAULT_TEAM_PATH, DEFAULT_DEX_PATH)
    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))
    mem = SwitchBattleMemory(specs, dex)
    advisor = SwitchPolicyAdvisor()
    mem.update_teampreview(1.0, ["staraptor", "gardevoir", "indeedeef", "latios", "sneasler", "armarouge"])
    mem.update_teampreview_own_selections(2.0, ["sneasler", "froslass", "regice", "rillaboom"])
    mem.in_battle = True
    mem.turn = 2
    mem.own_actives = ["sneasler", "froslass"]
    mem.opp_actives = ["indeedeef", "armarouge"]
    mem.opp_hp["indeedeef"] = 81
    mem.opp_hp["armarouge"] = 31
    mem.terrain = "Psychic Terrain"

    # Both popups AND logs arrive (possibly repeated with trailing 'l' OCR noise) -> exact deduped stages!
    mem.update_log_and_popups(161.0, "The opposing Armarouge's Defense felll", [{"text": "Armarouge's Weak Armor", "is_opponent": True, "key": "r:wa"}])
    mem.update_log_and_popups(162.0, "The opposing Armarouge's Defense fell!", [])
    mem.update_log_and_popups(163.0, "The opposing Armarouge's Speed rose sharplyl", [])
    mem.update_log_and_popups(165.0, None, [{"text": "Armarouge's Weakness Policy", "is_opponent": True, "key": "r:wp"}])
    mem.update_log_and_popups(167.0, "The opposing Armarouge's Attack and Sp. Atk rose sharplyl", [])
    assert mem.opp_boosts["armarouge"] == {"def": -1, "spe": 2, "atk": 2, "spa": 2}
    assert mem.opp_revealed_item["armarouge"] == "Weakness Policy"
    assert mem.opp_revealed_ability["armarouge"] == "Weak Armor"

    # Multi-mon Intimidate lowers both own actives' Attack by -1
    mem.update_log_and_popups(169.0, "Sneasler and Froslass's Attack felll", [])
    assert mem.own_boosts["sneasler"]["atk"] == -1
    assert mem.own_boosts["froslass"]["atk"] == -1

    rec = advisor.recommend(mem, packed, "TURN_DECISION", top_k=3)
    assert rec["ok"] is True

    # Base-name faint matching ("The opposing Indeedee faintedl" -> marks indeedeef FNT!)
    mem.update_log_and_popups(200.0, "The opposing Indeedee faintedl", [])
    assert "indeedeef" in mem.opp_fainted
    assert mem.opp_hp["indeedeef"] == 0
