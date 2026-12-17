"""Ranked Singles on the Switch: format detection, state machine singles mode, preview picks, advisor and helper."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.cv_bridge.switch_damage_bridge import _build_snapshot_from_memory
from src.cv_bridge.switch_format import format_from_text
from src.cv_bridge.switch_live_advisor import (
    _TP_BADGE_ROWS_Y,
    _TP_BADGE_X,
    DEFAULT_DEX_PATH,
    SwitchBattleMemory,
    load_own_team_from_export,
    read_switch_teampreview_selections,
)
from src.cv_bridge.switch_singles_advisor import DEFAULT_SINGLES_CHECKPOINT, SwitchSinglesPolicyAdvisor
from src.cv_bridge.switch_state_machine import SwitchBattleStateMachine

from test_switch_state_machine import _obs, _opp, _own

ROOT = Path(__file__).resolve().parents[1]
# Fixed copy of the user's Singles export (the live file may change).
SINGLES_TEAM = """Banette (M) @ Banettite
Ability: Frisk
Level: 50
EVs: 31 HP / 25 Atk / 9 Def / 1 Spe
Adamant Nature
- Poltergeist
- Gunk Shot
- Destiny Bond
- Encore

Archaludon (M) @ Sitrus Berry
Ability: Stamina
Level: 50
EVs: 31 HP / 1 SpA / 30 SpD / 4 Spe
Modest Nature
- Draco Meteor
- Flash Cannon
- Electro Shot
- Aura Sphere

Basculegion (M) @ Rocky Helmet
Ability: Adaptability
Level: 50
EVs: 20 HP / 8 Atk / 32 Def / 6 SpD
Adamant Nature
- Wave Crash
- Last Respects
- Aqua Jet
- Endure

Swampert (M) @ Swampertite
Ability: Damp
Level: 50
EVs: 14 HP / 30 Atk / 22 Spe
Adamant Nature
- Wave Crash
- Earthquake
- Ice Punch
- Substitute

Pawmot (M) @ Focus Sash
Ability: Iron Fist
Level: 50
EVs: 32 Atk / 2 Def / 32 Spe
Jolly Nature
- Close Combat
- Ice Punch
- Mach Punch
- Revival Blessing

Pelipper (F) @ Choice Scarf
Ability: Drizzle
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Hydro Pump
- Hurricane
- Ice Beam
- U-turn
"""
ENEMY = ["sceptile", "swampert", "emboar", "kingambit", "steelix", "regigigas"]


@pytest.fixture(scope="module")
def team(tmp_path_factory):
    path = tmp_path_factory.mktemp("singles") / "singles_team.txt"
    path.write_text(SINGLES_TEAM, encoding="utf-8")
    specs, packed = load_own_team_from_export(path, DEFAULT_DEX_PATH)
    return path, specs, packed


@pytest.fixture(scope="module")
def dex():
    return json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))


def _singles_board(specs, dex) -> SwitchBattleStateMachine:
    sm = SwitchBattleStateMachine(specs, dex)
    sm.set_battle_format("singles")
    for t in (1.0, 1.5, 2.0):
        sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=ENEMY))
    sm.update_teampreview_own_selections(3.0, ["pelipper", "archaludon", "swampert"])
    for t in (10.0, 10.4, 10.8):
        sm.ingest(_obs(t, "TURN_DECISION", own_a=_own(0, "pelipper", 27, 137), opp_b=_opp(1, "swampert", 52.0)))
    return sm


def test_format_from_header_and_prompt():
    assert format_from_text("15 Single Battle") == "singles"
    assert format_from_text("Double Battle") == "doubles"
    assert format_from_text("", "Select 3 Pokémon") == "singles"
    assert format_from_text("", "Select 4 Pokémon") == "doubles"
    assert format_from_text("", "") is None


def test_export_stats_match_the_game(team):
    _, specs, _ = team
    got = {m.species_id: (m.max_hp, m.stats["atk"], m.stats["def"], m.stats["spa"], m.stats["spd"], m.stats["spe"])
           for m in specs}
    # From the in-game Stats screen.
    assert got["banette"] == (170, 176, 94, 92, 83, 86)
    assert got["archaludon"] == (196, 112, 150, 160, 115, 109)
    assert got["pelipper"] == (137, 63, 120, 147, 90, 128)


def test_singles_mode_keeps_one_plate_per_side(team, dex):
    _, specs, _ = team
    sm = _singles_board(specs, dex)
    # A phantom read on the doubles-only plates is ignored.
    sm.ingest(_obs(11.0, "TURN_DECISION", own_a=_own(0, "pelipper", 27, 137), own_b=_own(1, "banette", 170, 170),
                   opp_a=_opp(0, "kingambit", 100.0), opp_b=_opp(1, "swampert", 52.0)))
    assert sm.own_slots[0].species_id == "pelipper"
    assert not sm.own_slots[1].has_occupant
    assert not sm.opp_slots[0].has_occupant
    assert sm.opp_slots[1].species_id == "swampert"
    assert sm.own_hp["pelipper"] == (27, 137)
    assert sm.to_public_dict()["battle_format"] == "singles"


def test_auto_preview_waits_through_wrong_opening_and_team_reorder(monkeypatch, dex):
    from types import SimpleNamespace
    import scripts.run_switch_live_advisor as runner
    from scripts.eval_singles_casebook import FIXTURES, recorded_cases
    from src.cv_bridge.switch_state_machine import FrameObservation

    pool = runner.load_switch_team_pool(primary_team_path=FIXTURES / "dec11_singles_team.txt",
                                        roster_dir=None, dex_path=DEFAULT_DEX_PATH)
    order = list(pool.active.species_order)
    pool.set_active_entry(pool.active.reordered_for_preview(order[::-1], dex=dex))
    sm = SwitchBattleStateMachine(pool.active.own_specs, dex)
    foe = next(c["preview"] for _, c in recorded_cases() if c.get("missing_reflect"))
    initial = ["wigglytuff", "meowscarada", "sneasler", "regieleki", "trevenant", "golisopod"]
    perc = SimpleNamespace(set_own_team=lambda team: None, set_enemy_team=lambda team: None)
    monkeypatch.setattr(runner, "detect_switch_battle_format", lambda *a: "singles")
    def read(frame, t, *args, **kwargs):
        return FrameObservation(t, "TEAM_PREVIEW", 1, "test", tp_ally_slots=order[::-1] if t < 1 else order,
                                tp_enemy_slots=initial if t < 2 else foe, tp_selected_count=0)

    monkeypatch.setattr(runner, "extract_frame_observation", read)
    calls = []
    def recommend(mem, packed, phase, **kwargs):
        calls.append((mem.battle_format, list(mem.enemy_team), [m.species_id for m in mem.own_specs], packed))
        return dict(ok=True, phase=phase, top_command="team 513")

    for t in range(9):
        runner.process_frame_state_machine(None, t, perc, sm, None, "", None, "", format_mode="auto",
                                           singles_advisor=SimpleNamespace(recommend=recommend), singles_pool=pool)
    assert calls == [("singles", foe, order, pool.active.packed_team)]


def test_preview_pick_count_follows_the_format(team, dex):
    _, specs, _ = team
    singles = SwitchBattleStateMachine(specs, dex)
    singles.set_battle_format("singles")
    assert not singles.update_teampreview_own_selections(1.0, ["pelipper", "archaludon", "swampert", "banette"])
    assert singles.update_teampreview_own_selections(1.0, ["pelipper", "archaludon", "swampert"])
    assert singles.own_brought == ["pelipper", "archaludon", "swampert"]
    doubles = SwitchBattleMemory(specs, dex)
    assert not doubles.update_teampreview_own_selections(1.0, ["pelipper", "archaludon", "swampert"])
    assert doubles.update_teampreview_own_selections(1.0, ["pelipper", "archaludon", "swampert", "banette"])


class _NoOcr:
    ocr_enabled = False


def _ribbon_frame(rows: list[int]) -> np.ndarray:
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for r in rows:
        y1, y2 = _TP_BADGE_ROWS_Y[r]
        frame[y1:y2, _TP_BADGE_X[0]:_TP_BADGE_X[1]] = 255
    return frame


def test_preview_ribbons_read_three_in_singles(team):
    _, specs, _ = team
    frame = _ribbon_frame([1, 3, 5])  # Archaludon, Swampert, Pelipper rows
    assert read_switch_teampreview_selections(_NoOcr(), frame, specs, count=3) == ["archaludon", "swampert", "pelipper"]
    assert read_switch_teampreview_selections(_NoOcr(), frame, specs) is None  # doubles waits for 4


def test_damage_snapshot_is_singles_shaped(team, dex):
    _, specs, _ = team
    sm = _singles_board(specs, dex)
    snap, own_slots, opp_slots = _build_snapshot_from_memory(sm, sequence=1, battle_format="singles")
    assert snap.format_id.endswith("bssregmd")
    assert set(snap.actives) == {("us", "A"), ("them", "A")}
    assert snap.actives[("us", "A")] == "us:pelipper"
    assert snap.actives[("them", "A")] == "them:swampert"
    assert len(snap.brought["us"]) == 3
    assert own_slots == {"us:pelipper": 0} and opp_slots == {"them:swampert": 1}


def test_dec11_rocks_persist_on_each_side_until_removed(team, dex):
    sm = _singles_board(team[1], dex)
    for t, line in enumerate((
        "Archaludon used Stealth Rockl",
        "But it failed!",
        "Pointed stones float in the air on the sidel",
        "Pointed stones floa he opposing sidel",
    ), 12):
        sm.ingest(_obs(t, "ANIMATION", log_text=line))
    assert not (sm.own_side_conditions or sm.opp_side_conditions)
    sm.ingest(_obs(16, "ANIMATION", log_text="Pointed stones float in the air on the opposing sidel"))
    assert sm.opp_side_conditions == {"Stealth Rock"}
    assert not sm.own_side_conditions
    sm.ingest(_obs(18, "ANIMATION", log_text="Pointed stones float in the air on your sidel"))
    sm.turn += 12
    sm._advance_field_turn(100)
    assert sm.own_side_conditions == sm.opp_side_conditions == {"Stealth Rock"}
    assert all(e["turns_left"] is None and e["turns_total"] is None for e in sm.field_tracker.snapshot(sm.turn))
    snap, _, _ = _build_snapshot_from_memory(sm, sequence=1, battle_format="singles")
    for side in ("us", "them"):
        assert [e.effect_id for e in snap.field_conditions.side_conditions[side]] == ["stealthrock"]
    sm.ingest(_obs(101, "ANIMATION", log_text="The pointed stones disappeared from around your team!"))
    assert not sm.own_side_conditions
    assert sm.opp_side_conditions == {"Stealth Rock"}
    sm.ingest(_obs(103, "ANIMATION", log_text="The pointed stones disappeared from around the opposing team!"))
    assert not sm.opp_side_conditions
    # Damage is independent evidence if the original setup went unread.
    sm.ingest(_obs(120, "ANIMATION", log_text="Pointed stones into the opposing Rotoml dug"))
    sm.ingest(_obs(121, "ANIMATION", log_text="Pointed stones dug into the opposing Rotom!"))
    assert sm.opp_side_conditions == {"Stealth Rock"}
    assert len(sm.field_tracker.history) == 5


def test_dec11_reordered_harsh_drop_is_one_event_per_use(team, dex):
    sm = _singles_board(team[1], dex)
    for t, suffix in ((20, "felll harshly"), (20.6, "harshly felll"), (21.1, "felll harshly"),
                      (21.6, "harshly felll"), (63, "felll harshly")):
        sm.ingest(_obs(t, "ANIMATION", log_text=f"Pelipper's Sp. Atk {suffix}"))
        assert sm.own_boosts["pelipper"] == {"spa": -2 if t < 63 else -4}
    sm.ingest(_obs(70, "ANIMATION", log_text="The opposing Swampert's Attack rose1 sharply"))
    sm.ingest(_obs(71, "ANIMATION", log_text="The opposing Swampert's Attack sharply rose!"))
    assert sm.opp_boosts["swampert"] == {"atk": 2}


@pytest.mark.skipif(not DEFAULT_SINGLES_CHECKPOINT.exists(), reason="Singles checkpoint not built")
def test_singles_casebook_reproduces_logged_policy_and_preserves_choices(dex):
    from scripts.eval_singles_casebook import FIXTURES, build_board, recorded_cases

    advisor = SwitchSinglesPolicyAdvisor()
    specs, packed = load_own_team_from_export(FIXTURES / "dec11_singles_team.txt")
    for name, case in recorded_cases():
        choices = []
        for corrected in (False, True):
            sm = build_board(case, specs, dex, corrected=corrected)
            phase = case.get("phase", "TURN_DECISION")
            rec = advisor.recommend(sm, packed, phase, top_k=12)
            assert rec["ok"]
            assert rec["phase"] == phase
            probs = {c["command"]: c["prob"] for c in rec["candidates"]}
            choices.append(set(probs))
            if not corrected and advisor.model_param_sha256.startswith("794fda24"):
                for command, prob in case["live"].items():
                    assert probs[command] == pytest.approx(prob, abs=0.0002)
            if corrected and name == "dec11_singles" and case["battle"] == 4:
                assert "Stealth Rock" in sm.opp_side_conditions
            if corrected and case.get("missing_reflect"):
                assert sm.opp_side_conditions == {"Reflect"}
                if phase == "FORCE_SWITCH" and advisor.model_param_sha256.startswith("794fda24"):
                    assert probs["switch 1"] == pytest.approx(0.6638, abs=0.0002)
                    assert rec["top_human"] == "Switch in: Salamence"
        assert choices[0] == choices[1]


@pytest.mark.parametrize("arrival", ["dragonite", None])
def test_singles_uturn_ko_reconciles_opponent_before_replacement(dex, arrival):
    from dataclasses import replace

    from scripts.eval_singles_casebook import FIXTURES, build_board, recorded_cases
    from src.cv_bridge.switch_state_machine import FrameObservation, PartyRowObservation

    specs, _ = load_own_team_from_export(FIXTURES / "dec11_singles_team.txt")
    case = next(c for _, c in recorded_cases() if c.get("sent_out") == "dragonite")
    sm = build_board(case, specs, dex, corrected=False)
    sm.own_fainted.clear()
    sm.own_hp["baxcalibur"] = (17, 191)
    sm.opp_seen_in_battle = ["gengar", "meowscarada"]
    sm.opp_hp.pop("dragonite")
    sm.ingest(_obs(622, "ANIMATION", log_text="The opposing Meowscarada used U-turnl"))
    sm.ingest(_obs(629, "ANIMATION", log_text="Baxcalibur faintedl"))
    sm.ingest(_obs(634, "ANIMATION", log_text="The opposing Meowscarada went back to X0XI"))
    if arrival:
        sm.ingest(_obs(640, "ANIMATION", log_text="X0X sent out Dragonitel"))
    # The bar for a living reserve alone cannot establish who is active.
    party = FrameObservation(644, "PARTY_SCREEN", 1, "party", party_opp_hp_percents={2: 100, 5: 12},
                             party_rows=[PartyRowObservation(1, "baxcalibur", 0, 191),
                                         PartyRowObservation(2, "salamence", 170, 170),
                                         PartyRowObservation(3, "primarina", 187, 187)])
    partial = sm.ingest(replace(party, t_s=643.5, party_opp_hp_percents={5: 12}))
    assert partial.pending_reason == "waiting_for_opponent_replacement"
    assert not partial.should_recommend
    decision = sm.ingest(party)
    if not arrival:
        assert not decision.should_recommend and decision.clear_advice
        assert decision.pending_reason == "waiting_for_opponent_replacement"
        return
    assert decision.should_recommend and decision.recommend_phase == "FORCE_SWITCH"
    assert sm.opp_actives == [arrival]
    assert sm.opp_hp["meowscarada"] == 12 and sm.opp_hp["dragonite"] == 100
    assert sm.opp_revealed_moves["meowscarada"] == ["U-turn"]
    assert not sm.opp_revealed_moves.get("dragonite")
    assert not sm.ingest(party).should_recommend
    fade = sm.ingest(replace(party, t_s=647.5, party_rows=party.party_rows[:1]))
    assert fade.advice_status == "ready" and not fade.should_recommend


def test_mega_damage_matches_evolved_form_and_leaves_current_board_alone(dex):
    from scripts.eval_singles_casebook import FIXTURES, build_board, recorded_cases
    from src.cv_bridge.switch_damage_bridge import SwitchDamageBridge

    team_path = FIXTURES / "dec11_singles_team.txt"
    specs, _ = load_own_team_from_export(team_path)
    case = next(c for name, c in recorded_cases() if name == "dec13_singles" and c["turn"] == 5)
    sm = build_board(case, specs, dex, corrected=True)
    rec = {"ok": True, "phase": "TURN_DECISION",
           "candidates": [{"command": "move 1 mega"}, {"command": "move 1"}]}
    bridge = SwitchDamageBridge(team_path, specs, battle_format="singles")
    try:
        board = bridge.compute(sm)
        assert bridge.compute(sm, rec=rec) is board
        mega, base = [c["damage_notes"][0]["targets"][0] for c in rec["candidates"]]
        assert mega["move_type"] == "Flying" and base["move_type"] == "Normal"
        assert mega["min_hp"] > base["max_hp"]
        assert not sm.own_mega_used and not bridge.last_snapshot.mons["us:salamence"].mega_evolved.value
        sm.own_mega_species = "salamencemega"
        sm.own_mega_used = True
        evolved = next(r for r in bridge.compute(sm)["outgoing"] if r["move_id"] == "doubleedge")
        for key in ("min_hp", "max_hp", "ko", "candidate", "move_type"):
            assert mega[key] == evolved[key]
    finally:
        bridge.close()


def test_switch_targets_are_named_by_roster_position(team):
    _, specs, _ = team
    by_id = {m.species_id: m for m in specs}
    brought = [by_id["pelipper"], by_id["archaludon"], by_id["swampert"]]
    human = SwitchSinglesPolicyAdvisor._human
    # pikapro "switch N" addresses the 6-Pokémon roster: 2 is Archaludon, 6 is Pelipper.
    assert human(None, "switch 2", "TURN_DECISION", specs, brought, brought[0]) == "Pelipper: Switch → Archaludon"
    assert human(None, "switch 6", "FORCE_SWITCH", specs, brought, None) == "Switch in: Pelipper"
    assert human(None, "team 625", "TEAM_PREVIEW", specs, [], None) == "Lead: Pelipper  |  Back: Archaludon, Pawmot"
    assert human(None, "move 1", "TURN_DECISION", specs, brought, brought[0]) == "Pelipper: Hydro Pump"


@pytest.mark.skipif(not (ROOT / DEFAULT_SINGLES_CHECKPOINT).exists() and not Path(DEFAULT_SINGLES_CHECKPOINT).exists(),
                    reason="Singles checkpoint not built")
def test_singles_advisor_recommends_for_the_board(team, dex):
    _, specs, packed = team
    advisor = SwitchSinglesPolicyAdvisor()
    sm = SwitchBattleStateMachine(specs, dex)
    sm.set_battle_format("singles")
    for t in (1.0, 1.5, 2.0):
        sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=ENEMY))
    preview = advisor.recommend(sm, packed, "TEAM_PREVIEW")
    assert preview["ok"] and preview["format"] == "singles" and preview["acting_slots"] == [0]
    assert all(c["human"].startswith("Lead: ") for c in preview["candidates"])
    sm = _singles_board(specs, dex)
    turn = advisor.recommend(sm, packed, "TURN_DECISION")
    assert turn["ok"], turn.get("reason")
    names = {"Hydro Pump", "Hurricane", "Ice Beam", "U-turn"}
    for c in turn["candidates"]:
        assert c["human"].startswith("Pelipper: ")
        what = c["human"].split(": ", 1)[1]
        assert what in names or what in ("Switch → Archaludon", "Switch → Swampert"), c["human"]


@pytest.mark.skipif(not Path(DEFAULT_SINGLES_CHECKPOINT).exists(), reason="Singles checkpoint not built")
def test_forced_switch_names_the_replacement(team, dex):
    # The action name counts the 6-slot roster, the session's choice the brought three: same Pokémon, no mismatch.
    _, specs, packed = team
    advisor = SwitchSinglesPolicyAdvisor()
    sm = _singles_board(specs, dex)
    sm.own_fainted.add("pelipper")
    sm.own_hp["pelipper"] = (0, 137)
    rec = advisor.recommend(sm, packed, "FORCE_SWITCH")
    assert rec["ok"], rec.get("reason")
    assert {c["human"] for c in rec["candidates"]} <= {"Switch in: Archaludon", "Switch in: Swampert"}


def _multihit_result(move_id, notes, hits_to_ko):
    from types import SimpleNamespace

    dist = SimpleNamespace(max_hp=191, hits_to_ko=lambda rem: hits_to_ko)
    sel = SimpleNamespace(notes=(), distribution=dist, target_hp=None)
    return SimpleNamespace(notes=notes, selected=sel, move_id=move_id, status_move=False,
                           feasibility=SimpleNamespace(immune=False))


def test_multihit_damage_is_labelled_per_hit():
    from src.cv_bridge.switch_damage_bridge import multihit_ko_text

    note = ("multihit_single_hit_rolls",)
    assert multihit_ko_text(_multihit_result("iciclespear", note, (3, 4))) == "per hit · KO in 3–4 hits"
    assert multihit_ko_text(_multihit_result("iciclespear", note, (2, 2))) == "per hit · OHKO"  # 2 hits always land
    assert multihit_ko_text(_multihit_result("tripleaxel", note, (3, 3))) == "per hit · OHKO"
    assert multihit_ko_text(_multihit_result("iciclespear", note, (6, 7))) == "per hit · KO in 6–7 hits"
    assert multihit_ko_text(_multihit_result("iceshard", (), (2, 2))) is None  # single-hit move: normal label


def test_live_singles_team_is_legal():
    text = (ROOT / "teams" / "reg_md_singles_team.txt").read_text(encoding="utf-8")
    specs, packed = load_own_team_from_export(ROOT / "teams" / "reg_md_singles_team.txt", DEFAULT_DEX_PATH)
    assert len(specs) == 6 and len({m.species_id for m in specs}) == 6
    for line in text.splitlines():
        if line.startswith("EVs:"):
            points = [int(part.split()[0]) for part in line[4:].split("/")]
            assert max(points) <= 32 and sum(points) <= 66, line
