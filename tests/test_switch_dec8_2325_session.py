"""Dec 8 23:25 live session (logs/switch_live/20261208_232547, Registeel team, v3): battle count, Encore and
turn evidence."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from src.cv_bridge.perception import PerceptionModule
from src.cv_bridge.switch_state_machine import PartyRowObservation

_spec = importlib.util.spec_from_file_location("_sm_tests_dec8", Path(__file__).parent / "test_switch_state_machine.py")
_smt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_smt)
_obs, _own, _opp, _alt_team_sm, _spy_policy_lines = (
    _smt._obs, _smt._own, _smt._opp, _smt._alt_team_sm, _smt._spy_policy_lines,
)

B5_ENEMY = ["heatran", "rillaboom", "sneasler", "froslass", "whimsicott", "regieleki"]
SEL = ["registeel", "raichu", "incineroar", "basculegion"]


def _part(cand: dict, idx: int) -> str:
    return cand["human"].split("|")[idx].strip()


def _start(sm, enemy, leads=("registeel", "raichu")):
    for t in (10.0, 11.0):
        sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=enemy, tp_own_sel=SEL))
    names = " and ".join(sm.own_by_id[s].species for s in leads)
    sm.ingest(_obs(20.0, "ANIMATION", log_text=f"Go! {names}!"))


def _menu(sm, t, own_a, own_b, opp_a=("heatran", 100.0), opp_b=("whimsicott", 100.0)):
    return sm.ingest(_obs(
        t, "TURN_DECISION",
        own_a=_own(0, *own_a), own_b=_own(1, *own_b),
        opp_a=_opp(0, *opp_a), opp_b=_opp(1, *opp_b),
    ))


def _logs(sm, t, lines):
    for i, ln in enumerate(lines):
        sm.ingest(_obs(t + i, "ANIMATION", log_text=ln))


def test_preview_prompt_tolerates_live_ocr_garbles():
    """The bring-4 "Done" frames read "Select 4 Polemon to send iito battle." / "Select 4Rokemon to sexd into
    battle:"; missing them made the frame a party screen and the next preview frame a new battle (b01->b02)."""
    ok = PerceptionModule._is_team_preview_prompt
    assert ok("Select 4 Polemon to send iito battle.")
    assert ok("Select 4Rokemon to sexd into battle:")
    assert ok("Selec4 Pokemon tosend into battle:")
    for other in ("What will Rillaboom do?", "Choose a Pokemon to switch in", "Battle Info", "Waiting for opponent..."):
        assert not ok(other)


def test_party_screen_between_previews_does_not_start_a_new_battle():
    _entry, sm, _adv = _alt_team_sm()
    for t in (190.6, 191.9):
        sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=B5_ENEMY, tp_own_sel=SEL))
    idx = sm.battle_index
    sm.ingest(_obs(212.6, "PARTY_SCREEN", party_rows=[PartyRowObservation(1, "registeel", 187, 187)]))
    assert not sm.in_battle
    sm.ingest(_obs(213.2, "TEAM_PREVIEW", tp_enemy=B5_ENEMY, tp_own_sel=SEL))
    assert sm.battle_index == idx


def test_encore_locks_raichu_into_fake_out_then_clears_on_switch():
    """B5 T2: Whimsicott Encored Raichu into Fake Out (it failed); T3 advice was still Zap Cannon."""
    _entry, sm, adv = _alt_team_sm()
    fed = _spy_policy_lines(adv)
    _start(sm, B5_ENEMY)
    _menu(sm, 30.0, ("registeel", 187, 187), ("raichu", 167, 167))
    _logs(sm, 40.0, ["Raichu used Fake Out!", "The opposing Heatran protected itself!"])
    _menu(sm, 60.0, ("registeel", 187, 187), ("raichu", 167, 167))
    _logs(sm, 70.0, [
        "The opposing Whimsicott used Encore!", "Raichu must do an encore!", "Raichu used Fake Out!", "But it failed!",
    ])
    _menu(sm, 90.0, ("registeel", 187, 187), ("raichu", 167, 167))
    assert sm.turn == 3
    assert sm.own_encore["raichu"]["move"] == "fakeout"
    assert sm.to_public_dict()["own_actives"][1]["encore_move"] == "Fake Out"
    rec = adv.recommend(sm, _entry.packed_team, "TURN_DECISION", top_k=400)
    assert rec["ok"]
    raichu_parts = {_part(c, 1) for c in rec["candidates"]}
    assert "Raichu: Struggle" in raichu_parts
    assert any(p.startswith("Raichu: Switch") for p in raichu_parts)
    assert all(p.startswith(("Raichu: Struggle", "Raichu: Switch")) for p in raichu_parts)
    assert any(ln == "|-start|p1b: Raichu|Encore" for ln in fed)

    _logs(sm, 100.0, ["Raichu, come back!", "Go! Incineroar!"])
    _menu(sm, 120.0, ("registeel", 187, 187), ("incineroar", 202, 202))
    assert "raichu" not in sm.own_encore


def test_encore_into_protect_end_line_can_only_use_and_fallback_expiry():
    """B5 T5-T8 and T9-T11: Registeel Encored into Protect while the advice said Iron Defense; T16-T18
    "Registeel can only use Iron Defense" while the advice said Body Press."""
    _entry, sm, adv = _alt_team_sm()
    _start(sm, B5_ENEMY)
    _menu(sm, 30.0, ("registeel", 187, 187), ("raichu", 167, 167))
    _logs(sm, 40.0, ["Registeel used Protect!", "Registeel protected itself!"])
    _menu(sm, 60.0, ("registeel", 187, 187), ("raichu", 167, 167))
    _logs(sm, 70.0, ["The opposing Whimsicott used Encore!", "Registeel must do an encore!", "Registeel used Protect!",
                     "But it failed!"])
    _menu(sm, 90.0, ("registeel", 187, 187), ("raichu", 167, 167))
    assert sm.own_encore["registeel"]["move"] == "protect"
    rec = adv.recommend(sm, _entry.packed_team, "TURN_DECISION", top_k=400)
    reg_parts = {_part(c, 0) for c in rec["candidates"]}
    assert reg_parts <= {"Registeel: Protect"} | {p for p in reg_parts if p.startswith("Registeel: Switch")}

    _logs(sm, 100.0, ["Registeel used Protect!", "Registeel protected itself!", "Registeel ended its encore!"])
    _menu(sm, 120.0, ("registeel", 187, 187), ("raichu", 167, 167))
    assert "registeel" not in sm.own_encore

    # Only the menu message: "Registeel can only use Iron Defense!" (no Encore line read).
    _logs(sm, 130.0, ["Registeel used Iron Defense!", "Registeel's Defense rose sharply!"])
    _menu(sm, 150.0, ("registeel", 187, 187), ("raichu", 167, 167))
    sm.ingest(_obs(152.0, "ANIMATION", log_text="Registeel can only use Iron Defensel"))
    assert sm.own_encore["registeel"]["move"] == "irondefense"
    start = sm.turn
    t = 160.0
    while sm.turn < start + 4:
        _logs(sm, t, [f"Raichu used Protect! {sm.turn}", "Raichu protected itself!"])
        _menu(sm, t + 20.0, ("registeel", 187, 187), ("raichu", 167, 167))
        t += 30.0
    assert "registeel" not in sm.own_encore


def test_taunt_and_disable_lock_out_moves():
    _entry, sm, _adv = _alt_team_sm()
    _start(sm, B5_ENEMY)
    _menu(sm, 30.0, ("registeel", 187, 187), ("raichu", 167, 167))
    _logs(sm, 40.0, ["Registeel fell for the taunt!", "Registeel's Body Press was disabled!"])
    assert sm.own_move_locked_out("registeel", "irondefense")
    assert sm.own_move_locked_out("registeel", "protect")
    assert sm.own_move_locked_out("registeel", "bodypress")
    assert not sm.own_move_locked_out("registeel", "heavyslam")
    _logs(sm, 50.0, ["Registeel shook off the taunt!", "Registeel's move is no longer disabled!"])
    assert not sm.own_move_locked_out("registeel", "irondefense")
    assert not sm.own_move_locked_out("registeel", "bodypress")


def test_junk_log_from_move_info_panel_does_not_advance_turn():
    """B5 1884-1914 s: the move-info panel was read as the log "Ui Cvciy"; the turn advanced with no battle
    message, Incineroar's first turn no longer allowed Fake Out and the advice flipped to Flare Blitz."""
    _entry, sm, _adv = _alt_team_sm()
    _start(sm, B5_ENEMY, leads=("registeel", "incineroar"))
    _menu(sm, 30.0, ("registeel", 187, 187), ("incineroar", 202, 202))
    turn = sm.turn
    on_field = dict(sm.own_turns_on_field)
    sm.ingest(_obs(31.3, "MOVE_SELECTION"))
    sm.ingest(_obs(50.2, "TURN_DECISION", own_a=_own(0, "registeel", 187, 187), own_b=_own(1, "incineroar", 202, 202),
                   opp_a=_opp(0, "heatran", 100.0), opp_b=_opp(1, "whimsicott", 100.0)))
    sm.ingest(_obs(51.2, "ANIMATION", log_text="Ui Cvciy"))
    _menu(sm, 54.3, ("registeel", 187, 187), ("incineroar", 202, 202))
    assert sm.turn == turn
    assert sm.own_turns_on_field == on_field


def test_move_list_frame_after_replacement_still_starts_next_turn():
    """B6 3077-3091 s: after Basculegion's forced replacement one move-list frame came before the command menu,
    the turn did not advance, and the counter stayed one behind for the rest of the battle."""
    _entry, sm, _adv = _alt_team_sm()
    _start(sm, ["golisopod", "archaludon", "heatran", "annihilape", "incineroar", "sableye"],
           leads=("registeel", "basculegion"))
    _menu(sm, 30.0, ("registeel", 187, 187), ("basculegion", 195, 195), ("sableye", 48.0), ("annihilape", 28.0))
    turn = sm.turn
    _logs(sm, 40.0, ["The opposing Annihilape used Rage Fist!", "Basculegion fainted!"])
    sm.ingest(_obs(60.0, "PARTY_SCREEN", party_rows=[
        PartyRowObservation(1, "registeel", 176, 187),
        PartyRowObservation(2, "basculegion", 0, 195),
        PartyRowObservation(3, "incineroar", 196, 202),
        PartyRowObservation(4, "raichu", 0, 167),
    ]))
    _logs(sm, 64.0, ["Go! Incineroar!", "The opposing Annihilape and the opposing Incineroar's Attack fell!"])
    sm.ingest(_obs(71.0, "MOVE_SELECTION"))
    _menu(sm, 73.7, ("registeel", 176, 187), ("incineroar", 196, 202), ("incineroar", 72.0), ("annihilape", 13.0))
    assert sm.turn == turn + 1
