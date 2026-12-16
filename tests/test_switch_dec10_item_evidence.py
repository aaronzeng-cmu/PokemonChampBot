"""Dec 10 00:00 live session (logs/switch_live/20261210_000021, Registeel team, v3): opponent items the battle
gives away (Assault Vest, Choice Band / Specs / Scarf) and the opponent Mega log line."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from src.battle_helper.contracts import Provenance
from src.cv_bridge.opp_item_inference import ItemInference
from src.cv_bridge.switch_damage_bridge import SwitchDamageBridge, _build_snapshot_from_memory

_spec = importlib.util.spec_from_file_location("_sm_tests_dec10", Path(__file__).parent / "test_switch_state_machine.py")
_smt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_smt)
_obs, _own, _opp, _alt_team_sm, _spy_policy_lines = (
    _smt._obs, _smt._own, _smt._opp, _smt._alt_team_sm, _smt._spy_policy_lines,
)

B2_ENEMY = ["camerupt", "raichu", "rillaboom", "incineroar", "primarina", "farigiraf"]


@pytest.fixture(scope="module")
def bridge():
    entry, _sm, _adv = _alt_team_sm()
    br = SwitchDamageBridge(entry.path, entry.own_specs)
    try:
        assert br.available, br._init_error
        yield br
    finally:
        br.close()


def _start(enemy, sel, leads_line, opp_line, *, grassy=False):
    entry, sm, adv = _alt_team_sm()
    for t in (10.0, 11.0):
        sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=enemy, tp_own_sel=sel))
    sm.ingest(_obs(20.0, "ANIMATION", log_text=opp_line))
    sm.ingest(_obs(21.0, "ANIMATION", log_text=leads_line))
    if grassy:
        sm.ingest(_obs(23.0, "ANIMATION", log_text="Grass grew to cover the battlefield!"))
    return entry, sm, adv


def _decide(entry, sm, adv, bridge, t, own, opp):
    """One published TURN_DECISION: menu frames, the policy's advice, the damage bridge (marks the board)."""
    for dt in (0.0, 0.5):
        sm.ingest(_obs(t + dt, "TURN_DECISION", own_a=_own(0, *own[0]), own_b=_own(1, *own[1]),
                       opp_a=_opp(0, *opp[0]), opp_b=_opp(1, *opp[1])))
    rec = adv.recommend(sm, entry.packed_team, "TURN_DECISION", top_k=50)
    assert rec["ok"], rec
    if bridge is not None:
        bridge.clear_cache()
        bridge.compute(sm, rec=rec)
    return rec


def _logs(sm, t, lines):
    for i, ln in enumerate(lines):
        sm.ingest(_obs(t + 3.0 * i, "ANIMATION", log_text=ln))
    return t + 3.0 * len(lines)


def _notes(rec, move):
    return [t for c in rec["candidates"] for dn in c.get("damage_notes", []) if dn["move"] == move for t in dn["targets"]]


def test_b2_rillaboom_assault_vest_inferred_from_dazzling_gleam_damage(bridge):
    """B2 T1: Mega Floette's spread Dazzling Gleam took Rillaboom 100% -> 73% after the Grassy heal (~33%). Even a
    32 HP / 32 SpD Calm Rillaboom without an item takes 37-44%; with Assault Vest 30-35%. The helper kept a Life Orb
    set from a matched public team, so at T2 it showed Moonblast 72-84% (81% OHKO) on Rillaboom."""
    entry, sm, adv = _start(B2_ENEMY, ["registeel", "floetteeternal", "rillaboom", "incineroar"],
                            "Go! Registeel and Floette!", "The Trainer sent out Farigiraf and Rillaboom!", grassy=True)
    _decide(entry, sm, adv, bridge, 30.0, [("registeel", 187, 187), ("floetteeternal", 151, 151)],
            [("rillaboom", 100.0), ("farigiraf", 100.0)])
    t = _logs(sm, 40.0, [
        "Floette's Floettite is reacting to CalmMindVGC's Omni Ring!", "Floette has Mega Evolved into Mega Floette!",
        "The opposing Farigiraf used Helping Hand!", "The opposing Farigiraf is ready to help Rillaboom!",
        "The opposing Rillaboom used Fake Out!", "It's not very effective on Registeel.", "Floette used Dazzling Gleam!",
        "Registeel flinched and couldn't move!", "The opposing Rillaboom had its HP restored.",
        "The opposing Farigiraf had its HP restored.", "Registeel had its HP restored.",
    ])
    rec = _decide(entry, sm, adv, bridge, t + 5.0, [("registeel", 187, 187), ("floetteeternal", 151, 151)],
                  [("rillaboom", 73.0), ("farigiraf", 66.0)])

    ev = sm.opp_item_evidence
    assert ev.inferred_item("rillaboom").item == "Assault Vest"
    # Farigiraf's 40% from the same Gleam fits an item-less build, and Helping Hand rules Assault Vest out.
    assert ev.inferred_item("farigiraf") is None
    assert "assaultvest" in ev.ruled_out["farigiraf"]
    opp = {o["species_id"]: o for o in sm.to_public_dict()["opp_actives"]}
    assert opp["rillaboom"]["item_inferred"]["item"] == "Assault Vest"
    assert opp["farigiraf"]["items_ruled_out"] == ["Assault Vest"]

    moon = [t for t in _notes(rec, "Moonblast") if t["target_id"] == "rillaboom"]
    assert moon and all(t["max_pct"] < 60 and t["ko"] != "OHKO" and "Assault Vest" in t["candidate"] for t in moon)
    snap, _, _ = _build_snapshot_from_memory(sm, sequence=1)
    item = snap.mons["them:rillaboom"].item
    assert item.value == "Assault Vest" and item.provenance is Provenance.INFERRED


def test_revised_decision_replaces_the_turn_result_and_late_recompute_does_not_remark(bridge):
    """The runner recomputes the damage panel with the last advice while a turn plays out; only a newly published
    decision (new turn or revision) may mark the board. A revision on settled HP replaces the earlier result."""
    entry, sm, adv = _start(B2_ENEMY, ["registeel", "floetteeternal", "rillaboom", "incineroar"],
                            "Go! Registeel and Floette!", "The Trainer sent out Farigiraf and Rillaboom!", grassy=True)
    _decide(entry, sm, adv, bridge, 30.0, [("registeel", 187, 187), ("floetteeternal", 151, 151)],
            [("rillaboom", 100.0), ("farigiraf", 100.0)])
    t = _logs(sm, 40.0, ["Floette has Mega Evolved into Mega Floette!", "Floette used Dazzling Gleam!",
                         "The opposing Rillaboom had its HP restored.", "The opposing Farigiraf had its HP restored."])
    rec = _decide(entry, sm, adv, bridge, t + 5.0, [("registeel", 187, 187), ("floetteeternal", 151, 151)],
                  [("rillaboom", 73.0), ("farigiraf", 66.0)])
    ev = sm.opp_item_evidence
    assert ev.inferred_item("rillaboom") is not None
    mark2 = ev.marks[2]

    # Later in turn 2 the board moves on (a hit, a forced switch); the panel recomputes with the same advice.
    sm.opp_hp["rillaboom"] = 20
    bridge.compute(sm, rec=rec)
    assert ev.marks[2] is mark2 and ev.inferred_item("rillaboom") is not None

    # A revised turn-2 decision on a settled read (62%: ~44% taken, an item-less build) drops the inference.
    sm.opp_hp["rillaboom"] = 62
    rec2 = dict(rec, decision_rev=rec["decision_rev"] + 1)
    bridge.compute(sm, rec=rec2)
    assert ev.marks[2].opp_hp["rillaboom"] == 62
    assert ev.inferred_item("rillaboom") is None
    assert any(e["kind"] == "item" and "no longer inferred" in e["text"] for e in sm.recent_events)


def test_choice_specs_inferred_when_a_hit_beats_every_item_less_build(bridge):
    """Primarina's Moonblast KOs a full 167 HP Raichu; an item-less 32 SpA Modest Primarina tops out at 124."""
    entry, sm, adv = _start(B2_ENEMY, ["registeel", "raichu", "rillaboom", "incineroar"],
                            "Go! Registeel and Raichu!", "The Trainer sent out Rillaboom and Primarina!")
    _decide(entry, sm, adv, bridge, 30.0, [("registeel", 187, 187), ("raichu", 167, 167)],
            [("primarina", 100.0), ("rillaboom", 100.0)])
    t = _logs(sm, 40.0, ["The opposing Primarina used Moonblast!", "Raichu fainted!", "Go! Incineroar!"])
    _decide(entry, sm, adv, bridge, t + 5.0, [("registeel", 187, 187), ("incineroar", 202, 202)],
            [("primarina", 100.0), ("rillaboom", 100.0)])
    inf = sm.opp_item_evidence.inferred_item("primarina")
    assert inf is not None and inf.item == "Choice Specs"
    assert sm.opp_item_evidence.choice_locked_move("primarina") == "moonblast"
    assert sm.to_public_dict()["opp_actives"][0]["choice_locked_move"] == "Moonblast"


def test_choice_scarf_inferred_from_move_order_but_not_from_grassy_glide_priority(bridge):
    """Rillaboom (item-less max 150 Speed) used High Horsepower before Raichu (168) used Zap Cannon: Scarf.
    Grassy Glide in Grassy Terrain has +1 priority, so going first with it proves nothing."""
    entry, sm, adv = _start(B2_ENEMY, ["registeel", "raichu", "rillaboom", "incineroar"],
                            "Go! Registeel and Raichu!", "The Trainer sent out Primarina and Rillaboom!")
    _decide(entry, sm, adv, bridge, 30.0, [("registeel", 187, 187), ("raichu", 167, 167)],
            [("rillaboom", 100.0), ("primarina", 100.0)])
    t = _logs(sm, 40.0, [
        "The opposing Rillaboom used High Horsepower!", "It's super effective on Registeel!",
        "Raichu used Zap Cannon!", "The opposing Primarina avoided the attack!",
    ])
    _decide(entry, sm, adv, bridge, t + 5.0, [("registeel", 102, 187), ("raichu", 167, 167)],
            [("rillaboom", 100.0), ("primarina", 100.0)])
    inf = sm.opp_item_evidence.inferred_item("rillaboom")
    assert inf is not None and inf.item == "Choice Scarf"
    assert sm.opp_item_evidence.inferred_item("primarina") is None

    entry, sm, adv = _start(B2_ENEMY, ["registeel", "raichu", "rillaboom", "incineroar"],
                            "Go! Registeel and Raichu!", "The Trainer sent out Primarina and Rillaboom!", grassy=True)
    _decide(entry, sm, adv, bridge, 30.0, [("registeel", 187, 187), ("raichu", 167, 167)],
            [("rillaboom", 100.0), ("primarina", 100.0)])
    t = _logs(sm, 40.0, [
        "The opposing Rillaboom used Grassy Glide!", "It's not very effective on Registeel!",
        "Raichu used Zap Cannon!", "The opposing Primarina avoided the attack!",
    ])
    _decide(entry, sm, adv, bridge, t + 5.0, [("registeel", 170, 187), ("raichu", 167, 167)],
            [("rillaboom", 100.0), ("primarina", 100.0)])
    assert sm.opp_item_evidence.inferred_item("rillaboom") is None


def test_choice_items_ruled_out_by_two_moves_on_different_turns_not_by_a_same_turn_misread():
    """B2: Rillaboom used Fake Out on T1 and Wood Hammer on T2 without switching: no Choice item. Two different
    moves read on one turn are an OCR misread (Dec 10 B2 "Heat Wave" / "I leat Walel") and rule nothing out."""
    entry, sm, adv = _start(B2_ENEMY, ["registeel", "floetteeternal", "rillaboom", "incineroar"],
                            "Go! Registeel and Floette!", "The Trainer sent out Farigiraf and Rillaboom!")
    _decide(entry, sm, adv, None, 30.0, [("registeel", 187, 187), ("floetteeternal", 151, 151)],
            [("rillaboom", 100.0), ("farigiraf", 100.0)])
    t = _logs(sm, 40.0, ["The opposing Rillaboom used Fake Out!", "The opposing Rillaboom used Grassy Glide!"])
    assert "rillaboom" not in sm.opp_item_evidence.ruled_out
    _decide(entry, sm, adv, None, t + 5.0, [("registeel", 180, 187), ("floetteeternal", 151, 151)],
            [("rillaboom", 100.0), ("farigiraf", 100.0)])
    t = _logs(sm, t + 10.0, ["The opposing Rillaboom used Wood Hammer!"])
    _decide(entry, sm, adv, None, t + 5.0, [("registeel", 150, 187), ("floetteeternal", 151, 151)],
            [("rillaboom", 80.0), ("farigiraf", 100.0)])
    t = _logs(sm, t + 10.0, ["The opposing Rillaboom used High Horsepower!"])
    ruled = sm.opp_item_evidence.ruled_out["rillaboom"]
    assert {"choiceband", "choicespecs", "choicescarf"} <= set(ruled)
    assert "assaultvest" not in ruled  # attacks only
    assert any(e["kind"] == "item" and "not Choice items" in e["text"] for e in sm.recent_events)

    # A switch-out starts a new stay: the first move after it rules nothing more out.
    entry, sm, adv = _start(B2_ENEMY, ["registeel", "floetteeternal", "rillaboom", "incineroar"],
                            "Go! Registeel and Floette!", "The Trainer sent out Farigiraf and Rillaboom!")
    _decide(entry, sm, adv, None, 30.0, [("registeel", 187, 187), ("floetteeternal", 151, 151)],
            [("rillaboom", 100.0), ("farigiraf", 100.0)])
    t = _logs(sm, 40.0, ["The opposing Rillaboom used U-turn!", "The opposing Rillaboom went back to Trainer!"])
    _decide(entry, sm, adv, None, t + 5.0, [("registeel", 180, 187), ("floetteeternal", 151, 151)],
            [("camerupt", 100.0), ("farigiraf", 100.0)])
    t = _logs(sm, t + 10.0, ["The Trainer sent out Rillaboom!", "The opposing Rillaboom used Wood Hammer!"])
    assert "rillaboom" not in sm.opp_item_evidence.ruled_out


def test_status_move_rules_out_assault_vest_and_drops_an_earlier_inference():
    entry, sm, adv = _start(B2_ENEMY, ["registeel", "floetteeternal", "rillaboom", "incineroar"],
                            "Go! Registeel and Floette!", "The Trainer sent out Farigiraf and Rillaboom!")
    _decide(entry, sm, adv, None, 30.0, [("registeel", 187, 187), ("floetteeternal", 151, 151)],
            [("rillaboom", 100.0), ("farigiraf", 100.0)])
    sm.opp_item_evidence.inferred["rillaboom"] = ItemInference("assaultvest", 1, "test")
    assert sm.opp_item_evidence.inferred_item("rillaboom") is not None
    _logs(sm, 40.0, ["The opposing Rillaboom used Protect!", "The opposing Rillaboom protected itself!"])
    assert sm.opp_item_evidence.inferred_item("rillaboom") is None
    assert sm.opp_item_evidence.ruled_out["rillaboom"]["assaultvest"] == "used Protect"
    assert sm.to_public_dict()["opp_actives"][0]["item_inferred"] is None


def test_b1_opponent_mega_taken_from_the_log_line():
    """B1 T1: "The opposing Golisopod has Mega Evolved into Mega Golisopod!" was the only sign (the sprite reader
    kept Golisopod), so the policy saw a Bug/Water Golisopod all battle."""
    entry, sm, adv = _start(["glimmora", "ditto", "houndstone", "farigiraf", "golisopod", "hippowdon"],
                            ["basculegion", "registeel", "incineroar", "floetteeternal"],
                            "Go! Basculegion and Registeel!", "Wolverfonz sent out Glimmora and Golisopod!")
    fed = _spy_policy_lines(adv)
    _decide(entry, sm, adv, None, 30.0, [("basculegion", 195, 195), ("registeel", 187, 187)],
            [("golisopod", 100.0), ("glimmora", 100.0)])
    assert sm.opp_mega_species is None
    _logs(sm, 40.0, ["The opposing Golisopod's Golisopite is reacting to Wolverfonz's Omni Ring!",
                     "The opposing Golisopod has Mega Evolved into Mega Golisopodl"])
    assert sm.opp_mega_species == "golisopodmega"
    fed.clear()
    _decide(entry, sm, adv, None, 60.0, [("basculegion", 24, 195), ("registeel", 187, 187)],
            [("golisopod", 100.0), ("glimmora", 100.0)])
    assert any(ln.startswith("|detailschange|p2a: Golisopod|Golisopod-Mega") for ln in fed)
