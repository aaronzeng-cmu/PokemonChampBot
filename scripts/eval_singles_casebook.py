"""Compare Singles checkpoints on recorded positions, with and without corrected observations."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cv_bridge.field_events import normalize_log
from src.cv_bridge.switch_live_advisor import load_own_team_from_export
from src.cv_bridge.switch_singles_advisor import DEFAULT_SINGLES_CHECKPOINT, SwitchSinglesPolicyAdvisor
from src.cv_bridge.switch_state_machine import PhysicalSlot, SwitchBattleStateMachine

FIXTURES = ROOT / "tests/fixtures/switch_advisor"


def recorded_cases():
    for name in ("dec11_singles", "dec13_singles"):
        for case in json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8")):
            yield name, case


def build_board(case, specs, dex, *, corrected):
    """Rebuild the model-visible state, including the preview order used for switch IDs."""
    sm = SwitchBattleStateMachine(specs, dex)
    sm.set_battle_format("singles")
    sm.in_battle = True
    sm.turn = case["turn"]
    own, foe = case["own"], case["foe"]
    if corrected:
        foe = case.get("sent_out", foe)
    sm.own_slots[0] = PhysicalSlot(0, "own", "OCCUPIED", own)
    sm.opp_slots[1] = PhysicalSlot(1, "opp", "OCCUPIED", foe)
    sm._sync_active_lists()
    sm.own_brought = list(case.get("brought", ["primarina", "salamence", "archaludon"]))
    sm.own_hp = {sp: (hp, sm.own_by_id[sp].max_hp) for sp, hp in case["hp"].items()}
    sm.own_fainted = {sp for sp, hp in case["hp"].items() if not hp}
    sm.own_boosts[own] = case["boosts"].copy()
    for sp in case["consumed"]:
        sm.own_consumed_items[sp] = sm.own_by_id[sp].item
    for move, used in case["pp_used"].items():
        _, maximum = sm.own_move_pp[own][move]
        sm.own_move_pp[own][move] = (maximum - used, maximum)
    if case["mega"]:
        sm.own_mega_used = True
        sm.own_mega_species = "salamencemega"
        sm.opp_mega_species = case.get("opp_mega", "golisopodmega")
    sm.enemy_team = case["preview"].copy()
    sm.opp_seen_in_battle = case["seen"].copy()
    sm.opp_hp = case["foe_hp"].copy()
    sm.opp_fainted = {sp for sp, hp in sm.opp_hp.items() if not hp}
    # On a pivot the previous active keeps its revealed moves and ability on the bench.
    previous = case["foe"]
    if foe == previous:
        sm.opp_boosts[foe] = case["foe_boosts"].copy()
    sm.opp_revealed_moves[previous] = case["moves"].copy()
    if case["item"]:
        sm.opp_revealed_item[previous] = case["item"]
    if case["ability"]:
        sm.opp_revealed_ability[previous] = case["ability"]
    if corrected and case.get("missing_reflect"):
        # The live HUD showed Reflect but the malformed side-start left the model's bit off.
        sm._apply_field_event(normalize_log("Reflect made the opposing side stronger against physical moves!", turn=1))
        sm.opp_revealed_moves["regieleki"] = ["Reflect"]
        sm.opp_move_turns["regieleki", "Reflect"] = {1}
        sm.opp_move_turns["primarina", "Energy Ball"] = {3, 4}
    if corrected and case.get("sent_out") == "dragonite" and previous == "meowscarada":
        # B2 journal, before the pivot. Gengar had already used up its Focus Sash.
        sm.opp_revealed_moves["gengar"] = ["Focus Blast"]
        sm.opp_move_turns["gengar", "Focus Blast"] = {1}
        sm.opp_move_turns[previous, "U-turn"] = {3}
    if corrected and case["battle"] == 4:
        sm._apply_field_event(normalize_log("Pointed stones float in the air on the opposing sidel", turn=3))
        if sm.turn == 11:
            sm.own_boosts[own]["spa"] = -2
    return sm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_SINGLES_CHECKPOINT)
    args = parser.parse_args()
    advisor = SwitchSinglesPolicyAdvisor(args.checkpoint)
    specs, packed = load_own_team_from_export(FIXTURES / "dec11_singles_team.txt")
    print(advisor.label)
    for name, case in recorded_cases():
        phase = case.get("phase", "TURN_DECISION")
        print(f"{name} B{case['battle']} T{case['turn']} {phase}  live {case['live']}")
        variants = [("original", case), ("corrected", case)]
        if "alternate_entry" in case:
            # Use the same public information, with the entry effects of the other replacement.
            variants.append(("alternate entry", {**case, **case["alternate_entry"]}))
        for label, board in variants:
            sm = build_board(board, specs, advisor.dex, corrected=label != "original")
            rec = advisor.recommend(sm, packed, phase, top_k=12)
            if not rec["ok"]:
                raise RuntimeError(rec["reason"])
            top = rec["candidates"][0]["human"].replace("→", "->")
            print(label, top, {c["command"]: round(c["prob"], 4) for c in rec["candidates"]})


if __name__ == "__main__":
    main()
