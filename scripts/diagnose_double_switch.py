"""Offline ablation for turn-2 double-switch from a live CV session."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import torch

from config.settings import BC_MODEL_PATH
from src.core.data.state_tokenizer import (
    FIELD_LAST_MOVE_ID,
    FIELD_TURNS_ACTIVE,
    N_FIELDS,
    N_TOKENS,
    TRAJECTORY_DEPTH,
    push_trajectory,
    stack_trajectory,
)
from src.core.model.transformer_bot import load_model
from src.core.data.perspective import move_vocab_id
from src.cv_bridge.model_context_audit import build_context_report, format_context_report
from src.cv_bridge.state_tracker import LiveBattleTracker
from src.doubles.battle.joint_action_scorer import (
    score_additive_legal_joint_actions,
    score_autoregressive_legal_joint_actions,
)
from src.doubles.battle.move_order import apply_joint_slot1_mask_numpy
from src.doubles.data.action_codec import decode_log_slot_action
from src.doubles.data.live_log_bridge import model_action_outputs
from src.doubles.evaluation.bc_examples import _topk_choices


def _seed_from_live_log() -> LiveBattleTracker:
    """Reconstruct sinistcha/ceruledge vs hawlucha/beedrill from 2026-07-04 run."""
    t = LiveBattleTracker(battle_format="doubles", player_side="p1")
    t.load_player_team_file("teams/champions_live_team.json")
    t.record_brought_ally(["sinistcha", "ceruledge", "ninetalesalola", "incineroar"])

    # Turn 1 decision board (from terminal [PERCEPTION] / [TRACKER]).
    t.update_from_perception(
        {
            "state": "TURN_DECISION",
            "battle_format": "doubles",
            "ocr": {
                "player_slot_a": {"species_id": "sinistcha", "hp": 178, "max_hp": 178},
                "player_slot_b": {"species_id": "ceruledge", "hp": 181, "max_hp": 181},
                "opp_slot_a": {"species_id": "hawlucha", "hp_percent": 100.0},
                "opp_slot_b": {"species_id": "beedrill", "hp_percent": 100.0},
            },
        }
    )
    return t


def _apply_turn1_actions(t: LiveBattleTracker) -> None:
    """Simulate log lines between turn 1 decision and turn 2 decision."""
    from src.cv_bridge.battle_log_parser import parse_string

    t.apply_log_event(parse_string("Ceruledge used Bulk Up!"))
    t.apply_log_event(parse_string("Ceruledge's Attack and Defense rose!"))
    t.apply_log_event(parse_string("The opposing Beedrill used Pin Missile!"))
    t.apply_log_event(parse_string("Sinistcha used Matcha Gotcha!"))
    t.record_committed_move("a", "matchagotcha")
    t.record_committed_move("b", "bulkup")

    # Turn 2 HP reads from terminal.
    t.update_from_perception(
        {
            "state": "TURN_DECISION",
            "battle_format": "doubles",
            "ocr": {
                "player_slot_a": {"species_id": "sinistcha", "hp": 145, "max_hp": 178},
                "player_slot_b": {"species_id": "ceruledge", "hp": 177, "max_hp": 181},
                "opp_slot_a": {"species_id": "hawlucha", "hp_percent": 79.0},
                "opp_slot_b": {"species_id": "beedrill", "hp_percent": 90.0},
            },
        }
    )


def _predict(model, device, obs: np.ndarray, masks: dict[str, np.ndarray], view, side: str) -> dict:
    x = torch.as_tensor(obs, dtype=torch.long, device=device).unsqueeze(0)
    l0, l1, conditional = model_action_outputs(model, x)
    ma, mb = masks["slot_a"], masks["slot_b"]
    slot1_mask = lambda a0: apply_joint_slot1_mask_numpy(
        mb, a0_canonical=a0, force_switch=False
    )
    if conditional is not None:
        selected = score_autoregressive_legal_joint_actions(
            l0[0], lambda a0: conditional[0, a0], ma, slot1_mask
        )
    else:
        selected = score_additive_legal_joint_actions(l0[0], l1[0], ma, slot1_mask)
    ca0, ca1 = selected.actions
    mb_joint = slot1_mask(ca0)
    selected_row1 = conditional[0, ca0] if conditional is not None else l1[0]
    top_a = _topk_choices(l0[0], view=view, side=side, slot_suffix="a", k=3, legal_mask=ma)
    top_b = _topk_choices(selected_row1, view=view, side=side, slot_suffix="b", k=3, legal_mask=mb_joint)
    return {
        "ca0": ca0,
        "ca1": ca1,
        "label0": decode_log_slot_action(view, side, "a", ca0),
        "label1": decode_log_slot_action(view, side, "b", ca1),
        "top_a": [(c.label, round(c.probability, 3)) for c in top_a],
        "top_b": [(c.label, round(c.probability, 3)) for c in top_b],
    }


def _set_temporal_in_obs(obs: np.ndarray, *, turns_active: int | None, clear_last_move: bool) -> np.ndarray:
    out = obs.copy()
    depth = out.shape[0] // N_TOKENS
    frames = out.reshape(depth, N_TOKENS, N_FIELDS)
    for fi in range(depth):
        if not frames[fi].any():
            continue
        for slot_i in range(2):
            tok = frames[fi, 1 + slot_i]
            if clear_last_move:
                tok[FIELD_LAST_MOVE_ID] = 0
            if turns_active is not None:
                tok[FIELD_TURNS_ACTIVE] = turns_active
    return out.reshape(-1, N_FIELDS)


def _increment_turns_active_on_view(view):
    for mon in view.mons.values():
        if mon.active and not mon.fainted and mon.species:
            mon.turns_active += 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=BC_MODEL_PATH)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    policy = load_model(args.model, device=args.device)
    policy.eval()
    device = args.device
    side = "p1"

    # --- Turn 1 ---
    t1 = _seed_from_live_log()
    obs1, masks1 = t1.get_model_inputs(advance=True)
    view1 = t1._state_with_bench()
    pred1 = _predict(policy, device, obs1, masks1, view1, side)
    print("=== TURN 1 (reconstructed) ===")
    print(format_context_report(
        build_context_report(t1, obs1, masks1, decision_index=1, advance=True, force_switch=False),
        {"first_decision": True},
    ))
    print(f"PRED: {pred1['label0']} | {pred1['label1']}")

    # --- Turn 2 (live path) ---
    t2 = _seed_from_live_log()
    t2.get_model_inputs(advance=True)  # push turn-1 history frame
    _apply_turn1_actions(t2)
    t2.end_turn()  # live shadow_loop hook (training |turn|N| parity)
    obs2, masks2 = t2.get_model_inputs(advance=True)
    view2 = t2._state_with_bench()
    pred2 = _predict(policy, device, obs2, masks2, view2, side)
    print("\n=== TURN 2 (live path — matches terminal) ===")
    print(format_context_report(
        build_context_report(t2, obs2, masks2, decision_index=2, advance=True, force_switch=False),
        None,
    ))
    print(f"PRED: {pred2['label0']} | {pred2['label1']}")
    print(f"top_a: {pred2['top_a']}")
    print(f"top_b: {pred2['top_b']}")

    # --- Ablations on turn 2 obs ---
    ablations = {
        "clear_last_move_id (t0 only)": _set_temporal_in_obs(obs2, turns_active=None, clear_last_move=True),
        "turns_active=1 (all frames)": _set_temporal_in_obs(obs2, turns_active=1, clear_last_move=False),
        "clear_last_move + turns_active=1": _set_temporal_in_obs(obs2, turns_active=1, clear_last_move=True),
        "clear_last_move (all frames)": obs2.copy(),
    }
    # clear last move on all non-empty frames
    ab = ablations["clear_last_move (all frames)"]
    depth = ab.shape[0] // N_TOKENS
    frames = ab.reshape(depth, N_TOKENS, N_FIELDS)
    for fi in range(depth):
        if frames[fi].any():
            for slot_i in range(2):
                frames[fi, 1 + slot_i, FIELD_LAST_MOVE_ID] = 0
    ablations["clear_last_move (all frames)"] = frames.reshape(-1, N_FIELDS)

    print("\n=== TURN 2 ABLATIONS ===")
    for name, obs_ab in ablations.items():
        p = _predict(policy, device, obs_ab, masks2, view2, side)
        print(f"  {name}: {p['label0']} | {p['label1']}  (top: {p['top_a'][0]}, {p['top_b'][0]})")

    # --- Training-parity: re-encode with turns_active incremented + end_turn last_move on view only ---
    t3 = _seed_from_live_log()
    t3.get_model_inputs(advance=True)
    _apply_turn1_actions(t3)
    view3 = t3._state_with_bench()
    _increment_turns_active_on_view(view3)
    from src.core.data.state_tokenizer import encode_log_state

    snap3 = encode_log_state(view3, side, format="doubles", force_switch=False)
    hist = list(t3._history)
    obs3 = stack_trajectory(hist, snap3, depth=TRAJECTORY_DEPTH)
    p3 = _predict(policy, device, obs3, masks2, view3, side)
    print("\n=== TURN 2 training-parity (turns_active+=1 on view, same history) ===")
    print(f"PRED: {p3['label0']} | {p3['label1']}")
    print(f"top_a: {p3['top_a']}")
    print(f"top_b: {p3['top_b']}")

    # Tensor diff summary
    diff = np.abs(obs2.astype(np.int64) - obs1.astype(np.int64))
    nz = np.argwhere(diff.reshape(TRAJECTORY_DEPTH, N_TOKENS, N_FIELDS))
    print(f"\n=== Tensor diff turn1 vs turn2: {len(nz)} field changes ===")
    by_token: dict[int, list] = {}
    for fi, ti, fi2 in nz:
        by_token.setdefault(int(ti), []).append(int(fi2))
    for ti in sorted(by_token):
        fields = sorted(set(by_token[ti]))
        print(f"  frame slot token {ti}: fields {fields}")


if __name__ == "__main__":
    main()
