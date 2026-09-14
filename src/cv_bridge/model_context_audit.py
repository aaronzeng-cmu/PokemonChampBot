"""Turn-by-turn model context audit for live CV inference debugging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.core.data.state_tokenizer import (
    FIELD_LAST_MOVE_ID,
    FIELD_PROTECT_COUNTER,
    FIELD_SPECIES,
    FIELD_TURNS_ACTIVE,
    N_FIELDS,
    N_TOKENS,
    human_readable_state,
    trajectory_frame_fingerprints,
)
from src.doubles.battle.move_order import apply_joint_slot1_mask_numpy, is_mega_action
from src.doubles.data.action_codec import decode_log_slot_action
from src.doubles.data.semantic_action import semantic_candidate_feature_tensors
from src.doubles.evaluation.bc_examples import _topk_choices

# Training parity notes (replay parser): turn N decision uses pre_turn_state after
# |turn|N|, which runs _end_turn() when advancing from N-1. ShadowLoop mirrors that
# timing by updating the new board first and then calling tracker.end_turn().
_TRAINING_PARITY_HINTS = (
    "turns_active should be (decision_index - 1) for mons that stayed in since lead",
    "last_move_id in history frame should reflect prior turn's committed move",
    "empty move list => mask has switches only (model may double-switch)",
)


def _mask_breakdown(mask: np.ndarray | None) -> dict[str, Any]:
    if mask is None:
        return {"legal_total": 0, "pass": False, "switches": [], "move_actions": 0, "moves_only": False}
    legal = [int(i) for i in np.where(mask)[0].tolist()]
    switches = [i for i in legal if 1 <= i <= 6]
    moves = [i for i in legal if i >= 7]
    megas = [i for i in legal if is_mega_action(i)]
    return {
        "legal_total": len(legal),
        "pass": 0 in legal,
        "switches": switches,
        "move_actions": len(moves),
        "mega_actions": len(megas),
        "moves_only": len(moves) == 0 and len(switches) > 0,
        "switches_only": len(moves) == 0 and len(switches) > 0 and not (0 in legal),
    }


def _slot_audit(view, side: str, suffix: str, mask: np.ndarray | None) -> dict[str, Any]:
    mon = view.mons.get(f"{side}{suffix}")
    mb = _mask_breakdown(mask)
    move_labels: list[str] = []
    if mask is not None and mb["move_actions"]:
        for idx in np.where(mask)[0].tolist():
            if int(idx) >= 7:
                move_labels.append(decode_log_slot_action(view, side, suffix, int(idx)))
                if len(move_labels) >= 6:
                    break
    switch_labels: list[str] = []
    if mask is not None and mb["switches"]:
        for idx in mb["switches"][:6]:
            switch_labels.append(decode_log_slot_action(view, side, suffix, idx))
    return {
        "slot": suffix,
        "species": mon.species if mon else None,
        "active": bool(mon and mon.active),
        "fainted": bool(mon and mon.fainted),
        "moves": list(mon.moves) if mon and mon.moves else [],
        "move_disabled": list(mon.move_disabled) if mon and mon.move_disabled else [],
        "volatiles": sorted(mon.volatiles) if mon and mon.volatiles else [],
        "turns_active": int(mon.turns_active) if mon else 0,
        "protect_counter": int(mon.protect_counter) if mon else 0,
        "last_move_id": int(mon.last_move_id) if mon and mon.last_move_id else 0,
        "mask": mb,
        "sample_move_labels": move_labels,
        "switch_labels": switch_labels,
    }


def _encoded_temporal(obs: np.ndarray) -> list[dict[str, Any]]:
    """Per-frame our-active temporal fields from the stacked observation tensor."""
    depth = obs.shape[0] // N_TOKENS
    frames = obs.reshape(depth, N_TOKENS, N_FIELDS)
    out: list[dict[str, Any]] = []
    for fi in range(depth):
        frame = frames[fi]
        if not frame.any():
            out.append({"frame": fi, "empty": True})
            continue
        actives: list[dict[str, Any]] = []
        for slot_i in range(2):
            tok = frame[1 + slot_i]  # TOKEN_OUR_ACTIVE + i
            actives.append(
                {
                    "species_hash": int(tok[FIELD_SPECIES]),
                    "turns_active": int(tok[FIELD_TURNS_ACTIVE]),
                    "protect_counter": int(tok[FIELD_PROTECT_COUNTER]),
                    "last_move_id": int(tok[FIELD_LAST_MOVE_ID]),
                }
            )
        out.append({"frame": fi, "our_actives": actives})
    return out


def _policy_preview(policy, obs: np.ndarray, masks: dict[str, np.ndarray] | None, view, side: str) -> dict[str, Any]:
    if policy is None or getattr(policy, "is_singles", False):
        return {}
    contract = (
        policy.contract_metadata() if hasattr(policy, "contract_metadata") else {}
    )
    if contract.get("policy_kind") == "ppo":
        action = policy(obs, masks)
        return {
            "argmax_a": int(action[0]),
            "argmax_b_joint": int(action[1]),
            "decoder": contract.get("decoder"),
        }
    try:
        x = torch.as_tensor(np.asarray(obs), dtype=torch.long, device=policy.device).unsqueeze(0)
        roster = list(
            (getattr(view, "team_roster", {}) or {}).get(side, [])
        )
        with torch.no_grad():
            semantic = bool(
                getattr(getattr(policy.model, "config", None), "semantic_actions", False)
            )
            conditioned = bool(
                getattr(getattr(policy.model, "config", None), "slot1_conditioned", False)
            )
            if semantic:
                vocab_path = getattr(policy.model, "semantic_vocab_path", None)
                f0, s0, m0 = semantic_candidate_feature_tensors(
                    x[0], actor_slot=0, vocab_path=vocab_path,
                    roster_species=roster,
                )
                f1, s1, m1 = semantic_candidate_feature_tensors(
                    x[0], actor_slot=1, vocab_path=vocab_path,
                    roster_species=roster,
                )
                features0 = torch.from_numpy(f0).to(policy.device).unsqueeze(0)
                features1 = torch.from_numpy(f1).to(policy.device).unsqueeze(0)
                species0 = torch.from_numpy(s0).to(policy.device).unsqueeze(0)
                moves0 = torch.from_numpy(m0).to(policy.device).unsqueeze(0)
                species1 = torch.from_numpy(s1).to(policy.device).unsqueeze(0)
                moves1 = torch.from_numpy(m1).to(policy.device).unsqueeze(0)
                pooled = policy.model.encode_state(x)
                if bool(getattr(policy.model.config, "semantic_residual", False)):
                    logits0, logits1 = policy.model(
                        x,
                        semantic_features0=features0,
                        semantic_features1=features1,
                        semantic_species_ids0=species0,
                        semantic_move_ids0=moves0,
                        semantic_species_ids1=species1,
                        semantic_move_ids1=moves1,
                    )
                    conditional_logits1 = policy.model.all_conditioned_policy_slot1_logits(
                        pooled, features1, species_ids1=species1, move_ids1=moves1
                    )
                else:
                    semantic_policy = policy.model.semantic_policy
                    if semantic_policy is None:
                        raise RuntimeError("Semantic checkpoint has no semantic policy")
                    logits0 = semantic_policy.slot0(
                        pooled, features0, species_ids=species0, move_ids=moves0
                    )
                    logits1 = semantic_policy.slot1(
                        pooled, features1, species_ids=species1, move_ids=moves1
                    )
                    conditional_logits1 = policy.model.all_conditioned_semantic_slot1_logits(
                        pooled, features1, species_ids1=species1, move_ids1=moves1
                    )
            elif conditioned:
                pooled = policy.model.encode_state(x)
                logits0 = policy.model.slot0_logits_from_pooled(pooled)
                conditional_logits1 = policy.model.all_conditioned_slot1_logits(pooled)
                logits1 = None
            else:
                logits0, logits1 = policy.model(x)
                conditional_logits1 = None
        mask_a = masks.get("slot_a") if masks else None
        mask_b = masks.get("slot_b") if masks else None
        selected = policy._select(obs, masks, roster_species=roster)
        if not isinstance(selected, tuple):
            return {}
        ca0, ca1 = selected
        force_switch = policy._infer_force_switch(mask_a, mask_b)
        joint_b = apply_joint_slot1_mask_numpy(
            mask_b, a0_canonical=ca0, force_switch=force_switch
        ) if mask_b is not None else None
        row1 = (
            conditional_logits1[0, ca0]
            if conditional_logits1 is not None
            else logits1[0]
        )
        top_a = _topk_choices(logits0[0], view=view, side=side, slot_suffix="a", k=5, legal_mask=mask_a)
        top_b = _topk_choices(row1, view=view, side=side, slot_suffix="b", k=5, legal_mask=joint_b)
        return {
            "top5_slot_a": [{"idx": c.index, "p": round(c.probability, 4), "label": c.label} for c in top_a],
            "top5_slot_b": [{"idx": c.index, "p": round(c.probability, 4), "label": c.label} for c in top_b],
            "argmax_a": ca0,
            "argmax_b_joint": ca1,
            "decoder": policy.contract_metadata().get("decoder"),
        }
    except Exception as exc:
        return {"error": repr(exc)}


def build_context_report(
    tracker,
    obs: np.ndarray,
    masks: dict[str, np.ndarray] | None,
    *,
    decision_index: int,
    advance: bool,
    force_switch: bool,
    policy=None,
) -> dict[str, Any]:
    view = tracker._state_with_bench()
    side = tracker.player_side
    hr = human_readable_state(view, side)
    history_len = len(getattr(tracker, "_history", []))
    model_input = {
        "schema_version": 1,
        "token_ids": np.asarray(obs, dtype=np.int64).tolist(),
        "slot_a_mask": (
            np.asarray(masks["slot_a"], dtype=np.uint8).tolist()
            if masks is not None and masks.get("slot_a") is not None
            else None
        ),
        "slot_b_mask": (
            np.asarray(masks["slot_b"], dtype=np.uint8).tolist()
            if masks is not None and masks.get("slot_b") is not None
            else None
        ),
    }
    report: dict[str, Any] = {
        "decision_index": decision_index,
        "state_turn_field": int(view.turn),
        "advance": advance,
        "force_switch": force_switch,
        "history_len": history_len,
        "trajectory_fingerprints": trajectory_frame_fingerprints(obs),
        "encoded_temporal": _encoded_temporal(obs),
        "obs_shape": list(obs.shape),
        # Preserve the exact tensor and legal-action masks used by live inference.
        # Human-readable state is useful for review, but cannot reproduce hashed
        # categorical fields or historical frames exactly enough for training.
        "model_input": model_input,
        "roster": list(view.team_roster.get(side, [])),
        "brought": list(view.brought_species.get(side, [])),
        "human_state": hr,
        "slot_a": _slot_audit(view, side, "a", masks.get("slot_a") if masks else None),
        "slot_b": _slot_audit(view, side, "b", masks.get("slot_b") if masks else None),
        "training_parity_hints": list(_TRAINING_PARITY_HINTS),
    }
    if masks:
        report["policy_preview"] = _policy_preview(policy, obs, masks, view, side)
    if policy is not None and hasattr(policy, "contract_metadata"):
        report["policy_contract"] = policy.contract_metadata()
    return report


def diff_context_reports(prev: dict[str, Any] | None, curr: dict[str, Any]) -> dict[str, Any]:
    """Highlight fields that differ from the previous decision (turn 1 vs turn 2+)."""
    if prev is None:
        return {"first_decision": True}
    diff: dict[str, Any] = {
        "decision_index": f"{prev.get('decision_index')} -> {curr.get('decision_index')}",
    }
    if prev.get("history_len") != curr.get("history_len"):
        diff["history_len"] = {"was": prev.get("history_len"), "now": curr.get("history_len")}
    if prev.get("trajectory_fingerprints") != curr.get("trajectory_fingerprints"):
        diff["trajectory_fingerprints"] = {
            "was": prev.get("trajectory_fingerprints"),
            "now": curr.get("trajectory_fingerprints"),
        }
    for suffix in ("a", "b"):
        pk, ck = prev.get(f"slot_{suffix}") or {}, curr.get(f"slot_{suffix}") or {}
        slot_diff: dict[str, Any] = {}
        for key in (
            "moves",
            "turns_active",
            "last_move_id",
            "protect_counter",
            "volatiles",
            "move_disabled",
        ):
            if pk.get(key) != ck.get(key):
                slot_diff[key] = {"was": pk.get(key), "now": ck.get(key)}
        pm, cm = pk.get("mask") or {}, ck.get("mask") or {}
        if pm != cm:
            slot_diff["mask"] = {"was": pm, "now": cm}
        if slot_diff:
            diff[f"slot_{suffix}"] = slot_diff
    prev_temp = (prev.get("encoded_temporal") or [])[-1:] if prev.get("encoded_temporal") else []
    curr_temp = (curr.get("encoded_temporal") or [])[-1:] if curr.get("encoded_temporal") else []
    if prev_temp != curr_temp:
        diff["encoded_temporal_latest"] = {"was": prev_temp, "now": curr_temp}
    return diff


def format_context_report(report: dict[str, Any], diff: dict[str, Any] | None = None) -> str:
    lines: list[str] = []
    di = report.get("decision_index", "?")
    lines.append(f"[CTX] === decision #{di} ===")
    lines.append(
        f"[CTX] history={report.get('history_len')} advance={report.get('advance')} "
        f"force_switch={report.get('force_switch')} obs={report.get('obs_shape')} "
        f"state.turn={report.get('state_turn_field')}"
    )
    lines.append(f"[CTX] trajectory: {' | '.join(report.get('trajectory_fingerprints') or [])}")
    for suffix in ("a", "b"):
        s = report.get(f"slot_{suffix}") or {}
        m = s.get("mask") or {}
        lines.append(
            f"[CTX] slot {suffix.upper()}: {s.get('species')} "
            f"mv={len(s.get('moves') or [])} legal_moves={m.get('move_actions', 0)} "
            f"switches={m.get('switches', [])} moves_only={m.get('moves_only')} "
            f"turns_active={s.get('turns_active')} last_move_id={s.get('last_move_id')} "
            f"prot={s.get('protect_counter')}"
        )
        if m.get("moves_only"):
            lines.append(
                f"[CTX]   ** slot {suffix.upper()} has NO legal moves — only switches/pass **"
            )
        if s.get("moves"):
            lines.append(f"[CTX]   moves: {s.get('moves')}")
        if s.get("switch_labels"):
            lines.append(f"[CTX]   switch options: {s.get('switch_labels')}")
    enc = report.get("encoded_temporal") or []
    if enc:
        latest = enc[-1]
        if not latest.get("empty"):
            lines.append(f"[CTX] encoded t0 temporal: {latest.get('our_actives')}")
    pp = report.get("policy_preview") or {}
    if pp and "error" not in pp:
        lines.append("[CTX] policy top-5 (masked):")
        for row_key, label in (("top5_slot_a", "A"), ("top5_slot_b", "B")):
            items = pp.get(row_key) or []
            fmt = ", ".join(f"{x['label']}({x['p']:.3f})" for x in items[:5])
            lines.append(f"[CTX]   slot {label}: {fmt}")
    if diff and not diff.get("first_decision"):
        lines.append(f"[CTX] diff vs prior decision: {json.dumps(diff, default=str)}")
    elif diff and diff.get("first_decision"):
        lines.append("[CTX] diff vs prior: (first decision this battle)")
    return "\n".join(lines)


def append_context_jsonl(path: Path, report: dict[str, Any], diff: dict[str, Any] | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"report": report, "diff": diff}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")
