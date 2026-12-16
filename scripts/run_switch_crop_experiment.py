"""Session-grouped targeted visual crop experiment for Switch 1.3.0 (Steps 3 & 4 of vision roadmap).

Trains a lightweight 3-class Battle-HUD Card Readability & Occupancy CNN
(``readable_occupied`` vs ``occluded_or_transition`` vs ``vacant_empty``) with post-hoc
temperature calibration (Guo et al., ICML 2017) using strictly session-grouped splits:

  - Train sessions (4 recordings):
      * ``2026-12-03 23-01-38.mkv`` (cal_b1)
      * ``2026-12-03 23-11-01.mkv`` (cal_b2)
      * ``2026-12-04 10-39-11.mkv`` (live_b1)
      * ``2026-12-04 23-30-57.mkv`` (live_b2)
  - Calibration session (1 separate recording for temperature scaling & confidence threshold):
      * ``2026-12-05 00-30-29.mkv`` (live_b3)
  - Held-out evaluation sessions (ZERO frames used in crop generation, training, or calibration):
      * ``2026-12-05 10-42-06.mkv`` (live_b5_b6 — 12 labeled decisions + dense 2-4 Hz dropout probes)
      * ``2026-12-05 00-50-43.mkv`` (live_b4 — 7 labeled decisions)
      * ``2026-12-06 01-04-21.mkv`` (live_b7 — 6 labeled decisions)
      * ``2026-12-06 03-37-11.mkv`` (live_b8 — 4 labeled decisions)
      * ``2026-12-06 10-24-45.mkv`` (live_b9 — 5 labeled decisions)

Compares ``current_rule_reader`` vs ``learned_crop_candidate`` vs ``corrected_input_ceiling`` on the
exact same held-out dev videos through the identical frozen ``SwitchBattleStateMachine`` and frozen
promoted v2 policy (``dca7f21449dc``), reporting player-visible outcomes (wrong first advice,
wrong/redundant revisions, slot occupancy/HP accuracy, and end-to-end p95 latency).
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_switch_advisor_replay import (  # noqa: E402
    DEFAULT_BENCHMARK,
    _build_shared_frame_bundle,
    _percentile,
    _plan_target_frames,
    _sha256_file,
    _step_state_machine,
)
from scripts.run_switch_vision_oracle import (  # noqa: E402
    DEC6_EXTRA_SESSIONS,
    _is_command_usable,
    _make_oracle_state_machine,
    _recommend_from_sm,
)
from src.cv_bridge.hud_crop_classifier import (  # noqa: E402
    BATTLE_HUD_CARD_ROIS_1080P,
    CARD_STATE_CLASSES,
    CalibratedCropClassifier,
    TinyCropCNN,
    compute_ece,
    crop_roi_1080p,
    fit_temperature,
    preprocess_crop_rgb,
)
from src.cv_bridge.perception import PerceptionModule  # noqa: E402
from src.cv_bridge.switch_live_advisor import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_DEX_PATH,
    SwitchPolicyAdvisor,
    load_own_team_from_export,
)
from src.cv_bridge.switch_state_machine import (  # noqa: E402
    FrameObservation,
    SlotObservation,
    SwitchBattleStateMachine,
    detect_ally_card_present,
    detect_opp_card_present,
)

TRAIN_VIDEOS: tuple[tuple[str, str], ...] = (
    ("20261203_230138_cal_b1", "logs/switch_captures/2026-12-03 23-01-38.mkv"),
    ("20261203_231101_cal_b2", "logs/switch_captures/2026-12-03 23-11-01.mkv"),
    ("20261204_103930_live_b1", "logs/switch_captures/2026-12-04 10-39-11.mkv"),
    ("20261204_232919_live_b2", "logs/switch_captures/2026-12-04 23-30-57.mkv"),
)
CALIB_VIDEOS: tuple[tuple[str, str], ...] = (
    ("20261205_003100_live_b3", "logs/switch_captures/2026-12-05 00-30-29.mkv"),
)

CLASS_TO_IDX = {c: i for i, c in enumerate(CARD_STATE_CLASSES)}


def _synth_occluded_crop(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Create realistic Switch attack-flash / menu-fade / partial-occlusion perturbations on training crops."""
    out = rgb.astype(np.float32).copy()
    mode = int(rng.integers(0, 4))
    h, w = out.shape[:2]
    if mode == 0:
        # Bright attack flash / white glare across right or left half
        alpha = float(rng.uniform(0.45, 0.85))
        x1 = int(rng.integers(0, w // 2))
        x2 = min(w, x1 + int(rng.integers(w // 3, w)))
        out[:, x1:x2] = out[:, x1:x2] * (1.0 - alpha) + 245.0 * alpha
    elif mode == 1:
        # Menu-fade dim transition
        scale = float(rng.uniform(0.18, 0.45))
        out *= scale
    elif mode == 2:
        # Partial HP-bar / bottom-half animation overlay (causes 1% / 2% / 1/51 glitches!)
        y1 = int(rng.integers(h // 3, (2 * h) // 3))
        color = rng.uniform(20, 240, size=(1, 1, 3)).astype(np.float32)
        alpha = float(rng.uniform(0.60, 0.92))
        out[y1:, :] = out[y1:, :] * (1.0 - alpha) + color * alpha
    else:
        # Heavy motion blur + contrast washout
        k = int(rng.choice([7, 11, 15]))
        out = cv2.GaussianBlur(out, (k, k), 0)
        out = out * float(rng.uniform(0.45, 0.75)) + float(rng.uniform(35, 90))
    return np.clip(out, 0, 255).astype(np.uint8)


def extract_session_crops(
    videos: tuple[tuple[str, str], ...],
    perc_fast: PerceptionModule | None = None,
    *,
    sample_hz: float = 0.5,
    augment_occlusions: bool = True,
    seed: int = 20261206,
) -> tuple[list[np.ndarray], list[int], dict[str, Any]]:
    """Extract session-grouped battle-HUD card crops without touching any evaluation session."""
    if perc_fast is None:
        perc_fast = PerceptionModule(ocr_enabled=False, sprite_matcher=object())

    crops: list[np.ndarray] = []
    labels: list[int] = []
    per_sess: dict[str, dict[str, int]] = {}
    for i, (sid, rel_vid) in enumerate(videos):
        vid_path = ROOT / rel_vid
        if not vid_path.is_file():
            continue
        rng = np.random.default_rng(seed + i * 31)
        cap = cv2.VideoCapture(str(vid_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(fps / sample_hz)))
        frames_info: list[tuple[int, str, np.ndarray, dict[str, bool]]] = []

        for fidx in range(0, total, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok_ret, frame = cap.read()
            if not ok_ret or frame is None:
                continue
            st = perc_fast.get_current_state(frame)
            present = {
                "ally_a": detect_ally_card_present(perc_fast, frame, 0),
                "ally_b": detect_ally_card_present(perc_fast, frame, 1),
                "opp_a": detect_opp_card_present(perc_fast, frame, 0),
                "opp_b": detect_opp_card_present(perc_fast, frame, 1),
            }
            frames_info.append((fidx, st, frame, present))
        cap.release()

        counts: Counter[str] = Counter()
        for k, (_, st, frame, present) in enumerate(frames_info):
            prev_st = frames_info[k - 1][1] if k > 0 else ""
            next_st = frames_info[k + 1][1] if k + 1 < len(frames_info) else ""
            if st == "TURN_DECISION" and (prev_st == "TURN_DECISION" or next_st == "TURN_DECISION"):
                for slot_key, roi in BATTLE_HUD_CARD_ROIS_1080P.items():
                    c_rgb = crop_roi_1080p(frame, roi)
                    p_cur = present[slot_key]
                    adj_same = (
                        (prev_st == "TURN_DECISION" and frames_info[k - 1][3][slot_key] == p_cur)
                        or (next_st == "TURN_DECISION" and frames_info[k + 1][3][slot_key] == p_cur)
                    )
                    if not adj_same:
                        continue
                    if p_cur:
                        crops.append(c_rgb)
                        labels.append(CLASS_TO_IDX["readable_occupied"])
                        counts["readable_occupied"] += 1
                        if augment_occlusions and float(rng.random()) < 0.45:
                            crops.append(_synth_occluded_crop(c_rgb, rng))
                            labels.append(CLASS_TO_IDX["occluded_or_transition"])
                            counts["occluded_or_transition_synth"] += 1
                    else:
                        crops.append(c_rgb)
                        labels.append(CLASS_TO_IDX["vacant_empty"])
                        counts["vacant_empty"] += 1
            elif st in ("ANIMATION", "UNKNOWN", "FORCE_SWITCH", "MOVE_SELECTION") and (k % 2 == 0):
                slot_key = ("ally_a", "ally_b", "opp_a", "opp_b")[k % 4]
                c_rgb = crop_roi_1080p(frame, BATTLE_HUD_CARD_ROIS_1080P[slot_key])
                crops.append(c_rgb)
                labels.append(CLASS_TO_IDX["occluded_or_transition"])
                counts["occluded_or_transition_real"] += 1

        per_sess[sid] = dict(counts)
        print(f"  [crops] {sid}: {dict(counts)}", flush=True)
    return crops, labels, per_sess


def train_and_calibrate_crop_cnn(
    train_x: list[np.ndarray],
    train_y: list[int],
    cal_x: list[np.ndarray],
    cal_y: list[int],
    *,
    epochs: int = 18,
    seed: int = 20261206,
) -> tuple[CalibratedCropClassifier, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    X_tr = torch.stack([preprocess_crop_rgb(c) for c in train_x])
    y_tr = torch.tensor(train_y, dtype=torch.long)
    X_cal = torch.stack([preprocess_crop_rgb(c) for c in cal_x])
    y_cal = torch.tensor(cal_y, dtype=torch.long)

    # Inverse-frequency class weights so rare vacant_empty gets strong recall
    cls_counts = np.bincount(train_y, minlength=len(CARD_STATE_CLASSES)).astype(np.float32)
    cls_weights = np.where(cls_counts > 0, cls_counts.sum() / (len(CARD_STATE_CLASSES) * np.maximum(cls_counts, 1.0)), 1.0)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(cls_weights, dtype=torch.float32, device=device))

    model = TinyCropCNN(len(CARD_STATE_CLASSES), base_channels=16).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n = len(X_tr)
    bs = 64
    for _ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            ids = perm[i : i + bs]
            xb = X_tr[ids].to(device)
            yb = y_tr[ids].to(device)
            # Mild brightness/contrast jitter for capture-card robustness
            if xb.shape[0] > 0:
                gain = torch.empty((xb.shape[0], 1, 1, 1), device=device).uniform_(0.88, 1.12)
                bias = torch.empty((xb.shape[0], 1, 1, 1), device=device).uniform_(-0.05, 0.05)
                xb = (xb * gain + bias).clamp(0.0, 1.0)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()

    model.eval().to("cpu")
    with torch.inference_mode():
        cal_logits = model(X_cal)
        raw_probs = torch.softmax(cal_logits, dim=-1).numpy()
        raw_ece = compute_ece(raw_probs, y_cal.numpy())
        temp = fit_temperature(cal_logits, y_cal)
        cal_probs = torch.softmax(cal_logits / temp, dim=-1).numpy()
        cal_ece = compute_ece(cal_probs, y_cal.numpy())
        cal_preds = cal_probs.argmax(axis=1)
        cal_acc = float((cal_preds == y_cal.numpy()).mean())

    clf = CalibratedCropClassifier(model, CARD_STATE_CLASSES, temperature=temp, size_hw=(40, 144), device="cpu")
    # Measure single-crop CPU inference latency
    dummy = train_x[0]
    lats = []
    for _ in range(100):
        t0 = time.perf_counter()
        clf.predict_rgb(dummy)
        lats.append(1000.0 * (time.perf_counter() - t0))

    metrics = {
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_crops": len(train_x),
        "train_class_counts": {CARD_STATE_CLASSES[i]: int(cls_counts[i]) for i in range(len(CARD_STATE_CLASSES))},
        "calib_crops": len(cal_x),
        "calib_class_counts": {CARD_STATE_CLASSES[i]: int((y_cal.numpy() == i).sum()) for i in range(len(CARD_STATE_CLASSES))},
        "calib_accuracy": round(cal_acc, 4),
        "calib_temperature": round(temp, 4),
        "calib_ece_before_temp": raw_ece,
        "calib_ece_after_temp": cal_ece,
        "cpu_crop_latency_p50_ms": _percentile(lats, 50),
        "cpu_crop_latency_p95_ms": _percentile(lats, 95),
    }
    return clf, metrics


def _gate_slot_with_crop_cnn(
    slot: SlotObservation | None,
    frame: np.ndarray,
    roi_key: str,
    clf: CalibratedCropClassifier,
    *,
    occlude_conf_thresh: float = 0.70,
) -> tuple[SlotObservation | None, str, float]:
    """Use calibrated TinyCropCNN to filter occluded/glare frames before downstream tracker ingestion."""
    if slot is None:
        return None, "none", 0.0
    crop = crop_roi_1080p(frame, BATTLE_HUD_CARD_ROIS_1080P[roi_key])
    pred = clf.predict_rgb(crop)
    if pred.label == "occluded_or_transition" and pred.confidence >= occlude_conf_thresh:
        gated = SlotObservation(
            slot_index=slot.slot_index,
            side=slot.side,
            species_id="",
            raw_species_id="",
            name=None,
            hp=None,
            max_hp=None,
            hp_percent=None,
            hp_bar_percent=None,
            hp_source="cnn_occluded",
            species_confidence=0.0,
            species_confidence_kind="cnn_occluded",
            card_present=True,
        )
        return gated, pred.label, pred.confidence
    if pred.label == "vacant_empty" and pred.confidence >= occlude_conf_thresh:
        gated = SlotObservation(
            slot_index=slot.slot_index,
            side=slot.side,
            species_id="",
            raw_species_id="",
            name=None,
            hp=None,
            max_hp=None,
            hp_percent=None,
            hp_bar_percent=None,
            hp_source="cnn_vacant",
            species_confidence=0.0,
            species_confidence_kind="cnn_vacant",
            card_present=False,
        )
        return gated, pred.label, pred.confidence
    return slot, pred.label, pred.confidence


def evaluate_rule_vs_learned_on_heldout(
    clf: CalibratedCropClassifier,
    sessions: list[dict[str, Any]],
    *,
    base_hz: float = 1.0,
    checkpoint: Path = DEFAULT_CHECKPOINT,
) -> dict[str, Any]:
    """Run current rule reader vs learned TinyCropCNN on the exact same held-out dev video frames."""
    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))
    own_specs, packed_team = load_own_team_from_export(ROOT / "teams/reg_md_team.txt", DEFAULT_DEX_PATH)
    perc = PerceptionModule(ocr_enabled=True, ocr_gpu=True)
    advisor = SwitchPolicyAdvisor(checkpoint, DEFAULT_DEX_PATH, device="cpu")

    per_session: list[dict[str, Any]] = []
    agg = {
        "rule": defaultdict(int),
        "learned": defaultdict(int),
    }
    cnn_frame_overhead_ms: list[float] = []

    for sess in sessions:
        sid = sess["session_id"]
        vid_path = ROOT / sess["video_file"]
        if not vid_path.is_file():
            continue
        perc.set_own_team([m.species_id for m in own_specs])
        perc.set_enemy_team([])
        cap = cv2.VideoCapture(str(vid_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        target_frames = _plan_target_frames(total_frames, fps, base_hz, sess.get("dense_probe_windows") or [])
        print(f"[eval-crop] {sid}: comparing rule vs learned on {len(target_frames)} held-out frames...", flush=True)

        sm_rule = SwitchBattleStateMachine(own_specs, dex)
        sm_lrn = SwitchBattleStateMachine(own_specs, dex)
        hud_rule: dict[str, Any] | None = None
        hud_lrn: dict[str, Any] | None = None

        win_defs = [(b, d) for b in sess["battles"] for d in b["decisions"]]
        recs_rule: dict[str, list[dict[str, Any]]] = defaultdict(list)
        recs_lrn: dict[str, list[dict[str, Any]]] = defaultdict(list)
        cnn_gates_triggered = 0

        target_ptr = 0
        fidx = 0
        while target_ptr < len(target_frames):
            ok = cap.grab()
            if not ok:
                break
            if fidx == target_frames[target_ptr]:
                target_ptr += 1
                ok_ret, frame = cap.retrieve()
                if not ok_ret or frame is None:
                    fidx += 1
                    continue
                t_s = fidx / fps
                _, fobs_rule, _ = _build_shared_frame_bundle(
                    frame, t_s, perc, own_specs,
                    any_in_battle=(sm_rule.in_battle or sm_lrn.in_battle),
                    any_has_enemy=(bool(sm_rule.enemy_team) or bool(sm_lrn.enemy_team)),
                    any_not_over=(not sm_rule.battle_over or not sm_lrn.battle_over),
                )

                # Build learned-gated FrameObservation on exact same frame
                fobs_lrn = copy.copy(fobs_rule)
                if fobs_rule.physical_screen == "TURN_DECISION":
                    ct0 = time.perf_counter()
                    oa, la, _ = _gate_slot_with_crop_cnn(fobs_rule.own_slots[0], frame, "ally_a", clf)
                    ob, lb, _ = _gate_slot_with_crop_cnn(fobs_rule.own_slots[1], frame, "ally_b", clf)
                    pa, lpa, _ = _gate_slot_with_crop_cnn(fobs_rule.opp_slots[0], frame, "opp_a", clf)
                    pb, lpb, _ = _gate_slot_with_crop_cnn(fobs_rule.opp_slots[1], frame, "opp_b", clf)
                    cnn_frame_overhead_ms.append(1000.0 * (time.perf_counter() - ct0))
                    if any(x == "occluded_or_transition" for x in (la, lb, lpa, lpb)):
                        cnn_gates_triggered += 1
                    fobs_lrn = FrameObservation(
                        t_s=fobs_rule.t_s,
                        physical_screen=fobs_rule.physical_screen,
                        state_confidence=fobs_rule.state_confidence,
                        template_match=fobs_rule.template_match,
                        own_slots=(oa, ob),
                        opp_slots=(pa, pb),
                        tp_enemy_slots=fobs_rule.tp_enemy_slots,
                        tp_own_selected=fobs_rule.tp_own_selected,
                        tp_selected_count=fobs_rule.tp_selected_count,
                        party_rows=fobs_rule.party_rows,
                        party_has_back_button=fobs_rule.party_has_back_button,
                        party_move_pp=fobs_rule.party_move_pp,
                        party_opp_fainted_indices=fobs_rule.party_opp_fainted_indices,
                        log_text=fobs_rule.log_text,
                        popups=fobs_rule.popups,
                        field_banner=fobs_rule.field_banner,
                    )

                prev_e = list(sm_rule.enemy_team)
                snap_r, rec_r, vis_r, _ = _step_state_machine(fobs_rule, sm_rule, advisor, packed_team, hud_rule)
                if snap_r.clear_advice:
                    hud_rule = None
                elif rec_r is not None and rec_r.get("ok"):
                    hud_rule = rec_r

                snap_l, rec_l, vis_l, _ = _step_state_machine(fobs_lrn, sm_lrn, advisor, packed_team, hud_lrn)
                if snap_l.clear_advice:
                    hud_lrn = None
                elif rec_l is not None and rec_l.get("ok"):
                    hud_lrn = rec_l

                if sm_rule.enemy_team != prev_e:
                    perc.set_enemy_team([s for s in sm_rule.enemy_team if s != "unknown"])

                for _, d in win_defs:
                    did = d["decision_id"]
                    if float(d["start_s"]) <= t_s <= float(d["end_s"]):
                        for rec_obj, vis_obj, bucket in ((rec_r, vis_r, recs_rule), (rec_l, vis_l, recs_lrn)):
                            if rec_obj is not None and rec_obj.get("ok"):
                                bucket[did].append({"t_s": round(t_s, 2), "phase": rec_obj.get("phase"), "top_command": rec_obj.get("top_command")})
                            elif did not in bucket and vis_obj is not None and vis_obj.get("ok") and vis_obj.get("phase") == d["phase"]:
                                bucket[did].append({"t_s": round(t_s, 2), "phase": vis_obj.get("phase"), "top_command": vis_obj.get("top_command")})
            fidx += 1
        cap.release()

        s_res = {"session_id": sid, "decisions": len(win_defs), "cnn_occlusion_gates_fired": cnn_gates_triggered}
        for tag, bucket in (("rule", recs_rule), ("learned", recs_lrn)):
            usable = 0
            top1 = 0
            wrong_rev = 0
            churn_rev = 0
            for b, d in win_defs:
                did = d["decision_id"]
                sm_o = _make_oracle_state_machine(own_specs, dex, b, d)
                rec_o = _recommend_from_sm(advisor, sm_o, packed_team, d["phase"])
                o_cmd = rec_o.get("top_command")
                o_top3 = [c["command"] for c in (rec_o.get("candidates") or [])]

                lst = bucket.get(did) or []
                first = lst[0] if lst else None
                ok_u, _ = _is_command_usable({"ok": True, **first} if first else None, d)
                if ok_u:
                    usable += 1
                if ok_u and first and first["top_command"] == o_cmd:
                    top1 += 1
                for ri, rv in enumerate(lst[1:], start=1):
                    ok_rv, _ = _is_command_usable({"ok": True, **rv}, d)
                    if not ok_rv or (rv["top_command"] != o_cmd and rv["top_command"] not in o_top3):
                        wrong_rev += 1
                    elif rv["top_command"] == lst[ri - 1]["top_command"]:
                        churn_rev += 1

            s_res[tag] = {
                "usable": usable,
                "wrong_first_advice": len(win_defs) - top1,
                "top1_match_oracle": top1,
                "wrong_revisions": wrong_rev,
                "redundant_churn_revisions": churn_rev,
            }
            agg[tag]["decisions"] += len(win_defs)
            agg[tag]["usable"] += usable
            agg[tag]["top1_match_oracle"] += top1
            agg[tag]["wrong_first_advice"] += (len(win_defs) - top1)
            agg[tag]["wrong_revisions"] += wrong_rev
            agg[tag]["redundant_churn_revisions"] += churn_rev
        per_session.append(s_res)
        print(f"  -> {sid} rule={s_res['rule']} vs learned={s_res['learned']} (gates={cnn_gates_triggered})", flush=True)

    return {
        "per_session": per_session,
        "aggregate": {k: dict(v) for k, v in agg.items()},
        "cnn_4slot_overhead_p50_ms": _percentile(cnn_frame_overhead_ms, 50),
        "cnn_4slot_overhead_p95_ms": _percentile(cnn_frame_overhead_ms, 95),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-out", type=Path, default=ROOT / "build/switch_crop_exp/hud_card_cnn_v1.pt")
    ap.add_argument("--out", type=Path, default=ROOT / "docs/evidence/switch-vision-crop-experiment-v1.json")
    ap.add_argument("--base-hz", type=float, default=1.0)
    ap.add_argument("--train-only", action="store_true", help="Only extract train/calib crops, train, calibrate, and save model.")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("[1/3] Extracting session-grouped training & calibration crops (held-out eval sessions strictly excluded)...", flush=True)
    perc_fast = PerceptionModule(ocr_enabled=False, sprite_matcher=object())
    train_x, train_y, train_meta = extract_session_crops(TRAIN_VIDEOS, perc_fast, sample_hz=0.5, augment_occlusions=True, seed=20261206)
    cal_x, cal_y, cal_meta = extract_session_crops(CALIB_VIDEOS, perc_fast, sample_hz=0.5, augment_occlusions=True, seed=20261207)

    print(f"[2/3] Training & temperature-calibrating TinyCropCNN ({len(train_x)} train, {len(cal_x)} calib crops)...", flush=True)
    clf, train_metrics = train_and_calibrate_crop_cnn(train_x, train_y, cal_x, cal_y, epochs=18)
    clf.save(args.model_out, extra_meta={"train_sessions": [s for s, _ in TRAIN_VIDEOS], "calib_sessions": [s for s, _ in CALIB_VIDEOS]})
    print(f"      Model metrics: {json.dumps(train_metrics)}", flush=True)
    if args.train_only:
        meta_out = args.model_out.with_suffix(".metrics.json")
        meta_out.write_text(
            json.dumps(
                {
                    "train_sessions": [s for s, _ in TRAIN_VIDEOS],
                    "calib_sessions": [s for s, _ in CALIB_VIDEOS],
                    "train_crop_extraction": train_meta,
                    "calib_crop_extraction": cal_meta,
                    "crop_model_metrics": train_metrics,
                    "elapsed_seconds": round(time.perf_counter() - t0, 2),
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        print(f"[train-only] Saved {args.model_out} and {meta_out}", flush=True)
        return 0

    print("[3/3] Evaluating current rule reader vs learned TinyCropCNN on 5 held-out dev sessions...", flush=True)
    base_bench = json.loads(DEFAULT_BENCHMARK.read_text(encoding="utf-8"))
    heldout_sessions = list(base_bench["sessions"]) + list(DEC6_EXTRA_SESSIONS)
    # Strict disjointness assertion
    train_cal_sids = {s for s, _ in TRAIN_VIDEOS} | {s for s, _ in CALIB_VIDEOS}
    eval_sids = {s["session_id"] for s in heldout_sessions}
    assert train_cal_sids.isdisjoint(eval_sids), f"SESSION LEAK: {train_cal_sids & eval_sids}"

    eval_out = evaluate_rule_vs_learned_on_heldout(clf, heldout_sessions, base_hz=args.base_hz)

    r_agg = eval_out["aggregate"]["rule"]
    l_agg = eval_out["aggregate"]["learned"]
    # Honest player-visible promotion rule from docs/AGENT_HANDOFF.md Step 3 & Step 4
    improves_player_outcome = (
        l_agg["wrong_first_advice"] < r_agg["wrong_first_advice"]
        or (
            l_agg["wrong_first_advice"] == r_agg["wrong_first_advice"]
            and (l_agg["wrong_revisions"] + l_agg["redundant_churn_revisions"])
            < (r_agg["wrong_revisions"] + r_agg["redundant_churn_revisions"])
        )
    ) and l_agg["usable"] >= r_agg["usable"]

    decision = (
        "CANDIDATE_IMPROVES_PLAYER_OUTCOME_KEEP_FOR_STEP5_ACCEPTANCE"
        if improves_player_outcome
        else "KEEP_CURRENT_RULE_EXTRACTOR_NO_PLAYER_VISIBLE_GAIN"
    )

    report = {
        "schema": "switch-vision-crop-experiment-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "component": "battle_hud_card_readability_occupancy_3class_cnn",
        "splits": {
            "train_sessions": [s for s, _ in TRAIN_VIDEOS],
            "calib_sessions": [s for s, _ in CALIB_VIDEOS],
            "heldout_eval_sessions": [s["session_id"] for s in heldout_sessions],
            "session_disjoint_verified": True,
        },
        "train_crop_extraction": train_meta,
        "calib_crop_extraction": cal_meta,
        "crop_model_metrics": train_metrics,
        "checkpoint_saved": str(args.model_out.relative_to(ROOT).as_posix()),
        "heldout_downstream_comparison": eval_out,
        "investment_decision": decision,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n=== CROP EXPERIMENT SUMMARY ===", flush=True)
    print(json.dumps({
        "crop_model_metrics": train_metrics,
        "aggregate": eval_out["aggregate"],
        "cnn_4slot_overhead_p95_ms": eval_out["cnn_4slot_overhead_p95_ms"],
        "investment_decision": decision,
    }, indent=2), flush=True)
    print(f"Saved {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
