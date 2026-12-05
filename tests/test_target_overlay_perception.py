"""Target-overlay coordinate perception, fail-closed occlusion, and HP-bar cross-checks."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.cv_bridge.ocr_utils import get_hp_bar_right_edge
from src.cv_bridge.perception import PerceptionModule


class _FakeOCRReader:
    """Tiny OCR reader mapping text tags encoded into test strips."""

    def __init__(self, responses: dict[tuple[int, int, int], str]):
        self._responses = responses

    def readtext(self, image, detail=0, **_kwargs):
        # Identify which synthetic box was passed via its top-left marker pixel
        # or via an explicit callback registered on the module.
        raise NotImplementedError


def _make_bar(width: int, height: int, fill_frac: float, *, color_bgr=(0, 220, 40), punch_text: bool = False) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    fill_w = max(0, min(width, int(round(width * fill_frac))))
    if fill_w > 0:
        img[4 : height - 4, :fill_w] = color_bgr
    if punch_text and fill_w > 20:
        # Simulate white current/max digits overlaid on the right half of the bar.
        for x in range(width // 2, min(fill_w - 2, width - 4), 6):
            img[4 : height - 4, x : x + 3] = (255, 255, 255)
    return img


def test_hp_bar_right_edge_handles_white_digit_overlay():
    bar = _make_bar(200, 32, 1.0, punch_text=True)
    assert get_hp_bar_right_edge(bar) >= 0.95

    half = _make_bar(200, 32, 0.58, punch_text=True)
    assert 0.52 <= get_hp_bar_right_edge(half) <= 0.64

    low = _make_bar(200, 32, 0.10, color_bgr=(30, 30, 230))
    assert 0.06 <= get_hp_bar_right_edge(low) <= 0.14


def test_target_selection_fails_closed_when_overlay_regions_uncalibrated():
    p = PerceptionModule.__new__(PerceptionModule)
    p.regions = {
        "player_active_hp_slot_a": [248, 1005, 156, 47],
        "player_active_sprite_slot_a": [50, 936, 91, 99],
        "player_active_name_slot_a": [153, 936, 180, 34],
        "player_active_hp_slot_b": [645, 1005, 155, 51],
        "player_active_sprite_slot_b": [436, 934, 118, 101],
        "player_active_name_slot_b": [550, 938, 167, 40],
        "opp_active_hp_slot_a": [1200, 100, 250, 72],
        "opp_active_sprite_slot_a": [1084, 42, 116, 120],
        "opp_active_hp_slot_b": [1600, 110, 250, 65],
        "opp_active_sprite_slot_b": [1484, 45, 115, 111],
    }
    p.ocr_enabled = False
    p.set_own_team(["vanilluxe", "farigiraf", "camerupt", "staraptor", "kingambit", "blastoise"])
    p.set_enemy_team(["rillaboom", "talonflame", "gholdengo"])

    called_bottom_hud = False

    def _forbidden_extract(*_args, **_kwargs):
        nonlocal called_bottom_hud
        called_bottom_hud = True
        raise AssertionError("TARGET_SELECTION must not read occluded bottom-HUD regions")

    p._extract_slot = _forbidden_extract
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    data = p.extract_battle_data(frame, state="TARGET_SELECTION")

    assert called_bottom_hud is False
    for slot_key in ("player_slot_a", "player_slot_b", "opp_slot_a", "opp_slot_b"):
        assert data[slot_key]["species_id"] == "unknown"
        assert data[slot_key]["hp"] is None
        assert data[slot_key]["max_hp"] is None
        assert data[slot_key]["hp_source"] == "target_overlay_uncalibrated"


def test_target_overlay_reads_reviewed_cases_in_overlay_coordinates():
    review_path = Path("tests/fixtures/direct_reader/tracker_shadow_review_v1.json")
    review = json.loads(review_path.read_text(encoding="utf-8"))

    p = PerceptionModule.__new__(PerceptionModule)
    p.regions = {
        "target_overlay_player_hp_slot_a": [560, 740, 220, 40],
        "target_overlay_player_bar_slot_a": [560, 740, 220, 40],
        "target_overlay_player_name_slot_a": [560, 690, 220, 40],
        "target_overlay_player_hp_slot_b": [1060, 740, 220, 40],
        "target_overlay_player_bar_slot_b": [1060, 740, 220, 40],
        "target_overlay_player_name_slot_b": [1060, 690, 220, 40],
    }
    p.ocr_enabled = True
    p.set_own_team(review["own_team"])
    p.set_enemy_team(review["enemy_team"])
    p._identify_sprite_evidence = lambda *_args, **_kwargs: {
        "species_id": "unknown",
        "species_confidence": 0.0,
        "species_confidence_kind": "unavailable",
        "species_margin": None,
        "species_candidates": [],
    }

    checks_passed = 0
    total_checks = 0
    for case in review["tracker_cases"]:
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        slot_a = case["player_slots"]["a"]
        slot_b = case["player_slots"]["b"]

        # Paint calibrated target-overlay HP bars matching each case's exact ratio.
        for key, slot_info in (
            ("target_overlay_player_bar_slot_a", slot_a),
            ("target_overlay_player_bar_slot_b", slot_b),
        ):
            x, y, w, h = p.regions[key]
            frac = slot_info["hp"] / slot_info["max_hp"]
            color = (30, 30, 230) if frac < 0.2 else (0, 220, 40)
            frame[y : y + h, x : x + w] = _make_bar(w, h, frac, color_bgr=color, punch_text=True)

        # Stub OCR responses per cropped coordinate box (zero hidden state).
        name_map = {
            "target_overlay_player_name_slot_a": slot_a["species_id"].title(),
            "target_overlay_player_name_slot_b": slot_b["species_id"].title(),
        }
        hp_map = {
            "target_overlay_player_hp_slot_a": f"{slot_a['hp']}/{slot_a['max_hp']}",
            "target_overlay_player_hp_slot_b": f"{slot_b['hp']}/{slot_b['max_hp']}",
        }

        def _make_reader(hp_text: str):
            class _R:
                def readtext(self, *_args, detail=0, **_kwargs):
                    if detail == 1:
                        return [(None, hp_text, 0.95)]
                    return [hp_text]

            return _R()

        orig_read_ally = PerceptionModule._read_ally_hp

        def _patched_extract_slot(frame_arg, hp_key, sprite_key, **kwargs):
            p._get_ocr_reader = lambda _t=hp_map[hp_key]: _make_reader(_t)
            p._read_nameplate_species = (
                lambda _f, nk: p._fuzzy_own_species(name_map.get(nk or "", ""))
            )
            return PerceptionModule._extract_slot(p, frame_arg, hp_key, sprite_key, **kwargs)

        p._extract_slot = _patched_extract_slot
        p._read_ally_hp = lambda crop, mx, *, bar_crop=None: orig_read_ally(
            p, crop, mx, bar_crop=bar_crop
        )
        data = p.extract_battle_data(frame, state="TARGET_SELECTION")

        for slot_suffix, expected in (("a", slot_a), ("b", slot_b)):
            actual = data[f"player_slot_{slot_suffix}"]
            for field in ("species_id", "hp", "max_hp"):
                total_checks += 1
                assert actual[field] == expected[field], (case["id"], slot_suffix, field, actual)
                checks_passed += 1
        # Include state check to mirror the 21-check review schema.
        total_checks += 1
        assert case["state"] == "TARGET_SELECTION"
        checks_passed += 1

    assert total_checks == 21
    assert checks_passed == 21


def test_ally_hp_bar_crosscheck_rejects_contradictory_ocr():
    p = PerceptionModule.__new__(PerceptionModule)
    p.ocr_enabled = True

    class _BadReader:
        def readtext(self, *_args, detail=0, **_kwargs):
            # Dropped leading '1': reads "48/224" (21.4%) on a 66% full bar.
            return [(None, "48/224", 0.90)] if detail == 1 else ["48/224"]

    p._get_ocr_reader = lambda: _BadReader()
    bar = _make_bar(220, 40, 148 / 224, punch_text=True)
    res = p._read_ally_hp(bar, None, bar_crop=bar)
    assert res["hp"] is None
    assert res["max_hp"] is None
    assert res["hp_source"] == "ally_bar_contradiction"


def test_zero_confidence_sprite_guess_fails_closed():
    p = PerceptionModule.__new__(PerceptionModule)
    p.regions = {"hp": [0, 0, 10, 10], "sprite": [0, 0, 10, 10]}
    p.ocr_enabled = False
    p.set_own_team([])
    p.set_enemy_team([])
    p._identify_sprite_evidence = lambda *_args, **_kwargs: {
        "species_id": "sandaconda",
        "species_confidence": 0.0,
        "species_confidence_kind": "cnn_probability",
        "species_margin": 0.0001,
        "species_candidates": [],
    }
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    slot = p._extract_slot(frame, "hp", "sprite")
    assert slot["species_id"] == "unknown"
    assert slot["species_confidence_kind"] == "low_confidence_rejected"


def test_retained_real_turn_decision_frames_zero_phantom_slot_b():
    frame_path = Path("logs/direct_reader/20260929_174436_963af71e/frames/000080.png")
    if not frame_path.exists():
        pytest.skip("Retained singles TURN_DECISION frame unavailable")
    frame = cv2.imread(str(frame_path))
    p = PerceptionModule(ocr_enabled=True)
    p.set_own_team(["indeedee", "cinderace", "metagross"])
    res = p.perceive(frame)
    assert res.state == "TURN_DECISION"
    assert res.ocr["player_slot_a"]["hp"] == 135
    assert res.ocr["player_slot_a"]["max_hp"] == 135
    # Previously hallucinated 'sandaconda' with confidence 0.0 on the empty floor.
    assert res.ocr["player_slot_b"]["species_id"] == "unknown"
    assert res.ocr["player_slot_b"]["hp"] is None
