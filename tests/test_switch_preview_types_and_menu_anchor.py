"""Dec 8 live session fixes: preview type icons constrain opponent sprites; weak menu matches need the menu anchor."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.cv_bridge.perception import PerceptionModule
from src.cv_bridge.type_icons import TypeIconReader

FIX = Path(__file__).parent / "fixtures" / "switch_preview_types"


@pytest.fixture(scope="module")
def perc() -> PerceptionModule:
    return PerceptionModule(ocr_enabled=False)


def _preview_frame() -> np.ndarray:
    """Dec 8 B3 preview (video 1186.3 s): a white Tatsugiri the sprite CNN reads as Castform at 0.73."""
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[150:920, 1600:1860] = cv2.imread(str(FIX / "dec8_b3_preview_opp_column.png"))
    return frame


def test_type_icons_read_every_opponent_row():
    reader = TypeIconReader()
    frame = _preview_frame()
    types = [reader.read_row(frame, row)["types"] for row in range(6)]
    assert types == [
        ["Normal"], ["Dragon", "Ghost"], ["Fire", "Steel"], ["Rock", "Poison"], ["Dragon", "Water"], ["Water"],
    ]


def test_type_icons_unreadable_on_empty_frame():
    reader = TypeIconReader()
    assert reader.read_row(np.zeros((1080, 1920, 3), np.uint8), 0)["types"] is None


def test_preview_tatsugiri_no_longer_read_as_castform(perc):
    frame = _preview_frame()
    crop = perc._crop_teampreview_slot(frame, "enemy_sprite_slots", 5)
    assert perc._identify_sprite_crop(crop, exclude_forms=True) == "castform"  # the unconstrained misread
    tp = perc.parse_team_preview(frame)
    assert tp["enemy_types"][4] == ["Dragon", "Water"]
    assert tp["enemy_team"][4].startswith("tatsugiri")
    assert tp["enemy_team"][:4] == ["kangaskhan", "dragapult", "heatran", "glimmora"]
    assert tp["enemy_team"][5] == "dondozo"


def test_weak_menu_match_on_rain_animation_is_not_a_turn_decision(perc):
    """Dec 8 B1 (rain): an attack animation passed the weak pokemon_button heuristic and the ally-HUD guard."""
    frame = cv2.imread(str(FIX / "dec8_b1_phantom_menu_frame.jpg"))
    assert perc.match_template(frame, "pokemon_button") >= 0.65  # the old rule's trigger
    assert perc._menu_anchor_confidence(frame) < 0.4
    assert perc.perceive(frame).state != "TURN_DECISION"


def test_weak_but_real_menu_still_detected(perc):
    """Dec 6 17:11 (1217 s): a real command menu that only the weak heuristic catches."""
    frame = cv2.imread(str(FIX / "dec6_1711_weak_real_menu_frame.jpg"))
    assert perc._menu_anchor_confidence(frame) >= 0.9
    result = perc.perceive(frame)
    assert result.state == "TURN_DECISION"
    assert result.template_match.endswith("_heuristic")


def test_preview_vote_hysteresis_keeps_a_flickering_slot_stable():
    """Dec 8 B3 replay: a shiny Tatsugiri read Droopy / Curly on alternate frames re-issued the preview advice."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_sm_tests", Path(__file__).parent / "test_switch_state_machine.py")
    sm_tests = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sm_tests)
    _specs, _packed, _dex, sm, _advisor = sm_tests._setup()
    base = ["kangaskhan", "dragapult", "heatran", "glimmora", None, "dondozo"]
    reads = ["tatsugiridroopy", "tatsugiri", "tatsugiridroopy", "tatsugiri", "tatsugiri", "tatsugiridroopy"]
    changes = 0
    for i, form in enumerate(reads):
        changes += sm.update_teampreview(float(i), [form if s is None else s for s in base])
    assert changes == 1 and sm.enemy_team[4] == "tatsugiridroopy"
    for i in range(5):  # a 2-vote lead (5 vs 3) still corrects the slot
        sm.update_teampreview(10.0 + i, [("tatsugiristretchy" if s is None else s) for s in base])
    assert sm.enemy_team[4] == "tatsugiristretchy"
