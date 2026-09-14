"""Screen-state confidence guards from retained live captures."""

import numpy as np

from src.cv_bridge.perception import PerceptionModule


def test_target_overlay_rejects_high_scoring_animation_background():
    # The latest Snorlax/Slowking animation reached 0.9181 against the old plain
    # navy target template and triggered three stray target recovery taps.
    assert PerceptionModule._is_target_overlay_match(0.9182) is False
    assert PerceptionModule._is_target_overlay_match(0.95) is True


def test_turn_heuristic_rejects_absent_pokemon_button_animation_match():
    perception = PerceptionModule.__new__(PerceptionModule)
    perception._crop_region = lambda _frame, _key: np.full((4, 4, 3), 255, dtype=np.uint8)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)

    assert perception._detect_turn_decision(
        frame,
        {
            "target_overlay_close": 0.80,
            "move_panel_anchor": 0.43,
            "fight_button": 0.31,
            "pokemon_button": 0.607,
        },
    ) is False
    assert perception._detect_turn_decision(
        frame,
        {
            "target_overlay_close": 0.80,
            "move_panel_anchor": 0.43,
            "fight_button": 0.65,
            "pokemon_button": 0.31,
        },
    ) is True


def test_commanding_slot_uses_lime_ally_hud_outline():
    perception = PerceptionModule.__new__(PerceptionModule)
    perception.regions = {
        "command_highlight_slot_a": [0, 0, 20, 20],
        "command_highlight_slot_b": [20, 0, 20, 20],
    }
    frame = np.zeros((20, 40, 3), dtype=np.uint8)

    frame[:, :20] = (0, 255, 128)  # BGR -> bright lime
    assert perception.detect_commanding_slot(frame) == 0

    frame[:] = 0
    frame[:, 20:] = (0, 255, 128)
    assert perception.detect_commanding_slot(frame) == 1

    frame[:] = 0
    assert perception.detect_commanding_slot(frame) is None
