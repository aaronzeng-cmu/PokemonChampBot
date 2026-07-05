"""Post-battle win/loss OCR from the action-log banner."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from src.cv_bridge.perception import PerceptionModule


def test_parse_battle_outcome_win():
    parsed = PerceptionModule.parse_battle_outcome("You defeated Kazumasa!")
    assert parsed is not None
    assert parsed["outcome"] == "win"
    assert parsed["opponent"] == "Kazumasa"


def test_parse_battle_outcome_loss():
    parsed = PerceptionModule.parse_battle_outcome("You lost to Yuuki!")
    assert parsed is not None
    assert parsed["outcome"] == "loss"
    assert parsed["opponent"] == "Yuuki"


@pytest.mark.skipif(
    not Path("logs/cv_bridge/shadow/20260704_191947_target_selection.png").is_file(),
    reason="victory reference screenshot missing",
)
def test_battle_outcome_on_reference_screenshot():
    frame = cv2.imread("logs/cv_bridge/shadow/20260704_191947_target_selection.png")
    assert frame is not None
    p = PerceptionModule()
    outcome = p.read_battle_outcome(frame)
    assert outcome is not None
    assert outcome["outcome"] == "win"
    assert outcome["message"].lower().startswith("you defeat")
