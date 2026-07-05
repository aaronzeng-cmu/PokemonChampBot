"""Ranked VS intro splash detection."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from src.cv_bridge.perception import PerceptionModule


@pytest.mark.skipif(
    not Path("logs/cv_bridge/shadow/20260704_191537_animation.png").is_file(),
    reason="intro reference screenshot missing",
)
def test_battle_intro_on_reference_screenshot():
    frame = cv2.imread("logs/cv_bridge/shadow/20260704_191537_animation.png")
    assert frame is not None
    p = PerceptionModule()
    assert p._detect_battle_intro(frame)
    intro = p.read_battle_intro(frame)
    assert intro["battle_mode"] == "ranked"
    assert intro["format_hint"] == "doubles"
    assert intro["player"]["rank"] == 4
    assert intro["opponent"]["rank"] == 4
    assert intro["player"]["tier"] == "Poke Ball Tier"
    assert intro["opponent"]["tier"] == "Poke Ball Tier"
    assert "name" not in intro["player"]
