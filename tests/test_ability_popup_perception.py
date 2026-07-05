"""End-to-end ability banner OCR on saved shadow-loop frames."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from src.cv_bridge.battle_log_parser import parse_ability_item_popup
from src.cv_bridge.perception import PerceptionModule

_ROOT = Path(__file__).resolve().parents[1]
_FRAMES = {
    "ally_left": _ROOT / "logs/cv_bridge/shadow/20260704_191548_animation.png",
    "opp_right": _ROOT / "logs/cv_bridge/shadow/20260704_191551_animation.png",
}


@pytest.mark.parametrize(
    "key,expected_holder,expected_ability,is_opponent",
    [
        ("ally_left", "ninetales", "snowwarning", False),
        ("opp_right", "kingambit", "pressure", True),
    ],
)
def test_ability_popup_on_shadow_frames(key, expected_holder, expected_ability, is_opponent):
    path = _FRAMES[key]
    if not path.is_file():
        pytest.skip(f"missing fixture {path}")

    frame = cv2.imread(str(path))
    assert frame is not None

    p = PerceptionModule()
    readings = p.read_ability_item_popups(frame)
    assert readings, f"no popup OCR on {path.name}"

    parsed = [
        parse_ability_item_popup(r["text"], banner_side=r.get("banner_side"))
        for r in readings
    ]
    parsed = [ev for ev in parsed if ev is not None]
    assert parsed, f"OCR {readings!r} did not parse on {path.name}"

    match = next(
        (ev for ev in parsed if ev["name_id"] == expected_ability),
        None,
    )
    assert match is not None, parsed
    assert match["holder"] == expected_holder
    assert match["is_opponent"] is is_opponent
