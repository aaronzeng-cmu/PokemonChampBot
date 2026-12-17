"""HP OCR: prove preprocessing recovers exact fractions and percentages.

These run EasyOCR against saved HUD crops. They are skipped automatically if the
reference crops or the easyocr model are unavailable.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.cv_bridge.ocr_utils import (
    get_hp_percentage_from_bar,
    hp_bar_present,
    parse_hp_percent,
    parse_hp_text,
    preprocess_hp_crop,
)
from src.cv_bridge.perception import PerceptionModule

_HP_DEBUG = Path("logs/cv_bridge/analysis/hp_debug")
_SCREENSHOT = Path("logs/cv_bridge/screenshots/20260624_232432.png")
_HP_REGIONS = {
    "player_active_hp_slot_a": (248, 1005, 156, 47),
    "player_active_hp_slot_b": (645, 1005, 155, 51),
    "opp_active_hp_slot_a": (1200, 100, 250, 72),
    "opp_active_hp_slot_b": (1600, 110, 250, 65),
}

_LOW_HP_SCREENSHOTS = (
    (
        Path(
            "logs/deploy/session_20260826_181803/battles/battle_001/"
            "screenshots/20260826_182701_turn_decision.png"
        ),
        (8.0, 54.0),
    ),
    (
        Path(
            "logs/deploy/session_20260826_175154/battles/battle_001/"
            "screenshots/20260826_180008_move_selection.png"
        ),
        (1.0, None),
    ),
)


@lru_cache(maxsize=1)
def _reader():
    try:
        import easyocr
    except ImportError:  # pragma: no cover
        pytest.skip("easyocr not installed")
    return easyocr.Reader(["en"], gpu=False, verbose=False)


def _crop(key: str) -> np.ndarray:
    saved = _HP_DEBUG / f"{key}.png"
    if saved.exists():
        img = cv2.imread(str(saved))
        if img is not None:
            return img
    if not _SCREENSHOT.exists():
        pytest.skip(f"No crop or screenshot available for {key}")
    frame = cv2.imread(str(_SCREENSHOT))
    if frame is None:
        pytest.skip("Reference screenshot unreadable")
    x, y, w, h = _HP_REGIONS[key]
    return frame[y : y + h, x : x + w]


def test_preprocess_outputs_binary_image():
    proc = preprocess_hp_crop(_crop("player_active_hp_slot_a"))
    assert proc is not None
    assert proc.ndim == 2
    assert set(np.unique(proc)).issubset({0, 255})


def test_preprocess_handles_empty():
    assert preprocess_hp_crop(None) is None
    assert preprocess_hp_crop(np.zeros((0, 0, 3), dtype=np.uint8)) is None


def test_parse_hp_text_reads_137_fraction():
    assert parse_hp_text(_crop("player_active_hp_slot_a"), _reader()) == (137, 137)


def test_parse_hp_text_reads_172_fraction():
    assert parse_hp_text(_crop("player_active_hp_slot_b"), _reader()) == (172, 172)


def test_parse_enemy_hp_percent():
    assert parse_hp_percent(_crop("opp_active_hp_slot_a"), _reader()) == 100.0
    assert parse_hp_percent(_crop("opp_active_hp_slot_b"), _reader()) == 100.0


def test_known_max_recovers_current_when_slash_missing():
    # No reader call: empty crop path is separate; here we check the digit-join logic
    # by constructing a synthetic crop is overkill, so validate the public contract
    # via a tiny fake reader.
    class _FakeReader:
        def __init__(self, text):
            self._text = text

        def readtext(self, *_a, **_k):
            return [self._text]

    crop = np.full((20, 60, 3), 255, dtype=np.uint8)
    # Slash dropped, digits run together -> "120137"; known_max=137 -> current 120.
    assert parse_hp_text(crop, _FakeReader("120137"), known_max=137) == (120, 137)
    # Single number with known max is clamped.
    assert parse_hp_text(crop, _FakeReader("88"), known_max=137) == (88, 137)


@pytest.mark.parametrize(("readings", "expected"), [
    (["58%"], 58.0),
    (["100"], 100.0),
    (["581%", "58%"], 58.0),
    (["581%", "581"], None),
])
def test_enemy_hp_ocr_rejects_impossible_percentages(readings, expected):
    texts = iter(readings)

    class Reader:
        def readtext(self, *_args, **_kwargs):
            return [next(texts)]

    crop = np.full((20, 60, 3), 255, dtype=np.uint8)
    assert parse_hp_percent(crop, Reader()) == expected


def test_ally_hp_rejects_dropped_digits_against_full_bar(monkeypatch):
    monkeypatch.setattr("src.cv_bridge.perception.parse_hp_text", lambda *_args, **_kwargs: (115, 151))
    perc = PerceptionModule.__new__(PerceptionModule)
    perc.ocr_enabled = True
    perc._get_ocr_reader = lambda: None
    text = np.full((20, 60, 3), 255, dtype=np.uint8)
    bar = np.zeros((20, 100, 3), dtype=np.uint8)
    bar[6:14, :, 1] = 255
    result = perc._read_ally_hp(text, 151, bar_crop=bar)
    assert result["hp"] is None
    assert result["hp_source"] == "ally_bar_contradiction"


def test_bar_percentage_full_and_empty():
    full = np.zeros((20, 100, 3), dtype=np.uint8)
    full[:, :, 1] = 255  # solid green
    assert get_hp_percentage_from_bar(full) > 0.95

    empty = np.zeros((20, 100, 3), dtype=np.uint8)
    assert get_hp_percentage_from_bar(empty) == 0.0

    half = np.zeros((20, 100, 3), dtype=np.uint8)
    half[:, :50, 1] = 255  # green left half
    assert 0.4 <= get_hp_percentage_from_bar(half) <= 0.6


def test_hp_bar_presence_rejects_saturated_scenery_but_accepts_bar_band():
    # Regression for a singleton-opponent capture: orange arena scenery filled
    # 93% of the empty slot-A crop and used to resurrect a stale opponent at 99%.
    scenery = np.full((52, 124, 3), (0, 165, 255), dtype=np.uint8)
    assert hp_bar_present(scenery) is False

    bar = np.zeros((52, 124, 3), dtype=np.uint8)
    bar[14:28, :80, 1] = 255
    assert hp_bar_present(bar) is True


def test_expanded_opponent_panel_detects_low_hp_chrome_but_not_empty_scenery():
    # The opponent crop intentionally includes stable red HUD chrome as well as
    # the complete bar. At 1% HP the fill alone is too small for the old 4% area
    # gate, while an actually empty slot has no HUD panel at all.
    low_hp_panel = np.zeros((72, 250, 3), dtype=np.uint8)
    low_hp_panel[0:18, 0:220, 2] = 255
    low_hp_panel[28:38, 0:3, 2] = 255
    assert hp_bar_present(low_hp_panel) is True

    empty_panel = np.zeros((72, 250, 3), dtype=np.uint8)
    assert hp_bar_present(empty_panel) is False


@pytest.mark.parametrize(("screenshot", "expected"), _LOW_HP_SCREENSHOTS)
def test_saved_low_hp_and_empty_opponent_panels(screenshot, expected):
    """Exact regression for the 8% miss and the prior 1%-plus-empty board."""
    if not screenshot.exists():
        pytest.skip(f"Saved live regression frame unavailable: {screenshot}")
    frame = cv2.imread(str(screenshot))
    if frame is None:
        pytest.skip(f"Saved live regression frame unreadable: {screenshot}")

    class _HPReader:
        ocr_enabled = True

        @staticmethod
        def _get_ocr_reader():
            return _reader()

    observed = []
    for key in ("opp_active_hp_slot_a", "opp_active_hp_slot_b"):
        x, y, w, h = _HP_REGIONS[key]
        crop = frame[y : y + h, x : x + w]
        result = PerceptionModule._read_enemy_hp(_HPReader(), crop)
        observed.append(result["hp_percent"] if result["hp_bar_present"] else None)

    assert tuple(observed) == expected
