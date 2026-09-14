"""Regression coverage for the two real Bring-4 preview layouts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from src.cv_bridge.perception import PerceptionModule


FIXTURES = Path(__file__).parent / "fixtures" / "preview_selection"
_SLOT_Y = (211, 337, 463, 589, 715, 826)


def _fixture_perception(
    *,
    fixture_name: str,
    origin: tuple[int, int],
    valid_layout: str,
    order_by_slot: dict[int, int],
) -> tuple[PerceptionModule, np.ndarray]:
    fixture = FIXTURES / fixture_name
    assert fixture.is_file(), fixture
    frame = np.asarray(Image.open(fixture).convert("RGB"))
    ox, oy = origin

    perception = PerceptionModule.__new__(PerceptionModule)
    perception.ocr_enabled = True
    perception.teampreview_regions = {
        f"roster_slot_{slot}": [258 - ox, y - oy]
        for slot, y in enumerate(_SLOT_Y, start=1)
    }
    perception._read_preview_counter = lambda _frame: {  # type: ignore[method-assign]
        "selected": 4,
        "required": 4,
        "text": "4/4",
    }

    calls: list[tuple[str, int]] = []

    def fake_ocr(crop: np.ndarray, **_kwargs: object) -> str:
        # The reader visits all six rows in each layout.  The fixture itself is
        # the real captured image; this deterministic OCR shim isolates layout
        # selection from EasyOCR model/version drift in unit tests.
        del crop
        index = len(calls)
        layout = "standing_by" if index < 6 else "pre_confirm"
        slot = (index % 6) + 1
        calls.append((layout, slot))
        if layout == valid_layout and slot in order_by_slot:
            return str(order_by_slot[slot])
        return ""

    perception._ocr_crop = fake_ocr  # type: ignore[method-assign]
    return perception, frame


def test_pre_confirm_fixture_uses_left_badge_layout() -> None:
    perception, frame = _fixture_perception(
        fixture_name="pre_confirm_left_roster.png",
        origin=(60, 130),
        valid_layout="pre_confirm",
        order_by_slot={3: 1, 4: 3, 5: 2, 6: 4},
    )

    result = perception.read_manual_preview_selection(frame, expected=4)

    assert result["status"] == "ready"
    assert result["layout"] == "pre_confirm"
    assert result["slots"] == [3, 5, 4, 6]
    assert result["layout_candidates"] == ["pre_confirm"]
    assert result["layouts"]["pre_confirm"][2]["crop_box"][0] == 8


def test_standing_by_fixture_uses_shifted_badge_layout() -> None:
    perception, frame = _fixture_perception(
        fixture_name="standing_by_roster.png",
        origin=(250, 130),
        valid_layout="standing_by",
        order_by_slot={3: 1, 4: 3, 5: 2, 6: 4},
    )

    result = perception.read_manual_preview_selection(frame, expected=4)

    assert result["status"] == "ready"
    assert result["layout"] == "standing_by"
    assert result["slots"] == [3, 5, 4, 6]
    assert result["layout_candidates"] == ["standing_by"]
    assert result["layouts"]["standing_by"][2]["crop_box"][0] == 36


def test_preview_layouts_with_different_permutations_fail_closed() -> None:
    perception, fixture_frame = _fixture_perception(
        fixture_name="standing_by_roster.png",
        origin=(250, 130),
        valid_layout="standing_by",
        order_by_slot={3: 1, 4: 3, 5: 2, 6: 4},
    )
    # Use a full-size frame so both candidate crop columns are in bounds; the
    # real standing-by crop is embedded at its captured screen location.
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame[130 : 130 + fixture_frame.shape[0], 250 : 250 + fixture_frame.shape[1]] = fixture_frame
    perception.teampreview_regions = {
        f"roster_slot_{slot}": [258, y] for slot, y in enumerate(_SLOT_Y, start=1)
    }

    # Make the alternate layout look like a different complete permutation.
    calls = 0

    def ambiguous_ocr(crop: np.ndarray, **_kwargs: object) -> str:
        del crop
        nonlocal calls
        index = calls
        calls += 1
        slot = (index % 6) + 1
        orders = {3: 2, 4: 4, 5: 1, 6: 3}
        return str(({3: 1, 4: 3, 5: 2, 6: 4} if index < 6 else orders).get(slot, ""))

    perception._ocr_crop = ambiguous_ocr  # type: ignore[method-assign]
    result = perception.read_manual_preview_selection(frame, expected=4)

    assert result["status"] == "unavailable", result
    assert result["reason"] == "selection_layout_ambiguous"
