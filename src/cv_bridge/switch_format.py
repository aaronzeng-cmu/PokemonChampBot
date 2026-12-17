"""Ranked battle format (Singles or Doubles) read from the Switch team-preview screen.

The team preview header reads "Ranked Battles  Single Battle" or "... Double Battle" at the top centre, and
the prompt says "Select 3 Pokémon" (Singles) or "Select 4 Pokémon" (Doubles). Read the header first and fall
back to the prompt. Coordinates are for 1920x1080 frames and scale with the frame size.
"""
from __future__ import annotations

import re
from typing import Any, Literal

import numpy as np

BattleFormatName = Literal["singles", "doubles"]

# (x0, y0, x1, y1) in 1920x1080 pixels.
_HEADER_BOX = (930, 28, 1250, 86)
_PROMPT_BOX = (680, 215, 980, 305)


def _crop(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    h, w = frame.shape[:2]
    sx, sy = w / 1920.0, h / 1080.0
    x0, y0, x1, y1 = box
    return frame[int(y0 * sy):int(y1 * sy), int(x0 * sx):int(x1 * sx)]


def format_from_text(header: str, prompt: str = "") -> BattleFormatName | None:
    """Decide from OCR text; None when neither the header nor the prompt says."""
    head = header.lower()
    if "single" in head:
        return "singles"
    if "double" in head:
        return "doubles"
    match = re.search(r"select\s*([34])", prompt.lower())
    if match:
        return "singles" if match.group(1) == "3" else "doubles"
    return None


def detect_switch_battle_format(perc: Any, frame: np.ndarray) -> BattleFormatName | None:
    """Read the team-preview header (then the prompt) with the perception module's OCR."""
    if frame is None or getattr(perc, "_ocr_crop", None) is None:
        return None
    header = perc._ocr_crop(_crop(frame, _HEADER_BOX))
    found = format_from_text(header)
    if found is not None:
        return found
    return format_from_text("", perc._ocr_crop(_crop(frame, _PROMPT_BOX)))
