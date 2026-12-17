"""Robust OCR helpers for HP fractions and health-bar fallback.

The Champions HUD draws HP as **white glyphs with a dark navy outline** on top of a
colored HP bar (green / yellow / red) that fades into a dark background. Plain
grayscale + Otsu thresholding bleeds the bright bar into the text and garbles the
``/`` separator (e.g. ``137/137`` -> ``1374137``).

The fix is to isolate "whiteness" via the per-pixel channel minimum: white text is
high in every channel, while green/yellow/red bar pixels and the dark background all
have a low minimum. Thresholding that map cleanly separates the digits regardless of
the current bar colour.
"""

from __future__ import annotations

import re
from typing import Any

import cv2
import numpy as np

from src.cv_bridge.battle_event_pipeline import OCRCandidate

_HP_FRACTION_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
_PERCENT_RE = re.compile(r"(\d+)\s*%")
_DIGITS_RE = re.compile(r"\d+")

_HP_ALLOWLIST = "0123456789/"
_PERCENT_ALLOWLIST = "0123456789%"

# A current HP value should never exceed max by more than this slack (OCR sanity).
_MAX_HP_SLACK = 1.2


def preprocess_hp_crop(crop: np.ndarray | None, *, scale: int = 3) -> np.ndarray | None:
    """Upscale + isolate white text as black-on-white for OCR.

    Returns a single-channel uint8 image (black digits on a white field, padded)
    or ``None`` if the crop is empty.
    """
    if crop is None or crop.size == 0:
        return None

    if crop.ndim == 3:
        # White text is high in R, G and B; coloured bar / dark bg are not.
        whiteness = crop.min(axis=2)
    else:
        whiteness = crop

    if scale and scale > 1:
        whiteness = cv2.resize(
            whiteness, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )

    # Otsu adapts to the crop; text becomes white (255) on black (0).
    _, binary = cv2.threshold(whiteness, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # EasyOCR is most reliable on dark text over a light field.
    binary = cv2.bitwise_not(binary)
    return cv2.copyMakeBorder(binary, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)


def _read_text(reader: Any, image: np.ndarray, allowlist: str, *, min_conf: float = 0.0) -> str:
    if min_conf <= 0.0:
        lines = reader.readtext(image, allowlist=allowlist, detail=0)
        return " ".join(str(line) for line in lines).strip()
    items = reader.readtext(image, allowlist=allowlist, detail=1)
    return " ".join(str(t) for (_b, t, c) in items if float(c) >= min_conf).strip()


def _read_candidate(
    reader: Any,
    image: np.ndarray,
    *,
    min_conf: float = 0.0,
    source: str,
    allowlist: str | None = None,
) -> OCRCandidate:
    """Return OCR text together with a length-weighted token confidence."""

    kwargs: dict[str, Any] = {"detail": 1}
    if allowlist is not None:
        kwargs["allowlist"] = allowlist
    items = reader.readtext(image, **kwargs)
    kept: list[tuple[str, float]] = []
    for _box, raw_text, raw_confidence in items:
        text = str(raw_text).strip()
        confidence = float(raw_confidence)
        if text and confidence >= min_conf:
            kept.append((text, confidence))
    if not kept:
        return OCRCandidate(text="", confidence=None, source=source)
    text = " ".join(token for token, _confidence in kept).strip()
    total_chars = sum(max(1, len(token)) for token, _confidence in kept)
    confidence = sum(
        max(1, len(token)) * token_confidence
        for token, token_confidence in kept
    ) / total_chars
    return OCRCandidate(text=text, confidence=float(confidence), source=source)


def read_text_lines(
    cropped_image: np.ndarray | None,
    reader: Any,
    *,
    scale: int = 2,
    min_conf: float = 0.0,
) -> str:
    """OCR free-form light text (legacy HP-style whiteness pipeline).

    Prefer :func:`read_battle_log_lines` for the battle-log box.
    """
    processed = preprocess_hp_crop(cropped_image, scale=scale)
    if processed is None:
        return ""
    if min_conf <= 0.0:
        lines = reader.readtext(processed, detail=0)
        return " ".join(str(line) for line in lines).strip()
    items = reader.readtext(processed, detail=1)
    return " ".join(str(t) for (_b, t, c) in items if float(c) >= min_conf).strip()


def read_popup_banner_lines(
    cropped_image: np.ndarray | None,
    reader: Any,
    *,
    scale: int = 2,
    min_conf: float = 0.30,
) -> str:
    """OCR white-on-dark mid-screen ability/item banners."""
    return read_text_lines(cropped_image, reader, scale=scale, min_conf=min_conf)


def read_battle_log_lines(
    frame_buffer: list[np.ndarray],
    reader: Any,
    *,
    thresh: int = 200,
    morph_close: bool = True,
    scale: int = 2,
    min_conf: float = 0.0,
) -> str:
    """OCR the battle-log box using temporal median blend + luminance threshold.

    ``frame_buffer`` holds recent BGR crops of the log region (5–10 frames).
    """
    frames = [f for f in frame_buffer if f is not None and f.size > 0]
    if not frames:
        return ""

    from src.cv_bridge.log_ocr_preprocess import preprocess_log_box_for_ocr

    processed = preprocess_log_box_for_ocr(
        frames,
        thresh=thresh,
        morph_close=morph_close,
        scale=scale,
    )
    if processed is None:
        return ""

    rgb = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
    if min_conf <= 0.0:
        lines = reader.readtext(rgb, detail=0)
        return " ".join(str(line) for line in lines).strip()
    items = reader.readtext(rgb, detail=1)
    return " ".join(str(t) for (_b, t, c) in items if float(c) >= min_conf).strip()


def read_battle_log_candidate(
    frame_buffer: list[np.ndarray],
    reader: Any,
    *,
    thresh: int = 200,
    morph_close: bool = True,
    scale: int = 2,
    min_conf: float = 0.0,
    source: str = "temporal_easyocr",
) -> OCRCandidate:
    """Detailed battle-log OCR retaining the confidence lost by the legacy API."""

    frames = [frame for frame in frame_buffer if frame is not None and frame.size > 0]
    if not frames:
        return OCRCandidate(text="", confidence=None, source=source)

    from src.cv_bridge.log_ocr_preprocess import preprocess_log_box_for_ocr

    processed = preprocess_log_box_for_ocr(
        frames,
        thresh=thresh,
        morph_close=morph_close,
        scale=scale,
    )
    if processed is None:
        return OCRCandidate(text="", confidence=None, source=source)
    rgb = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
    return _read_candidate(
        reader,
        rgb,
        min_conf=min_conf,
        source=source,
    )


def read_text_candidate(
    cropped_image: np.ndarray | None,
    reader: Any,
    *,
    scale: int = 2,
    min_conf: float = 0.0,
    source: str = "single_frame_easyocr",
) -> OCRCandidate:
    """Detailed single-frame OCR using the legacy light-text preprocessing."""

    processed = preprocess_hp_crop(cropped_image, scale=scale)
    if processed is None:
        return OCRCandidate(text="", confidence=None, source=source)
    return _read_candidate(
        reader,
        processed,
        min_conf=min_conf,
        source=source,
    )


def parse_hp_text(
    cropped_image: np.ndarray,
    reader: Any,
    *,
    known_max: int | None = None,
    scale: int = 3,
    min_conf: float = 0.0,
    require_fraction: bool = False,
) -> tuple[int, int] | None:
    """Read a ``current/max`` HP fraction from a HUD crop.

    Returns ``(current_hp, max_hp)`` or ``None`` when nothing usable is read.
    ``known_max`` (e.g. from the teambuilder) lets us recover the current HP when
    the ``/`` separator is missed and the digits run together.
    """
    processed = preprocess_hp_crop(cropped_image, scale=scale)
    if processed is None:
        return None

    text = _read_text(reader, processed, _HP_ALLOWLIST, min_conf=min_conf)

    match = _HP_FRACTION_RE.search(text)
    if match:
        current, maximum = int(match.group(1)), int(match.group(2))
        if maximum > 0 and current <= maximum * _MAX_HP_SLACK:
            return current, maximum
    if require_fraction:
        # At native scale the tilted slash often reads as 1 or 7. Require the
        # entire fraction and a three-digit maximum, validated against the roster.
        joined = re.fullmatch(r"(\d{1,3})[17](\d{3})", text)
        if joined and 0 <= int(joined[1]) <= int(joined[2]) <= 450:
            return int(joined[1]), int(joined[2])
        return None

    digits = _DIGITS_RE.findall(text)
    if not digits:
        return None

    # Fallback: slash dropped. Try to recover using a known max HP.
    if known_max and known_max > 0:
        joined = "".join(digits)
        max_str = str(known_max)
        if joined.endswith(max_str) and len(joined) > len(max_str):
            current = int(joined[: -len(max_str)])
            return min(current, known_max), known_max
        return min(int(digits[0]), known_max), known_max

    if len(digits) >= 2:
        current, maximum = int(digits[0]), int(digits[1])
        if 0 < maximum <= 450 and current <= maximum * _MAX_HP_SLACK:
            return current, maximum

    # Recover slash misread as '1'/'7' in a run-on fraction (e.g. "1517151" ->
    # 151/151, "1641197" -> 164/197, even with a stray prefix token like "8 1641197").
    for tok in reversed(digits):
        if len(tok) >= 5:
            for sep_idx in range(1, len(tok) - 2):
                if tok[sep_idx] not in ("1", "7"):
                    continue
                lhs, rhs = int(tok[:sep_idx]), int(tok[sep_idx + 1 :])
                if 50 <= rhs <= 450 and 0 <= lhs <= rhs:
                    return lhs, rhs

    value = int(digits[0])
    if value > 450:
        return None
    return value, value


def parse_hp_percent(
    cropped_image: np.ndarray,
    reader: Any,
    *,
    scale: int = 3,
    min_conf: float = 0.0,
) -> float | None:
    """Read an enemy ``NN%`` HP readout. Returns percent in ``[0, 100]`` or ``None``."""
    # A different resize can separate the percent glyph from an extra OCR digit (58% -> 581%).
    for crop_scale in (scale, 2 if scale != 2 else 3):
        processed = preprocess_hp_crop(cropped_image, scale=crop_scale)
        if processed is None:
            return None
        text = _read_text(reader, processed, _PERCENT_ALLOWLIST, min_conf=min_conf)
        percent = _PERCENT_RE.search(text)
        digits = _DIGITS_RE.search(text)
        if digits is None:
            return None
        value = int(percent.group(1) if percent else digits.group())
        if value <= 100:
            return float(value)
    return None


def _hp_bar_colour_mask(cropped_image: np.ndarray) -> np.ndarray | None:
    """Boolean mask of green / yellow / red HP-bar pixels, or ``None`` if unusable."""
    if cropped_image is None or cropped_image.size == 0 or cropped_image.ndim != 3:
        return None
    hsv = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2HSV)
    # Saturated, bright pixels only (excludes dark background / white text outline).
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    hue = hsv[:, :, 0]
    bright = (sat > 80) & (val > 80)
    green = (hue >= 35) & (hue <= 90)
    yellow = (hue >= 18) & (hue < 35)
    red = (hue <= 12) | (hue >= 168)
    return bright & (green | yellow | red)


def hp_bar_present(
    cropped_image: np.ndarray,
    *,
    min_frac: float = 0.04,
    max_frac: float = 0.75,
) -> bool:
    """True when the crop contains a real HP bar (not an empty / missing slot).

    Empty opponent slots (one mon fainted, not yet replaced) have no bar chrome;
    colour-mask fill on those crops is noise and must not keep a stale active.
    The upper bound rejects saturated scenery that fills almost the entire crop;
    a real horizontal HP bar only occupies part of the configured rectangle.
    """
    bar_mask = _hp_bar_colour_mask(cropped_image)
    if bar_mask is None:
        return False
    fraction = float(bar_mask.mean())
    return min_frac <= fraction <= max_frac


def get_hp_percentage_from_bar(cropped_image: np.ndarray) -> float:
    """Estimate HP fill from a coloured health bar via column-wise colour masking.

    Masks green / yellow / red bar pixels and returns the fraction of bar columns
    that contain bar colour (fill is left-anchored), in ``[0.0, 1.0]``. Use this for
    enemies that show only a visual bar with no numeric readout.
    """
    bar_mask = _hp_bar_colour_mask(cropped_image)
    if bar_mask is None:
        return 0.0

    width = bar_mask.shape[1]
    if width == 0:
        return 0.0

    # A column counts as "filled" if a meaningful number of its pixels are bar colour.
    col_counts = bar_mask.sum(axis=0)
    height = bar_mask.shape[0]
    filled_cols = int(np.count_nonzero(col_counts > max(1, height * 0.15)))
    return float(filled_cols) / float(width)


def get_hp_bar_right_edge(cropped_image: np.ndarray) -> float:
    """Estimate HP bar fill from the rightmost filled bar column in ``[0.0, 1.0]``.

    Unlike :func:`get_hp_percentage_from_bar`, which counts every bar-coloured
    column and undercounts full ally bars when white ``cur/max`` digits sit on
    top of the bar, the rightmost filled column tracks the visual bar's fill
    edge even through overlaid white text.
    """
    bar_mask = _hp_bar_colour_mask(cropped_image)
    if bar_mask is None:
        return 0.0

    width = bar_mask.shape[1]
    if width == 0:
        return 0.0

    col_counts = bar_mask.sum(axis=0)
    height = bar_mask.shape[0]
    filled_indices = np.flatnonzero(col_counts > max(1, height * 0.15))
    if filled_indices.size == 0:
        return 0.0
    return float(int(filled_indices[-1]) + 1) / float(width)
