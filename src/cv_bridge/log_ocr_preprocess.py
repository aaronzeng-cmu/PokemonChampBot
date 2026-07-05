"""Battle-log box preprocessing: temporal blend + luminance threshold for OCR."""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

# Default temporal window: ~0.2–0.4s at 15–20 fps (8 frames @ 0.15s ≈ 1.2s max;
# we cap at 8 so older animation does not dilute a fresh line).
DEFAULT_LOG_BUFFER_SIZE = 8
DEFAULT_LOG_THRESH = 200
# Minimum fraction of near-white pixels for a crop to count as "log text present".
# Empty log boxes are mostly dark arena; active lines are bright UI glyphs.
DEFAULT_LOG_TEXT_PIXEL_FRAC = 0.004
DEFAULT_LOG_TEXT_LUMA = 200


def preprocess_log_box_for_ocr(
    frame_buffer: list[np.ndarray] | np.ndarray,
    *,
    thresh: int = DEFAULT_LOG_THRESH,
    morph_close: bool = True,
    scale: int = 2,
) -> np.ndarray | None:
    """Prepare a battle-log crop for OCR.

    1. Temporal median over ``frame_buffer`` blurs the animated background while
       reinforcing static white text.
    2. Grayscale + strict high-luminance threshold isolates UI text.
    3. Optional morphological closing reconnects broken glyph strokes.
    4. Invert to black-on-white (EasyOCR-friendly).

    ``frame_buffer`` may be a single BGR crop or a list of recent crops.
    """
    if isinstance(frame_buffer, np.ndarray):
        frames = [frame_buffer]
    else:
        frames = [f for f in frame_buffer if f is not None and getattr(f, "size", 0) > 0]
    if not frames:
        return None

    if len(frames) == 1:
        blended = frames[0]
    else:
        stacked = np.stack(frames, axis=0)
        blended = np.median(stacked, axis=0).astype(np.uint8)

    if blended.ndim == 3:
        gray = cv2.cvtColor(blended, cv2.COLOR_BGR2GRAY)
    else:
        gray = blended

    if scale > 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    _, binary = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    if morph_close:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    inverted = cv2.bitwise_not(binary)
    return cv2.copyMakeBorder(inverted, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)


def log_crop_has_text(
    crop: np.ndarray | None,
    *,
    luma: int = DEFAULT_LOG_TEXT_LUMA,
    min_frac: float = DEFAULT_LOG_TEXT_PIXEL_FRAC,
) -> bool:
    """True when the log crop looks like it contains bright UI text.

    Used to avoid pushing empty frames into the temporal buffer: at low sample
    rates a single active line diluted by empty neighbors median-blends to
    nothing (e.g. "Meteor Beam" present on one frame, blank on the rest).
    """
    if crop is None or crop.size == 0:
        return False
    if crop.ndim == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop
    bright = int(np.count_nonzero(gray >= luma))
    return bright >= max(1, int(gray.size * min_frac))


class LogFrameBuffer:
    """Rolling buffer of battle-log crops for temporal median blending."""

    def __init__(self, maxlen: int = DEFAULT_LOG_BUFFER_SIZE) -> None:
        self.maxlen = max(1, int(maxlen))
        self._frames: deque[np.ndarray] = deque(maxlen=self.maxlen)

    def clear(self) -> None:
        self._frames.clear()

    def push(self, crop: np.ndarray | None) -> None:
        if crop is None or crop.size == 0:
            return
        self._frames.append(crop.copy())

    def push_if_text(self, crop: np.ndarray | None) -> bool:
        """Push only when the crop has text; clear the buffer on empty crops.

        Returns True when the crop was kept (text present).
        """
        if not log_crop_has_text(crop):
            self.clear()
            return False
        self.push(crop)
        return True

    def __len__(self) -> int:
        return len(self._frames)

    def frames(self) -> list[np.ndarray]:
        return list(self._frames)

    def preprocess(
        self,
        *,
        thresh: int = DEFAULT_LOG_THRESH,
        morph_close: bool = True,
        scale: int = 2,
    ) -> np.ndarray | None:
        if not self._frames:
            return None
        return preprocess_log_box_for_ocr(
            self.frames(),
            thresh=thresh,
            morph_close=morph_close,
            scale=scale,
        )
