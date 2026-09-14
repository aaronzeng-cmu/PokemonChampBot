"""Battle-log OCR preprocessing: temporal blend + threshold."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.cv_bridge.log_ocr_preprocess import (
    LogFrameBuffer,
    log_crops_show_same_message,
    preprocess_log_box_for_ocr,
)


def _synthetic_log_frames(
    n: int = 5,
    *,
    text: str = "TEST",
    bg_seed: int = 0,
) -> list[np.ndarray]:
    """Build frames with static white text on a shifting colored background."""
    rng = np.random.default_rng(bg_seed)
    h, w = 40, 200
    frames: list[np.ndarray] = []
    for i in range(n):
        bg = rng.integers(40, 180, size=(h, w, 3), dtype=np.uint8)
        # Simulate animation: shift background horizontally each frame.
        bg = np.roll(bg, shift=i * 3, axis=1)
        frame = bg.copy()
        cv2.putText(
            frame,
            text,
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        frames.append(frame)
    return frames


def test_preprocess_single_frame_returns_inverted_binary():
    frames = _synthetic_log_frames(1)
    out = preprocess_log_box_for_ocr(frames, scale=1, morph_close=False)
    assert out is not None
    assert out.ndim == 2
    assert out.dtype == np.uint8
    # Border is white (255); text strokes should be dark after invert.
    assert out.min() < 128


def test_temporal_median_preserves_static_text():
    frames = _synthetic_log_frames(8)
    single = preprocess_log_box_for_ocr([frames[0]], scale=1, morph_close=False)
    blended = preprocess_log_box_for_ocr(frames, scale=1, morph_close=False)
    assert single is not None and blended is not None
    # Blended output should retain a strong text signal (non-uniform ink).
    assert blended.std() > 20


def test_log_frame_buffer_respects_maxlen():
    buf = LogFrameBuffer(maxlen=3)
    for i in range(5):
        buf.push(np.full((4, 4, 3), i, dtype=np.uint8))
    assert len(buf) == 3
    assert buf.frames()[0][0, 0, 0] == 2


def test_log_frame_buffer_clear():
    buf = LogFrameBuffer()
    buf.push(np.zeros((2, 2, 3), dtype=np.uint8))
    buf.clear()
    assert len(buf) == 0
    assert buf.preprocess() is None


def test_preprocess_empty_returns_none():
    assert preprocess_log_box_for_ocr([]) is None


def test_log_frame_buffer_starts_fresh_when_sentence_changes():
    first = _synthetic_log_frames(2, text="ATTACK", bg_seed=1)
    second = _synthetic_log_frames(1, text="FAINTED", bg_seed=2)[0]
    assert log_crops_show_same_message(first[0], first[1]) is True
    assert log_crops_show_same_message(first[1], second) is False

    buf = LogFrameBuffer(maxlen=8)
    assert buf.push_if_text(first[0]) is True
    assert buf.push_if_text(first[1]) is True
    assert len(buf) == 2
    assert buf.push_if_text(second) is True
    # The new sentence must not be median-blended with the old one.
    assert len(buf) == 1
