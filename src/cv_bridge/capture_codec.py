"""Lossless Android screencap decoding into the bridge's existing BGR pixels."""

from __future__ import annotations

import struct
import zlib

import cv2
import numpy as np


CAPTURE_BACKENDS = ("adb-png", "adb-raw", "adb-gzip")
MAX_CAPTURE_PIXELS = 4096 * 4096
MAX_RAW_BYTES = 16 + 4 * MAX_CAPTURE_PIXELS


def decompress_capture(payload: bytes) -> bytes:
    """Decode one bounded, complete gzip member; never accept a partial image."""
    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        data = decoder.decompress(payload, MAX_RAW_BYTES + 1)
    except zlib.error as exc:
        raise ValueError("invalid gzip capture") from exc
    if len(data) > MAX_RAW_BYTES or not decoder.eof or decoder.unused_data:
        raise ValueError("oversized, incomplete, or trailing gzip capture")
    return data


def decode_raw_capture(data: bytes) -> np.ndarray:
    """Decode the modern 16-byte (width, height, format, colorspace) header.

    Android's screencap writes tightly packed rows without stride padding.
    Require this exact layout rather than guessing a legacy 12-byte header:
    guessing could mistake a truncated modern capture for a complete old one.
    Unsupported formats/colorspaces fail explicitly; adb-png remains available.
    """
    if len(data) < 16:
        raise ValueError("truncated screencap header")
    width, height, pixel_format, colorspace = struct.unpack_from("<4I", data)
    if not width or not height or width * height > MAX_CAPTURE_PIXELS:
        raise ValueError("invalid screencap dimensions")
    # 0 is unspecified; 1 is sRGB. Wide-gamut frames need color management,
    # so they must not silently enter the existing sRGB perception pipeline.
    if colorspace not in {0, 1}:
        raise ValueError("unsupported screencap colorspace; use adb-png")
    formats = {
        1: (4, cv2.COLOR_RGBA2BGR),  # RGBA_8888
        2: (4, cv2.COLOR_RGBA2BGR),  # RGBX_8888
        3: (3, cv2.COLOR_RGB2BGR),   # RGB_888
        4: (2, cv2.COLOR_BGR5652BGR),
        5: (4, cv2.COLOR_BGRA2BGR),
    }
    if pixel_format not in formats:
        raise ValueError("unsupported screencap pixel format; use adb-png")
    channels, conversion = formats[pixel_format]
    if len(data) != 16 + width * height * channels:
        raise ValueError("screencap payload length does not match header")
    pixels = np.frombuffer(data, dtype=np.uint8, offset=16).reshape(height, width, channels)
    return cv2.cvtColor(pixels, conversion)
