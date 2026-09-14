import gzip
import struct
import subprocess
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.cv_bridge.capture_codec import decode_raw_capture, decompress_capture
from src.cv_bridge.emulator_bridge import EmulatorBridge


IMAGE = np.array([[[0, 0, 255], [0, 255, 0], [255, 0, 0]],
                  [[123, 45, 67], [255, 255, 255], [0, 0, 0]]], dtype=np.uint8)


def raw_image(image=IMAGE):
    return struct.pack("<4I", image.shape[1], image.shape[0], 1, 1) + cv2.cvtColor(image, cv2.COLOR_BGR2RGBA).tobytes()


@pytest.mark.parametrize("backend", ["adb-png", "adb-raw", "adb-gzip"])
def test_backends_preserve_pixels_and_report_timing(monkeypatch, backend):
    payload = {
        "adb-png": cv2.imencode(".png", IMAGE)[1].tobytes(),
        "adb-raw": raw_image(), "adb-gzip": gzip.compress(raw_image()),
    }[backend]
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert kwargs["timeout"] == 30
        return SimpleNamespace(returncode=0, stdout=payload)

    monkeypatch.setattr("src.cv_bridge.emulator_bridge.subprocess.run", run)
    bridge = EmulatorBridge(auto_connect=False, capture_backend=backend)
    assert np.array_equal(bridge.get_screen(), IMAGE)
    assert bridge._last_raw_size == (3, 2)
    assert bridge.last_capture_metrics["backend"] == backend
    assert bridge.last_capture_metrics["success"]
    assert bridge.last_capture_metrics["payload_bytes"] == len(payload)
    assert bridge.last_capture_metrics["total_s"] >= bridge.last_capture_metrics["adb_elapsed_s"] >= 0
    assert len(calls) == 1
    if backend == "adb-gzip":
        assert calls[0][-2:] == ["exec-out", "screencap | gzip -1"]


@pytest.mark.parametrize("pixel_format,channels,pixel", [
    (1, 4, [255, 0, 0, 255]), (2, 4, [255, 0, 0, 0]),
    (3, 3, [255, 0, 0]), (4, 2, [0, 248]), (5, 4, [0, 0, 255, 255]),
])
def test_supported_raw_formats_have_correct_channel_order(pixel_format, channels, pixel):
    raw = struct.pack("<4I", 1, 1, pixel_format, 1) + bytes(pixel)
    image = decode_raw_capture(raw)
    # RGB565 expands five red bits to 248, matching OpenCV's conversion.
    assert image.tolist() == [[[0, 0, 248 if pixel_format == 4 else 255]]]


@pytest.mark.parametrize("payload", [
    b"", raw_image()[:-1], raw_image()[:-4], raw_image() + b"tail",
    struct.pack("<4I", 0, 2, 1, 1),
    struct.pack("<4I", 2**31, 2**31, 1, 1),
    struct.pack("<4I", 1, 1, 43, 1) + b"1234",
    struct.pack("<4I", 1, 1, 1, 2) + b"1234",
])
def test_invalid_raw_frames_are_rejected_without_guessing(payload):
    with pytest.raises(ValueError):
        decode_raw_capture(payload)


@pytest.mark.parametrize("payload", [b"not gzip", gzip.compress(raw_image())[:-4], gzip.compress(raw_image()) + b"tail"])
def test_incomplete_or_extra_gzip_data_is_rejected(payload):
    with pytest.raises(ValueError):
        decompress_capture(payload)


def test_gzip_decode_has_a_memory_bound(monkeypatch):
    monkeypatch.setattr("src.cv_bridge.capture_codec.MAX_RAW_BYTES", 100)
    with pytest.raises(ValueError, match="oversized"):
        decompress_capture(gzip.compress(b"x" * 101))


def test_failed_capture_never_reuses_pixels_or_silently_falls_back(monkeypatch):
    payloads = iter([raw_image(), b"bad", raw_image()])
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout=next(payloads))

    monkeypatch.setattr("src.cv_bridge.emulator_bridge.subprocess.run", run)
    bridge = EmulatorBridge(auto_connect=False, capture_backend="adb-raw")
    assert bridge.get_screen() is not None
    assert bridge.get_screen() is None
    assert not bridge.last_capture_metrics["success"]
    assert "error" in bridge.last_capture_metrics
    assert bridge.get_screen() is not None
    assert "error" not in bridge.last_capture_metrics
    assert len(calls) == 3


def test_capture_timeout_is_reported(monkeypatch):
    def timeout(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr("src.cv_bridge.emulator_bridge.subprocess.run", timeout)
    bridge = EmulatorBridge(auto_connect=False, capture_backend="adb-gzip")
    assert bridge.get_screen() is None
    assert "TimeoutExpired" in bridge.last_capture_metrics["error"]
    assert bridge.last_capture_metrics["adb_elapsed_s"] >= 0


def test_raw_capture_preserves_rotation_and_tap_coordinate_mapping(monkeypatch):
    monkeypatch.setattr("src.cv_bridge.emulator_bridge.subprocess.run",
                        lambda *a, **k: SimpleNamespace(returncode=0, stdout=raw_image()))
    bridge = EmulatorBridge(auto_connect=False, capture_backend="adb-raw", rotation="90cw")
    assert np.array_equal(bridge.get_screen(), cv2.rotate(IMAGE, cv2.ROTATE_90_CLOCKWISE))
    assert bridge._to_device_coords(0, 0) == (2, 0)


def test_invalid_backend_fails_before_connecting():
    with pytest.raises(ValueError, match="unsupported capture backend"):
        EmulatorBridge(capture_backend="typo")
