import time

import numpy as np
import pytest

from src.cv_bridge.capture_benchmark import CaptureOnlyBridge, benchmark_capture
from src.cv_bridge.frame_replay import RecordedFrames


class FakeBridge:
    capture_backend = "fake"
    count = 0

    def get_screen(self):
        self.count += 1
        self.last_capture_metrics = {"backend": "fake", "success": True, "adb_elapsed_s": 0.001}
        return np.full((12, 16, 3), self.count % 256, dtype=np.uint8)


def test_benchmark_records_stages_and_replays_the_pixels(tmp_path):
    report = benchmark_capture(FakeBridge(), tmp_path / "run", seconds=0.1, interval_s=0.01)
    assert report["capture_and_archive_healthy"]
    assert report["capture_fps"] > 0
    assert not report["perception_enabled"]
    assert report["capture_stages"]["adb_elapsed_s"]["p50_s"] == 0.001
    assert report["archive_stages"]["encode_s"]["count"] == report["saved_frames"]
    recording = RecordedFrames(tmp_path / "run")
    packet = recording.packet(recording.frames[0])
    assert packet.metadata()["capture_metrics"]["backend"] == "fake"
    assert np.all(packet.image == 1)


def test_slow_consumer_exposes_eviction_and_staleness(tmp_path):
    class SlowPerception:
        def perceive(self, frame):
            time.sleep(0.07)
    report = benchmark_capture(FakeBridge(), tmp_path / "run", seconds=0.2,
                               interval_s=0.005, buffer_size=2, max_age_s=0.02,
                               perception=SlowPerception())
    assert report["perception_enabled"]
    assert report["evidence_lost_ids"]
    assert report["stale_at_processing_end"] > 0
    assert report["peak_batch_frames"] <= 2


def test_failed_capture_benchmark_is_bounded(tmp_path):
    class FailedBridge:
        def get_screen(self):
            return None
    report = benchmark_capture(FailedBridge(), tmp_path / "run", seconds=0.05, interval_s=0.01)
    assert not report["capture_and_archive_healthy"]
    assert report["capture_failures"] > 0
    assert report["capture_fps"] == 0


def test_benchmark_bridge_cannot_send_input():
    bridge = CaptureOnlyBridge(auto_connect=False)
    with pytest.raises(RuntimeError, match="cannot send input"):
        bridge.tap(1, 2)
    with pytest.raises(RuntimeError, match="cannot send input"):
        bridge.swipe(1, 2, 3, 4)
