from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from src.cv_bridge.frame_stream import FrameArchive, FramePacket, SharedFrameSource
from src.cv_bridge.frame_replay import RecordedFrames


def packet(index, at=None):
    at = float(index) if at is None else at
    return FramePacket(index, at, at + 0.01, "2026-09-07T00:00:00+00:00",
                       np.full((12, 16, 3), index, dtype=np.uint8))


def test_archive_round_trip_never_overwrites_and_checks_pixels(tmp_path):
    root = tmp_path / "capture"
    archive = FrameArchive(root)
    archive.submit(packet(1))
    archive.submit(packet(2))
    archive.close()
    archive.close()
    saved = RecordedFrames(root)
    assert saved.diagnostics()["archive_closed_cleanly"]
    assert np.array_equal(saved.packet(saved.by_id[2]).image, packet(2).image)
    with pytest.raises(FileExistsError):
        FrameArchive(root)
    (root / saved.by_id[1]["path"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        saved.packet(saved.by_id[1])


def test_writer_overflow_is_explicit_and_does_not_block_capture(tmp_path, monkeypatch):
    import src.cv_bridge.frame_stream as module
    entered, release = threading.Event(), threading.Event()
    encode = module.cv2.imencode

    def blocked(*args):
        entered.set()
        assert release.wait(5)
        return encode(*args)

    monkeypatch.setattr(module.cv2, "imencode", blocked)
    archive = FrameArchive(tmp_path / "capture", queue_size=1)
    try:
        archive.submit(packet(1))
        assert entered.wait(5)
        archive.submit(packet(2))
        archive.submit(packet(3))
    finally:
        release.set()
        archive.close()
    diagnostics = RecordedFrames(archive.root).diagnostics()
    assert diagnostics["captured_frames"] == 3
    assert diagnostics["saved_frames"] == 2
    assert diagnostics["archive_drops"] == 1
    assert diagnostics["captured_but_unsaved_ids"] == [3]


def test_single_capture_owner_fresh_reads_and_bounded_memory(tmp_path):
    class Bridge:
        def __init__(self):
            self.callers = set()
            self.buffer = np.zeros((8, 8, 3), dtype=np.uint8)
            self.count = 0

        def get_screen(self):
            self.callers.add(threading.current_thread().name)
            self.count += 1
            self.buffer.fill(self.count)
            return self.buffer

    bridge = Bridge()
    archive = FrameArchive(tmp_path / "capture")
    source = SharedFrameSource(bridge, archive=archive, interval_s=0.01, buffer_size=2)
    source.start()
    try:
        first = source.latest(timeout_s=5)
        assert first is not None
        original = first.image.copy()
        # Slow processing is represented by waiting while capture continues.
        later = source.latest(after_id=first.frame_id + 4, timeout_s=5)
        assert later is not None
        assert len(source.buffered_after(0)) == 2
        assert np.array_equal(first.image, original)
        assert not first.image.flags.writeable
        new_screen = source.get_screen()
        assert new_screen is not None and new_screen[0, 0, 0] > later.image[0, 0, 0]
        assert source.latest(after_id=100000, timeout_s=0.01) is None
    finally:
        source.close()
    assert bridge.callers == {"shared-frames"}
    assert RecordedFrames(archive.root).diagnostics()["saved_frames"] >= 6


def test_capture_failure_and_backend_exception_are_reported(tmp_path):
    class Bridge:
        calls = 0

        def get_screen(self):
            self.calls += 1
            if self.calls == 1:
                return None
            raise RuntimeError("device gone")

    archive = FrameArchive(tmp_path / "capture")
    source = SharedFrameSource(Bridge(), archive=archive, interval_s=0.01)
    source.start()
    with pytest.raises(RuntimeError, match="source failed"):
        source.latest(timeout_s=5)
    with pytest.raises(RuntimeError, match="source failed"):
        source.close()
    assert RecordedFrames(archive.root).diagnostics()["capture_failures"] == 1


def test_writer_failure_is_propagated(tmp_path, monkeypatch):
    import src.cv_bridge.frame_stream as module
    monkeypatch.setattr(module.cv2, "imencode", lambda *_args: (False, None))
    archive = FrameArchive(tmp_path / "capture")
    archive.submit(packet(1))
    with pytest.raises(RuntimeError, match="writer failed"):
        archive.close()
    assert not RecordedFrames(archive.root).diagnostics()["archive_closed_cleanly"]


@pytest.mark.parametrize("interval,size", [(0, 1), (float("nan"), 1), (1, 0)])
def test_invalid_capture_configuration(interval, size):
    with pytest.raises(ValueError):
        SharedFrameSource(object(), archive=object(), interval_s=interval, buffer_size=size)


def test_shadow_run_shares_capture_with_debug_screenshots_and_records_slow_processing(tmp_path, monkeypatch):
    from src.cv_bridge.shadow_loop import ShadowLoop
    from src.cv_bridge.perception import PerceptionModule

    class Bridge:
        callers = set()

        def get_screen(self):
            self.callers.add(threading.current_thread().name)
            return np.zeros((40, 40, 3), dtype=np.uint8)

    class SlowPerception(PerceptionModule):
        def perceive(self, frame):
            time.sleep(0.08)
            return super().perceive(frame)

    debug_frames = []
    bridge = Bridge()
    loop = ShadowLoop(
        bridge=bridge, perception=SlowPerception(ocr_enabled=False),
        save_screenshots=True, save_battle_log=False, screenshot_interval=0.01,
        screenshot_dir=tmp_path / "debug", frame_archive_dir=tmp_path / "raw",
        capture_interval=0.01, poll_interval=0,
    )
    monkeypatch.setattr(loop, "_poll_hotkey", lambda: None)
    monkeypatch.setattr(loop, "_save_screenshot", lambda _image, observation: debug_frames.append(observation))
    loop.run(max_iterations=3)
    recording = RecordedFrames(tmp_path / "raw")
    report = recording.diagnostics()
    assert report["processed_frames"] == 3
    assert report["saved_frames"] > 3
    assert report["saved_but_unprocessed_ids"]
    assert bridge.callers == {"shared-frames"}
    assert debug_frames and all(row["source_frame"]["frame_id"] in recording.by_id for row in debug_frames)
    ids = [row["frame_id"] for row in recording.processed]
    assert ids == sorted(set(ids))
    assert loop._frame_source._thread.is_alive() is False
    assert loop._screenshot_thread is None


def test_stale_cached_frame_is_not_used_when_capture_stalls(tmp_path):
    archive = FrameArchive(tmp_path / "capture")
    source = SharedFrameSource(object(), archive=archive)
    try:
        source._frames.append(packet(1, at=time.monotonic() - 10))
        assert source.latest(max_age_s=2, timeout_s=0) is None
        source._frames.append(packet(2, at=time.monotonic()))
        assert source.latest(max_age_s=2, timeout_s=0).frame_id == 2
    finally:
        source.close()
