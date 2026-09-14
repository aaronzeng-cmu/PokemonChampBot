"""Select ordered buffered evidence without turning old menus into commands."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

from src.cv_bridge.frame_stream import FramePacket


@dataclass
class EvidenceBatch:
    packets: list[FramePacket]
    coalesced_ids: list[int]
    lost_ids: list[int]
    timing_gaps: list[dict]


def select_evidence(packets: tuple[FramePacket, ...] | list[FramePacket], *,
                    after_id: int, limit: int = 32, max_gap_s: float = 2.0,
                    previous_capture_s: float | None = None) -> EvidenceBatch:
    if limit < 1:
        raise ValueError("evidence batch limit must be positive")
    retained: list[FramePacket] = []
    coalesced, lost = [], []
    timing_gaps = []
    last_digest = None
    expected = after_id + 1
    for packet in packets:
        if packet.frame_id <= after_id:
            continue
        if previous_capture_s is not None and packet.capture_finished_s - previous_capture_s > max_gap_s:
            timing_gaps.append({"before_frame_id": packet.frame_id,
                                "duration_s": packet.capture_finished_s - previous_capture_s})
        previous_capture_s = packet.capture_finished_s
        lost.extend(range(expected, packet.frame_id))
        expected = packet.frame_id + 1
        digest = hashlib.blake2b(str(packet.image.shape).encode() + packet.image.tobytes(), digest_size=16).digest()
        if retained and digest == last_digest:
            coalesced.append(retained[-1].frame_id)
            retained[-1] = packet
        else:
            retained.append(packet)
        last_digest = digest
    if len(retained) > limit:
        lost.extend(packet.frame_id for packet in retained[:-limit])
        retained = retained[-limit:]
    return EvidenceBatch(retained, coalesced, sorted(set(lost)), timing_gaps)
