"""Bounded action transactions: sent input is not proof of acceptance."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
import time


class ActionAcknowledgementError(RuntimeError):
    pass


@dataclass(frozen=True)
class ScreenEvidence:
    frame_id: int
    captured_at_s: float
    state: str
    command_slot: int | None = None
    frame: Any = None


class AcknowledgedActions:
    def __init__(self, *, read: Callable[[], ScreenEvidence | None], send: Callable[[Any], None],
                 record: Callable[[dict[str, Any]], None], clock: Callable[[], float] = time.monotonic,
                 pause: Callable[[float], None] = time.sleep, timeout_s: float = 3.0,
                 max_reads: int = 12, tap_delay_s: float = 0.1):
        self.read, self.send, self.record = read, send, record
        self.clock, self.pause = clock, pause
        self.timeout_s, self.max_reads = timeout_s, max_reads
        self.tap_delay_s = tap_delay_s
        self.sequence = 0

    def perform(self, name: str, taps: list[Any], **kwargs: Any) -> ScreenEvidence:
        try:
            return self._perform(name, taps, **kwargs)
        except ActionAcknowledgementError:
            raise
        except Exception as exc:
            self.record({"transaction_id": self.sequence, "name": name, "status": "unacknowledged",
                         "reason": "transport_or_perception_error", "error": str(exc)})
            raise ActionAcknowledgementError(f"{name}: transport or perception failed") from exc

    def _perform(self, name: str, taps: list[Any], *, before: Callable[[ScreenEvidence], bool],
                after: Callable[[ScreenEvidence], bool], retry_opener: bool = False,
                tap_delay_s: float | None = None) -> ScreenEvidence:
        self.sequence += 1
        transaction_id = self.sequence
        self.record({"transaction_id": transaction_id, "name": name, "status": "requested",
                     "tap_labels": [tap.label for tap in taps]})
        initial = self.read()
        if initial is None or not before(initial):
            self.record({"transaction_id": transaction_id, "name": name, "status": "rejected",
                         "reason": "precondition_unverified"})
            raise ActionAcknowledgementError(f"{name}: precondition not verified")
        # Only reversible menu openers may be retried, and only while the exact
        # source state/command slot remains visible. Never repeat a target/confirm.
        for attempt in range(1, 3 if retry_opener else 2):
            sent_at = self.clock()
            for tap in taps:
                self.send(tap)
                self.pause(self.tap_delay_s if tap_delay_s is None else tap_delay_s)
            sent_finished = self.clock()
            self.record({"transaction_id": transaction_id, "name": name, "status": "sent",
                         "attempt": attempt, "sent_at_s": sent_at, "sent_finished_s": sent_finished})
            latest = None
            for _ in range(self.max_reads):
                if self.clock() - sent_finished >= self.timeout_s:
                    break
                observed = self.read()
                if self.clock() - sent_finished >= self.timeout_s:
                    break
                if observed is not None and observed.frame_id > initial.frame_id and observed.captured_at_s >= sent_finished:
                    latest = observed
                    if after(observed):
                        self.record({"transaction_id": transaction_id, "name": name, "status": "acknowledged",
                                     "attempt": attempt, "frame_id": observed.frame_id,
                                     "state": observed.state, "command_slot": observed.command_slot})
                        return observed
                self.pause(0.05)
            if not (retry_opener and attempt == 1 and latest is not None
                    and latest.state == initial.state and latest.command_slot == initial.command_slot and before(latest)):
                break
            initial = latest
        self.record({"transaction_id": transaction_id, "name": name, "status": "unacknowledged",
                     "reason": "deadline_or_read_limit"})
        raise ActionAcknowledgementError(f"{name}: no visible acknowledgement")
