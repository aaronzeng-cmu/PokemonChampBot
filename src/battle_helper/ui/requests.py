"""Request identity and in-flight coalescing. No Qt."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from ..contracts import BattleSnapshot
from ..observation_adapter import SourceHealth
from ..switch_preview import SwitchOption
from .presentation import HelperPresentation, SourceKind, UiMode


def board_identity(snapshot: BattleSnapshot | None) -> tuple[str, str, int, str]:
    """Stable board key. Journal sequence is display-only and must not retrigger analysis."""

    if snapshot is None:
        return ("", "", 0, "")
    return (
        snapshot.session_id,
        snapshot.battle_id,
        snapshot.lifecycle_epoch,
        snapshot.context_fingerprint(),
    )


@dataclass(frozen=True)
class AnalysisRequest:
    """One worker job. A candidate change at the same sequence is still new."""

    revision: int
    source_generation: int
    snapshot: BattleSnapshot | None
    own_sets: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    source_health: SourceHealth = field(default_factory=lambda: SourceHealth(source="none"))
    source_kind: SourceKind = "none"
    source_name: str = ""
    replay_index: int = 0
    replay_count: int = 0
    selected_bundle_id: str = ""
    mega_choices: Mapping[str, str] = field(default_factory=dict)
    switch_options: Mapping[str, tuple[SwitchOption, ...]] = field(default_factory=dict)
    switch_selected: Mapping[str, str] = field(default_factory=dict)
    frozen: bool = False
    ui_mode: UiMode = "companion"
    issues: tuple[str, ...] = ()
    observed_snapshot: BattleSnapshot | None = None

    @property
    def identity(self) -> tuple[str, str, int, int, str]:
        if self.snapshot is None:
            return ("", "", 0, 0, "")
        return (
            self.snapshot.session_id,
            self.snapshot.battle_id,
            self.snapshot.lifecycle_epoch,
            self.snapshot.sequence,
            self.snapshot.context_fingerprint(),
        )


class RequestGate:
    """One in-flight calculation and one replaceable pending request."""

    def __init__(self) -> None:
        self.revision = 0
        self.source_generation = 0
        self.in_flight: int | None = None
        self.pending: AnalysisRequest | None = None

    def next_revision(self) -> int:
        self.revision += 1
        return self.revision

    def bump_source(self) -> int:
        self.source_generation += 1
        self.pending = None
        return self.source_generation

    def invalidate_pending(self) -> int:
        """Reject an in-flight board and discard queued work after battle end."""
        self.pending = None
        return self.next_revision()

    def submit(self, request: AnalysisRequest) -> AnalysisRequest | None:
        """Return the request to send now, or None when it replaces the pending slot."""
        if self.in_flight is None:
            self.in_flight = request.revision
            return request
        self.pending = request
        return None

    def accept(self, presentation: HelperPresentation) -> bool:
        return (
            presentation.request_revision == self.revision
            and presentation.source_generation == self.source_generation
        )

    def finish(self, presentation: HelperPresentation) -> tuple[bool, AnalysisRequest | None]:
        """Whether to paint this result, plus the next queued request if any."""
        if self.in_flight == presentation.request_revision:
            self.in_flight = None
        accepted = self.accept(presentation)
        nxt: AnalysisRequest | None = None
        if self.in_flight is None and self.pending is not None:
            nxt = self.pending
            self.pending = None
            self.in_flight = nxt.revision
        return accepted, nxt

    def stop_intake(self) -> None:
        self.pending = None
