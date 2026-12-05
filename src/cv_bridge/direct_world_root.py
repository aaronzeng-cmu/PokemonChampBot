"""World-root acquisition: owned native pointer first, heap scan as fallback.

The live reader in ``direct_reader_memory.js`` follows this contract. This
module is the offline/testable arbitration so heap enumeration is never the
primary discovery rule.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

SOURCE_OWNED = "owned_local_user"
SOURCE_SCENE = "battle_scene"
SOURCE_UNIQUE_WORLD = "unique_world"
SOURCE_HEAP_USER = "heap_user"

SOURCE_RANK = {
    SOURCE_OWNED: 1,
    SOURCE_SCENE: 2,
    SOURCE_UNIQUE_WORLD: 3,
    SOURCE_HEAP_USER: 4,
}

STATE_UNRESOLVED = "unresolved"
STATE_PENDING = "pending_initialization"
STATE_CANDIDATE = "candidate"
STATE_LOCKED = "locked"
STATE_INVALIDATED = "invalidated"

REASON_IMPLAUSIBLE = "battle_user_candidates_implausible"
REASON_AMBIGUOUS = "battle_user_candidates_ambiguous"
REASON_WORLD_NOT_FOUND = "world_data_not_found"
REASON_OWNED_UNAVAILABLE = "owned_root_unavailable"
REASON_CONFLICT = "world_root_conflict"
REASON_PENDING = "world_root_pending"
REASON_MOVED = "owned_pointer_moved"
REASON_NOT_FOUND = "battle_user_data_not_found"

# Historical journals used this for both "zero plausible" and "several live".
LEGACY_AMBIGUOUS = "ambiguous_battle_user_data"

STICKY_UNAVAILABLE_REASONS = frozenset({
    REASON_IMPLAUSIBLE,
    REASON_AMBIGUOUS,
    REASON_WORLD_NOT_FOUND,
    REASON_CONFLICT,
    LEGACY_AMBIGUOUS,
})
NONSTICKY_UNAVAILABLE_REASONS = frozenset({
    REASON_PENDING,
    REASON_OWNED_UNAVAILABLE,
    REASON_MOVED,
    REASON_NOT_FOUND,
})

OWNED_POLL_MS = 400
HEAP_FALLBACK_MS = 8000
LOCK_CONSISTENT_READS = 2
INIT_WINDOW_MS = 2000
CLASS_REDISCOVERY_MS = 1000
CLASS_REDISCOVERY_MAX = 8
OPTIONAL_BATTLE_CLASS_NAMES = (
    "BattleUserData",
    "WorldData",
    "SideData",
    "EffectManagement",
    "TeamData",
    "BattleLocalUserData",
    "BattleScene",
    "CmdProductManager",
)


@dataclass(frozen=True)
class RootPointer:
    source: str
    user: str | None = None
    world: str | None = None
    pointee_type: str | None = None
    partial: bool = False


@dataclass(frozen=True)
class HeapScanCounts:
    instance_count: int = 0
    filtered_instance_count: int = 0
    world_instance_count: int = 0
    live_world_instance_count: int = 0
    scene_instance_count: int = 0


@dataclass(frozen=True)
class RootDecision:
    state: str
    source: str | None = None
    user: str | None = None
    world: str | None = None
    reason: str | None = None
    partial: bool = False
    sticky: bool = False
    counts: HeapScanCounts = field(default_factory=HeapScanCounts)
    pointee_type: str | None = None
    latency_ms: int | None = None


def classify_heap_scan(counts: HeapScanCounts, chosen_user: str | None, chosen_world: str | None) -> str:
    """Split the old ambiguous_battle_user_data bucket."""

    if chosen_user or chosen_world:
        return ""
    if counts.instance_count <= 0 and counts.world_instance_count <= 0:
        return REASON_NOT_FOUND
    if counts.live_world_instance_count <= 0 and counts.world_instance_count <= 0:
        if counts.filtered_instance_count <= 0:
            return REASON_IMPLAUSIBLE if counts.instance_count else REASON_WORLD_NOT_FOUND
        return REASON_WORLD_NOT_FOUND
    if counts.filtered_instance_count <= 0:
        if counts.live_world_instance_count == 1:
            return ""
        if counts.live_world_instance_count == 0:
            return REASON_WORLD_NOT_FOUND
        return REASON_AMBIGUOUS
    if counts.filtered_instance_count > 1:
        return REASON_AMBIGUOUS
    return REASON_IMPLAUSIBLE


def pointers_agree(left: RootPointer | None, right: RootPointer | None) -> bool:
    if left is None or right is None:
        return True
    if left.user and right.user:
        return left.user == right.user
    if left.world and right.world:
        return left.world == right.world
    if left.user and right.world and not right.user:
        return left.world == right.world
    if right.user and left.world and not left.user:
        return right.world == left.world
    return True


def arbitrate_world_root(
    *,
    owned: RootPointer | None = None,
    scene: RootPointer | None = None,
    unique_world: RootPointer | None = None,
    heap_user: RootPointer | None = None,
    heap_counts: HeapScanCounts | None = None,
    ui_ready: bool = False,
    elapsed_since_ui_ready_ms: int | None = None,
) -> RootDecision:
    """Ranked sources. Two present sources must agree on the user or world pointer."""

    counts = heap_counts or HeapScanCounts()
    ranked: list[RootPointer] = []
    for candidate in (owned, scene, unique_world, heap_user):
        if candidate is None:
            continue
        if not candidate.user and not candidate.world:
            continue
        ranked.append(candidate)
    ranked.sort(key=lambda item: SOURCE_RANK.get(item.source, 99))

    if len(ranked) >= 2:
        primary, secondary = ranked[0], ranked[1]
        if not pointers_agree(primary, secondary):
            return RootDecision(
                state=STATE_INVALIDATED,
                reason=REASON_CONFLICT,
                sticky=True,
                counts=counts,
            )
        extra = ranked[2:] if len(ranked) > 2 else []
        for other in extra:
            if not pointers_agree(primary, other):
                return RootDecision(
                    state=STATE_INVALIDATED,
                    reason=REASON_CONFLICT,
                    sticky=True,
                    counts=counts,
                )

    if ranked:
        chosen = ranked[0]
        return RootDecision(
            state=STATE_CANDIDATE,
            source=chosen.source,
            user=chosen.user,
            world=chosen.world,
            partial=bool(chosen.partial or (chosen.world and not chosen.user)),
            sticky=False,
            counts=counts,
            pointee_type=chosen.pointee_type,
        )

    owned_missing = owned is None or (not owned.user and not owned.world)
    if owned_missing and not ui_ready:
        return RootDecision(
            state=STATE_UNRESOLVED,
            reason=REASON_OWNED_UNAVAILABLE,
            sticky=False,
            counts=counts,
        )
    pending = (
        elapsed_since_ui_ready_ms is None
        or elapsed_since_ui_ready_ms < INIT_WINDOW_MS
    )
    if owned_missing and ui_ready and pending:
        return RootDecision(
            state=STATE_PENDING,
            reason=REASON_PENDING,
            sticky=False,
            counts=counts,
            latency_ms=elapsed_since_ui_ready_ms,
        )

    heap_reason = classify_heap_scan(counts, None, None)
    return RootDecision(
        state=STATE_UNRESOLVED,
        reason=heap_reason or REASON_OWNED_UNAVAILABLE,
        sticky=heap_reason in STICKY_UNAVAILABLE_REASONS,
        counts=counts,
        latency_ms=elapsed_since_ui_ready_ms,
    )


def sticky_world_unavailable(reason: str | None) -> bool:
    return reason in STICKY_UNAVAILABLE_REASONS


def migrate_legacy_reason(payload: Mapping[str, Any] | None) -> str | None:
    if not isinstance(payload, Mapping):
        return None
    reason = payload.get("reason")
    if reason != LEGACY_AMBIGUOUS:
        return reason if isinstance(reason, str) else None
    if not any(payload.get(key) for key in ("instanceCount", "filteredInstanceCount", "worldInstanceCount")):
        return LEGACY_AMBIGUOUS
    counts = HeapScanCounts(
        instance_count=int(payload.get("instanceCount") or 0),
        filtered_instance_count=int(payload.get("filteredInstanceCount") or 0),
        world_instance_count=int(payload.get("worldInstanceCount") or 0),
        live_world_instance_count=int(payload.get("liveWorldInstanceCount") or 0),
    )
    return classify_heap_scan(counts, None, None) or LEGACY_AMBIGUOUS


class AcquisitionMachine:
    """Two consistent cheap reads lock a root; hub change or a moved owned pointer clears it."""

    def __init__(self) -> None:
        self.state = STATE_UNRESOLVED
        self.locked: RootPointer | None = None
        self._pending: RootPointer | None = None
        self._pending_hits = 0
        self.generation: str | None = None
        self.ui_ready_ms: int | None = None

    def observe_generation(self, generation: str | None, *, now_ms: int) -> None:
        if generation and self.generation and generation != self.generation:
            self.invalidate()
        if generation:
            self.generation = generation

    def mark_ui_ready(self, now_ms: int) -> None:
        if self.ui_ready_ms is None:
            self.ui_ready_ms = now_ms

    def invalidate(self) -> None:
        self.state = STATE_INVALIDATED
        self.locked = None
        self._pending = None
        self._pending_hits = 0

    def validate_locked(self, still_valid: bool) -> None:
        if self.locked is not None and not still_valid:
            self.invalidate()

    def consider(self, decision: RootDecision) -> RootDecision:
        if decision.reason == REASON_CONFLICT:
            self.invalidate()
            return decision
        if decision.user or decision.world:
            pointer = RootPointer(
                source=decision.source or SOURCE_OWNED,
                user=decision.user,
                world=decision.world,
                pointee_type=decision.pointee_type,
                partial=decision.partial,
            )
            if self.locked is not None:
                if pointers_agree(self.locked, pointer):
                    self.state = STATE_LOCKED
                    return RootDecision(
                        state=STATE_LOCKED,
                        source=self.locked.source,
                        user=self.locked.user,
                        world=self.locked.world,
                        partial=self.locked.partial,
                        sticky=False,
                        counts=decision.counts,
                        pointee_type=self.locked.pointee_type,
                        latency_ms=decision.latency_ms,
                    )
                # Sequential replacement (new battle) is not a sticky two-source conflict.
                self.invalidate()
            if (
                self._pending is not None
                and self._pending.user == pointer.user
                and self._pending.world == pointer.world
            ):
                self._pending_hits += 1
            else:
                self._pending = pointer
                self._pending_hits = 1
                self.state = STATE_CANDIDATE
            if self._pending_hits >= LOCK_CONSISTENT_READS:
                self.locked = pointer
                self.state = STATE_LOCKED
                self._pending = None
                self._pending_hits = 0
                return RootDecision(
                    state=STATE_LOCKED,
                    source=pointer.source,
                    user=pointer.user,
                    world=pointer.world,
                    partial=pointer.partial,
                    sticky=False,
                    counts=decision.counts,
                    pointee_type=pointer.pointee_type,
                    latency_ms=decision.latency_ms,
                )
            return RootDecision(
                state=STATE_CANDIDATE,
                source=pointer.source,
                user=pointer.user,
                world=pointer.world,
                partial=pointer.partial,
                sticky=False,
                counts=decision.counts,
                pointee_type=pointer.pointee_type,
                latency_ms=decision.latency_ms,
            )
        if self.locked is not None:
            return RootDecision(
                state=STATE_LOCKED,
                source=self.locked.source,
                user=self.locked.user,
                world=self.locked.world,
                partial=self.locked.partial,
                sticky=False,
                counts=decision.counts,
                pointee_type=self.locked.pointee_type,
                latency_ms=decision.latency_ms,
            )
        self.state = decision.state
        return decision
