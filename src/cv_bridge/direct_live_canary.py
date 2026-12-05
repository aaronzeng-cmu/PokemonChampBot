"""Live A.6 canary: private A.3 clone + policy tensors, logs only, no taps."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, TextIO

from src.cv_bridge.direct_observation import DirectObservationAdapter
from src.cv_bridge.direct_policy_source import (
    fail_closed_blockers,
    mask_true_counts as _mask_true_counts,
    policy_observation_digest as _digest,
)
from src.cv_bridge.direct_tracker_ingest import ClockMode, DirectTrackerShadowAdapter

_INGEST_KINDS = frozenset({
    "battle_ui_graph_candidate",
    "battle_world_graph_candidate",
    "battle_world_graph_partial",
    "battle_world_graph_unavailable",
    "battle_world_graph_root_invalidated",
    "ui_text_candidate",
    "detached",
    "finished",
    "operator_stop",
    "interrupted",
    "error",
    "integrity_failed",
})


class DirectLiveCanary:
    """Apply reviewed native state to a private tracker while the user plays."""

    def __init__(
        self,
        jsonl_path: Path,
        *,
        exclusive: bool = True,
        clock_mode: ClockMode = "live",
    ) -> None:
        if clock_mode not in ("live", "replay"):
            raise ValueError("clock_mode must be 'live' or 'replay'")
        self.jsonl_path = jsonl_path
        self.clock_mode = clock_mode
        self._file: TextIO = jsonl_path.open("x" if exclusive else "w", encoding="utf-8")
        self._adapter = DirectObservationAdapter()
        self._shadow = DirectTrackerShadowAdapter(
            apply_a3_reviewed_fields=True,
            clock_mode=clock_mode,
        )
        self.applied = 0
        self.packets = 0

    def consume_row(self, row: Mapping[str, Any]) -> None:
        kind = row.get("kind")
        self._adapter.consume(row)
        if kind not in _INGEST_KINDS:
            return
        now_ns = row.get("host_monotonic_ns")
        snapshot = self._adapter.snapshot(now_ns if type(now_ns) is int else 0)
        packet = {
            "sequence": row.get("sequence"),
            "host_monotonic_ns": now_ns,
            "journal_kind": kind,
            **snapshot,
        }
        contract = self._shadow.consume(
            packet,
            now_ns=now_ns if type(now_ns) is int else None,
            clock_mode=self.clock_mode,
        )
        self.packets += 1
        if not contract.shadow_tracker_applied:
            return
        self.applied += 1
        comparison = self._shadow.comparison_snapshot()
        fainted = any(
            isinstance(mon, Mapping) and (mon.get("fainted") is True or mon.get("hp") == 0)
            for mon in (comparison.get("state") or {}).get("mons", {}).values()
        )
        party_fainted = []
        for memory in self._shadow.shadow_tracker._mon_memory.values():
            if memory.fainted or memory.hp == 0:
                party_fainted.append({
                    "species": memory.species,
                    "hp": memory.hp,
                    "max_hp": memory.max_hp,
                })
                fainted = True
        policy = comparison.get("policy") if isinstance(comparison.get("policy"), Mapping) else {}
        field = comparison.get("field") if isinstance(comparison.get("field"), Mapping) else {
            "weather": self._shadow.shadow_tracker.state.field.weather,
            "terrain": self._shadow.shadow_tracker.state.field.terrain,
            "trick_room": self._shadow.shadow_tracker.state.field.trick_room,
            "tailwind_p1": self._shadow.shadow_tracker.state.field.tailwind_p1,
            "tailwind_p2": self._shadow.shadow_tracker.state.field.tailwind_p2,
            "light_screen_p1": self._shadow.shadow_tracker.state.field.light_screen_p1,
            "light_screen_p2": self._shadow.shadow_tracker.state.field.light_screen_p2,
            "reflect_p1": self._shadow.shadow_tracker.state.field.reflect_p1,
            "reflect_p2": self._shadow.shadow_tracker.state.field.reflect_p2,
        }
        record = {
            "schema_version": 1,
            "sequence": row.get("sequence"),
            "journal_kind": kind,
            "shadow_tracker_applied": contract.shadow_tracker_applied,
            "applied_fields": list(contract.shadow_applied_fields),
            "blockers": list(dict.fromkeys((
                *list(contract.blockers),
                *fail_closed_blockers(
                    tracker=self._shadow.shadow_tracker,
                    snapshot=snapshot,
                ),
            )))[:16],
            "command_ready": False,
            "state_authority": False,
            "tracker_apply_authorized": False,
            "taps_enabled": False,
            "fainted_native": fainted,
            "mons": (comparison.get("state") or {}).get("mons"),
            "party_fainted": party_fainted,
            "field": {
                "weather": field.get("weather") or "",
                "terrain": field.get("terrain") or "",
                "trick_room": bool(field.get("trick_room")),
                "tailwind_p1": field.get("tailwind_p1") or 0,
                "tailwind_p2": field.get("tailwind_p2") or 0,
                "light_screen_p1": field.get("light_screen_p1") or 0,
                "light_screen_p2": field.get("light_screen_p2") or 0,
                "reflect_p1": field.get("reflect_p1") or 0,
                "reflect_p2": field.get("reflect_p2") or 0,
            },
            "policy": {
                "observation_shape": policy.get("observation_shape"),
                "observation_sha256": _digest(policy.get("observation")),
                "mask_true_counts": _mask_true_counts(policy.get("masks")),
                "advance": False,
            },
            "field_policy_version": contract.shadow_field_policy_version,
        }
        self._file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def replay_journal(
    events_path: Path,
    jsonl_path: Path,
    *,
    clock_mode: ClockMode = "replay",
    exclusive: bool = True,
) -> DirectLiveCanary:
    """Rebuild an A.6 canary log from a saved journal. Does not tap."""

    canary = DirectLiveCanary(jsonl_path, exclusive=exclusive, clock_mode=clock_mode)
    with events_path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                canary.consume_row(json.loads(line))
    canary.close()
    return canary
