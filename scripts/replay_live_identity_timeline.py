"""Replay saved live battle timelines through the identity-safe tracker.

This is an audit tool, not a simulator or a replacement for a live session.  It
replays the structured OCR events and board packets already written by
``ShadowLoop`` so identity/faint/move regressions can be checked without taps.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poke_env.data import to_id_str  # noqa: E402
from src.cv_bridge.battle_log_parser import _load_move_vocab  # noqa: E402
from src.doubles.data.action_space_spec import move_default_target_offset  # noqa: E402
from src.cv_bridge.state_tracker import LiveBattleTracker


def _jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            yield row


def _species_from_board(record: dict[str, Any], prefix: str) -> list[str]:
    perception = record.get("perception") or {}
    if not isinstance(perception, dict):
        return []
    out: list[str] = []
    for suffix in ("a", "b"):
        row = perception.get(f"{prefix}_slot_{suffix}") or {}
        if not isinstance(row, dict):
            continue
        species = to_id_str(str(row.get("species_id") or row.get("name") or ""))
        if species and species != "unknown" and species not in out:
            out.append(species)
    return out


def _event_species(event: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for key in ("species", "target", "user", "holder", "source"):
        value = event.get(key)
        if isinstance(value, list):
            candidates = value
        else:
            candidates = [value]
        for item in candidates:
            species = to_id_str(str(item or ""))
            if species and species != "unknown" and species not in values:
                values.append(species)
    return values


def _closed_rosters(records: list[dict[str, Any]]) -> tuple[list[str], list[str], list[str]]:
    # Board packets are the strongest side assignment available in historical
    # logs.  Parser side flags are deliberately only a fallback: a side-less or
    # misread subtitle must not poison the closed roster used for reconciliation.
    board_own: list[str] = []
    board_enemy: list[str] = []
    own: list[str] = []
    enemy: list[str] = []
    brought: list[str] = []

    def add(target: list[str], values: Any) -> None:
        if isinstance(values, str):
            values = [values]
        if not isinstance(values, (list, tuple, set)):
            return
        for value in values:
            species = to_id_str(str(value or ""))
            if species and species != "unknown" and species not in target:
                target.append(species)

    for record in records:
        if record.get("kind") == "team_preview_selection":
            add(brought, record.get("brought"))
        if record.get("kind") == "board":
            add(board_own, _species_from_board(record, "player"))
            add(board_enemy, _species_from_board(record, "opp"))
        event = record.get("event") if record.get("kind") == "log" else None
        if not isinstance(event, dict):
            continue
        values = _event_species(event)
        for value in values:
            if value in board_own:
                add(own, [value])
            elif value in board_enemy:
                add(enemy, [value])
            else:
                add(enemy if bool(event.get("is_opponent")) else own, [value])
    add(own, board_own)
    add(enemy, board_enemy)
    add(own, brought)
    return own, enemy, brought


_PROGRESS_EVENT_TYPES = frozenset(
    {
        "move",
        "move_failure",
        "switch_out",
        "sent_out",
        "faint",
        "field_effect",
        "weather",
        "terrain",
        "side_condition",
        "status",
        "mega_evolve",
        "protect",
        "transform",
    }
)


def _audit_shadow_lifecycle(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit decision boundaries and manual-label windows from one timeline.

    This intentionally consumes the complete structured shadow log rather than
    reconstructing decisions from tracker events alone.  It catches the failure
    mode where a weak identity change rearmed inference without any intervening
    battle event, and it marks exact labels that were produced on an invalid
    board or whose event window continued after the label was emitted.
    """
    decision_positions: list[tuple[int, dict[str, Any]]] = [
        (index, record)
        for index, record in enumerate(records)
        if record.get("kind") == "decision"
    ]
    labels_by_index: dict[int, list[tuple[int, dict[str, Any]]]] = {}
    for index, record in enumerate(records):
        if record.get("kind") != "manual_action_label":
            continue
        try:
            decision_index = int(record.get("decision_index"))
        except (TypeError, ValueError):
            continue
        labels_by_index.setdefault(decision_index, []).append((index, record))

    windows: list[dict[str, Any]] = []
    duplicate_suspects: list[dict[str, Any]] = []
    invalid_exact: list[dict[str, Any]] = []
    label_post_events: list[dict[str, Any]] = []
    index_gaps: list[dict[str, Any]] = []
    previous_position = -1
    previous_decision_index: int | None = None

    for ordinal, (position, decision) in enumerate(decision_positions):
        decision_index = int(decision.get("decision_index") or 0)
        segment_start = previous_position + 1
        segment_end = position
        segment = records[segment_start : segment_end + 1]
        event_rows = [
            row
            for row in segment
            if row.get("kind") in {"log", "popup"}
            and isinstance(row.get("event"), dict)
        ]
        applied_events = [
            row for row in event_rows if row.get("applied") is not False
        ]
        progress_events = [
            row
            for row in applied_events
            if str((row.get("event") or {}).get("type") or "")
            in _PROGRESS_EVENT_TYPES
        ]
        boards = [row for row in segment if row.get("kind") == "board"]
        rearmed = [
            row for row in segment if row.get("kind") == "decision_rearmed"
        ]
        labels = [
            (label_position, label)
            for label_position, label in labels_by_index.get(decision_index, [])
        ]
        duplicate = bool(
            ordinal > 0
            and not progress_events
            and bool(rearmed)
        )
        window = {
            "decision_index": decision_index,
            "record_start": segment_start,
            "record_end": segment_end,
            "record_count": len(segment),
            "event_count": len(event_rows),
            "applied_event_count": len(applied_events),
            "progress_event_count": len(progress_events),
            "progress_event_types": sorted(
                {
                    str((row.get("event") or {}).get("type") or "")
                    for row in progress_events
                }
            ),
            "board_count": len(boards),
            "rearm_count": len(rearmed),
            "duplicate_suspect": duplicate,
            "label_count": len(labels),
        }
        windows.append(window)
        if duplicate:
            duplicate_suspects.append(window)
        if previous_decision_index is not None and decision_index != previous_decision_index + 1:
            index_gaps.append(
                {
                    "previous": previous_decision_index,
                    "current": decision_index,
                }
            )

        next_position = (
            decision_positions[ordinal + 1][0]
            if ordinal + 1 < len(decision_positions)
            else len(records)
        )
        for label_position, label in labels:
            reasons = {
                str(reason) for reason in (label.get("reasons") or [])
            }
            actions = label.get("actions_reconstructed") or []
            def _target_missing(action: Any) -> bool:
                if not isinstance(action, dict) or action.get("kind") != "move":
                    return False
                if action.get("target_resolved") is not False:
                    return False
                move_id = to_id_str(str(action.get("move") or ""))
                # Old captures predate the implicit-target bit in
                # ``actions_reconstructed``.  Recompute it here so Protect,
                # Trick Room and spread/field moves are not falsely labelled
                # as unresolved during replay.
                if move_id and move_default_target_offset(move_id) is not None:
                    return False
                return True

            unresolved_target = any(_target_missing(action) for action in actions)
            exact_invalid = bool(
                label.get("label") == "exact"
                and (
                    label.get("board_valid") is False
                    or reasons
                    or unresolved_target
                )
            )
            post_events = [
                row
                for row in records[label_position + 1 : next_position]
                if row.get("kind") in {"log", "popup"}
                and isinstance(row.get("event"), dict)
                and row.get("applied") is not False
            ]
            label_audit = {
                "decision_index": decision_index,
                "label": label.get("label"),
                "board_valid": label.get("board_valid"),
                "reasons": sorted(reasons),
                "unresolved_target": unresolved_target,
                "post_label_event_count": len(post_events),
                "exact_invalid": exact_invalid,
            }
            if exact_invalid:
                invalid_exact.append(label_audit)
            if post_events:
                label_post_events.append(label_audit)

        previous_position = position
        previous_decision_index = decision_index

    return {
        "decision_count": len(decision_positions),
        "decision_index_gaps": index_gaps,
        "windows": windows,
        "duplicate_suspects": duplicate_suspects,
        "invalid_exact_labels": invalid_exact,
        "labels_with_post_label_events": label_post_events,
        "duplicate_suspect_count": len(duplicate_suspects),
        "invalid_exact_count": len(invalid_exact),
        "labels_with_post_label_events_count": len(label_post_events),
    }


def replay_battle_log(path: Path) -> dict[str, Any]:
    records = list(_jsonl(path))
    own, enemy, brought = _closed_rosters(records)
    tracker = LiveBattleTracker(battle_format="doubles", player_side="p1")
    tracker.record_team_preview(own, enemy)
    if brought:
        tracker.record_brought_ally(brought)

    counters: Counter[str] = Counter()
    unresolved: list[dict[str, Any]] = []
    side_corrections: list[dict[str, Any]] = []
    ghost_active: list[dict[str, Any]] = []
    board_identity_mismatches: list[dict[str, Any]] = []
    fainted: set[str] = set()
    reported_apply_mismatches = 0

    for index, record in enumerate(records):
        kind = str(record.get("kind") or "")
        if kind == "decision_rearmed":
            counters["decision_rearmed"] += 1
            continue
        if kind == "decision":
            counters["decisions"] += 1
        if kind == "board":
            perception = record.get("perception")
            if isinstance(perception, dict):
                tracker.update_from_perception(
                    {"state": record.get("state", "UNKNOWN"), "ocr": perception}
                )
                observed: dict[str, str] = {}
                for side, prefix in ((tracker.player_side, "player"), (tracker.opponent_side, "opp")):
                    for suffix in ("a", "b"):
                        row = perception.get(f"{prefix}_slot_{suffix}") or {}
                        if isinstance(row, dict):
                            species = to_id_str(str(row.get("species_id") or row.get("name") or ""))
                            if species and species != "unknown":
                                observed[f"{side}{suffix}"] = species
                for slot, species in observed.items():
                    mon = tracker.state.mons.get(slot)
                    if mon is None or to_id_str(mon.species) != species:
                        board_identity_mismatches.append(
                            {"record_index": index, "slot": slot, "observed": species,
                             "tracked": mon.species if mon else ""}
                        )
            continue
        if kind != "log" or not isinstance(record.get("event"), dict):
            continue
        event = dict(record["event"])
        before_side = bool(event.get("is_opponent"))
        applied = tracker.apply_log_event(event)
        after_side = bool(event.get("is_opponent"))
        if before_side != after_side:
            side_corrections.append(
                {"record_index": index, "type": event.get("type"),
                 "before_is_opponent": before_side, "after_is_opponent": after_side,
                 "species": _event_species(event)}
            )
        reported = record.get("applied")
        if isinstance(reported, bool) and reported != applied:
            reported_apply_mismatches += 1
        counters[f"events_{'applied' if applied else 'unresolved'}"] += 1
        if not applied:
            unresolved.append(
                {"record_index": index, "type": event.get("type"),
                 "move": event.get("move"), "user": event.get("user"),
                 "target": event.get("target"), "text": record.get("text")}
            )
        kind_name = str(event.get("type") or "")
        if kind_name == "faint":
            # Only a faint target changes liveness.  Including users/holders in
            # this set creates false ghosts when a side-less subtitle mentions
            # both the attacker and the victim.
            faint_targets = event.get("target") or event.get("species") or []
            if isinstance(faint_targets, str):
                faint_targets = [faint_targets]
            for value in faint_targets if isinstance(faint_targets, list) else []:
                species = to_id_str(str(value or ""))
                if species and species != "unknown":
                    fainted.add(species)
        elif kind_name == "sent_out":
            for species in _event_species(event):
                fainted.discard(species)
        elif kind_name == "move" and not applied:
            counters["invalid_or_unresolved_moves"] += 1
            move_id = to_id_str(str(event.get("move") or ""))
            if move_id and move_id not in _load_move_vocab():
                counters["invalid_ocr_moves"] += 1
            else:
                counters["unresolved_moves"] += 1

        for slot, mon in tracker.state.mons.items():
            if mon.active and mon.species and to_id_str(mon.species) in fainted:
                ghost_active.append(
                    {"record_index": index, "slot": slot, "species": mon.species,
                     "event_type": kind_name, "event": event}
                )

    meta_path = path.parent / "battle_meta.json"
    meta = {}
    if meta_path.is_file():
        try:
            parsed = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                meta = parsed
        except json.JSONDecodeError:
            pass
    lifecycle = _audit_shadow_lifecycle(records)
    return {
        "battle_log": path.as_posix(),
        "battle_id": path.parent.name,
        "records": len(records),
        "roster": {"own": own, "enemy": enemy, "brought": brought},
        "meta": {key: meta.get(key) for key in ("outcome", "decisions", "finalization_status")},
        "counters": dict(counters),
        "unresolved_events": unresolved,
        "side_corrections": side_corrections,
        "ghost_active": ghost_active,
        "board_identity_mismatches": board_identity_mismatches,
        "reported_apply_mismatches": reported_apply_mismatches,
        "lifecycle": lifecycle,
        "status": (
            "ok"
            if not ghost_active
            and not board_identity_mismatches
            and not lifecycle["duplicate_suspects"]
            and not lifecycle["invalid_exact_labels"]
            and not lifecycle["labels_with_post_label_events"]
            else "needs_review"
        ),
    }


def replay_root(root: Path) -> dict[str, Any]:
    # Screenshot debug folders may contain a copy of ``battle_log.jsonl``.  A
    # replay report must count the canonical battle directory once, not treat
    # that nested copy as a second battle.
    paths: list[Path] = []
    seen_dirs: set[Path] = set()
    for path in sorted(root.rglob("battle_log.jsonl")):
        parent = path.parent.resolve()
        if parent.name.lower() == "screenshots":
            continue
        if parent in seen_dirs:
            continue
        seen_dirs.add(parent)
        paths.append(path)
    battles = [replay_battle_log(path) for path in paths]
    totals: Counter[str] = Counter()
    for row in battles:
        for key, value in (row.get("counters") or {}).items():
            totals[key] += int(value)
    return {
        "schema_version": 2,
        "root": root.resolve().as_posix(),
        "battle_count": len(battles),
        "status_counts": dict(Counter(str(row["status"]) for row in battles)),
        "totals": dict(totals),
        "ghost_active_count": sum(len(row["ghost_active"]) for row in battles),
        "board_identity_mismatch_count": sum(
            len(row["board_identity_mismatches"]) for row in battles
        ),
        "lifecycle_duplicate_suspect_count": sum(
            int((row.get("lifecycle") or {}).get("duplicate_suspect_count", 0))
            for row in battles
        ),
        "lifecycle_invalid_exact_count": sum(
            int((row.get("lifecycle") or {}).get("invalid_exact_count", 0))
            for row in battles
        ),
        "lifecycle_label_post_event_count": sum(
            int((row.get("lifecycle") or {}).get("labels_with_post_label_events_count", 0))
            for row in battles
        ),
        "battles": battles,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = replay_root(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "battle_count", "status_counts", "totals", "ghost_active_count",
        "board_identity_mismatch_count", "lifecycle_duplicate_suspect_count",
        "lifecycle_invalid_exact_count", "lifecycle_label_post_event_count",
    )}, indent=2))
    print(f"Identity replay report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
