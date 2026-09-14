"""Summarize passive direct-reader coverage, reviewed accuracy, and source age.

Coverage uses unique native source timestamps so replay-emitted event packets do
not count the same memory snapshot repeatedly.  Source age is the first observed
host time minus the native source time; it is transport/adapter age, not OCR or
end-to-end command latency.  This report never authorizes tracker or controller
state.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Callable


def _rate(numerator: int, denominator: int) -> dict[str, Any]:
    return {
        'observed': numerator,
        'eligible': denominator,
        'rate': round(numerator / denominator, 6) if denominator else None,
    }


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _age_summary(values: list[float], invalid: int) -> dict[str, Any]:
    return {
        'samples': len(values),
        'invalid_or_negative': invalid,
        'p50_ms': round(_percentile(values, .50), 3) if values else None,
        'p95_ms': round(_percentile(values, .95), 3) if values else None,
        'max_ms': round(max(values), 3) if values else None,
    }


def _unique_snapshots(rows: list[dict[str, Any]], channel: str) -> list[dict[str, Any]]:
    """Return the first emitted packet for each sequenced channel snapshot."""
    seen: set[int] = set()
    result = []
    for row in rows:
        value = row.get(channel)
        source_time = (row.get('source_times_ns') or {}).get(channel)
        if value is None or type(source_time) is not int or source_time in seen:
            continue
        seen.add(source_time)
        result.append(row)
    return result


def _coverage(values: list[dict[str, Any]], predicate: Callable[[dict[str, Any]], bool],
              eligible: Callable[[dict[str, Any]], bool] = lambda _: True) -> dict[str, Any]:
    denominator = [value for value in values if eligible(value)]
    return _rate(sum(bool(predicate(value)) for value in denominator), len(denominator))


def summarize_session(path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]
    ui_rows = _unique_snapshots(rows, 'ui')
    ui = [row['ui'] for row in ui_rows]
    untruncated = [value for value in ui if value.get('truncated') is False]
    move_catalog_snapshots = [value for value in untruncated if value.get('moves')]
    move_menu_snapshots = [value for value in untruncated
                           if value.get('command_phase_candidate') == 'move' and value.get('moves')]
    target_snapshots = [value for value in untruncated
                        if value.get('command_phase_candidate') == 'target']
    roster_rows = [pokemon for value in untruncated for pokemon in value.get('native_pokemon') or []]

    def valid_hp(row: dict[str, Any]) -> bool:
        current = row.get('current') or {}
        hp, maximum = current.get('hp'), current.get('max_hp')
        return type(hp) is int and type(maximum) is int and maximum > 0 and 0 <= hp <= maximum

    source_age = {}
    for channel in ('ui', 'info', 'popup_lifecycle', 'hud'):
        ages, invalid = [], 0
        for row in _unique_snapshots(rows, channel):
            host = row.get('host_monotonic_ns')
            source = (row.get('source_times_ns') or {}).get(channel)
            if type(host) is not int or type(source) is not int or host < source:
                invalid += 1
            else:
                ages.append((host - source) / 1_000_000)
        source_age[channel] = _age_summary(ages, invalid)

    phases: dict[str, int] = {}
    for value in untruncated:
        phase = value.get('command_phase_candidate') or 'none'
        phases[phase] = phases.get(phase, 0) + 1
    positive_status = sum(
        (row.get('current') or {}).get('status_code_candidate') not in (None, 0)
        for row in roster_rows)
    mapped_positive_status = sum(
        (row.get('current') or {}).get('status_code_candidate') not in (None, 0)
        and isinstance((row.get('current') or {}).get('status'), str)
        and bool((row.get('current') or {}).get('status'))
        for row in roster_rows)
    stable_slots = sum((row.get('identity') or {}).get('battle_slot') in ('a', 'b')
                       for row in roster_rows)
    mega_positive = sum(bool((value.get('mega_selection') or {}).get('special_active_candidate'))
                        for value in untruncated)
    switch_snapshots = [value for value in untruncated if value.get('switch_selection')]

    return {
        'session': path.parent.name,
        'observations': str(path),
        'packets': len(rows),
        'integrity_failed_packets': sum(row.get('integrity_failed') is True for row in rows),
        'unique_ui_snapshots': len(ui),
        'command_phase_counts': dict(sorted(phases.items())),
        'coverage': {
            'ui_untruncated': _rate(len(untruncated), len(ui)),
            'owned_roster_present': _coverage(untruncated, lambda value: bool(value.get('native_pokemon'))),
            'roster_hp_valid': _rate(sum(valid_hp(row) for row in roster_rows), len(roster_rows)),
            'roster_types_present': _rate(sum(bool((row.get('current') or {}).get('types'))
                                               for row in roster_rows), len(roster_rows)),
            'positive_status_semantics_mapped': _rate(
                mapped_positive_status, positive_status),
            'snapshot_active_battle_slot': _rate(stable_slots, len(roster_rows)),
            'move_owner_complete': _rate(
                sum(all(move.get('owner') is not None for move in value['moves'])
                    for value in move_menu_snapshots), len(move_menu_snapshots)),
            'native_move_pp_complete': _rate(
                sum(all(type(move.get('pp')) is int and type(move.get('max_pp')) is int
                        for move in value['moves']) for value in move_catalog_snapshots),
                len(move_catalog_snapshots)),
            'target_owner_present': _rate(
                sum((value.get('target_selection') or {}).get('owner') is not None
                    for value in target_snapshots), len(target_snapshots)),
            'target_side_mask_present': _rate(
                sum(bool((value.get('target_selection') or {}).get('selectable_side_masks_candidate'))
                    for value in target_snapshots), len(target_snapshots)),
            'complete_active_player_slots': _rate(
                sum(set(((value.get('target_selection') or {}).get('active_player_slots') or {}))
                    == {'a', 'b'} for value in target_snapshots), len(target_snapshots)),
            'complete_active_player_slot_map': _rate(
                sum(set(((value.get('target_selection') or {}).get('active_player_slots') or {}))
                    == {'a', 'b'} for value in target_snapshots), len(target_snapshots)),
            'mega_owner_present': _rate(
                sum((value.get('mega_selection') or {}).get('owner') is not None
                    for value in untruncated if value.get('mega_selection')),
                sum(bool(value.get('mega_selection')) for value in untruncated)),
            'switch_options_present': _rate(
                sum(bool((value.get('switch_selection') or {}).get('options'))
                    for value in switch_snapshots), len(switch_snapshots)),
        },
        'evidence_occurrences': {
            'positive_player_status_rows': positive_status,
            'mapped_positive_player_status_rows': mapped_positive_status,
            'unmapped_positive_player_status_rows': positive_status - mapped_positive_status,
            'mega_active_snapshots': mega_positive,
            'switch_selection_snapshots': len(switch_snapshots),
            'history_nonempty_snapshots': sum(bool(value.get('history')) for value in untruncated),
            'popup_event_packets': sum(len(row.get('popup_events') or []) for row in rows),
        },
        'source_age': source_age,
        'state_authority': False,
        'production_ready': False,
    }


def summarize_reviews(paths: list[Path]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in ('direct', 'legacy_ocr'):
        reports = []
        passed = failed = available = checks = 0
        for path in paths:
            report = json.loads(path.read_text(encoding='utf-8'))
            section = report.get(key) or {}
            section_checks = section.get('checks') or []
            reports.append({'session': report.get('session'), 'report': str(path),
                            'status': section.get('status', 'completed'),
                            'passed': section.get('passed', 0), 'failed': section.get('failed', 0)})
            checks += len(section_checks)
            passed += sum(check.get('passed') is True for check in section_checks)
            failed += sum(check.get('passed') is not True for check in section_checks)
            available += sum(check.get('available') is True for check in section_checks)
        result[key] = {'reports': reports, 'checks': checks, 'available': available,
                       'passed': passed, 'failed': failed,
                       'accuracy': round(passed / checks, 6) if checks else None,
                       'availability': round(available / checks, 6) if checks else None}
    return result


def build_report(observations: list[Path], reviews: list[Path]) -> dict[str, Any]:
    return {
        'schema_version': 1,
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'sessions': [summarize_session(path) for path in observations],
        'reviewed_correctness': summarize_reviews(reviews),
        'measurement_notes': [
            'Coverage counts unique sequenced native snapshots, not repeated replay packets.',
            'Reviewed correctness is limited to explicitly annotated checks and is not inferred from coverage.',
            'Source age is first-observed transport/adapter age, not command or OCR latency.',
        ],
        'state_authority': False,
        'production_ready': False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observations', type=Path, action='append', required=True)
    parser.add_argument('--review-report', type=Path, action='append', default=[])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = build_report(args.observations, args.review_report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    print(json.dumps({'sessions': len(report['sessions']),
                      'reviewed_correctness': report['reviewed_correctness'],
                      'production_ready': False}))


if __name__ == '__main__':
    main()
