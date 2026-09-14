"""Build a reviewed direct-reader versus legacy screenshot/OCR shadow report.

The report is observational only.  Missing paths fail closed, output is created
exclusively, and neither direct nor OCR evidence is promoted into controller
state.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any


_MISSING = object()


def _resolve(value: Any, path: list[Any]) -> Any:
    current = value
    for part in path:
        if isinstance(part, int) and isinstance(current, list) and 0 <= part < len(current):
            current = current[part]
        elif isinstance(part, str) and isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return _MISSING
    return current


def compare_cases(rows: list[dict], cases: list[dict]) -> dict:
    by_frame = {row.get('frame'): row for row in rows if row.get('frame')}
    popup_events = {}
    for row in rows:
        for event in row.get('popup_events') or []:
            popup_events.setdefault(event.get('journal_sequence'), []).append(event)
    checks = []
    for case in cases:
        if 'frame' in case:
            source = by_frame.get(case['frame'], _MISSING)
        else:
            source = {'popup_events': popup_events.get(case.get('popup_sequence'), [])}
        for expected in case.get('checks', []):
            actual = _resolve(source, expected['path']) if source is not _MISSING else _MISSING
            checks.append({'case': case['id'], 'frame': case.get('frame'),
                'popup_sequence': case.get('popup_sequence'), 'path': expected['path'],
                'expected': expected.get('expected'),
                'actual': None if actual is _MISSING else actual,
                'available': actual is not _MISSING,
                'passed': actual is not _MISSING and actual == expected.get('expected')})
    passed = sum(check['passed'] for check in checks)
    return {'checks': checks, 'passed': passed, 'failed': len(checks) - passed,
            'all_passed': bool(checks) and passed == len(checks)}


def _run_ocr(session: Path, cases: list[dict]) -> dict:
    # Keep optional library settings within the recording workspace rather than
    # writing user-wide configuration during a passive comparison.
    os.environ.setdefault('YOLO_CONFIG_DIR', str(session / 'tool_cache' / 'ultralytics'))
    import cv2
    from src.cv_bridge.perception import PerceptionModule

    perception = PerceptionModule()
    outputs = []
    for case in cases:
        frame_path = session / case['frame'].replace('\\', '/')
        frame = cv2.imread(str(frame_path))
        if frame is None:
            actual = _MISSING
        elif case['reader'] == 'battle_data':
            perception.set_own_team(case.get('own_team'))
            perception.set_enemy_team(case.get('enemy_team'))
            actual = perception.extract_battle_data(frame)
        elif case['reader'] == 'popup':
            actual = perception.read_ability_item_popups(frame)
        else:
            raise ValueError('Unsupported OCR reader: ' + str(case['reader']))
        outputs.append({'id': case['id'], 'frame': case['frame'],
                        'actual': None if actual is _MISSING else actual})
    synthetic = [{'frame': output['frame'], 'ocr': output['actual']} for output in outputs]
    comparisons = compare_cases(synthetic, [
        {'id': case['id'], 'frame': case['frame'],
         'checks': [{'path': ['ocr', *check['path']], 'expected': check.get('expected')}
                    for check in case.get('checks', [])]}
        for case in cases
    ])
    return {'status': 'completed', 'outputs': outputs, **comparisons}


def build_report(session: Path, observations: Path, review: Path, *, run_ocr: bool) -> dict:
    spec = json.loads(review.read_text(encoding='utf-8'))
    if spec.get('session') != session.name:
        raise ValueError('Review specification does not match session')
    rows = [json.loads(line) for line in observations.read_text(encoding='utf-8').splitlines() if line]
    direct = compare_cases(rows, spec.get('direct_cases', []))
    ocr = (_run_ocr(session, spec.get('ocr_cases', [])) if run_ocr else
           {'status': 'not_run', 'checks': [], 'passed': 0, 'failed': 0, 'all_passed': False})
    return {'schema_version': 1, 'generated_utc': datetime.now(timezone.utc).isoformat(),
            'session': session.name, 'observations': str(observations), 'review': str(review),
            'direct': direct, 'legacy_ocr': ocr,
            'state_authority': False, 'production_ready': False,
            'note': ('Checks compare exact reviewed frames or popup journal episodes. '
                     'Reference frames are not atomic with nearby memory samples.')}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--observations', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run-ocr', action='store_true')
    args = parser.parse_args()
    report = build_report(args.session, args.observations, args.review, run_ocr=args.run_ocr)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    print(json.dumps({'direct': {key: report['direct'][key] for key in ('passed', 'failed', 'all_passed')},
                      'legacy_ocr': {key: report['legacy_ocr'][key]
                                     for key in ('status', 'passed', 'failed', 'all_passed')},
                      'production_ready': False}))


if __name__ == '__main__':
    main()
