import json
from pathlib import Path

import pytest

from scripts.compare_direct_shadow import compare_cases

_REPO = Path(__file__).resolve().parents[1]
_A3_REVIEW = (
    Path(__file__).parent / 'fixtures/direct_reader/a3_status_slot_review_v1.json'
)
_A3_OBS = _REPO / 'logs/direct_reader/20260913_222929_da6b9ca2/observations_a3_v2.jsonl'
_A3_FRZ_REVIEW = (
    Path(__file__).parent / 'fixtures/direct_reader/a3_status_frz_tox_review_v1.json'
)
_A3_FRZ_OBS = _REPO / 'logs/direct_reader/20260913_230154_ac4b01d4/observations_a3_v2.jsonl'
_A3_CURE_REVIEW = (
    Path(__file__).parent / 'fixtures/direct_reader/a3_status_cure_review_v1.json'
)
_A3_CURE_OBS = _REPO / 'logs/direct_reader/20260913_233552_ed40e55d/observations_a3_v1.jsonl'


def test_shadow_review_missing_values_fail_closed_and_null_can_be_reviewed():
    rows = [{'frame': 'frames\\one.png', 'ui': {'known_null': None, 'value': 7}},
            {'popup_events': [{'journal_sequence': 9, 'holder_text': 'Vanilluxe'}]}]
    result = compare_cases(rows, [
        {'id': 'frame', 'frame': 'frames\\one.png', 'checks': [
            {'path': ['ui', 'value'], 'expected': 7},
            {'path': ['ui', 'known_null'], 'expected': None},
            {'path': ['ui', 'missing'], 'expected': None}]},
        {'id': 'popup', 'popup_sequence': 9, 'checks': [
            {'path': ['popup_events', 0, 'holder_text'], 'expected': 'Vanilluxe'}]},
    ])
    assert result['passed'] == 3 and result['failed'] == 1
    assert not result['all_passed']
    missing = next(row for row in result['checks'] if row['path'][-1] == 'missing')
    assert not missing['available'] and not missing['passed']


@pytest.mark.skipif(
    not _A3_OBS.is_file(),
    reason='local A.3 status/slot observations are not checked in',
)
def test_a3_status_slot_review_matches_local_session_replay():
    spec = json.loads(_A3_REVIEW.read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in _A3_OBS.read_text(encoding='utf-8').splitlines()
            if line]
    result = compare_cases(rows, spec['direct_cases'])
    assert spec['session'] == '20260913_222929_da6b9ca2'
    assert result['all_passed']
    assert result['failed'] == 0
    assert result['passed'] >= 37


@pytest.mark.skipif(
    not _A3_FRZ_OBS.is_file(),
    reason='local A.3 freeze/toxic observations are not checked in',
)
def test_a3_freeze_toxic_review_matches_local_session_replay():
    spec = json.loads(_A3_FRZ_REVIEW.read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in _A3_FRZ_OBS.read_text(encoding='utf-8').splitlines()
            if line]
    result = compare_cases(rows, spec['direct_cases'])
    assert spec['session'] == '20260913_230154_ac4b01d4'
    assert result['all_passed']
    assert result['failed'] == 0
    assert result['passed'] >= 30


@pytest.mark.skipif(
    not _A3_CURE_OBS.is_file(),
    reason='local A.3 sleep-cure observations are not checked in',
)
def test_a3_sleep_cure_review_matches_local_session_replay():
    spec = json.loads(_A3_CURE_REVIEW.read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in _A3_CURE_OBS.read_text(encoding='utf-8').splitlines()
            if line]
    result = compare_cases(rows, spec['direct_cases'])
    assert spec['session'] == '20260913_233552_ed40e55d'
    assert result['all_passed']
    assert result['failed'] == 0
    assert result['passed'] >= 18
