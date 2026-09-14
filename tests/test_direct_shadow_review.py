from scripts.compare_direct_shadow import compare_cases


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
