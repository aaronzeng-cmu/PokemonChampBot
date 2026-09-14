import json

from scripts.summarize_direct_ui_graph import summarize


def write_events(tmp_path, events):
    (tmp_path / 'events.jsonl').write_text('\n'.join(json.dumps({
        'sequence': i + 1, 'host_monotonic_ns': i, 'kind': kind, 'payload': payload
    }) for i, (kind, payload) in enumerate(events)), encoding='utf-8')


def test_graph_preserves_empty_reference_false_and_opaque_evidence(tmp_path):
    node = {'object': '0x100', 'type': 'UI.Panel', 'fields': {
        'active': {'value': False, 'typeCode': 2},
        'item': {'reference': None, 'typeCode': 18},
        'type': {'opaque': True, 'prefixHex': '01000000', 'prefixBytes': 4},
    }}
    graph = {'nodes': [node], 'truncated': True}
    write_events(tmp_path, [('battle_ui_graph_candidate', graph),
                            ('battle_ui_graph_candidate', graph), ('finished', {'failed': False})])
    result = summarize(tmp_path)
    assert len(result['field_observations']) == 3
    assert result['counts']['truncated_snapshots'] == 2
    assert not result['state_authority'] and not result['integrity_failed']
    assert result['field_observations'][0]['encoding']['value'] is False
    assert result['field_observations'][1]['encoding']['reference'] is None
    assert 'value' not in result['field_observations'][2]['encoding']


def test_graph_errors_do_not_become_valid_fields(tmp_path):
    write_events(tmp_path, [('battle_ui_graph_candidate', {'nodes': [
        {'object': '0x100', 'unavailable': 'destroyed', 'fields': {'x': {'value': 9}}},
        {'object': '0x200', 'fields': {'x': {'unavailable': 'dirty'}}},
    ]}), ('detached', {'expected': False}), ('finished', {'failed': False})])
    result = summarize(tmp_path)
    assert not result['field_observations']
    assert result['errors'] == {'destroyed': 1, 'dirty': 1}
    assert result['integrity_failed']


def test_old_recording_does_not_claim_graph_coverage(tmp_path):
    write_events(tmp_path, [('finished', {'failed': False})])
    result = summarize(tmp_path)
    assert result['counts'].get('snapshots', 0) == 0
    assert result['finished'] and not result['field_observations']


def test_direct_subtitle_status_and_clear_preserve_provenance(tmp_path):
    from scripts.summarize_direct_reader import summarize as summarize_text
    rows = [('ui_text_candidate', {'object': '0x200', 'phase': 'changed', 'text': text})
            for text in ['<voffset=1>Vanilluxe used Blizzard!</voffset>',
                         'Vanilluxe was paralyzed!', 'Vanilluxe woke up!']]
    # An unowned status label must not become a log event.
    rows.append(('ui_text_candidate', {'object': '0x300', 'phase': 'changed', 'text': 'Paralyzed'}))
    rows.append(('finished', {'failed': False}))
    write_events(tmp_path, rows)
    result = summarize_text(tmp_path)
    assert len(result['subtitles']) == 3
    onset, clear = result['subtitles'][1:]
    assert onset['event_candidate']['status'] == 'par'
    assert clear['event_candidate']['status'] == ''
    assert onset['journal_sequence'] == 2 and not onset['visually_verified']
    assert not result['state_authority']


def test_choice_restriction_is_not_a_move_execution():
    from scripts.summarize_direct_reader import parse_direct_event
    event = parse_direct_event('The Choice Scarf only allows the use of Brave Bird!')
    assert event['type'] == 'action_restriction'
    assert event['allowed_move_name'] == 'Brave Bird'
    assert event['target'] is None
    assert parse_direct_event('Staraptor used Brave Bird!')['type'] == 'move'
