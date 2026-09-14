from copy import deepcopy
import json

from scripts.audit_direct_switch_evidence import audit_session, inspect_switch_graph


def _graph(*, policy='focused_ui_native_v4', overview=False, codes=('00', '01'),
           change_timing=2):
    return {
        'capturePolicy': policy,
        'nodes': [
            {'object': 'manager', 'type': 'PKB.Battle.UserInterface.ChangePokemonManager',
             'fields': {
                 'M.<IsActiveController>k__BackingField': {'value': True},
                 'M._changeOverView': {'reference': {'object': 'overview'}},
                 'M._playerPokePlates': {'reference': {'object': 'plates'}},
                 'M._selectErrorCodes': {'reference': {'object': 'errors'}},
                 'M._changeTiming': {'opaque': True,
                                     'prefixHex': change_timing.to_bytes(4, 'little').hex()},
                 'M.<PlayerPokePos>k__BackingField': {
                     'opaque': True, 'prefixHex': '01000000'},
             }},
            {'object': 'overview', 'fields': {'O.<IsOpen>k__BackingField': {'value': overview}}},
            {'object': 'plates', 'elements': [{'object': 'p0'}, {'object': 'p1'}]},
            {'object': 'p0', 'type': 'PKB.Battle.UserInterface.PlayerPokePlate',
             'fields': {'P.Name': {'reference': {'object': 'n0'}},
                        'P.<BattlePokemon>k__BackingField': {'reference': {'object': 'd0'}},
                        'P.<Select>k__BackingField': {'reference': {'object': 's0'}}}},
            {'object': 'p1', 'type': 'PKB.Battle.UserInterface.PlayerPokePlate',
             'fields': {'P.Name': {'reference': {'object': 'n1'}},
                        'P.<BattlePokemon>k__BackingField': {'reference': {'object': 'd1'}},
                        'P.<Select>k__BackingField': {'reference': {'object': 's1'}}}},
            {'object': 'n0', 'text': {'text': 'First'}},
            {'object': 'n1', 'text': {'text': 'Second'}},
            {'object': 'd0', 'type': '.PokemonData', 'fields': {
                'D.<GroupIndex>k__BackingField': {'value': 1},
                'D.<SelectionOrder>k__BackingField': {'value': -1},
                'D.<NowHPValue>k__BackingField': {'value': 100},
                'D.<IsFainting>k__BackingField': {'value': False}}},
            {'object': 'd1', 'type': '.PokemonData', 'fields': {
                'D.<GroupIndex>k__BackingField': {'value': 0},
                'D.<SelectionOrder>k__BackingField': {'value': 0},
                'D.<NowHPValue>k__BackingField': {'value': 0},
                'D.<IsFainting>k__BackingField': {'value': True}}},
            {'object': 's0', 'type': '.PokePlateSelectProcessor', 'fields': {
                'S._button': {'reference': {'object': 'p0'}},
                'S._pokemon': {'reference': {'object': 'd0'}},
                'S._isInteractable': {'value': False}}},
            {'object': 's1', 'type': '.PokePlateSelectProcessor', 'fields': {
                'S._button': {'reference': {'object': 'p1'}},
                'S._pokemon': {'reference': {'object': 'd1'}},
                'S._isInteractable': {'value': True}}},
            {'object': 'errors', 'valueElements': [
                {'opaque': True, 'prefixHex': value, 'prefixBytes': 1} for value in codes]},
        ],
    }


def test_prepared_switch_sample_requires_aligned_native_v4_bytes():
    result = inspect_switch_graph(_graph())
    assert result['classification'] == 'prepared_native_v4_timed_switch_sample'
    assert result['select_error_codes_candidate'] == [0, 1]
    assert result['error_code_order_basis'] == 'native_team_group_index'
    assert [row['select_error_code_candidate']
            for row in result['options_in_visible_plate_order']] == [1, 0]
    assert [row['screen_fact'] for row in result['options_in_visible_plate_order']] == [
        'unbrought', 'fainted']
    assert result['prepared_for_review']
    assert not result['error_code_semantics_verified']
    assert not result['state_authority'] and not result['command_ready']


def test_overlay_and_old_stride_are_never_prepared():
    overlay = inspect_switch_graph(_graph(overview=True))
    assert overlay['classification'] == 'team_screen_overview_with_error_array'
    old = inspect_switch_graph(_graph(policy='focused_ui_native_v3', codes=('00000000', '01000000')))
    assert old['classification'] == 'untrusted_capture_policy'
    assert old['select_error_codes_candidate'] is None
    assert not overlay['prepared_for_review'] and not old['prepared_for_review']


def test_ordinary_team_screen_is_neutral_and_has_no_legality_claim():
    value = _graph(overview=True, codes=(), change_timing=0)
    manager = value['nodes'][0]
    manager['fields']['M._selectErrorCodes']['reference'] = None
    result = inspect_switch_graph(value)
    assert result['classification'] == 'team_screen_overview_no_error_array'
    assert result['change_timing_code_candidate'] == 0
    assert result['reviewed_error_codes'] == []
    assert all(row['game_legal'] is None for row in result['options_in_visible_plate_order'])


def test_misaligned_or_inactive_switch_graph_fails_closed():
    assert inspect_switch_graph(_graph(codes=('00',)))['classification'] == (
        'switch_screen_missing_aligned_error_codes')
    inactive = _graph()
    inactive['nodes'][0] = deepcopy(inactive['nodes'][0])
    inactive['nodes'][0]['fields']['M.<IsActiveController>k__BackingField']['value'] = False
    assert inspect_switch_graph(inactive) is None


def test_duplicate_group_indices_fail_closed():
    value = _graph()
    d1 = next(node for node in value['nodes'] if node['object'] == 'd1')
    d1['fields']['D.<GroupIndex>k__BackingField']['value'] = 1
    result = inspect_switch_graph(value)
    assert result['classification'] == 'switch_screen_missing_aligned_error_codes'
    assert result['options_in_visible_plate_order'] == []


def test_audit_deduplicates_stable_samples_but_counts_occurrences(tmp_path):
    session = tmp_path / 'capture'
    session.mkdir()
    events = [
        {'sequence': sequence, 'host_utc': f't{sequence}',
         'kind': 'battle_ui_graph_candidate', 'payload': _graph()}
        for sequence in (10, 11)
    ]
    (session / 'events.jsonl').write_text(
        ''.join(json.dumps(event) + '\n' for event in events), encoding='utf-8')
    report = audit_session(session)
    assert report['prepared_sample_occurrences'] == 2
    assert len(report['prepared_samples']) == 1
    sample = report['prepared_samples'][0]
    assert sample['first_sequence'] == 10 and sample['last_sequence'] == 11
    assert sample['first_host_utc'] == 't10' and sample['last_host_utc'] == 't11'
