from copy import deepcopy

from src.cv_bridge.direct_observation import (
    DirectObservationAdapter,
    PopupEpisodeTracker,
    compact_journal_payload,
    graph_observations,
    normalize_pokemon_icon_candidate,
    normalize_pokemon_icon_raw_candidate,
    world_graph_observations,
)


def graph():
    return {'nodes': [
        {'object': 'move', 'type': 'PKB.Battle.UserInterface.BattleMoveBtn', 'fields': {
            'Move.Name': {'reference': {'object': 'text'}}, 'Move._index': {'value': 1}}},
        {'object': 'text', 'type': 'PKB.MessageStudio.MSText', 'text': {'text': 'Protect'}},
    ], 'truncated': False}


def event(seq, time, kind='battle_ui_graph_candidate', payload=None):
    return {'sequence': seq, 'host_monotonic_ns': time, 'kind': kind, 'payload': graph() if payload is None else payload}


def test_focused_label_resolution_does_not_invent_owner_or_legality():
    result = graph_observations(graph())
    move = result['moves'][0]
    assert move['name'] == 'Protect' and move['index'] == 1
    assert move['owner'] is None and move['enabled'] is None
    assert move['pp_text'] is None


def test_adapter_replays_compact_observation_payloads():
    observed = compact_journal_payload('battle_ui_graph_candidate', graph())
    assert observed['payload_form'] == 'observation'
    adapter = DirectObservationAdapter()
    adapter.consume(event(1, 100, payload=observed))
    move = adapter.snapshot(100)['ui']['moves'][0]
    assert move['name'] == 'Protect' and move['index'] == 1


def test_graph_ttl_and_unavailable_barrier():
    adapter = DirectObservationAdapter()
    adapter.consume(event(1, 100))
    assert adapter.snapshot(100)['ui']
    assert adapter.snapshot(2_500_000_101)['ui'] is None
    adapter.consume(event(2, 200, 'battle_ui_graph_unavailable', {}))
    assert adapter.snapshot(201)['ui'] is None


def test_gap_clears_all_observations_and_cannot_recover_in_same_journal():
    adapter = DirectObservationAdapter()
    adapter.consume(event(1, 100))
    adapter.consume(event(3, 200))
    adapter.consume(event(4, 300))
    result = adapter.snapshot(300)
    assert result['integrity_failed'] and result['ui'] is None
    assert result['command_ready'] is None and not result['state_authority']


def test_destroyed_label_is_withheld_even_if_text_is_retained():
    value = graph()
    value['nodes'][1]['unavailable'] = 'destroyed'
    assert graph_observations(value)['moves'][0]['name'] is None


def test_capture_policy_omits_callbacks_and_render_internals():
    from src.cv_bridge.direct_ui_policy import CAPTURE_FIELDS
    assert '_onPointerClick' not in CAPTURE_FIELDS['PKB.Battle.UserInterface.Button.BattleButton']
    assert 'Description' in CAPTURE_FIELDS['PKB.Battle.UserInterface.SubAnnounceItem']


def test_unexpected_detach_poison_and_duplicate_node_rejection():
    adapter = DirectObservationAdapter()
    adapter.consume(event(1, 100))
    adapter.consume(event(2, 200, 'detached', {'expected': False}))
    assert adapter.snapshot(200)['integrity_failed']
    duplicate = graph()
    duplicate['nodes'].append(duplicate['nodes'][0])
    import pytest
    with pytest.raises(ValueError, match='Duplicate'):
        graph_observations(duplicate)


def test_expected_shutdown_tail_stays_clean_but_cannot_repopulate_same_session():
    for stop_kind in ('operator_stop', 'interrupted'):
        adapter = DirectObservationAdapter()
        adapter.consume(event(1, 100))
        adapter.consume(event(2, 200, stop_kind, {}))
        adapter.consume(event(3, 250))  # queued before stop, delivered while draining
        assert adapter.snapshot(250)['ui'] is None
        adapter.consume(event(4, 300, 'detached', {'expected': True}))
        adapter.consume(event(5, 400, 'finished', {'failed': False}))
        stopped = adapter.snapshot(400)
        assert not stopped['integrity_failed'] and stopped['ui'] is None
        adapter.consume(event(6, 500))
        assert adapter.snapshot(500)['integrity_failed']


def test_restart_requires_and_accepts_a_fresh_adapter():
    failed = DirectObservationAdapter()
    failed.consume(event(1, 100))
    failed.consume(event(2, 200, 'detached', {'expected': False}))
    assert failed.snapshot(200)['integrity_failed']
    restarted = DirectObservationAdapter()
    restarted.consume(event(1, 1_000))
    result = restarted.snapshot(1_000)
    assert result['ui'] is not None and not result['integrity_failed']


def test_popup_does_not_default_to_own_side_or_rename_holder():
    from src.cv_bridge.direct_observation import popup_candidate
    result = popup_candidate('Kingambit’s\nDefiant')
    assert result['holder_text'] == 'Kingambit'
    assert result['is_opponent'] is None and result['battle_slot'] is None
    assert not result['activation_verified']
    assert popup_candidate('Ability\nDefiant') is None


def pokemon_icon_candidate(*, number=876, form=1, gender=1, shiny=False):
    return {
        'number': {'typeCode': 7, 'value': number},
        'form': {'typeCode': 7, 'value': form},
        'gender': {'typeCode': 17, 'prefixHex': gender.to_bytes(4, 'little').hex(),
                   'prefixBytes': 4},
        'shiny': {'typeCode': 2, 'value': shiny},
        'evidenceBasis': 'subannounceitem_inline_pokemonicon_twice_equal',
        'stateAuthority': False,
    }


def pokemon_icon_raw_candidate(prefix='6c030000010000000100000000000000'):
    return {
        'prefixHex': prefix,
        'prefixBytes': 16,
        'evidenceBasis': 'subannounceitem_inline_pokemonicon_raw_twice_equal',
        'stateAuthority': False,
    }


def test_popup_pokemon_icon_is_bounded_evidence_not_identity_authority():
    normalized = normalize_pokemon_icon_candidate(pokemon_icon_candidate())
    assert normalized == {
        'species_no_candidate': 876,
        'form_id_candidate': 1,
        'gender_code_candidate': 1,
        'is_shiny_candidate': False,
        'evidence_basis': 'subannounceitem_inline_pokemonicon_twice_equal',
        'semantic_mapping_reviewed': False,
        'identity_authority': False,
    }
    assert normalize_pokemon_icon_candidate(
        pokemon_icon_candidate(number=9999)
    ) is None


def test_raw_popup_pokemon_icon_is_retained_without_inventing_field_layout():
    normalized = normalize_pokemon_icon_raw_candidate(pokemon_icon_raw_candidate())
    assert normalized == {
        'raw_prefix_hex': '6c030000010000000100000000000000',
        'raw_prefix_bytes': 16,
        'evidence_basis': 'subannounceitem_inline_pokemonicon_raw_twice_equal',
        'field_layout_reviewed': False,
        'semantic_mapping_reviewed': False,
        'identity_authority': False,
    }
    assert normalize_pokemon_icon_raw_candidate(
        pokemon_icon_raw_candidate(prefix='abcd')) is None


def test_popup_episode_carries_coherent_native_icon_candidate_without_promoting_it():
    tracker = PopupEpisodeTracker()
    initial = {'items': [{
        'object': '0x1', 'collectionIndex': 2,
        'description': {'text': ''}, 'afterDescription': {'text': ''},
        'animationPlaying': False, 'animationState': 0,
    }]}
    assert tracker.consume(initial, sequence=1, timestamp_ns=10) == []
    shown = {'items': [{
        'object': '0x1', 'collectionIndex': 2,
        'description': {'text': "Indeedee's\nPsychic Surge"},
        'afterDescription': {'text': ''},
        'animationPlaying': True, 'animationState': 2,
        'pokemonIconCandidate': pokemon_icon_candidate(),
        'pokemonIconRawCandidate': pokemon_icon_raw_candidate(),
    }]}
    events = tracker.consume(shown, sequence=2, timestamp_ns=20)
    assert len(events) == 1
    assert events[0]['side_candidate'] == 'opponent'
    assert events[0]['native_identity_candidate']['species_no_candidate'] == 876
    assert events[0]['native_identity_candidate']['form_id_candidate'] == 1
    assert events[0]['native_identity_candidate']['identity_authority'] is False
    assert events[0]['native_identity_raw_candidate']['raw_prefix_bytes'] == 16


def test_popup_episode_keeps_raw_icon_when_value_type_decode_is_unavailable():
    tracker = PopupEpisodeTracker()
    tracker.consume({'items': [{
        'object': '0x1', 'collectionIndex': 2,
        'description': {'text': ''}, 'afterDescription': {'text': ''},
        'animationPlaying': False, 'animationState': 0,
    }]}, sequence=1, timestamp_ns=10)
    events = tracker.consume({'items': [{
        'object': '0x1', 'collectionIndex': 2,
        'description': {'text': "Indeedee's\nPsychic Surge"},
        'afterDescription': {'text': ''},
        'animationPlaying': True, 'animationState': 2,
        'pokemonIconCandidate': None,
        'pokemonIconRawCandidate': pokemon_icon_raw_candidate(),
    }]}, sequence=2, timestamp_ns=20)
    assert len(events) == 1
    assert 'native_identity_candidate' not in events[0]
    assert events[0]['native_identity_raw_candidate']['field_layout_reviewed'] is False


def test_bounded_ui_graph_retains_short_pokemon_icon_prefix_for_diagnostics():
    value = {'nodes': [{
        'object': 'popup', 'type': 'PKB.Battle.UserInterface.SubAnnounceItem',
        'fields': {'S.PokemonIcon': {
            'typeCode': 17, 'opaque': True, 'prefixHex': '6c030000',
            'prefixBytes': 4,
        }},
    }], 'truncated': False}
    candidate = graph_observations(value)['popups'][0]['native_identity_raw_candidate']
    assert candidate['raw_prefix_hex'] == '6c030000'
    assert candidate['raw_prefix_bytes'] == 4
    assert candidate['field_layout_reviewed'] is False


def test_move_label_array_requires_consistent_available_variants():
    value = graph()
    value['nodes'][0]['fields']['Move.Name']['reference'] = {'object': 'array'}
    value['nodes'].append({'object': 'array', 'elements': [{'object': 'text'}, {'object': 'second'}]})
    value['nodes'].append({'object': 'second', 'text': {'text': 'Protect'}})
    assert graph_observations(value)['moves'][0]['name'] == 'Protect'
    value['nodes'][-1]['text']['text'] = 'Blizzard'
    assert graph_observations(value)['moves'][0]['name'] is None
    value['nodes'].pop()
    assert graph_observations(value)['moves'][0]['name'] is None


def test_screenshot_reviewed_move_name_and_pp_fixture():
    import json
    from pathlib import Path
    fixture = json.loads((Path(__file__).parent / 'fixtures/direct_reader/moves_120_reviewed.json').read_text(encoding='utf-8'))
    result = graph_observations(fixture['graph'])
    moves = sorted(result['moves'], key=lambda move: move['index'])
    assert [[m['name'], m['pp_text'], m['max_pp_text']] for m in moves] == fixture['expected']
    assert [[m['pp'], m['max_pp']] for m in moves] == [[12, 12], [12, 12], [20, 20], [7, 8]]
    assert all(m['owner'] is None and m['enabled'] is None for m in moves)


def owned_fixture():
    import json
    from pathlib import Path
    return json.loads((Path(__file__).parent / 'fixtures/direct_reader/owned_moves_120_reviewed.json').read_text(encoding='utf-8'))['graph']


def test_native_reference_owner_matches_reviewed_farigiraf_menu():
    moves = graph_observations(owned_fixture())['moves']
    assert len(moves) == 4
    assert all(m['owner']['name'] == 'Farigiraf' and m['owner']['side'] == 'player' for m in moves)
    assert all(m['owner']['identity_scope'] == 'snapshot_only' for m in moves)
    assert all(m['owner']['battle_slot'] is None and m['enabled'] is None for m in moves)


def test_inactive_or_truncated_graph_cannot_assign_move_owner():
    value = owned_fixture()
    value['truncated'] = True
    assert all(m['owner'] is None for m in graph_observations(value)['moves'])
    value['truncated'] = False
    for node in value['nodes']:
        if node.get('type', '').endswith('.BattleMoveBtnManager'):
            for name, field in node['fields'].items():
                if name.endswith('.<IsActiveController>k__BackingField'):
                    field['value'] = False
    assert all(m['owner'] is None for m in graph_observations(value)['moves'])


def test_missing_native_reference_does_not_fall_back_to_matching_names():
    value = owned_fixture()
    for node in value['nodes']:
        if node.get('type', '').endswith('.BattleMoveBtnManager'):
            for name, field in node['fields'].items():
                if name.endswith('._playerPoke'):
                    field['reference'] = None
    assert all(m['owner'] is None for m in graph_observations(value)['moves'])


def test_interactable_flag_requires_back_reference_and_is_not_legality():
    value = graph()
    value['nodes'][0]['fields']['Button.<Select>k__BackingField'] = {'reference': {'object': 'processor'}}
    value['nodes'].append({'object': 'processor', 'fields': {
        'Processor._button': {'reference': {'object': 'move'}},
        'Processor._isInteractable': {'value': False}}})
    move = graph_observations(value)['moves'][0]
    assert move['interactable_candidate'] is False and move['enabled'] is None
    value['nodes'][-1]['fields']['Processor._button']['reference']['object'] = 'different'
    assert graph_observations(value)['moves'][0]['interactable_candidate'] is None


def test_conflicting_native_team_rows_withhold_owner():
    value = owned_fixture()
    for node in value['nodes']:
        if node.get('type', '').endswith('.PlayerPokePlate[]'):
            node['elements'] += node['elements']
    assert all(m['owner'] is None for m in graph_observations(value)['moves'])


def test_popup_heartbeat_expires_and_unavailable_clears():
    adapter = DirectObservationAdapter()
    payload = {'items': [{'object': '0x123', 'animationTime': 0.2, 'animationPlaying': False,
                           'side': None, 'activationVerified': False}]}
    adapter.consume(event(1, 100, 'popup_snapshot_candidate', payload))
    assert adapter.snapshot(100)['popup_lifecycle']
    assert adapter.snapshot(1_500_000_101)['popup_lifecycle'] is None
    adapter.consume(event(2, 200, 'popup_unavailable', {}))
    assert adapter.snapshot(200)['popup_lifecycle'] is None


def test_reviewed_choice_rejection_does_not_turn_interactable_into_legal():
    import json
    from pathlib import Path
    from scripts.summarize_direct_reader import parse_direct_event, plain_text
    fixture = json.loads((Path(__file__).parent / 'fixtures/direct_reader/choice_lock_120_reviewed.json').read_text(encoding='utf-8'))
    moves = graph_observations(fixture['graph'])['moves']
    assert [m['name'] for m in moves] == ['Final Gambit', 'Brave Bird', 'Close Combat', 'U-turn']
    assert all(m['controller_active'] and m['interactable_candidate'] for m in moves)
    assert all(m['enabled'] is None for m in moves)
    # Team-panel references are null, but exact move/top/target PokemonData links
    # independently bind the active menu to the screenshot-reviewed Staraptor.
    assert all(m['owner']['name'] == 'Staraptor' for m in moves)
    assert all(m['owner']['basis'] == 'native_top_move_target_reference_match' for m in moves)
    assert all(m['owner']['team_index'] is None and m['owner']['battle_slot'] is None for m in moves)
    event = parse_direct_event(plain_text(fixture['feedback']))
    assert event['type'] == 'action_restriction'
    assert event['reason'] == 'choice_lock'
    assert event['allowed_move_name'] == 'Close Combat'
    assert event['item_name'] == 'Choice Scarf'
    assert event['ownership'] == 'unresolved'

    from src.cv_bridge.direct_observation import reconcile_action_restriction
    bound = reconcile_action_restriction(event, graph_observations(fixture['graph']))
    assert bound['owner']['name'] == 'Staraptor'
    assert bound['ownership'] == 'snapshot_native_reference' and not bound['persistent']
    legality = {row['name']: row['legal'] for row in bound['move_legality']}
    assert legality == {'Final Gambit': False, 'Brave Bird': False,
                        'Close Combat': None, 'U-turn': False}


def test_independent_owner_join_withholds_ambiguous_or_conflicting_target_rows():
    value = owned_fixture()
    manager = next(n for n in value['nodes'] if n.get('type', '').endswith('.ChangePokemonManager'))
    plates_ref = next(v['reference']['object'] for k, v in manager['fields'].items()
                      if k.endswith('._playerPokePlates'))
    plate_array = next(n for n in value['nodes'] if n['object'] == plates_ref)
    for plate_ref in plate_array['elements']:
        plate = next(n for n in value['nodes'] if n['object'] == plate_ref['object'])
        for name, entry in plate['fields'].items():
            if name.endswith('.<BattlePokemon>k__BackingField'):
                entry['reference'] = None
    target = next(n for n in value['nodes'] if n.get('type', '').endswith('.BattleTargetUiButton')
                  and any((entry.get('reference') or {}).get('object') == '0x75e4e9912240'
                          for entry in n.get('fields', {}).values()))
    duplicate = {**target, 'object': 'duplicate-target'}
    value['nodes'].append(duplicate)
    target_array = next(n for n in value['nodes'] if n.get('type', '').endswith('.BattleTargetUiButton[]'))
    target_array['elements'].append({'object': duplicate['object']})
    assert all(m['owner'] is None for m in graph_observations(value)['moves'])


def test_independent_owner_join_requires_top_reference_and_available_target_label():
    import json
    from pathlib import Path
    fixture = json.loads((Path(__file__).parent / 'fixtures/direct_reader/choice_lock_120_reviewed.json').read_text(encoding='utf-8'))
    value = fixture['graph']
    top = next(n for n in value['nodes'] if n.get('type', '').endswith('.BattleTopManager'))
    for name, entry in top['fields'].items():
        if name.endswith('.<PlayerPoke>k__BackingField'):
            entry['reference'] = None
    assert all(m['owner'] is None for m in graph_observations(value)['moves'])


def test_zero_pp_is_a_negative_legality_fact_but_positive_pp_is_not_authority():
    value = owned_fixture()
    move = next(n for n in value['nodes'] if n.get('type', '').endswith('.BattleMoveBtn'))
    current_ref = next(v['reference']['object'] for k, v in move['fields'].items()
                       if k.endswith('.CurrentPowerPoint'))
    current = next(n for n in value['nodes'] if n['object'] == current_ref)
    current['text']['text'] = '0'
    snapshot = graph_observations(value)
    result = snapshot['moves']
    zero = next(row for row in result if row['object'] == move['object'])
    assert zero['pp'] == 0 and zero['game_legal'] is False
    assert zero['legality_evidence'] == ['zero_pp']
    assert all(row['game_legal'] is None for row in result if row is not zero)
    legality = snapshot['legality_snapshot']
    assert legality['command_ready'] is False and legality['complete'] is False
    assert any(row['reason'] == 'zero_pp' for row in legality['move_negatives'])


def test_target_index_is_not_misread_as_legality_while_target_controller_is_active():
    value = owned_fixture()
    canvas = next(n for n in value['nodes'] if n.get('type', '').endswith('.BattleTargetUiCanvas'))
    for name, entry in canvas['fields'].items():
        if name.endswith('.<IsActiveController>k__BackingField'):
            entry['value'] = True
    manager = next(n for n in value['nodes'] if n.get('type', '').endswith('.BattleMoveBtnManager'))
    for name, entry in manager['fields'].items():
        if name.endswith('.<IsActiveController>k__BackingField'):
            entry['value'] = False
    target = next(n for n in value['nodes'] if n.get('type', '').endswith('.BattleTargetUiButton'))
    for name, entry in target['fields'].items():
        if name.endswith('.<TargetIndex>k__BackingField'):
            entry['value'] = -1
    result = graph_observations(value)
    unresolved = next(row for row in result['targets'] if row['object'] == target['object'])
    assert unresolved['index'] == -1 and unresolved['target_validity_candidate'] is None
    assert result['command_phase_candidate'] == 'target' and not result['command_ready']
    for name, entry in canvas['fields'].items():
        if name.endswith('.<IsActiveController>k__BackingField'):
            entry['value'] = False
    assert all(row['target_validity_candidate'] is None
               for row in graph_observations(value)['targets'])


def test_animating_controller_never_becomes_a_command_phase_candidate():
    value = owned_fixture()
    manager = next(n for n in value['nodes'] if n.get('type', '').endswith('.BattleMoveBtnManager'))
    animation_ref = next(v['reference']['object'] for k, v in manager['fields'].items()
                         if k.endswith('._animModule'))
    animation = next(n for n in value['nodes'] if n['object'] == animation_ref)
    for name, entry in animation['fields'].items():
        if name.endswith('.<IsPlayAnimation>k__BackingField'):
            entry['value'] = True
    result = graph_observations(value)
    menu = next(row for row in result['menus'] if row['type'] == 'BattleMoveBtnManager')
    assert menu['controller_active'] and menu['animation_playing_candidate']
    assert result['command_phase_candidate'] is None and not result['command_ready']


def selection_fixture(*, move_active=False, switch_active=False):
    nodes = [
        {'object': 'move-manager', 'type': 'PKB.Battle.UserInterface.BattleMoveBtnManager',
         'fields': {'M.<IsActiveController>k__BackingField': {'value': move_active},
                    'M._playerPoke': {'reference': {'object': 'poke0'}},
                    'M._specialBtnManager': {'reference': {'object': 'special'}}}},
        {'object': 'special', 'type': 'PKB.Battle.UserInterface.SpecialBtnManager',
         'fields': {'S._megaBtn': {'reference': {'object': 'mega'}},
                    'S.<IsActive>k__BackingField': {'value': True}}},
        {'object': 'mega', 'type': 'PKB.Battle.UserInterface.SpecialBtn_Mega',
         'fields': {'B.<Select>k__BackingField': {'reference': {'object': 'mega-processor'}},
                    'B.<IsSwitchOn>k__BackingField': {'value': False}}},
        {'object': 'mega-processor', 'type': '.MegaSelectProcessor', 'fields': {
            'P._button': {'reference': {'object': 'mega'}},
            'P._pokemon': {'reference': {'object': 'poke0'}},
            'P._isInteractable': {'value': True}}},
        {'object': 'change', 'type': 'PKB.Battle.UserInterface.ChangePokemonManager',
         'fields': {'C.<IsActiveController>k__BackingField': {'value': switch_active},
                    'C._animModule': {'reference': {'object': 'change-animation'}},
                    'C._changeTiming': {'opaque': True, 'prefixHex': '02000000'},
                    'C.<PlayerPokePos>k__BackingField': {
                        'opaque': True, 'prefixHex': '01000000'},
                    'C._playerPokePlates': {'reference': {'object': 'plates'}},
                    'C._selectErrorCodes': {'reference': {'object': 'errors'}},
                    'C._contextMenu': {'reference': {'object': 'context-menu'}},
                    'C._changeOverView': {'reference': {'object': 'overview'}}}},
        {'object': 'change-animation', 'type': 'PKB.Battle.UserInterface.BattleUIAnimSequencerModule',
         'fields': {'A.<IsPlayAnimation>k__BackingField': {'value': False}}},
        {'object': 'overview', 'type': 'PKB.Battle.UserInterface.ChangeOverView',
         'fields': {'O.<IsOpen>k__BackingField': {'value': False},
                    'O._pokemon': {'reference': {'object': 'poke0'}}}},
        {'object': 'plates', 'type': 'PKB.Battle.UserInterface.PlayerPokePlate[]',
         'elements': [{'object': 'plate0'}, {'object': 'plate1'}]},
        {'object': 'errors', 'type': 'PKB.Battle.SelectErrorCode[]', 'valueElements': [
            {'opaque': True, 'prefixHex': '05', 'prefixBytes': 1},
            {'opaque': True, 'prefixHex': '01', 'prefixBytes': 1}]},
        {'object': 'context-menu', 'type': 'PKBUI.CommonUI.ContextMenu', 'fields': {
            'X._currentIndex': {'opaque': True, 'prefixHex': '00000000'},
            'X._activeButtonsCount': {'value': 2},
            'X.<currentContextMenuLabel>k__BackingField': {
                'opaque': True, 'prefixHex': '02000000'},
            'X.<selectIndex>k__BackingField': {
                'opaque': True, 'prefixHex': '01000000'},
            'X._currentButtonNum': {'value': 1},
            'X._isInputEnabled': {'value': True}}},
    ]
    for index in range(2):
        nodes.extend([
            {'object': f'plate{index}', 'type': 'PKB.Battle.UserInterface.PlayerPokePlate',
             'fields': {'L.Name': {'reference': {'object': f'name{index}'}},
                        'L.<Index>k__BackingField': {'value': index},
                        'L.<BattlePokemon>k__BackingField': {'reference': {'object': f'poke{index}'}},
                        'L.<Select>k__BackingField': {'reference': {'object': f'plate-processor{index}'}}}},
            {'object': f'name{index}', 'type': 'PKB.MessageStudio.MSText',
             'text': {'text': f'Pokemon {index}'}},
            {'object': f'plate-processor{index}', 'type': '.PokePlateSelectProcessor',
             'fields': {'P._button': {'reference': {'object': f'plate{index}'}},
                        'P._pokemon': {'reference': {'object': f'poke{index}'}},
                        'P._isInteractable': {'value': index == 0}}},
            {'object': f'poke{index}', 'type': '.PokemonData', 'fields': {
                # Reverse the native team order to prove error codes are joined
                # by GroupIndex rather than zipped to the visible plate order.
                'D.<GroupIndex>k__BackingField': {'value': 1 - index},
                'D.<SelectionOrder>k__BackingField': {'value': index},
                'D.<CanMega>k__BackingField': {'value': index == 0},
                'D.<IsMegaLock>k__BackingField': {'value': False}}},
        ])
    return {'nodes': nodes, 'truncated': False, 'capturePolicy': 'focused_ui_native_v4'}


def test_mega_readiness_requires_closed_native_backrefs_and_never_authorizes():
    value = selection_fixture(move_active=True)
    result = graph_observations(value)
    mega = result['mega_selection']
    assert mega['owner']['name'] == 'Pokemon 0'
    assert mega['special_active_candidate'] is True
    assert mega['switch_on_candidate'] is False
    assert mega['interactable_candidate'] is True
    assert mega['can_mega_candidate'] is True and mega['mega_lock_candidate'] is False
    assert mega['game_legal'] is None and not mega['state_authority']
    processor = next(n for n in value['nodes'] if n['object'] == 'mega-processor')
    processor['fields']['P._button']['reference']['object'] = 'wrong-button'
    assert graph_observations(value)['mega_selection'] is None


def test_switch_error_codes_align_to_owned_plates_but_do_not_become_legality():
    value = selection_fixture(switch_active=True)
    switch = graph_observations(value)['switch_selection']
    assert [row['owner']['name'] for row in switch['options']] == ['Pokemon 0', 'Pokemon 1']
    assert [row['owner']['team_index'] for row in switch['options']] == [1, 0]
    assert [row['owner']['plate_index_candidate'] for row in switch['options']] == [0, 1]
    assert [row['group_index'] for row in switch['options']] == [1, 0]
    assert [row['select_error_code_candidate'] for row in switch['options']] == [1, 5]
    assert [row['interactable_candidate'] for row in switch['options']] == [True, False]
    assert [row['select_error_semantic_candidate'] for row in switch['options']] == [
        'legal_bench', 'currently_active']
    assert [row['game_legal'] for row in switch['options']] == [True, False]
    assert all(not row['state_authority'] for row in switch['options'])
    assert switch['reviewed_error_codes'] == [1, 2, 3, 5]
    assert not switch['error_code_semantics_verified'] and not switch['state_authority']
    errors = next(n for n in value['nodes'] if n['object'] == 'errors')
    errors['valueElements'].pop()
    assert graph_observations(value)['switch_selection'] is None


def test_switch_error_codes_fail_closed_without_unique_group_indices():
    value = selection_fixture(switch_active=True)
    pokemon = next(n for n in value['nodes'] if n['object'] == 'poke1')
    pokemon['fields']['D.<GroupIndex>k__BackingField']['value'] = 1
    assert graph_observations(value)['switch_selection'] is None


def test_open_change_overview_suppresses_false_switch_phase_and_options():
    value = selection_fixture(switch_active=True)
    overview = next(n for n in value['nodes'] if n['object'] == 'overview')
    overview['fields']['O.<IsOpen>k__BackingField']['value'] = True
    result = graph_observations(value)
    assert result['command_phase_candidate'] == 'team_screen'
    assert result['team_screen']['switch_capability'] is None
    assert result['team_screen']['selected_pokemon']['name'] == 'Pokemon 0'
    assert result['switch_selection'] is None


def test_team_context_menu_is_bounded_evidence_without_choice_or_owner_semantics():
    value = selection_fixture(switch_active=False)
    overview = next(n for n in value['nodes'] if n['object'] == 'overview')
    overview['fields']['O.<IsOpen>k__BackingField']['value'] = True
    result = graph_observations(value)
    menu = result['team_context_menu']
    assert menu['current_index_candidate'] == 0
    assert menu['select_index_candidate'] == 1
    assert menu['menu_label_code_candidate'] == 2
    assert menu['active_button_count_candidate'] == 2
    assert menu['current_button_num_candidate'] == 1
    assert menu['input_enabled_candidate'] is True
    assert menu['visible_candidate'] is True
    assert menu['menu_kind_candidate'] == 'switch_in_cancel'
    assert menu['switch_kind_candidate'] == 'forced_replacement'
    assert menu['selected_pokemon']['name'] == 'Pokemon 0'
    assert menu['selected_pokemon']['team_index'] == 1
    assert menu['menu_semantics_verified']
    assert not menu['choice_semantics_verified'] and not menu['state_authority']


def test_native_history_preserves_data_order_and_raw_identity_without_replaying_it():
    value = {'nodes': [
        {'object': 'manager', 'type': 'PKB.Battle.UserInterface.BattleHistoryManager',
         'fields': {'M._selectTurn': {'value': 3},
                    'M._battleHistoryScrollCtr': {'reference': {'object': 'scroll'}}}},
        {'object': 'scroll', 'type': 'PKB.Battle.UserInterface.BattleHistoryScrollController',
         'fields': {'S._dataList': {'reference': {'object': 'list'}}}},
        {'object': 'list', 'type': 'System.Collections.Generic.List`1',
         'fields': {'L._size': {'value': 2}, 'L._items': {'reference': {'object': 'array'}}}},
        {'object': 'array', 'type': 'PKB.Battle.UserInterface.BattleHistoryData[]',
         'elements': [{'object': 'd1'}, {'object': 'd2'}, None]},
        {'object': 'd1', 'type': 'PKB.Battle.UserInterface.BattleHistoryData',
         'fields': {'D._historyContent': {'reference': {'object': 'c1'}}}},
        {'object': 'd2', 'type': 'PKB.Battle.UserInterface.BattleHistoryData',
         'fields': {'D._historyContent': {'reference': {'object': 'c2'}}}},
        {'object': 'c1', 'type': 'PKB.Battle.UserInterface.HistoryContentHp',
         'fields': {'H._beforeHp': {'value': 100}, 'H._afterHp': {'value': 45}}},
        {'object': 'c2', 'type': 'PKB.Battle.UserInterface.HistoryContentCommon',
         'fields': {'H._battleHistoryDataType': {'opaque': True, 'prefixHex': '03000000'}}},
    ], 'truncated': False}
    history = graph_observations(value)['history']
    assert history['selected_turn_candidate'] == 3
    assert [row['content_object'] for row in history['entries']] == ['c1', 'c2']
    assert history['entries'][0]['fields']['_beforeHp']['value'] == 100
    assert history['entries'][0]['hp_percent_transition_candidate'] == {
        'before': 100, 'after': 45, 'basis': 'reviewed_visible_history_percent'}
    assert history['entries_complete_candidate'] is True
    assert not history['event_authority'] and history['order_basis'] == 'native_data_list'
    assert history['capture_diagnostic']['persistent']['status'] == 'owner_unavailable'
    assert history['capture_diagnostic']['visible_fallback']['status'] == 'complete'
    assert history['capture_diagnostic']['visible_fallback']['member_type_candidates'] == [
        'PKB.Battle.UserInterface.BattleHistoryData']

    # Never present a shortened list as complete ordered history when one native
    # row or its content becomes unavailable.
    content = next(node for node in value['nodes'] if node['object'] == 'c2')
    content['unavailable'] = 'destroyed'
    incomplete = graph_observations(value)['history']
    assert incomplete['entries'] is None
    assert incomplete['entries_complete_candidate'] is False
    assert incomplete['order_basis'] is None and not incomplete['event_authority']


def test_persistent_history_container_exposes_public_form_gender_and_side_candidates():
    value = {'nodes': [
        {'object': 'container', 'type': 'PKB.Battle.UserInterface.HistoryContainer',
         'fields': {'H._historyData': {'reference': {'object': 'list'}},
                    'H._lastTurnNumber': {'value': 4}}},
        {'object': 'list', 'type': 'System.Collections.Generic.List`1',
         'fields': {'L._size': {'value': 1}, 'L._items': {'reference': {'object': 'array'}}}},
        {'object': 'array', 'type': 'PKB.Battle.UserInterface.BattleHistoryData[]',
         'elements': [{'object': 'data'}]},
        {'object': 'data', 'type': 'PKB.Battle.UserInterface.BattleHistoryData',
         'fields': {'D._historyContent': {'reference': {'object': 'content'}}}},
        {'object': 'content', 'type': 'PKB.Battle.UserInterface.HistoryContentMoveStart',
         'fields': {
             'C._playerSide': {'value': False},
             'C._pokeNo': {'value': 876},
             'C._form': {'value': 1},
             'C._gender': {'value': 1},
             'C._isShiny': {'value': False},
         }},
    ], 'truncated': False}
    history = graph_observations(value)['history']
    assert history['order_basis'] == 'persistent_history_container'
    assert history['last_turn_number_candidate'] == 4
    assert history['entries'][0]['subject_candidate'] == {
        'side': 'opponent', 'species_no': 876, 'form_id': 1,
        'gender_code': 1, 'is_shiny': False,
    }
    assert history['event_authority'] is False
    assert history['capture_diagnostic']['persistent'] == {
        'status': 'complete',
        'reference_type_candidate': None,
        'reference_opaque_candidate': None,
        'reference_unavailable_reason': None,
        'collection_type_candidate': 'System.Collections.Generic.List`1',
        'size_candidate': 1,
        'member_count_candidate': 1,
        'member_type_candidates': ['PKB.Battle.UserInterface.BattleHistoryData'],
        'dictionary_count_candidate': None,
        'dictionary_free_count_candidate': None,
        'dictionary_active_count_candidate': None,
        'dictionary_entries_type_candidate': None,
        'dictionary_entries_opaque_candidate': None,
    }
    assert history['capture_diagnostic']['entry_decode_complete'] is True


def test_history_diagnostic_distinguishes_null_persistent_storage_from_empty_history():
    missing = {'nodes': [{
        'object': 'container', 'type': 'PKB.Battle.UserInterface.HistoryContainer',
        'fields': {'H._historyData': {'reference': None},
                   'H._lastTurnNumber': {'value': 1}},
    }], 'truncated': False}
    history = graph_observations(missing)['history']
    assert history['entries'] is None
    assert history['capture_diagnostic']['persistent']['status'] == 'null_reference'

    opaque = deepcopy(missing)
    opaque['nodes'][0]['fields']['H._historyData'] = {'reference': {
        'object': 'opaque-history',
        'type': 'UniRx.ReactiveCollection`1',
        'opaque': True,
    }}
    diagnostic = graph_observations(opaque)['history']['capture_diagnostic']['persistent']
    assert diagnostic['status'] == 'referenced_node_missing'
    assert diagnostic['reference_type_candidate'] == 'UniRx.ReactiveCollection`1'
    assert diagnostic['reference_opaque_candidate'] is True

    dictionary = deepcopy(missing)
    dictionary['nodes'][0]['fields']['H._historyData'] = {
        'reference': {'object': 'dictionary'}
    }
    dictionary['nodes'].append({
        'object': 'dictionary',
        'type': 'System.Collections.Generic.Dictionary`2',
        'fields': {
            'D._count': {'value': 5},
            'D._freeCount': {'value': 1},
            'D._entries': {'reference': {
                'object': 'entries', 'type': 'System.Collections.Generic.Entry[]',
                'opaque': True,
            }},
        },
    })
    diagnostic = graph_observations(dictionary)['history']['capture_diagnostic']['persistent']
    assert diagnostic['status'] == 'dictionary_entries_opaque'
    assert diagnostic['dictionary_count_candidate'] == 5
    assert diagnostic['dictionary_free_count_candidate'] == 1
    assert diagnostic['dictionary_active_count_candidate'] == 4
    assert diagnostic['dictionary_entries_type_candidate'] == 'System.Collections.Generic.Entry[]'
    assert diagnostic['dictionary_entries_opaque_candidate'] is True

    empty = deepcopy(missing)
    empty['nodes'][0]['fields']['H._historyData'] = {'reference': {'object': 'list'}}
    empty['nodes'].extend([
        {'object': 'list', 'type': 'System.Collections.Generic.List`1', 'fields': {
            'L._size': {'value': 0}, 'L._items': {'reference': {'object': 'array'}},
        }},
        {'object': 'array', 'type': 'PKB.Battle.UserInterface.BattleHistoryData[]',
         'elements': []},
    ])
    history = graph_observations(empty)['history']
    assert history['entries'] == []
    assert history['entries_complete_candidate'] is True
    assert history['capture_diagnostic']['persistent']['status'] == 'complete'


def test_native_pokemon_fields_remain_raw_snapshot_evidence():
    value = {'nodes': [
        {'object': 'top', 'type': 'PKB.Battle.UserInterface.BattleTopManager', 'fields': {
            'Top.<PlayerPoke>k__BackingField': {'reference': {'object': 'poke'}}}},
        {'object': 'poke', 'type': '.PokemonData', 'fields': {
        'PokemonData.<UniqueID>k__BackingField': {'value': 42},
        'PokemonData.<CanMega>k__BackingField': {'value': True},
        'PokemonData.<IsSubstitute>k__BackingField': {'value': True},
        'PokemonData.IsEnterField': {'value': False},
        'PokemonData.<StatusCondition>k__BackingField': {
            'opaque': True, 'prefixHex': '01000000', 'prefixBytes': 4},
    }}], 'truncated': False}
    row = graph_observations(value)['native_pokemon'][0]
    assert row['object'] == 'poke' and row['fields']['<UniqueID>k__BackingField']['value'] == 42
    assert row['fields']['<CanMega>k__BackingField']['value'] is True
    assert row['current']['can_mega'] is True
    assert row['current']['substitute'] is True
    assert row['current']['enter_field'] is False
    assert not row['state_authority'] and row['identity_scope'] == 'snapshot_only'


def test_native_opponent_pokemon_without_player_reference_is_withheld():
    value = {'nodes': [
        {'object': 'target', 'type': 'PKB.Battle.UserInterface.BattleTargetUiButton',
         'fields': {'T.<BattlePokemon>k__BackingField': {'reference': {'object': 'opponent'}}}},
        {'object': 'opponent', 'type': '.PokemonData',
         'fields': {'P.<NowHPValue>k__BackingField': {'value': 149}}},
    ], 'truncated': False}
    assert graph_observations(value)['native_pokemon'] == []


def test_popup_episode_tracker_deduplicates_heartbeat_and_hide_animation():
    from src.cv_bridge.direct_observation import PopupEpisodeTracker
    tracker = PopupEpisodeTracker()

    def payload(text, playing, time, state=None):
        return {'items': [{'object': '0x123', 'collectionIndex': 0,
            'description': {'text': text}, 'afterDescription': {'text': ''},
            'animationPlaying': playing, 'animationTime': time,
            'animationState': state}]}

    assert not tracker.consume(payload('Vanilluxe’s\nSnow Warning', False, .2),
                               sequence=1, timestamp_ns=1)
    events = tracker.consume(payload('Farigiraf’s\nSitrus Berry', True, .01),
                             sequence=2, timestamp_ns=2)
    assert len(events) == 1 and events[0]['holder_text'] == 'Farigiraf'
    assert events[0]['activation_candidate'] and not events[0]['activation_verified']
    assert events[0]['animation_state_candidate'] is None
    assert events[0]['side_candidate'] == 'player'
    assert events[0]['side_candidate_basis'] == 'screen_reviewed_popup_collection_index_0_2'
    assert events[0]['side'] is None and events[0]['battle_slot'] is None
    assert not tracker.consume(payload('Farigiraf’s\nSitrus Berry', True, .1),
                               sequence=3, timestamp_ns=3)
    assert not tracker.consume(payload('Farigiraf’s\nSitrus Berry', False, .2),
                               sequence=4, timestamp_ns=4)
    # The second rising edge is the fade-out phase for retained text.
    assert not tracker.consume(payload('Farigiraf’s\nSitrus Berry', True, .01),
                               sequence=5, timestamp_ns=5)


def test_popup_tracker_rejects_non_show_animation_state():
    from src.cv_bridge.direct_observation import PopupEpisodeTracker
    tracker = PopupEpisodeTracker()
    base = {'items': [{'object': '0x123', 'collectionIndex': 0,
        'description': {'text': 'Vanilluxe’s\nSnow Warning'},
        'afterDescription': {'text': ''}, 'animationPlaying': False,
        'animationTime': 0.0, 'animationState': 0}]}
    assert not tracker.consume(base, sequence=1, timestamp_ns=1)
    changed = deepcopy(base)
    changed['items'][0].update({'description': {'text': 'Grimmsnarl’s\nLum Berry'},
                                'animationPlaying': True, 'animationState': 3})
    assert not tracker.consume(changed, sequence=2, timestamp_ns=2)


def test_popup_side_candidate_is_limited_to_screen_reviewed_collection_indices():
    from src.cv_bridge.direct_observation import PopupEpisodeTracker

    def episode(index):
        tracker = PopupEpisodeTracker()
        base = {'items': [{'object': '0x123', 'collectionIndex': index,
            'description': {'text': 'Aerodactyl’s\nUnnerve'},
            'afterDescription': {'text': ''}, 'animationPlaying': False,
            'animationTime': 0.0, 'animationState': 0}]}
        assert not tracker.consume(base, sequence=1, timestamp_ns=1)
        shown = deepcopy(base)
        shown['items'][0].update({'description': {'text': 'Kingambit’s\nDefiant'},
                                  'animationPlaying': True, 'animationState': 2})
        return tracker.consume(shown, sequence=2, timestamp_ns=2)[0]

    assert episode(0)['side_candidate'] == 'player'
    assert episode(2)['side_candidate'] == 'opponent'
    assert episode(1)['side_candidate'] is None
    assert episode(3)['side_candidate_basis'] is None


def test_native_player_state_and_move_scope_are_typed_but_non_authoritative():
    value = owned_fixture()
    manager = next(n for n in value['nodes'] if n.get('type', '').endswith('.BattleMoveBtnManager'))
    owner_id = next(entry['reference']['object'] for name, entry in manager['fields'].items()
                    if name.endswith('._playerPoke'))
    owner = {'object': owner_id, 'type': '.PokemonData', 'fields': {}}
    value['nodes'].append(owner)
    owner['fields'].update({
        'P.<MaxHp>k__BackingField': {'value': 178},
        'P.<NowHPValue>k__BackingField': {'value': 178},
        'P.<RawHpRatio>k__BackingField': {'value': 10000},
        'P.<IsFainting>k__BackingField': {'value': False},
        'P.<PokemonType01>k__BackingField': {'value': 14},
        'P.<PokemonType02>k__BackingField': {'value': 14},
        'P.<StatusCondition>k__BackingField': {'opaque': True, 'prefixHex': '00000000'},
        'P.<AbilityMdId>k__BackingField': {'value': 117},
        'P.<LastAbilityMdId>k__BackingField': {'value': 117},
        'P.<ItemMdId>k__BackingField': {'value': 223},
    })
    slots = []
    for index, (pp, move_id, target) in enumerate(((12, 59, 6), (12, 573, 1), (20, 182, 8), (7, 420, 1))):
        object_id = f'slot{index}'
        slots.append({'object': object_id})
        positions = ([6], [4, 2, 32], [16], [54])[index]
        value['nodes'].append({'object': object_id, 'type': '.MoveSlotData', 'fields': {
            'S.<NowPP>k__BackingField': {'value': pp}, 'S.<MaxPP>k__BackingField': {'value': pp},
            'S.<IsLock>k__BackingField': {'value': False},
            'S.<MdId>k__BackingField': {'value': move_id},
            'S.<SlotIndex>k__BackingField': {'value': index},
            'S.<SelectPositionList>k__BackingField': {'reference': {'object': f'position-list{index}'}},
            'S.<Target>k__BackingField': {'opaque': True, 'prefixHex': f'{target:02x}000e00'},
            'S._moveType': {'value': 14},
        }})
        value['nodes'].extend([
            {'object': f'position-list{index}', 'type': 'System.Collections.Generic.List`1',
             'fields': {'L._size': {'value': len(positions)},
                        'L._items': {'reference': {'object': f'position-array{index}'}}}},
            {'object': f'position-array{index}', 'type': 'PKB.Battle.SelectPosition[]',
             'valueElements': [{'opaque': True, 'prefixHex': f'{position:02x}000000'}
                               for position in positions]},
        ])
    owner['fields']['P._arrayMoveSlot'] = {'reference': {'object': 'slots'}}
    value['nodes'].append({'object': 'slots', 'type': '.MoveSlotData[]', 'fields': {},
                           'elements': slots})
    canvas = next(n for n in value['nodes'] if n.get('type', '').endswith('.BattleTargetUiCanvas'))
    for name, entry in canvas['fields'].items():
        if name.endswith('.<IsActiveController>k__BackingField'):
            entry['value'] = True
    for suffix, object_id in (('._pokemonData', owner_id), ('._currentMove', 'slot0')):
        matches = [name for name in canvas['fields'] if name.endswith(suffix)]
        if matches:
            canvas['fields'][matches[0]] = {'reference': {'object': object_id}}
        else:
            canvas['fields']['C' + suffix] = {'reference': {'object': object_id}}
    self_index_fields = [name for name in canvas['fields'] if name.endswith('._myselfIndex')]
    canvas['fields'][self_index_fields[0] if self_index_fields else 'C._myselfIndex'] = {'value': 3}
    for name, entry in manager['fields'].items():
        if name.endswith('.<IsActiveController>k__BackingField'):
            entry['value'] = False
    result = graph_observations(value)
    player = next(row for row in result['native_pokemon'] if row['object'] == owner['object'])
    assert player['current']['hp'] == 178 and player['current']['types'] == ['ice']
    assert player['current']['status'] == 'none' and not player['state_authority']
    assert player['current']['status_mapping_basis'] == 'screen_reviewed_native_no_status'
    assert not player['current']['status_enum_complete']
    assert player['current']['ability_md_id_candidate'] == 117
    assert player['current']['last_ability_md_id_candidate'] == 117
    assert player['current']['item_md_id_candidate'] == 223
    assert player['current']['ability_name_candidate'] is None
    assert player['current']['last_ability_name_candidate'] is None
    assert player['current']['item_name_candidate'] is None
    assert result['legality_snapshot']['command_ready'] is False
    assert result['legality_snapshot']['complete'] is False
    assert player['moves'][0]['target_scope_candidate'] == 'opponent_all'
    assert player['moves'][0]['selection_position_mask_candidate'] == 6
    assert player['moves'][0]['selection_side_masks_candidate'] == {'opponent': 6, 'player': 0}
    assert player['moves'][1]['selection_side_masks_candidate'] == {'opponent': 6, 'player': 32}
    assert player['moves'][2]['selection_side_masks_candidate'] == {'opponent': 0, 'player': 16}
    assert player['moves'][3]['selection_position_mask_candidate'] == 54
    assert player['moves'][2]['target_scope_candidate'] == 'oneself'
    assert result['target_selection']['owner']['name'] == 'Farigiraf'
    assert result['target_selection']['owner']['battle_position_index_candidate'] == 3
    assert result['target_selection']['owner']['battle_slot'] == 'b'
    assert player['identity']['battle_slot'] == 'b'
    assert set(result['target_selection']['active_player_slots']) == {'a', 'b'}
    assert result['target_selection']['active_player_slots']['b']['name'] == 'Farigiraf'
    assert result['target_selection']['move']['target_scope_candidate'] == 'opponent_all'
    assert result['target_selection']['selectable_side_masks_candidate'] == {
        'opponent': 6, 'player': 0}
    assert result['target_selection']['individual_target_legality'] is None


def test_positive_status_mapping_is_bounded_to_screen_reviewed_codes():
    value = owned_fixture()
    manager = next(n for n in value['nodes']
                   if n.get('type', '').endswith('.BattleMoveBtnManager'))
    owner_id = next(entry['reference']['object'] for name, entry in manager['fields'].items()
                    if name.endswith('._playerPoke'))
    owner = {'object': owner_id, 'type': '.PokemonData', 'fields': {
        'P.<MaxHp>k__BackingField': {'value': 202},
        'P.<NowHPValue>k__BackingField': {'value': 10},
        'P.<StatusCondition>k__BackingField': {
            'opaque': True, 'prefixHex': '04000000'},
    }}
    value['nodes'].append(owner)

    current = next(row for row in graph_observations(value)['native_pokemon']
                   if row['object'] == owner_id)['current']
    assert current['status_code_candidate'] == 4
    assert current['status'] == 'psn'
    assert current['status_mapping_basis'] == 'screen_reviewed_native_v4_regular_poison'
    assert not current['status_enum_complete']
    assert 'status_enum_name_candidate' not in current

    reviewed = {
        '01000000': ('par', 'screen_reviewed_native_v4_paralysis'),
        '02000000': ('frz', 'screen_reviewed_native_v4_freeze'),
        '03000000': ('brn', 'screen_reviewed_native_v4_burn'),
        '05000000': ('tox', 'screen_reviewed_native_v4_toxic'),
        '06000000': ('slp', 'screen_reviewed_native_v4_sleep'),
    }
    for prefix, (status, basis) in reviewed.items():
        owner['fields']['P.<StatusCondition>k__BackingField']['prefixHex'] = prefix
        mapped = next(row for row in graph_observations(value)['native_pokemon']
                      if row['object'] == owner_id)['current']
        assert mapped['status'] == status
        assert mapped['status_mapping_basis'] == basis
        assert not mapped['status_enum_complete']

    owner['fields']['P.<StatusCondition>k__BackingField']['prefixHex'] = '7f000000'
    unknown = next(row for row in graph_observations(value)['native_pokemon']
                   if row['object'] == owner_id)['current']
    assert unknown['status_code_candidate'] == 127
    assert unknown['status'] is None
    assert unknown['status_mapping_basis'] is None


def opposite_orientation_fixture():
    value = selection_fixture(switch_active=False)
    pokemon = next(node for node in value['nodes'] if node['object'] == 'poke0')
    slots = []
    specifications = [
        (6, [48]),           # opponent-all establishes the 0x30 group
        (8, [4]),            # oneself establishes the complementary 0x06 group
        (1, [32, 16, 2]),    # both opponents plus the ally
        (0, []),
    ]
    for index, (target, positions) in enumerate(specifications):
        slot = f'orientation-slot-{index}'
        slots.append({'object': slot})
        value['nodes'].extend([
            {'object': slot, 'type': '.MoveSlotData', 'fields': {
                'S.<NowPP>k__BackingField': {'value': 8},
                'S.<MaxPP>k__BackingField': {'value': 8},
                'S.<IsLock>k__BackingField': {'value': False},
                'S.<MdId>k__BackingField': {'value': 100 + index},
                'S.<SlotIndex>k__BackingField': {'value': index},
                'S.<SelectPositionList>k__BackingField': {
                    'reference': {'object': f'orientation-list-{index}'}},
                'S.<Target>k__BackingField': {
                    'opaque': True, 'prefixHex': f'{target:02x}000000'},
                'S._moveType': {'value': 0}}},
            {'object': f'orientation-list-{index}',
             'type': 'System.Collections.Generic.List`1', 'fields': {
                 'L._size': {'value': len(positions)},
                 'L._items': {'reference': {'object': f'orientation-array-{index}'}}}},
            {'object': f'orientation-array-{index}',
             'type': 'PKB.Battle.SelectPosition[]',
             'valueElements': [{'opaque': True, 'prefixHex': f'{position:02x}000000'}
                               for position in positions]},
        ])
    pokemon['fields']['D._arrayMoveSlot'] = {'reference': {'object': 'orientation-slots'}}
    value['nodes'].append({'object': 'orientation-slots', 'type': '.MoveSlotData[]',
                           'fields': {}, 'elements': slots})
    return value


def target_selection_fixture(*, target_code=1, positions=(32, 16, 2)):
    value = opposite_orientation_fixture()
    selected_slot = next(node for node in value['nodes']
                         if node['object'] == 'orientation-slot-2')
    selected_slot['fields']['S.<Target>k__BackingField']['prefixHex'] = (
        f'{target_code:02x}000000')
    position_list = next(node for node in value['nodes']
                         if node['object'] == 'orientation-list-2')
    position_list['fields']['L._size']['value'] = len(positions)
    position_array = next(node for node in value['nodes']
                          if node['object'] == 'orientation-array-2')
    position_array['valueElements'] = [
        {'opaque': True, 'prefixHex': f'{position:02x}000000'}
        for position in positions]
    value['nodes'].extend([
        {'object': 'target-canvas',
         'type': 'PKB.Battle.UserInterface.BattleTargetUiCanvas', 'fields': {
             'C.<IsActiveController>k__BackingField': {'value': True},
             'C._battleTargetUiButtons': {'reference': {'object': 'target-buttons'}},
             'C._pokemonData': {'reference': {'object': 'poke0'}},
             'C._myselfIndex': {'value': 3},
             'C._currentMove': {'reference': {'object': 'orientation-slot-2'}}}},
        {'object': 'target-buttons', 'type': 'PKB.Battle.UserInterface.BattleTargetUiButton[]',
         'elements': [{'object': f'target-{index}'} for index in range(4)]},
    ])
    target_pokemon = ('opponent-0', 'opponent-1', 'poke1', 'poke0')
    target_names = ('Indeedee', 'Kingambit', 'Pokemon 1', 'Pokemon 0')
    target_indices = (0, 1, 2, -1)
    for index, (pokemon, name, target_index) in enumerate(
            zip(target_pokemon, target_names, target_indices)):
        value['nodes'].extend([
            {'object': f'target-{index}',
             'type': 'PKB.Battle.UserInterface.BattleTargetUiButton', 'fields': {
                 'T.<TargetIndex>k__BackingField': {'value': target_index},
                 'T.<BattlePokemon>k__BackingField': {'reference': {'object': pokemon}},
                 'T._pokeName': {'reference': {'object': f'target-name-{index}'}}}},
            {'object': f'target-name-{index}', 'type': 'PKB.MessageStudio.MSText',
             'text': {'text': name}},
        ])
    return value


def test_select_position_sides_follow_snapshot_orientation_not_fixed_masks():
    value = opposite_orientation_fixture()

    result = graph_observations(value)
    moves = next(row for row in result['native_pokemon']
                 if row['object'] == 'poke0')['moves']
    assert moves[0]['selection_side_masks_candidate'] == {'opponent': 48, 'player': 0}
    assert moves[1]['selection_side_masks_candidate'] == {'opponent': 0, 'player': 4}
    assert moves[2]['selection_side_masks_candidate'] == {'opponent': 48, 'player': 2}
    assert 'snapshot_consensus' in moves[2]['selection_side_mask_basis']

    # A contradictory self-only move cannot establish which absolute position
    # group belongs to the local player.
    self_array = next(node for node in value['nodes']
                      if node['object'] == 'orientation-array-1')
    self_array['valueElements'][0]['prefixHex'] = '10000000'
    conflicting = graph_observations(value)
    conflicting_moves = next(row for row in conflicting['native_pokemon']
                             if row['object'] == 'poke0')['moves']
    assert all(move['selection_side_masks_candidate'] is None
               for move in conflicting_moves)


def test_selected_other_single_selectability_uses_position_and_occupancy_not_target_index():
    value = target_selection_fixture()

    result = graph_observations(value)
    options = result['target_selection']['individual_target_selectability_candidate']
    assert [row['side_candidate'] for row in options] == [
        'opponent', 'opponent', 'player', 'player']
    assert [row['position_bit_candidate'] for row in options] == [16, 32, 2, 4]
    assert [row['selectable_candidate'] for row in options] == [True, True, True, False]
    assert all(row['game_legal'] is None and not row['state_authority'] for row in options)
    assert result['target_selection']['individual_target_legality'] is None

    # An empty opponent panel can retain TargetIndex=0. Occupancy closes that
    # option without treating the stale index as a legality signal.
    first = next(node for node in value['nodes'] if node['object'] == 'target-0')
    first['fields']['T.<BattlePokemon>k__BackingField']['reference'] = None
    first_name = next(node for node in value['nodes'] if node['object'] == 'target-name-0')
    first_name['text']['text'] = ''
    empty = graph_observations(value)
    empty_options = empty['target_selection']['individual_target_selectability_candidate']
    assert empty['targets'][0]['index'] == 0
    assert empty_options[0]['occupied_candidate'] is False
    assert empty_options[0]['position_allowed_candidate'] is True
    assert empty_options[0]['selectable_candidate'] is False
    assert empty['targets'][0]['target_validity_candidate'] is None


def test_selected_friend_single_selectability_uses_same_position_contract():
    value = target_selection_fixture(target_code=3, positions=(2,))
    result = graph_observations(value)
    selection = result['target_selection']
    assert selection['move']['target_scope_candidate'] == 'selected_friend_single'
    options = selection['individual_target_selectability_candidate']
    assert [row['selectable_candidate'] for row in options] == [False, False, True, False]
    assert options[2]['name'] == 'Pokemon 1' and options[2]['side_candidate'] == 'player'
    assert all(row['game_legal'] is None for row in options)
    assert selection['individual_target_legality'] is None


def test_inactive_target_canvas_cannot_assign_cached_battle_slot():
    value = owned_fixture()
    canvas = next(n for n in value['nodes'] if n.get('type', '').endswith('.BattleTargetUiCanvas'))
    self_index_fields = [name for name in canvas['fields'] if name.endswith('._myselfIndex')]
    canvas['fields'][self_index_fields[0] if self_index_fields else 'C._myselfIndex'] = {'value': 2}
    result = graph_observations(value)
    assert all(move['owner']['battle_slot'] is None for move in result['moves'])


def test_active_target_slot_join_fails_closed_on_duplicate_player_reference():
    value = owned_fixture()
    canvas = next(n for n in value['nodes'] if n.get('type', '').endswith('.BattleTargetUiCanvas'))
    by_object = {node['object']: node for node in value['nodes']}
    buttons_ref = next(entry['reference']['object'] for name, entry in canvas['fields'].items()
                       if name.endswith('._battleTargetUiButtons'))
    button_objects = [entry['object'] for entry in by_object[buttons_ref]['elements']]
    player_buttons = [by_object[button_objects[index]] for index in (2, 3)]
    first_pokemon = next(entry['reference']['object'] for name, entry in player_buttons[0]['fields'].items()
                         if name.endswith('.<BattlePokemon>k__BackingField'))
    for name in list(player_buttons[1]['fields']):
        if name.endswith('.<BattlePokemon>k__BackingField'):
            player_buttons[1]['fields'][name] = {'reference': {'object': first_pokemon}}
    for name, entry in canvas['fields'].items():
        if name.endswith('.<IsActiveController>k__BackingField'):
            entry['value'] = True
    result = graph_observations(value)
    assert result['target_selection'] is None or result['target_selection']['active_player_slots'] is None


def test_native_ui_root_change_is_a_scene_barrier_for_prior_hud_and_info():
    adapter = DirectObservationAdapter()
    first = graph()
    first['root'] = {'object': '0x100'}
    second = graph()
    second['root'] = {'object': '0x200'}
    adapter.consume(event(1, 100, payload=first))
    adapter.info, adapter.info_time = [{'name': 'stale'}], 100
    adapter.popups, adapter.popup_time = [{'description': 'stale'}], 100
    adapter.hud.rows, adapter.hud.snapshot_time = [{'name': 'stale'}], 100
    adapter.consume(event(2, 200, payload=second))
    result = adapter.snapshot(200)
    assert result['scene_generation'] == 1
    assert result['ui']['snapshot_root'] == '0x200'
    assert result['info'] is None and result['popup_lifecycle'] is None
    assert result['hud']['items'] == [] and result['hud']['status'] == 'scene_transition'


def test_metadata_status_enum_defaults_are_not_used_as_status_names():
    import json
    from pathlib import Path
    fixture = json.loads((Path(__file__).parent /
                          'fixtures/direct_reader/pokemon_status_condition_metadata_v1.json'
                          ).read_text(encoding='utf-8'))
    assert fixture['default_value_bytes']['Freeze'] == 4
    assert fixture['default_value_bytes']['Poison'] == 8
    assert fixture['reviewed_pokemondata_statuscondition'] == {
        '0': 'none', '1': 'par', '2': 'frz', '3': 'brn',
        '4': 'psn', '5': 'tox', '6': 'slp',
    }
    assert fixture['promotion'] is False


def test_champions_mdid_review_table_is_accumulate_only():
    import json
    from pathlib import Path
    table = json.loads((Path(__file__).parent /
                        'fixtures/direct_reader/champions_mdid_review_v1.json'
                        ).read_text(encoding='utf-8'))
    assert table['promotion'] is False
    ability_ids = [row['md_id'] for row in table['abilities']]
    item_ids = [row['md_id'] for row in table['items']]
    assert ability_ids == sorted(ability_ids)
    assert item_ids == sorted(item_ids)
    assert len(ability_ids) == len(set(ability_ids))
    assert len(item_ids) == len(set(item_ids))
    assert all(row.get('name') for row in table['abilities'])
    empty = next(row for row in table['items'] if row['md_id'] == 0)
    assert empty['empty'] is True and empty['name'] is None

    from src.cv_bridge.direct_mdid import (
        ability_name_candidate,
        item_empty_reviewed,
        item_name_candidate,
        reviewed_mdid_table,
    )
    reviewed_mdid_table.cache_clear()
    assert ability_name_candidate(229) == 'Grassy Surge'
    assert ability_name_candidate(22) == 'Intimidate'
    assert ability_name_candidate(99) == 'No Guard'
    assert item_name_candidate(239) == 'Miracle Seed'
    assert item_name_candidate(158) == 'Sitrus Berry'
    assert item_name_candidate(0) is None
    assert item_empty_reviewed(0) is True
    assert ability_name_candidate(117) is None


def test_player_hud_pokemon_is_not_promoted_to_a_battle_slot():
    value = owned_fixture()
    manager = next(n for n in value['nodes']
                   if n.get('type', '').endswith('.HeadUpDisplayManager'))
    plates = [n for n in value['nodes']
              if n.get('type', '').endswith('.PlayerPokePlate')]
    poke_ids = []
    for plate in plates:
        for name, entry in plate.get('fields', {}).items():
            if name.endswith('.<BattlePokemon>k__BackingField'):
                poke_ids.append(entry['reference']['object'])
                break
    assert len(poke_ids) >= 2
    manager['fields']['HUD._playerheadUpDisplayItems'] = {
        'reference': {'object': 'hud-list'}}
    value['nodes'].extend([
        {'object': 'hud-list', 'type': 'System.Collections.Generic.List`1',
         'fields': {'L._size': {'value': 2},
                    'L._items': {'reference': {'object': 'hud-array'}}}},
        {'object': 'hud-array', 'type': 'PKB.Battle.UserInterface.HeadUpDisplayItem[]',
         'elements': [{'object': 'hud0'}, {'object': 'hud1'}]},
        {'object': 'hud0', 'type': 'PKB.Battle.UserInterface.HeadUpDisplayItem',
         'fields': {
             'I.<IsDisplay>k__BackingField': {'value': True},
             'B._isPlaying': {'value': False},
             'B._pokemon': {'reference': {'object': poke_ids[0]}}}},
        {'object': 'hud1', 'type': 'PKB.Battle.UserInterface.HeadUpDisplayItem',
         'fields': {
             'I.<IsDisplay>k__BackingField': {'value': True},
             'B._isPlaying': {'value': False},
             'B._pokemon': {'reference': {'object': poke_ids[1]}}}},
    ])
    result = graph_observations(value)
    rows = result['hud_player_pokemon_candidates']
    assert len(rows) == 2
    assert {row['pokemon_object'] for row in rows} == set(poke_ids[:2])
    assert all(row['battle_slot'] is None and not row['state_authority'] for row in rows)
    assert all(row['identity']['side'] == 'player' for row in rows)
    assert result['command_ready'] is False


def test_enemy_hud_collection_blocks_player_hud_pokemon_join():
    value = owned_fixture()
    manager = next(n for n in value['nodes']
                   if n.get('type', '').endswith('.HeadUpDisplayManager'))
    plate = next(n for n in value['nodes']
                 if n.get('type', '').endswith('.PlayerPokePlate'))
    poke_id = next(entry['reference']['object'] for name, entry in plate['fields'].items()
                   if name.endswith('.<BattlePokemon>k__BackingField'))
    manager['fields'].update({
        'HUD._playerheadUpDisplayItems': {'reference': {'object': 'hud-list'}},
        'HUD._enemyheadUpDisplayItems': {'reference': {'object': 'enemy-hud-list'}},
    })
    value['nodes'].extend([
        {'object': 'hud-list', 'type': 'System.Collections.Generic.List`1',
         'fields': {'L._size': {'value': 1},
                    'L._items': {'reference': {'object': 'hud-array'}}}},
        {'object': 'hud-array', 'type': 'PKB.Battle.UserInterface.HeadUpDisplayItem[]',
         'elements': [{'object': 'hud0'}]},
        {'object': 'hud0', 'type': 'PKB.Battle.UserInterface.HeadUpDisplayItem',
         'fields': {
             'I.<IsDisplay>k__BackingField': {'value': True},
             'B._isPlaying': {'value': False},
             'B._pokemon': {'reference': {'object': poke_id}}}},
        {'object': 'enemy-hud-list', 'type': 'System.Collections.Generic.List`1',
         'fields': {'L._size': {'value': 1},
                    'L._items': {'reference': {'object': 'enemy-hud-array'}}}},
        {'object': 'enemy-hud-array',
         'type': 'PKB.Battle.UserInterface.HeadUpDisplayItem[]',
         'elements': [{'object': 'enemy-hud0'}]},
        {'object': 'enemy-hud0', 'type': 'PKB.Battle.UserInterface.HeadUpDisplayItem',
         'fields': {
             'I.<IsDisplay>k__BackingField': {'value': True},
             'B._isPlaying': {'value': False},
             'B._pokemon': {'reference': {'object': '0xbad'}}}},
    ])
    result = graph_observations(value)
    assert result['hud_player_pokemon_candidates'] is None
    assert all(row['object'] != '0xbad' for row in result['native_pokemon'])


def test_field_effect_banner_and_info_items_do_not_fill_reviewed_titles():
    value = owned_fixture()
    announce = next(n for n in value['nodes']
                    if n.get('type', '').endswith('.SubAnnounceManager'))
    announce['fields']['A._infomationSub'] = {'reference': {'object': 'info-sub'}}
    value['nodes'].extend([
        {'object': 'info-sub', 'type': 'PKB.Battle.UserInterface.InfomationSub',
         'fields': {
             'S._titleText': {'reference': {'object': 'tr-title'}},
             'S._turnText': {'reference': {'object': 'tr-turn'}},
             'S._isWorldEffect': {'value': True},
             'S._isPlayerEffect': {'value': False},
             'S._isEnemyEffect': {'value': False},
             'S._displayParam': {'value': 4},
             'S._isOpen': {'value': True}}},
        {'object': 'tr-title', 'type': 'PKB.MessageStudio.MSText',
         'text': {'text': 'Trick Room'}},
        {'object': 'tr-turn', 'type': 'PKB.MessageStudio.MSText',
         'text': {'text': '4'}},
        {'object': 'effect-item', 'type': 'PKB.Battle.UserInterface.BattleInfomationItem',
         'fields': {
             'I._titleText': {'reference': {'object': 'item-title'}},
             'I._turnText': {'reference': {'object': 'item-turn'}},
             'I.<Index>k__BackingField': {'value': 0},
             'I.<Param>k__BackingField': {'value': 5},
             'I.<EffectData>k__BackingField': {'reference': {'object': 'effect-data'}},
             'I._pokemonData': {'reference': {'object': '0xfoe'}}}},
        {'object': 'item-title', 'type': 'PKB.MessageStudio.MSText',
         'text': {'text': 'Trick Room'}},
        {'object': 'item-turn', 'type': 'PKB.MessageStudio.MSText',
         'text': {'text': '5'}},
        {'object': 'effect-data', 'type': '.EffectData', 'fields': {
            'E.MdId': {'value': 1},
            'E.LifeSpanTurn': {'value': 5},
            'E.ElapsedTurn': {'value': 1},
            'E.StepOrCount': {'value': 4}}},
    ])
    result = graph_observations(value)
    banner = result['field_effect_banner_candidate']
    assert banner['title'] == 'Trick Room' and banner['turn_text'] == '4'
    assert banner['side_scope_candidate'] == 'world'
    assert banner['duration_semantics'] is None and not banner['state_authority']
    items = result['battle_info_effect_item_candidates']
    assert len(items) == 1
    assert items[0]['title'] == 'Trick Room'
    assert items[0]['life_span_turn_candidate'] == 5
    assert items[0]['elapsed_turn_candidate'] == 1
    assert items[0]['pokemon_object'] == '0xfoe'
    assert items[0]['duration_semantics'] is None
    info = result['battle_info_state']
    assert info is None or info['selected_effect_title'] is None
    assert info is None or info['selected_effect_turns'] is None
    assert all(row['object'] != '0xfoe' for row in result['native_pokemon'])
    assert all(popup.get('holder_pokemon_object') is None for popup in result['popups'])


def test_world_graph_records_native_clock_and_keeps_opponent_team_opaque():
    world_graph = {
        'capturePolicy': 'focused_world_native_v1',
        'truncated': False,
        'root': {'object': '0xuser'},
        'nodes': [
            {'object': '0xuser', 'type': 'PKB.Battle.BattleUserData', 'fields': {
                'U.<World>k__BackingField': {'reference': {'object': '0xworld'}},
                'U.<LocalPlayerTeamIndex>k__BackingField': {'value': 0},
                'U.<BattleType>k__BackingField': {'value': 2},
                'U.<BattleRule>k__BackingField': {'value': 7},
                'U._listTeamData': {'reference': {'object': '0xteams'}},
                'U.IsReplayMode': {'value': False},
            }},
            {'object': '0xworld', 'type': '.WorldData', 'fields': {
                'W.<CurrentWeatherId>k__BackingField': {'value': 3},
                'W.<CurrentWeatherIifeSpanTurn>k__BackingField': {'value': 5},
                'W.<CurrentWeatherElapsedTurn>k__BackingField': {'value': 1},
                'W.<GameElapsedTurns>k__BackingField': {'value': 4},
                'W.<BattleRule>k__BackingField': {'value': 7},
                'W.<FieldEffectManagement>k__BackingField': {'reference': {'object': '0xwfx'}},
                'W._arraySide': {'reference': {'object': '0xsides'}},
            }},
            {'object': '0xwfx', 'type': '.EffectManagement', 'fields': {
                'E.EffectList': {'reference': {'object': '0xwlist'}},
            }},
            {'object': '0xwlist', 'type': 'System.Collections.Generic.List`1', 'fields': {
                'L._size': {'value': 1},
                'L._items': {'reference': {'object': '0xwitems'}},
            }},
            {'object': '0xwitems', 'type': '.EffectData[]', 'elements': [{'object': '0xweffect'}]},
            {'object': '0xweffect', 'type': '.EffectData', 'fields': {
                'E.MdId': {'value': 9},
                'E.LifeSpanTurn': {'value': 5},
                'E.ElapsedTurn': {'value': 2},
                'E.StepOrCount': {'value': 3},
                'E.SourcePokemonData': {'reference': {'object': '0xfoepoke'}},
            }},
            {'object': '0xsides', 'type': '.SideData[]', 'elements': [{'object': '0xside0'}]},
            {'object': '0xside0', 'type': '.SideData', 'fields': {
                'S.<SideIndex>k__BackingField': {'value': 0},
                'S.<FieldEffectManagement>k__BackingField': {'reference': {'object': '0xsfx'}},
                'S._arrayPosition': {'reference': {'object': '0xpos'}},
            }},
            {'object': '0xsfx', 'type': '.EffectManagement', 'fields': {
                'E.EffectList': {'reference': {'object': '0xslist'}},
            }},
            {'object': '0xslist', 'type': 'System.Collections.Generic.List`1', 'fields': {
                'L._size': {'value': 0},
                'L._items': {'reference': {'object': '0xsitems'}},
            }},
            {'object': '0xsitems', 'type': '.EffectData[]', 'elements': []},
            {'object': '0xpos', 'type': '.PokemonData[]', 'elements': []},
            {'object': '0xteams', 'type': 'System.Collections.Generic.List`1', 'fields': {
                'L._size': {'value': 2},
                'L._items': {'reference': {'object': '0xteamitems'}},
            }},
            {'object': '0xteamitems', 'type': '.TeamData[]', 'elements': [
                {'object': '0xteam0'}, {'object': '0xteam1'},
            ]},
            {'object': '0xteam0', 'type': '.TeamData', 'fields': {
                'T.<IsLocalPlayer>k__BackingField': {'value': True},
                'T.<TeamIndex>k__BackingField': {'value': 0},
                'T._arrayPoke': {'reference': {'object': '0xlocalarr'}},
                'T._arrayEntryPoke': {'reference': {'object': '0xlocalentry'}},
            }},
            {'object': '0xteam1', 'type': '.TeamData', 'fields': {
                'T.<IsLocalPlayer>k__BackingField': {'value': False},
                'T.<TeamIndex>k__BackingField': {'value': 1},
                'T._arrayPoke': {'reference': {'object': '0xfoearr'}},
                'T._arrayEntryPoke': {'reference': {'object': '0xfoeentry'}},
            }},
            {'object': '0xlocalarr', 'type': '.PokemonData[]', 'elements': [{'object': '0xlocalpoke'}]},
            {'object': '0xlocalentry', 'type': '.PokemonData[]', 'elements': []},
            {'object': '0xfoearr', 'type': '.PokemonData[]', 'elements': [{'object': '0xfoepoke'}]},
            {'object': '0xfoeentry', 'type': '.PokemonData[]', 'elements': []},
            {'object': '0xlocalpoke', 'type': '.PokemonData', 'fields': {
                'P.<UniqueID>k__BackingField': {'value': 1},
            }},
            {'object': '0xfoepoke', 'type': '.PokemonData', 'opaque': True,
             'withheld': 'not_proven_player_owned', 'fields': {}},
        ],
    }
    result = world_graph_observations(world_graph)
    assert result['game_elapsed_turns_candidate'] == 4
    assert result['battle_type_code_candidate'] == 2
    assert result['user_battle_rule_code_candidate'] == 7
    assert result['world_battle_rule_code_candidate'] == 7
    assert result['weather_id_candidate'] == 3
    assert result['weather_lifespan_turn_candidate'] == 5
    assert result['world_effects'][0]['effect_md_id_candidate'] == 9
    assert result['world_effects'][0]['remaining_turns_candidate'] == 3
    assert result['weather_remaining_turns_candidate'] == 4
    assert result['world_effects'][0]['source_pokemon_object'] == '0xfoepoke'
    assert result['world_effects'][0]['source_pokemon_expanded'] is False
    assert result['sides'][0]['side_index_candidate'] == 0
    assert result['sides'][0]['positions'] == []
    assert result['teams'][0]['local_player_candidate'] is True
    assert result['teams'][0]['pokemon'][0]['expanded'] is True
    assert result['teams'][0]['pokemon'][0]['volatile_effects'] == []
    assert result['teams'][0]['pokemon'][0]['substitute_candidate'] is None
    assert result['teams'][1]['ownership_basis'] == 'opponent_team_opaque'
    assert result['teams'][1]['pokemon'][0]['expanded'] is False
    assert 'volatile_effects' not in result['teams'][1]['pokemon'][0]
    assert result['teams'][1]['pokemon'][0]['withheld'] == 'not_proven_player_owned'
    assert result['state_authority'] is False

    adapter = DirectObservationAdapter()
    adapter.consume(event(1, 100, payload={'nodes': graph()['nodes'], 'truncated': False}))
    adapter.consume({
        'sequence': 2,
        'host_monotonic_ns': 200,
        'kind': 'battle_world_graph_candidate',
        'payload': world_graph,
    })
    snap = adapter.snapshot(200)
    assert snap['world']['game_elapsed_turns_candidate'] == 4
    assert snap['ui']['game_elapsed_turns_candidate'] == 4
    assert snap['ui']['native_world_candidate']['weather_id_candidate'] == 3
    assert snap['ui']['native_world_source_time_ns'] == 200
    legality = snap['ui']['legality_snapshot']
    assert legality['command_ready'] is False
    assert 'unknown_weather_id' in legality['blockers']
    assert 'unknown_world_field_effects' in legality['blockers']
    assert legality['unknown_native']['weather_ids'] == [3]
    assert legality['unknown_native']['world_effect_md_ids'] == [9]


def test_world_graph_emits_local_position_occupants_and_withholds_opponent():
    world_graph = {
        'capturePolicy': 'focused_world_native_v1',
        'truncated': False,
        'root': {'object': '0xuser'},
        'nodes': [
            {'object': '0xuser', 'type': 'PKB.Battle.BattleUserData', 'fields': {
                'U.<World>k__BackingField': {'reference': {'object': '0xworld'}},
                'U.<LocalPlayerTeamIndex>k__BackingField': {'value': 1},
                'U._listTeamData': {'reference': {'object': '0xteams'}},
            }},
            {'object': '0xworld', 'type': '.WorldData', 'fields': {
                'W.<GameElapsedTurns>k__BackingField': {'value': 1},
                'W.<CurrentWeatherId>k__BackingField': {'value': 0},
                'W._arraySide': {'reference': {'object': '0xsides'}},
            }},
            {'object': '0xsides', 'type': '.SideData[]', 'elements': [
                {'object': '0xside0'}, {'object': '0xside1'},
            ]},
            {'object': '0xside0', 'type': '.SideData', 'fields': {
                'S.<SideIndex>k__BackingField': {'value': 0},
                'S._arrayPosition': {'reference': {'object': '0xfoepos'}},
            }},
            {'object': '0xside1', 'type': '.SideData', 'fields': {
                'S.<SideIndex>k__BackingField': {'value': 1},
                'S._arrayPosition': {'reference': {'object': '0xlocalpos'}},
            }},
            {'object': '0xfoepos', 'type': '.PositionData[]', 'elements': [
                {'object': '0xfoepos0'}, {'object': '0xfoepos1'}, {'object': '0xfoepos2'},
            ]},
            {'object': '0xlocalpos', 'type': '.PositionData[]', 'elements': [
                {'object': '0xlocalpos0'}, {'object': '0xlocalpos1'}, {'object': '0xlocalpos2'},
            ]},
            {'object': '0xfoepos0', 'type': '.PositionData', 'fields': {
                'P.<PosInf>k__BackingField': {'opaque': True, 'prefixHex': '00000000'},
            }},
            {'object': '0xfoepos1', 'type': '.PositionData', 'fields': {
                'P.<PosInf>k__BackingField': {'opaque': True, 'prefixHex': '00000000'},
                'P.<RegistedPokemon>k__BackingField': {'reference': {
                    'object': '0xfoepoke', 'opaque': True,
                    'withheld': 'not_proven_player_owned',
                }},
                'P.<LastRegistedPokemon>k__BackingField': {'reference': {
                    'object': '0xfoepoke', 'opaque': True,
                    'withheld': 'not_proven_player_owned',
                }},
            }},
            {'object': '0xfoepos2', 'type': '.PositionData', 'fields': {
                'P.<PosInf>k__BackingField': {'opaque': True, 'prefixHex': '00000000'},
                'P.<RegistedPokemon>k__BackingField': {'reference': {
                    'object': '0xfoepoke2', 'opaque': True,
                    'withheld': 'not_proven_player_owned',
                }},
            }},
            {'object': '0xlocalpos0', 'type': '.PositionData', 'fields': {
                'P.<PosInf>k__BackingField': {'opaque': True, 'prefixHex': '01000000'},
            }},
            {'object': '0xlocalpos1', 'type': '.PositionData', 'fields': {
                'P.<PosInf>k__BackingField': {'opaque': True, 'prefixHex': '01000000'},
                'P.<RegistedPokemon>k__BackingField': {'reference': {'object': '0xrilla'}},
                'P.<LastRegistedPokemon>k__BackingField': {'reference': {'object': '0xrilla'}},
            }},
            {'object': '0xlocalpos2', 'type': '.PositionData', 'fields': {
                'P.<PosInf>k__BackingField': {'opaque': True, 'prefixHex': '01000000'},
                'P.<RegistedPokemon>k__BackingField': {'reference': {'object': '0xgoliso'}},
                'P.<LastRegistedPokemon>k__BackingField': {'reference': {'object': '0xoutgoing'}},
            }},
            {'object': '0xteams', 'type': 'System.Collections.Generic.List`1', 'fields': {
                'L._size': {'value': 2},
                'L._items': {'reference': {'object': '0xteamitems'}},
            }},
            {'object': '0xteamitems', 'type': '.TeamData[]', 'elements': [
                {'object': '0xteam0'}, {'object': '0xteam1'},
            ]},
            {'object': '0xteam0', 'type': '.TeamData', 'fields': {
                'T.<IsLocalPlayer>k__BackingField': {'value': False},
                'T.<TeamIndex>k__BackingField': {'value': 0},
                'T._arrayPoke': {'reference': {'object': '0xfoearr'}},
                'T._arrayEntryPoke': {'reference': {'object': '0xfoeentry'}},
            }},
            {'object': '0xteam1', 'type': '.TeamData', 'fields': {
                'T.<IsLocalPlayer>k__BackingField': {'value': True},
                'T.<TeamIndex>k__BackingField': {'value': 1},
                'T._arrayPoke': {'reference': {'object': '0xlocalarr'}},
                'T._arrayEntryPoke': {'reference': {'object': '0xlocalentry'}},
            }},
            {'object': '0xlocalarr', 'type': '.PokemonData[]', 'elements': [
                {'object': '0xgoliso'}, {'object': '0xrilla'}, {'object': '0xoutgoing'},
            ]},
            {'object': '0xlocalentry', 'type': '.PokemonData[]', 'elements': []},
            {'object': '0xfoearr', 'type': '.PokemonData[]', 'elements': [
                {'object': '0xfoepoke', 'opaque': True, 'withheld': 'not_proven_player_owned'},
            ]},
            {'object': '0xfoeentry', 'type': '.PokemonData[]', 'elements': []},
            {'object': '0xgoliso', 'type': '.PokemonData', 'fields': {
                'P.<GroupIndex>k__BackingField': {'value': 0},
                'P.<IsFainting>k__BackingField': {'value': False},
            }},
            {'object': '0xrilla', 'type': '.PokemonData', 'fields': {
                'P.<GroupIndex>k__BackingField': {'value': 1},
                'P.<IsFainting>k__BackingField': {'value': False},
            }},
            {'object': '0xoutgoing', 'type': '.PokemonData', 'fields': {
                'P.<GroupIndex>k__BackingField': {'value': 2},
                'P.<IsFainting>k__BackingField': {'value': False},
            }},
        ],
    }
    result = world_graph_observations(world_graph)
    local = result['sides'][1]['positions']
    foe = result['sides'][0]['positions']
    assert [row['array_index'] for row in local] == [0, 1, 2]
    assert local[0]['validation'] == 'empty'
    assert local[1]['registered_pokemon_object'] == '0xrilla'
    assert local[1]['validation'] == 'current'
    assert local[2]['registered_pokemon_object'] == '0xgoliso'
    assert local[2]['last_registered_pokemon_object'] == '0xoutgoing'
    assert local[1]['posinf_prefix_hex'] == '01000000'
    assert foe[1]['validation'] == 'withheld'
    assert foe[1]['registered_pokemon_object'] is None
    assert foe[1]['last_registered_pokemon_object'] is None
    assert result['state_authority'] is False


def test_world_graph_skips_opaque_effect_data():
    world_graph = {
        'capturePolicy': 'focused_world_native_v1',
        'truncated': False,
        'root': {'object': '0xuser'},
        'nodes': [
            {'object': '0xuser', 'type': 'PKB.Battle.BattleUserData', 'fields': {
                'U.<World>k__BackingField': {'reference': {'object': '0xworld'}},
                'U.<LocalPlayerTeamIndex>k__BackingField': {'value': 1},
                'U._listTeamData': {'reference': {'object': '0xteams'}},
            }},
            {'object': '0xworld', 'type': '.WorldData', 'fields': {
                'W.<GameElapsedTurns>k__BackingField': {'value': 2},
                'W.<CurrentWeatherId>k__BackingField': {'value': 0},
                'W.<FieldEffectManagement>k__BackingField': {'reference': {'object': '0xwfx'}},
                'W._arraySide': {'reference': {'object': '0xsides'}},
            }},
            {'object': '0xwfx', 'type': '.EffectManagement', 'fields': {
                'E.EffectList': {'reference': {'object': '0xwlist'}},
            }},
            {'object': '0xwlist', 'type': 'System.Collections.Generic.List`1', 'fields': {
                'L._size': {'value': 1},
                'L._items': {'reference': {'object': '0xwitems'}},
            }},
            {'object': '0xwitems', 'type': '.EffectData[]', 'elements': [{'object': '0xweffect'}]},
            {'object': '0xweffect', 'type': '.EffectData', 'opaque': True, 'fields': {}},
            {'object': '0xsides', 'type': '.SideData[]', 'elements': []},
            {'object': '0xteams', 'type': 'System.Collections.Generic.List`1', 'fields': {
                'L._size': {'value': 0},
                'L._items': {'reference': {'object': '0xteamitems'}},
            }},
            {'object': '0xteamitems', 'type': '.TeamData[]', 'elements': []},
        ],
    }
    result = world_graph_observations(world_graph)
    assert result['world_effects'] == []
    assert result['game_elapsed_turns_candidate'] == 2


def test_world_graph_keeps_opponent_array_refs_opaque_without_nodes():
    world_graph = {
        'capturePolicy': 'focused_world_native_v1',
        'truncated': False,
        'root': {'object': '0xuser'},
        'nodes': [
            {'object': '0xuser', 'type': 'PKB.Battle.BattleUserData', 'fields': {
                'U.<World>k__BackingField': {'reference': {'object': '0xworld'}},
                'U.<LocalPlayerTeamIndex>k__BackingField': {'value': 1},
                'U._listTeamData': {'reference': {'object': '0xteams'}},
            }},
            {'object': '0xworld', 'type': '.WorldData', 'fields': {
                'W.<GameElapsedTurns>k__BackingField': {'value': 2},
                'W.<CurrentWeatherId>k__BackingField': {'value': 0},
                'W._arraySide': {'reference': {'object': '0xsides'}},
            }},
            {'object': '0xsides', 'type': '.SideData[]', 'elements': []},
            {'object': '0xteams', 'type': 'System.Collections.Generic.List`1', 'fields': {
                'L._size': {'value': 2},
                'L._items': {'reference': {'object': '0xteamitems'}},
            }},
            {'object': '0xteamitems', 'type': '.TeamData[]', 'elements': [
                {'object': '0xteam0'}, {'object': '0xteam1'},
            ]},
            {'object': '0xteam0', 'type': '.TeamData', 'fields': {
                'T.<IsLocalPlayer>k__BackingField': {'value': False},
                'T.<TeamIndex>k__BackingField': {'value': 0},
                'T._arrayPoke': {'reference': {'object': '0xfoearr'}},
                'T._arrayEntryPoke': {'reference': {'object': '0xfoeentry'}},
            }},
            {'object': '0xteam1', 'type': '.TeamData', 'fields': {
                'T.<IsLocalPlayer>k__BackingField': {'value': True},
                'T.<TeamIndex>k__BackingField': {'value': 1},
                'T._arrayPoke': {'reference': {'object': '0xlocalarr'}},
                'T._arrayEntryPoke': {'reference': {'object': '0xlocalentry'}},
            }},
            {'object': '0xlocalarr', 'type': '.PokemonData[]', 'elements': [{'object': '0xlocalpoke'}]},
            {'object': '0xlocalentry', 'type': '.PokemonData[]', 'elements': []},
            {'object': '0xfoearr', 'type': '.PokemonData[]', 'elements': [
                {'object': '0xfoepoke', 'opaque': True, 'withheld': 'not_proven_player_owned'},
            ]},
            {'object': '0xfoeentry', 'type': '.PokemonData[]', 'elements': [
                {'object': '0xfoeentrypoke', 'opaque': True, 'withheld': 'not_proven_player_owned'},
            ]},
            {'object': '0xlocalpoke', 'type': '.PokemonData', 'fields': {
                'P.<GroupIndex>k__BackingField': {'value': 0},
                'P.<IsSubstitute>k__BackingField': {'value': False},
                'P.IsEnterField': {'value': True},
                'P.<VolatileEffectManagement>k__BackingField': {'reference': {'object': '0xvfx'}},
            }},
            {'object': '0xvfx', 'type': '.EffectManagement', 'fields': {
                'E.EffectList': {'reference': {'object': '0xvlist'}},
            }},
            {'object': '0xvlist', 'type': 'System.Collections.Generic.List`1', 'fields': {
                'L._size': {'value': 1},
                'L._items': {'reference': {'object': '0xvitems'}},
            }},
            {'object': '0xvitems', 'type': '.EffectData[]', 'elements': [{'object': '0xveffect'}]},
            {'object': '0xveffect', 'type': '.EffectData', 'fields': {
                'E.MdId': {'value': 49},
                'E.ExKindID': {'value': 7},
                'E.LifeSpanTurn': {'value': 0},
                'E.ElapsedTurn': {'value': 0},
            }},
        ],
    }
    result = world_graph_observations(world_graph)
    assert result['teams'][0]['local_player_candidate'] is False
    assert result['teams'][0]['pokemon'][0]['expanded'] is False
    assert result['teams'][0]['pokemon'][0]['withheld'] == 'not_proven_player_owned'
    assert result['teams'][0]['entry_pokemon'][0]['expanded'] is False
    assert result['teams'][1]['pokemon'][0]['expanded'] is True
    assert result['teams'][1]['pokemon'][0]['withheld'] is None
    assert result['teams'][1]['pokemon'][0]['enter_field_candidate'] is True
    assert result['teams'][1]['pokemon'][0]['substitute_candidate'] is False
    assert result['teams'][1]['pokemon'][0]['volatile_effects'][0]['effect_md_id_candidate'] == 49
    assert result['teams'][1]['pokemon'][0]['volatile_effects'][0]['ex_kind_id_candidate'] == 7
    compact = compact_journal_payload('battle_world_graph_candidate', world_graph)
    assert compact['payload_form'] == 'observation'
    assert compact['teams'][1]['pokemon'][0]['volatile_effects'][0]['effect_md_id_candidate'] == 49
    assert compact['teams'][1]['pokemon'][0]['volatile_effects'][0]['ex_kind_id_candidate'] == 7
    assert 'nodes' not in compact
    assert result['teams'][1]['pokemon'][0]['volatile_effects'][0]['remaining_turns_candidate'] is None
    assert 'volatile_effects' not in result['teams'][0]['pokemon'][0]
