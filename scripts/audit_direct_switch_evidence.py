"""Audit saved direct-reader graphs for native-v4 Team Screen/switch evidence.

This is passive and replay-only.  It reports the limited error-code meanings that
were screenshot-reviewed at change timing 2, but never mutates tracker state or
sends input.  Ordinary Team Screens are retained without being mislabeled as
read-only or switch-disabled.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from typing import Any

from src.cv_bridge.direct_observation import REVIEWED_TIMED_SWITCH_ERROR_CODES


def _field(node: dict[str, Any], suffix: str) -> dict[str, Any]:
    matches = [value for name, value in (node.get('fields') or {}).items()
               if name.endswith('.' + suffix)]
    return matches[0] if len(matches) == 1 and isinstance(matches[0], dict) else {}


def _ref(node: dict[str, Any], suffix: str) -> str | None:
    reference = _field(node, suffix).get('reference') or {}
    return reference.get('object') if not reference.get('unavailable') else None


def _value(node: dict[str, Any], suffix: str) -> Any:
    return _field(node, suffix).get('value')


def _i32(node: dict[str, Any], suffix: str) -> int | None:
    text = _field(node, suffix).get('prefixHex')
    if not isinstance(text, str) or not re.fullmatch(r'[0-9a-fA-F]{8}', text):
        return None
    return int.from_bytes(bytes.fromhex(text), 'little', signed=True)


def _label(nodes: dict[str, dict[str, Any]], node: dict[str, Any], suffix: str) -> str | None:
    text_node = nodes.get(_ref(node, suffix), {})
    value = (text_node.get('text') or {}).get('text')
    return value if isinstance(value, str) and value else None


def inspect_switch_graph(graph: dict[str, Any]) -> dict[str, Any] | None:
    nodes = {node.get('object'): node for node in graph.get('nodes') or []
             if isinstance(node, dict) and node.get('object')}
    managers = [node for node in nodes.values()
                if node.get('type') == 'PKB.Battle.UserInterface.ChangePokemonManager'
                and not node.get('unavailable')]
    if len(managers) != 1:
        return None
    manager = managers[0]
    if _field(manager, '<IsActiveController>k__BackingField').get('value') is not True:
        return None

    overview = nodes.get(_ref(manager, '_changeOverView'), {})
    overview_open = _field(overview, '<IsOpen>k__BackingField').get('value')
    change_timing_code = _i32(manager, '_changeTiming')
    player_poke_pos_code = _i32(manager, '<PlayerPokePos>k__BackingField')
    plate_array = nodes.get(_ref(manager, '_playerPokePlates'), {})
    plate_elements = plate_array.get('elements') or []
    plate_count = len(plate_elements) if not plate_array.get('unavailable') else None
    error_array = nodes.get(_ref(manager, '_selectErrorCodes'), {})
    raw_elements = error_array.get('valueElements')
    codes = None
    if isinstance(raw_elements, list):
        encoded = [value.get('prefixHex') if isinstance(value, dict) else None
                   for value in raw_elements]
        if all(isinstance(value, str) and re.fullmatch(r'[0-9a-fA-F]{2}', value)
               for value in encoded):
            codes = [int(value, 16) for value in encoded]

    policy = graph.get('capturePolicy')
    options = []
    group_indices: set[int] = set()
    if type(plate_count) is int:
        for plate_index, element in enumerate(plate_elements):
            plate = nodes.get(element.get('object') if isinstance(element, dict) else None, {})
            pokemon = nodes.get(_ref(plate, '<BattlePokemon>k__BackingField'), {})
            processor = nodes.get(_ref(plate, '<Select>k__BackingField'), {})
            group_index = _value(pokemon, '<GroupIndex>k__BackingField')
            if (plate.get('type') != 'PKB.Battle.UserInterface.PlayerPokePlate' or
                    pokemon.get('type') != '.PokemonData' or
                    processor.get('type') != '.PokePlateSelectProcessor' or
                    _ref(processor, '_button') != plate.get('object') or
                    _ref(processor, '_pokemon') != pokemon.get('object') or
                    type(group_index) is not int or group_index < 0 or
                    group_index >= plate_count or group_index in group_indices):
                options = []
                break
            group_indices.add(group_index)
            hp = _value(pokemon, '<NowHPValue>k__BackingField')
            fainting = _value(pokemon, '<IsFainting>k__BackingField')
            selection_order = _value(pokemon, '<SelectionOrder>k__BackingField')
            if selection_order == -1:
                screen_fact = 'unbrought'
            elif fainting is True or hp == 0:
                screen_fact = 'fainted'
            elif type(selection_order) is int and selection_order >= 0:
                screen_fact = 'brought_alive_active_or_bench'
            else:
                screen_fact = 'unknown'
            error_code = (codes[group_index]
                          if codes is not None and group_index < len(codes) else None)
            reviewed_semantic = (REVIEWED_TIMED_SWITCH_ERROR_CODES.get(error_code)
                                 if policy == 'focused_ui_native_v4' and
                                 change_timing_code == 2 else None)
            options.append({
                'plate_index': plate_index,
                'group_index': group_index,
                'name': _label(nodes, plate, 'Name'),
                'selection_order_candidate': selection_order
                    if type(selection_order) is int else None,
                'hp_candidate': hp if type(hp) is int else None,
                'fainting_candidate': fainting if type(fainting) is bool else None,
                'need_change_candidate': _value(pokemon, '<IsNeedChange>k__BackingField')
                    if type(_value(pokemon, '<IsNeedChange>k__BackingField')) is bool else None,
                'interactable_candidate': _value(processor, '_isInteractable')
                    if type(_value(processor, '_isInteractable')) is bool else None,
                'screen_fact': screen_fact,
                'select_error_code_candidate': error_code,
                'select_error_semantic_candidate': (
                    reviewed_semantic[0] if reviewed_semantic else None),
                'game_legal': reviewed_semantic[1] if reviewed_semantic else None,
                'legality_evidence': (
                    ['screen_reviewed_native_v4_timed_replacement_error_code']
                    if reviewed_semantic else []),
            })

    group_alignment_complete = (
        type(plate_count) is int and len(options) == plate_count and
        group_indices == set(range(plate_count)))
    if overview_open is True:
        classification = ('team_screen_overview_with_error_array'
                          if codes is not None else 'team_screen_overview_no_error_array')
    elif overview_open is not False:
        classification = 'overview_state_unknown'
    elif policy != 'focused_ui_native_v4':
        classification = 'untrusted_capture_policy'
    elif change_timing_code != 2:
        classification = 'switch_state_without_reviewed_timing'
    elif (type(plate_count) is not int or not 0 < plate_count <= 6 or
          codes is None or len(codes) != plate_count or not group_alignment_complete):
        classification = 'switch_screen_missing_aligned_error_codes'
    else:
        classification = 'prepared_native_v4_timed_switch_sample'
    return {
        'classification': classification,
        'capture_policy': policy,
        'overview_open': overview_open if type(overview_open) is bool else None,
        'change_timing_code_candidate': change_timing_code,
        'player_poke_pos_code_candidate': player_poke_pos_code,
        'player_plate_count': plate_count,
        'select_error_codes_candidate': codes,
        'error_code_order_basis': ('native_team_group_index'
                                   if group_alignment_complete else None),
        'options_in_visible_plate_order': options if group_alignment_complete else [],
        'reviewed_error_codes': (sorted(REVIEWED_TIMED_SWITCH_ERROR_CODES)
                                 if policy == 'focused_ui_native_v4' and
                                 change_timing_code == 2 else []),
        'error_code_semantics_verified': False,
        'error_code_semantics_scope': (
            'screen_reviewed_codes_only_at_change_timing_2'
            if policy == 'focused_ui_native_v4' and change_timing_code == 2 else None),
        'prepared_for_review': classification == 'prepared_native_v4_timed_switch_sample',
        'state_authority': False,
        'command_ready': False,
    }


def audit_session(session: Path) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    samples_by_signature: dict[str, dict[str, Any]] = {}
    with (session / 'events.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            event = json.loads(line)
            if event.get('kind') != 'battle_ui_graph_candidate':
                continue
            result = inspect_switch_graph(event.get('payload') or {})
            if result is None:
                continue
            counts[result['classification']] += 1
            if result['prepared_for_review']:
                signature = json.dumps(result, sort_keys=True, separators=(',', ':'))
                sample = samples_by_signature.get(signature)
                if sample is None:
                    samples_by_signature[signature] = {
                        'first_sequence': event.get('sequence'),
                        'last_sequence': event.get('sequence'),
                        'first_host_utc': event.get('host_utc'),
                        'last_host_utc': event.get('host_utc'),
                        'occurrence_count': 1,
                        **result,
                    }
                else:
                    sample['last_sequence'] = event.get('sequence')
                    sample['last_host_utc'] = event.get('host_utc')
                    sample['occurrence_count'] += 1
    samples = list(samples_by_signature.values())
    return {
        'session': session.name,
        'active_change_manager_graphs': sum(counts.values()),
        'classification_counts': dict(sorted(counts.items())),
        'prepared_samples': samples,
        'prepared_sample_occurrences': sum(
            sample['occurrence_count'] for sample in samples),
        'has_prepared_native_v4_timed_switch_sample': bool(samples),
        'state_authority': False,
        'command_ready': False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path, nargs='+')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = {'schema_version': 2,
              'sessions': [audit_session(session) for session in args.session],
              'state_authority': False, 'command_ready': False,
              'note': ('Codes 1/2/3/5 have limited screen-reviewed semantics at '
                       'change timing 2; the enum and command readiness remain incomplete.')}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2)
            stream.write('\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
