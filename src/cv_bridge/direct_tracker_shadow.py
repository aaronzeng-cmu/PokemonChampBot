"""Side-effect-free projection from direct-reader evidence toward tracker input.

This module never calls ``LiveBattleTracker.update_from_perception``.  It makes
the remaining identity/freshness blockers explicit so reviewed direct fields can
be compared with the production tracker contract without mutating battle state.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from poke_env.data import to_id_str


def project_direct_tracker_shadow(
    snapshot: dict[str, Any], *, now_ns: int | None = None,
    max_ui_age_ns: int = 2_500_000_000,
) -> dict[str, Any]:
    result = {
        'schema_version': 1,
        'source': 'direct_reader_shadow',
        'scene_generation': snapshot.get('scene_generation'),
        'roster_evidence': [],
        'tracker_update_candidate': None,
        'tracker_apply_authorized': False,
        'state_authority': False,
        'command_ready': False,
        'blockers': [],
    }
    if snapshot.get('integrity_failed') is True:
        result['blockers'].append('integrity_failed')
        return result
    ui = snapshot.get('ui')
    if not isinstance(ui, dict):
        result['blockers'].append('fresh_ui_unavailable')
        return result
    source_time = (snapshot.get('source_times_ns') or {}).get('ui')
    result['ui_source_time_ns'] = source_time
    if now_ns is not None:
        if type(source_time) is not int or not 0 <= now_ns - source_time <= max_ui_age_ns:
            result['blockers'].append('ui_stale_or_unsequenced')
            return result
    if ui.get('truncated') is not False:
        result['blockers'].append('ui_graph_truncated_or_unknown')
        return result

    seen_team_indices: set[int] = set()
    active_slots: dict[str, dict[str, Any]] = {}
    for row in ui.get('native_pokemon') or []:
        identity = row.get('identity')
        current = row.get('current')
        if not isinstance(identity, dict) or not isinstance(current, dict):
            continue
        team_index = identity.get('team_index')
        name = identity.get('name')
        if (type(team_index) is not int or not 0 <= team_index < 6 or
                team_index in seen_team_indices or not isinstance(name, str) or not name.strip()):
            continue
        hp, max_hp = current.get('hp'), current.get('max_hp')
        hp_valid = type(hp) is int and type(max_hp) is int and 0 <= hp <= max_hp and max_hp > 0
        species_id = to_id_str(name)
        if not species_id or not hp_valid:
            continue
        seen_team_indices.add(team_index)
        evidence = {
            'team_index': team_index, 'species_id_candidate': species_id,
            'display_name': name, 'hp': hp, 'max_hp': max_hp,
            'types_candidate': deepcopy(current.get('types')),
            'status_candidate': current.get('status'),
            'status_code_candidate': current.get('status_code_candidate'),
            'status_mapping_basis': current.get('status_mapping_basis'),
            'status_enum_complete': current.get('status_enum_complete') is True,
            'mega_mode_candidate': current.get('mega_mode'),
            'battle_slot': identity.get('battle_slot'),
            'battle_slot_basis': identity.get('battle_slot_basis'),
            'provenance': 'player_only_native_pokemon_snapshot',
            'state_authority': False,
        }
        result['roster_evidence'].append(evidence)
        battle_slot = identity.get('battle_slot')
        if battle_slot in ('a', 'b'):
            key = 'player_slot_' + battle_slot
            if key in active_slots:
                result['blockers'].append('duplicate_battle_slot')
            else:
                active_slots[key] = {
                    'species_id': species_id, 'hp': hp, 'max_hp': max_hp,
                    'hp_bar_present': True,
                    'direct_shadow_only': True,
                }
    result['roster_evidence'].sort(key=lambda row: row['team_index'])

    if not result['roster_evidence']:
        result['blockers'].append('owned_roster_evidence_unavailable')
    if not active_slots:
        result['blockers'].append('stable_battle_slot_mapping_unavailable')
    elif 'duplicate_battle_slot' not in result['blockers']:
        phase = ui.get('command_phase_candidate')
        state = {'top': 'TURN_DECISION', 'move': 'MOVE_SELECTION',
                 'target': 'TARGET_SELECTION', 'switch': 'FORCE_SWITCH'}.get(phase, 'UNKNOWN')
        result['tracker_update_candidate'] = {
            'state': state, 'battle_format': 'doubles', 'ocr': active_slots,
            'source': 'direct_reader_shadow', 'state_authority': False,
        }
        result['blockers'].append('battle_slot_mapping_snapshot_only')
        if len(active_slots) < 2:
            result['blockers'].append('complete_active_battle_slot_mapping_unavailable')
    result['blockers'].extend([
        'visibility_unverified', 'event_completeness_unverified',
        'legal_actions_unavailable', 'input_acknowledgement_unavailable'])
    return result
