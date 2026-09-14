import json
from copy import deepcopy
from pathlib import Path

from src.cv_bridge.direct_tracker_shadow import project_direct_tracker_shadow


def _reviewed_frame():
    path = Path('logs/direct_reader/20260912_020931_e7ffb2dc/observations_v3.jsonl')
    return next(json.loads(line) for line in path.open(encoding='utf-8')
                if 'frames\\\\000150.png' in line)


def _reviewed_target_frame():
    path = Path('logs/direct_reader/20260912_020931_e7ffb2dc/observations_v5.jsonl')
    return next(json.loads(line) for line in path.open(encoding='utf-8')
                if 'frames\\\\000093.png' in line)


def test_reviewed_native_v4_roster_projects_without_mutating_tracker_slots():
    row = _reviewed_frame()
    projected = project_direct_tracker_shadow(row, now_ns=row['host_monotonic_ns'])
    assert len(projected['roster_evidence']) == 6
    assert projected['roster_evidence'][2]['species_id_candidate'] == 'camerupt'
    assert projected['roster_evidence'][2]['hp'] == 135
    assert projected['tracker_update_candidate'] is None
    assert 'stable_battle_slot_mapping_unavailable' in projected['blockers']
    assert not projected['tracker_apply_authorized'] and not projected['state_authority']


def test_slot_complete_projection_is_still_shadow_only():
    row = _reviewed_frame()
    ui = row['ui']
    ui['native_pokemon'] = deepcopy(ui['native_pokemon'][:2])
    ui['native_pokemon'][0]['identity']['battle_slot'] = 'a'
    ui['native_pokemon'][1]['identity']['battle_slot'] = 'b'
    projected = project_direct_tracker_shadow(row, now_ns=row['host_monotonic_ns'])
    candidate = projected['tracker_update_candidate']
    assert set(candidate['ocr']) == {'player_slot_a', 'player_slot_b'}
    assert candidate['state'] == 'MOVE_SELECTION'
    assert all(slot['direct_shadow_only'] for slot in candidate['ocr'].values())
    assert not projected['tracker_apply_authorized']


def test_partial_slot_projection_remains_explicitly_incomplete():
    row = _reviewed_frame()
    row['ui']['native_pokemon'] = deepcopy(row['ui']['native_pokemon'][:1])
    row['ui']['native_pokemon'][0]['identity']['battle_slot'] = 'a'
    projected = project_direct_tracker_shadow(row, now_ns=row['host_monotonic_ns'])
    assert set(projected['tracker_update_candidate']['ocr']) == {'player_slot_a'}
    assert 'complete_active_battle_slot_mapping_unavailable' in projected['blockers']
    assert not projected['tracker_apply_authorized']


def test_reviewed_status_provenance_survives_shadow_projection():
    row = _reviewed_frame()
    current = row['ui']['native_pokemon'][0]['current']
    current.update({
        'status': 'psn',
        'status_code_candidate': 4,
        'status_mapping_basis': 'screen_reviewed_native_v4_regular_poison',
        'status_enum_complete': False,
    })
    projected = project_direct_tracker_shadow(row, now_ns=row['host_monotonic_ns'])
    evidence = projected['roster_evidence'][0]
    assert evidence['status_candidate'] == 'psn'
    assert evidence['status_code_candidate'] == 4
    assert evidence['status_mapping_basis'] == 'screen_reviewed_native_v4_regular_poison'
    assert not evidence['status_enum_complete']
    assert not projected['tracker_apply_authorized']


def test_reviewed_target_canvas_projects_both_current_player_slots():
    row = _reviewed_target_frame()
    projected = project_direct_tracker_shadow(row, now_ns=row['host_monotonic_ns'])
    assert set(projected['tracker_update_candidate']['ocr']) == {'player_slot_a', 'player_slot_b'}
    assert projected['tracker_update_candidate']['ocr']['player_slot_a']['species_id'] == 'vanilluxe'
    assert projected['tracker_update_candidate']['ocr']['player_slot_b']['species_id'] == 'farigiraf'
    assert 'battle_slot_mapping_snapshot_only' in projected['blockers']
    assert 'complete_active_battle_slot_mapping_unavailable' not in projected['blockers']
    assert not projected['tracker_apply_authorized']


def test_integrity_and_freshness_fail_before_any_projection():
    row = _reviewed_frame()
    failed = deepcopy(row)
    failed['integrity_failed'] = True
    assert project_direct_tracker_shadow(failed)['roster_evidence'] == []
    stale = project_direct_tracker_shadow(row, now_ns=row['host_monotonic_ns'] + 3_000_000_000)
    assert stale['roster_evidence'] == []
    assert stale['blockers'] == ['ui_stale_or_unsequenced']
