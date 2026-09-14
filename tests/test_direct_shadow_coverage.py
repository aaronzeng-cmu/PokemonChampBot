import json

from scripts.summarize_direct_shadow_coverage import (
    _percentile, build_report, summarize_session,
)


def test_percentile_interpolates_without_external_statistics_dependency():
    assert _percentile([], .5) is None
    assert _percentile([1.0], .95) == 1.0
    assert _percentile([1.0, 3.0], .5) == 2.0


def test_session_coverage_deduplicates_source_snapshots_and_measures_first_age(tmp_path):
    path = tmp_path / 'session' / 'observations.jsonl'
    path.parent.mkdir()
    ui = {
        'truncated': False, 'command_phase_candidate': 'target',
        'native_pokemon': [
            {
                'identity': {'battle_slot': None},
                'current': {'hp': 5, 'max_hp': 10, 'types': ['water'],
                            'status': 'none', 'status_code_candidate': 0},
            },
            {
                'identity': {'battle_slot': None},
                'current': {'hp': 4, 'max_hp': 10, 'types': ['fire'],
                            'status': 'psn', 'status_code_candidate': 4},
            },
            {
                'identity': {'battle_slot': None},
                'current': {'hp': 3, 'max_hp': 10, 'types': ['grass'],
                            'status': None, 'status_code_candidate': 127},
            },
        ],
        'moves': [{'owner': {'name': 'A'}, 'pp': 3, 'max_pp': 5}],
        'target_selection': {'owner': {'name': 'A'},
                             'selectable_side_masks_candidate': {'opponent': 6, 'player': 0}},
        'mega_selection': None, 'switch_selection': None, 'history': [],
    }
    rows = [
        {'host_monotonic_ns': 1_005_000_000, 'ui': ui, 'info': None, 'hud': None,
         'popup_lifecycle': None, 'source_times_ns': {'ui': 1_000_000_000},
         'integrity_failed': False},
        {'host_monotonic_ns': 1_020_000_000, 'ui': ui, 'info': None, 'hud': None,
         'popup_lifecycle': None, 'source_times_ns': {'ui': 1_000_000_000},
         'integrity_failed': False},
    ]
    path.write_text('\n'.join(json.dumps(row) for row in rows), encoding='utf-8')
    result = summarize_session(path)
    assert result['packets'] == 2 and result['unique_ui_snapshots'] == 1
    assert result['coverage']['move_owner_complete']['rate'] is None
    assert result['coverage']['native_move_pp_complete']['rate'] == 1.0
    assert result['coverage']['complete_active_player_slots']['rate'] == 0.0
    assert result['coverage']['snapshot_active_battle_slot']['rate'] == 0.0
    assert result['coverage']['positive_status_semantics_mapped'] == {
        'observed': 1, 'eligible': 2, 'rate': 0.5}
    assert result['evidence_occurrences']['positive_player_status_rows'] == 2
    assert result['evidence_occurrences']['mapped_positive_player_status_rows'] == 1
    assert result['evidence_occurrences']['unmapped_positive_player_status_rows'] == 1
    assert result['source_age']['ui']['samples'] == 1
    assert result['source_age']['ui']['p50_ms'] == 5.0
    assert not result['state_authority'] and not result['production_ready']


def test_review_aggregation_keeps_unavailable_checks_in_accuracy_denominator(tmp_path):
    observations = tmp_path / 's' / 'rows.jsonl'
    observations.parent.mkdir()
    observations.write_text('', encoding='utf-8')
    review = tmp_path / 'review.json'
    review.write_text(json.dumps({
        'session': 's',
        'direct': {'checks': [
            {'available': True, 'passed': True},
            {'available': False, 'passed': False},
        ]},
        'legacy_ocr': {'status': 'not_run', 'checks': []},
    }), encoding='utf-8')
    result = build_report([observations], [review])
    direct = result['reviewed_correctness']['direct']
    assert direct['checks'] == 2 and direct['available'] == 1
    assert direct['accuracy'] == .5 and direct['availability'] == .5
    assert not result['state_authority'] and not result['production_ready']
