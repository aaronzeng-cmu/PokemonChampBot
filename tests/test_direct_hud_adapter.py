"""Synthetic safety cases; real device evidence is reviewed separately."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from src.cv_bridge.direct_hud_adapter import HudEvidenceAdapter, normalize_snapshot
from src.cv_bridge.direct_hud_adapter import normalize_battle_info, species_hypothesis
from src.cv_bridge.direct_hud_adapter import normalize_battle_info_panels


def payload():
    def item(side, address):
        return {'side': side, 'collectionIndex': 0, 'object': address, 'cached': address,
                'displayFlag': True, 'hpAnimating': False,
                'labels': {k: {'text': v} for k, v in {
                    'Name': 'Milotic', 'CurrentHitPoint': '10', 'MaxHitPoint': '/202',
                    'CurrentHitRate': '100%'}.items()}}
    return {'visibility': 'display_flag_only', 'slotMapping': 'collection_index_unverified',
            'items': [item('player', '0x100'), item('enemy', '0x200')]}


def event(sequence=1, timestamp=10, kind='hud_snapshot_candidate', data=None):
    return {'sequence': sequence, 'host_monotonic_ns': timestamp, 'kind': kind,
            'payload': payload() if data is None else data}


def test_owned_values_keep_display_and_slot_uncertainty():
    own, enemy = normalize_snapshot(payload())
    assert (own['hp'], own['max_hp'], enemy['hp_percent']) == (10, 202, 100)
    assert enemy['hp'] is None and enemy['max_hp'] is None
    assert own['battle_slot'] is None and own['visibility'] == 'unverified'
    assert own['state_authority'] is False
    assert own['pokemon_object_candidate'] is None
    assert enemy['pokemon_object_candidate'] is None


@pytest.mark.parametrize('flag,status', [('displayFlag', 'hidden'), ('hpAnimating', 'hp_animating')])
def test_hidden_or_animating_values_are_withheld(flag, status):
    p = payload()
    p['items'][0][flag] = flag == 'hpAnimating'
    own = normalize_snapshot(p)[0]
    assert own['status'] == status
    assert own['name'] is None and own['hp'] is None


@pytest.mark.parametrize('text', ['203', '-1', '10/202', '1O', '1e2'])
def test_invalid_or_out_of_range_hp_rejected(text):
    p = payload(); p['items'][0]['labels']['CurrentHitPoint']['text'] = text
    with pytest.raises(ValueError):
        normalize_snapshot(p)


def test_duplicate_ownership_rejected():
    p = payload(); p['items'].append(deepcopy(p['items'][0]))
    with pytest.raises(ValueError):
        normalize_snapshot(p)


def test_snapshot_expiry_and_caller_cannot_mutate_state():
    adapter = HudEvidenceAdapter(max_age_ns=20)
    adapter.consume(event())
    adapter.snapshot(20)['items'][0]['hp'] = 999
    assert adapter.snapshot(30)['items'][0]['hp'] == 10
    assert adapter.snapshot(31)['items'] == []
    assert adapter.snapshot(9)['status'] == 'stale'


@pytest.mark.parametrize('kind', ['hud_unavailable', 'detached', 'finished', 'operator_stop'])
def test_unavailable_or_session_end_clears_previous_values(kind):
    adapter = HudEvidenceAdapter()
    adapter.consume(event())
    adapter.consume(event(2, 20, kind))
    assert adapter.snapshot(20)['items'] == []


@pytest.mark.parametrize('second', [event(3, 20), event(2, 9), event(2, 20, 'overflow')])
def test_integrity_failure_cannot_be_cleared_by_later_good_snapshot(second):
    adapter = HudEvidenceAdapter()
    adapter.consume(event())
    adapter.consume(second)
    adapter.consume(event(4, 40))
    assert adapter.failed and adapter.snapshot(40)['items'] == []


def test_invalid_snapshot_does_not_retain_old_values_and_can_recover():
    adapter = HudEvidenceAdapter()
    adapter.consume(event())
    adapter.consume(event(2, 20, data={}))
    assert adapter.snapshot(20)['status'] == 'invalid_snapshot'
    assert adapter.snapshot(20)['items'] == []
    adapter.consume(event(3, 30))
    assert adapter.snapshot(30)['items']


def test_battle_info_type_ids_are_icon_evidence():
    from src.cv_bridge.direct_hud_adapter import types_from_icon_ids

    assert types_from_icon_ids([10, 12]) == ['water', 'electric']
    assert types_from_icon_ids([10, -1]) == ['water']
    assert types_from_icon_ids([10, 10]) == ['water']
    assert types_from_icon_ids([99, None]) is None


def test_inactive_info_never_reuses_hidden_labels():
    result = normalize_battle_info({'controllerActive': False, 'visibility': 'unverified',
                                   'labels': {'_abilityText': {'text': 'Intimidate'}}})
    assert result['ability_text'] is None


def test_empty_condition_does_not_imply_healthy():
    result = normalize_battle_info({'controllerActive': True, 'visibility': 'unverified',
        'labels': {'Name': {'text': 'Milotic'}, '_conditionText': {'text': ''},
                   '_abilityText': {'text': 'Marvel Scale'}, '_itemText': None},
        'typeIds': [10, -1]})
    assert result['condition_text'] is None and result['item_text'] is None
    assert result['ability_text'] == 'Marvel Scale' and not result['state_authority']
    assert result['types'] == ['water']


def test_species_hypothesis_does_not_assert_current_types_ability_or_status():
    result = species_hypothesis('Milotic', {'milotic': {'types': ['Water'],
        'abilities': {'0': 'Marvel Scale', '1': 'Competitive', 'H': 'Cute Charm'}}})
    assert result['base_type_candidates'] == ['Water']
    assert len(result['possible_abilities']) == 3
    assert result['current_types'] is None and result['current_ability'] is None
    assert result['current_status'] is None and not result['state_authority']
    assert species_hypothesis('An unknown nickname', {}) is None


def test_reviewed_live_hp_damage_and_replacement_samples():
    fixture = Path(__file__).parent / 'fixtures/direct_reader/hud_120_reviewed.json'
    samples = json.loads(fixture.read_text(encoding='utf-8'))['samples']
    for sample in samples:
        actual = normalize_snapshot(sample['payload'])
        assert [[r['name'], r['hp'], r['max_hp'], r['hp_percent']] for r in actual] == sample['expected']
    before, after = [normalize_snapshot(samples[i]['payload'])[0] for i in (0, 2)]
    assert before['object'] == after['object']  # HUD reuse must not freeze Pokémon identity.
    assert before['name'] == 'Staraptor' and after['name'] == 'Vanilluxe'


def test_info_panels_preserve_separate_owners_without_asserting_visibility():
    payload = {'controllerActive': True, 'visibility': 'unverified', 'panels': [
        {'panelIndex': 0, 'labels': {'Name': {'text': 'Staraptor'}, '_abilityText': {'text': 'Intimidate'}},
         'typeIds': [0, 2]},
        {'panelIndex': 1, 'labels': {'Name': {'text': 'Farigiraf'}, '_abilityText': {'text': 'Armor Tail'}}}]
    }
    result = normalize_battle_info_panels(payload)
    assert [p['ability_text'] for p in result] == ['Intimidate', 'Armor Tail']
    assert result[0]['types'] == ['normal', 'flying']
    assert result[1]['types'] is None
    assert all(p['visibility'] == 'unverified' and not p['state_authority'] for p in result)
    payload['panels'][1]['panelIndex'] = 0
    with pytest.raises(ValueError):
        normalize_battle_info_panels(payload)


def test_reviewed_live_ability_and_item_preserve_unknown_condition():
    fixture = Path(__file__).parent / 'fixtures/direct_reader/info_120_reviewed.json'
    payload = json.loads(fixture.read_text(encoding='utf-8'))['payload']
    own, empty = normalize_battle_info_panels(payload)
    assert (own['name'], own['ability_text'], own['item_text']) == ('Camerupt', 'Solid Rock', 'Cameruptite')
    assert own['condition_text'] is None
    assert empty['name'] is None and empty['ability_text'] is None
    assert not own['state_authority']


def test_player_hud_pokemon_object_is_not_a_battle_slot():
    p = payload()
    p['items'][0]['pokemonObject'] = '0xabc'
    own, enemy = normalize_snapshot(p)
    assert own['pokemon_object_candidate'] == '0xabc'
    assert own['battle_slot'] is None
    assert enemy['pokemon_object_candidate'] is None


def test_enemy_hud_pokemon_object_is_rejected():
    p = payload()
    p['items'][1]['pokemonObject'] = '0xdef'
    with pytest.raises(ValueError, match='Enemy HUD pokemon'):
        normalize_snapshot(p)
