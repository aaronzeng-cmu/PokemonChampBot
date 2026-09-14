import copy
import json
from pathlib import Path

import numpy as np
import pytest

from src.core.data.perspective import MonPerspective
from src.core.data.roster_profile import roster_species_key
from src.cv_bridge.frame_replay import ReplayBridge
from src.cv_bridge.shadow_loop import ShadowLoop


ROWS = json.loads(Path('tests/fixtures/live_identity/clams_20260908_second_hud.json').read_text())['rows']


def make_loop(sample, tmp_path):
    class Perception:
        ocr_enabled = False
        def get_current_state(self, _frame):
            return sample['state']
        def extract_battle_data(self, _frame):
            return copy.deepcopy(sample['perception'])
        def reset_log_frame_buffer(self):
            pass
    loop = ShadowLoop(bridge=ReplayBridge(), perception=Perception(), temporal_control=True,
                      shadow_observation=True, save_screenshots=False, save_battle_log=False,
                      screenshot_dir=tmp_path)
    loop.tracker.load_player_team_file('teams/champions_live_team.json')
    for key, slot in dict(us_a='p1a', us_b='p1b', opp_a='p2a', opp_b='p2b').items():
        data = sample['actives'][key]
        loop.tracker.state.mons[slot] = MonPerspective(slot=slot, **data)
        loop.tracker._authoritative_active[slot] = data['species']
        if data['active']:
            loop.tracker.state.active[slot] = data['species']
    loop.tracker.enemy_species = ['farigiraf', 'blastoise', 'kingambit', 'sneasler', 'garchomp', 'charizard']
    return loop


@pytest.mark.parametrize('sample', [r for r in ROWS if r['frame_id'] in (416,490,549,585,774)], ids=lambda r:str(r['frame_id']))
def test_repeated_recorded_weak_mega_sprite_cannot_rearm(sample, tmp_path):
    loop = make_loop(sample, tmp_path)
    loop.turn_processed = True
    loop._rearm_transition_seen = True
    loop._last_decision_observed_actives = tuple(roster_species_key(v['species']) if v['active'] else ''
                                                 for v in sample['actives'].values())
    for _ in range(3):
        loop._maybe_rearm_from_active_board(np.zeros((40,40,3), dtype=np.uint8))
    assert not loop._seen_post_action
    assert loop._decision_index == 0


@pytest.mark.parametrize('sample', [r for r in ROWS if r['frame_id'] in (882,887)], ids=lambda r:str(r['frame_id']))
def test_final_turn_can_decide_with_confirmed_fainted_empty_slot(sample, tmp_path):
    loop = make_loop(sample, tmp_path)
    row = loop.process_frame(np.zeros((40,40,3), dtype=np.uint8))
    assert row['decided']
    assert row['reconciliation']['status'] == 'ready'
    assert loop.tracker.state.mons['p2b'].fainted
    assert not loop.tracker.state.mons['p2b'].active
    assert loop.tracker.state.mons['p2a'].species == 'sneasler'


def test_clean_decision_resumes_labels_without_importing_paused_events(tmp_path):
    sample = next(r for r in ROWS if r['frame_id'] == 128)
    loop = make_loop(sample, tmp_path)
    loop._manual_labeling_paused = True
    loop._decision_index = 1
    event = {'type': 'move', 'user': 'incineroar', 'is_opponent': False, 'move': 'fakeout', '_applied': True}
    loop._record_manual_decision_event(event)
    assert loop._manual_decision_events == {}
    row = loop.process_frame(np.zeros((40,40,3), dtype=np.uint8))
    assert row['decided']
    assert not loop._manual_labeling_paused
    loop._decision_index = 2
    loop._record_manual_decision_event(event)
    assert loop._manual_decision_events == {2: [event]}


def test_actual_strong_replacement_can_still_rearm(tmp_path):
    sample = next(r for r in ROWS if r['frame_id'] == 490)
    loop = make_loop(sample, tmp_path)
    loop.turn_processed = True
    loop._rearm_transition_seen = True
    loop._last_decision_observed_actives = ('floette','ceruledge','farigiraf','blastoise')
    frame = np.zeros((40,40,3), dtype=np.uint8)
    loop._maybe_rearm_from_active_board(frame)
    assert not loop._seen_post_action
    loop._maybe_rearm_from_active_board(frame)
    assert loop._seen_post_action
