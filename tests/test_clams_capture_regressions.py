import copy
import json
from pathlib import Path

import numpy as np
import pytest

from src.core.data.perspective import MonPerspective
from src.cv_bridge.board_reconciliation import BoardReconciler
from src.cv_bridge.state_tracker import LiveBattleTracker
from src.cv_bridge.perception import PerceptionModule


FIXTURE = json.loads(Path('tests/fixtures/live_identity/clams_20260908_mega_hud.json').read_text())


@pytest.mark.parametrize('sample', FIXTURE['rows'], ids=lambda row: str(row['frame_id']))
def test_recorded_mega_nameplate_and_exact_hp_preserve_established_occupant(sample):
    tracker = LiveBattleTracker()
    tracker.load_player_team_file('teams/champions_live_team.json')
    slots = dict(us_a='p1a', us_b='p1b', opp_a='p2a', opp_b='p2b')
    for key, value in sample['actives'].items():
        tracker.state.mons[slots[key]] = MonPerspective(slot=slots[key], **value)
    reconciler = BoardReconciler()
    raw = copy.deepcopy(sample['perception'])
    accepted, report = reconciler.reconcile(tracker, raw, frame_id=sample['frame_id'], observed_at_s=1)
    assert accepted['player_slot_a']['species_id'] == 'floetteeternal'
    assert report['evidence']['p1a']['source'] == 'established_nameplate_and_profile_hp'
    assert not any(p['slot'] == 'p1a' for p in report['pending'])
    assert raw == sample['perception']
    # Conflicting high-confidence sprites must still block; neither a nickname
    # nor HP alone authorizes a new occupant.
    raw['player_slot_a']['species_confidence'] = .99
    accepted, report = reconciler.reconcile(tracker, raw, frame_id=999, observed_at_s=2)
    assert 'player_slot_a' not in accepted


@pytest.mark.parametrize('text, expected', [
    ('Selec4 Pokemon tosend into battle:', True),
    ('Select 4 Pokemon to send into battle:', True),
    ('FIRE U) DARK Flare Blitz', False),
])
def test_preview_prompt_tolerates_recorded_ocr_word_joining(monkeypatch, text, expected):
    p = PerceptionModule(ocr_enabled=False)
    p.ocr_enabled = True
    p._crop_region = lambda *_: np.zeros((20, 20, 3), dtype=np.uint8)
    p._get_ocr_reader = lambda: None
    monkeypatch.setattr('src.cv_bridge.perception.read_text_lines', lambda *_: text)
    assert p._detect_team_preview(np.zeros((20, 20, 3), dtype=np.uint8)) is expected


def test_party_summary_during_preview_is_not_battle_progress(tmp_path):
    from src.cv_bridge.shadow_loop import ShadowLoop
    from src.cv_bridge.frame_replay import ReplayBridge
    class Perception:
        ocr_enabled = False
        def get_current_state(self, _frame):
            return 'FORCE_SWITCH'
    loop = ShadowLoop(bridge=ReplayBridge(), perception=Perception(), save_screenshots=False,
                      save_battle_log=False, screenshot_dir=tmp_path)
    loop.preview_processed = True
    loop._evidence_only = True
    loop.process_frame(np.zeros((40, 40, 3), dtype=np.uint8))
    assert not loop._battle_progressed
    assert not loop._has_open_battle_context()


def test_replay_shadow_mode_does_not_rearm_from_animation_without_event(tmp_path):
    from src.cv_bridge.shadow_loop import ShadowLoop
    from src.cv_bridge.frame_replay import ReplayBridge
    class Perception:
        ocr_enabled = False
        def get_current_state(self, _frame):
            return 'ANIMATION'
        def read_battle_outcome(self, _frame):
            return None
        def read_battle_log(self, _frame):
            return ''
        def parse_battle_outcome(self, _text):
            return None
        def read_ability_item_popups(self, _frame):
            return []
    loop = ShadowLoop(bridge=ReplayBridge(), perception=Perception(), shadow_observation=True,
                      save_screenshots=False, save_battle_log=False, screenshot_dir=tmp_path)
    loop.turn_processed = True
    loop._track_log = False
    loop.process_frame(np.zeros((40, 40, 3), dtype=np.uint8))
    assert not loop._seen_post_action
