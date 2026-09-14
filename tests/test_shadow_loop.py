"""Shadow loop body: log-event application + once-per-turn decision gating."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pytest

from src.cv_bridge.deploy_session import DeploySession
from src.cv_bridge.bc_policy import PolicyDecisionError
from src.cv_bridge.battle_log_parser import parse_string
from src.cv_bridge.shadow_loop import ShadowLoop, _normalize_shadow_stability
from src.cv_bridge.perception import PerceptionModule
from src.cv_bridge.state_tracker import LiveBattleTracker
from src.cv_bridge.live_shadow_lookahead import LiveLookaheadCanary, LiveShadowLookahead
from src.doubles.battle.joint_action_scorer import JointActionSelection


class _FakeBridge:
    def __init__(self):
        self.taps: list[tuple[int, int]] = []

    def get_screen(self):
        return np.zeros((4, 4, 3), dtype=np.uint8)

    def tap(self, x, y):
        self.taps.append((x, y))


def test_shadow_lookahead_cannot_execute_taps() -> None:
    with pytest.raises(ValueError, match="cannot be combined"):
        ShadowLoop(
            bridge=object(),
            perception=object(),
            shadow_lookahead=LiveShadowLookahead(),
            execute_taps=True,
        )


def test_marginal_shadow_forces_one_frame_stability():
    args = argparse.Namespace(
        shadow_lookahead=False,
        marginal_shadow=True,
        stability_frames=2,
    )
    _normalize_shadow_stability(args)
    assert args.stability_frames == 1


def test_live_lookahead_canary_requires_bounded_logged_execution() -> None:
    with pytest.raises(ValueError, match="requires structured deploy logging"):
        ShadowLoop(
            bridge=object(),
            perception=object(),
            live_lookahead_canary=LiveLookaheadCanary(),
            execute_taps=True,
            max_battles=1,
        )


def test_live_lookahead_validation_requires_three_battle_loop() -> None:
    with pytest.raises(ValueError, match="max_battles=3"):
        ShadowLoop(
            bridge=object(),
            perception=object(),
            live_lookahead_canary=LiveLookaheadCanary(session_battles=3),
            execute_taps=True,
            deploy_session=object(),
            max_battles=1,
        )


class _FakePerception:
    """Scriptable stand-in for PerceptionModule."""

    def __init__(self, script):
        self._script = list(script)
        self._i = -1
        self.party_slots: list[dict] = []
        self.party_species: dict[int, str] = {}
        self.popups: list[str | dict] = []
        self.ocr_enabled = False
        self.own_team_species: list[str] = []
        self.enemy_team_species: list[str] = []
        self.battle_data = {
            "player_slot_a": {
                "species_id": "gyarados",
                "hp": 172,
                "max_hp": 172,
                "hp_text": "172/172",
                "hp_bar_present": True,
            },
            "player_slot_b": {
                "species_id": "raichu",
                "hp": 137,
                "max_hp": 137,
                "hp_text": "137/137",
                "hp_bar_present": True,
            },
            "opp_slot_a": {"species_id": "azumarill", "hp_percent": 100.0},
            "opp_slot_b": {"species_id": "heracross", "hp_percent": 100.0},
        }

    def step(self):
        self._i += 1

    def get_current_state(self, frame):
        return self._script[self._i][0]

    def read_battle_log(self, frame):
        return self._script[self._i][1]

    def extract_battle_data(self, frame):
        return self.battle_data

    def read_party_slots(self, frame, *, max_slots=6):
        return self.party_slots

    def read_party_species(self, frame, *, max_slots=6):
        return self.party_species

    def read_ability_item_popups(self, frame):
        out = []
        for popup in self.popups:
            if isinstance(popup, dict):
                out.append(popup)
            else:
                out.append(
                    {
                        "key": f"unknown:{popup}",
                        "text": popup,
                        "banner_side": None,
                    }
                )
        return out

    parse_battle_outcome = staticmethod(PerceptionModule.parse_battle_outcome)

    def read_battle_outcome(self, frame):
        return None

    def read_ally_move_target_slots(self, frame):
        return []

    def reset_log_frame_buffer(self):
        return None

    def set_enemy_team(self, species):
        self.enemy_team_species = list(species)


class _FakeShadowAdapter:
    """Minimal no-tap adapter used to exercise shadow capture lifecycle."""

    adapter_id = "test_shadow_adapter"

    def __init__(self):
        self.reset_count = 0

    def rerank(self, baseline, *args, **kwargs):
        del args, kwargs
        return baseline, {
            "baseline": list(baseline),
            "selected": list(baseline),
            "activated": False,
            "reason": "test",
            "candidates": [],
        }

    def reset(self):
        self.reset_count += 1

    def summary(self):
        return {"adapter_id": self.adapter_id}


def _mark_needs_force_switch(tracker: LiveBattleTracker) -> None:
    """Simulate a fainted active so party-screen UI is treated as forced replacement."""
    tracker.load_player_team(
        {
            "pokemon": [
                {"species": "gyarados", "max_hp": 172, "moves": ["waterfall"]},
                {"species": "raichu", "max_hp": 186, "moves": ["thunderbolt"]},
                {"species": "garchomp", "max_hp": 185, "moves": ["earthquake"]},
            ]
        }
    )
    tracker.record_brought_ally(["gyarados", "raichu", "garchomp"])
    tracker._seen_full_side = True
    for sl, mon in list(tracker.state.mons.items()):
        if sl.startswith(tracker.player_side) and mon.active:
            mon.fainted = True
            mon.active = False
            mon.hp = 0
            break


def _seed_tracker() -> LiveBattleTracker:
    t = LiveBattleTracker(battle_format="doubles", player_side="p1")
    t.update_from_perception(
        {
            "state": "TURN_DECISION",
            "battle_format": "doubles",
            "ocr": {
                "player_slot_a": {"species_id": "gyarados", "hp": 172, "max_hp": 172},
                "opp_slot_a": {"species_id": "azumarill", "hp_percent": 100.0},
            },
        }
    )
    return t


def _run(script, *, policy=None, track_log=False):
    perception = _FakePerception(script)
    tracker = _seed_tracker()
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        tracker=tracker,
        policy=policy,
    )
    # Battle-log OCR is gated to the post-action window; open it for log tests that
    # feed bare ANIMATION frames (in live play a submitted move opens the window).
    loop._track_log = track_log
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    for _ in script:
        perception.step()
        loop.process_frame(frame)
    return loop, tracker


def test_policy_mask_fault_skips_all_live_taps_and_records_issue() -> None:
    def blocked_policy(obs, masks):
        raise PolicyDecisionError("missing_masks", "policy masks are unavailable")

    bridge = _FakeBridge()
    loop = ShadowLoop(
        bridge=bridge,
        perception=_FakePerception([]),
        tracker=_seed_tracker(),
        policy=blocked_policy,
        execute_taps=True,
    )
    decision = loop._on_decision(np.zeros((39, 25), dtype=np.int64), None)

    assert decision["skipped"] == "policy_fail_closed"
    assert decision["fault_code"] == "missing_masks"
    assert bridge.taps == []
    assert loop._battle_issues[-1]["category"] == "policy_fail_closed"


def test_decision_debounced_until_state_stable():
    calls = []

    def policy(obs, masks):
        calls.append(1)
        return None

    perception = _FakePerception([("TURN_DECISION", None)] * 3)
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        tracker=_seed_tracker(),
        policy=policy,
        stability_frames=3,
    )
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    obs = []
    for _ in range(3):
        perception.step()
        obs.append(loop.process_frame(frame))
    # Decision only fires once the state has held for 3 consecutive frames.
    assert [o["stable"] for o in obs] == [False, False, True]
    assert len(calls) == 1


def test_transient_decision_frame_is_skipped():
    calls = []

    def policy(obs, masks):
        calls.append(1)
        return None

    # A lone TURN_DECISION sandwiched by animation never reaches 2 in a row.
    script = [("ANIMATION", None), ("TURN_DECISION", None), ("ANIMATION", None)]
    perception = _FakePerception(script)
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        tracker=_seed_tracker(),
        policy=policy,
        stability_frames=2,
    )
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    for _ in script:
        perception.step()
        loop.process_frame(frame)
    assert calls == []


def test_tracker_prefers_sprite_icon_over_nameplate():
    # The icon/CNN match is authoritative (nickname-proof); the nameplate text is
    # only a fallback, so it must NOT override a good sprite read.
    t = LiveBattleTracker(battle_format="doubles", player_side="p1")
    t.update_from_perception(
        {
            "state": "TURN_DECISION",
            "battle_format": "doubles",
            "ocr": {
                "player_slot_a": {
                    "name": "sparky",          # nickname on the plate
                    "species_id": "garchomp",  # CNN icon match
                    "hp": 100,
                    "max_hp": 100,
                },
            },
        }
    )
    assert t.state.mons["p1a"].species == "garchomp"


def test_tracker_falls_back_to_nameplate_when_sprite_unknown():
    t = LiveBattleTracker(battle_format="doubles", player_side="p1")
    t.update_from_perception(
        {
            "state": "TURN_DECISION",
            "battle_format": "doubles",
            "ocr": {
                "player_slot_a": {
                    "name": "garchomp",       # nameplate happens to be the species
                    "species_id": "unknown",  # sprite unreadable this frame
                    "hp": 100,
                    "max_hp": 100,
                },
            },
        }
    )
    assert t.state.mons["p1a"].species == "garchomp"


def test_log_event_applied_once_and_deduped():
    script = [
        ("ANIMATION", "Gyarados's Attack rose!"),
        ("ANIMATION", "Gyarados's Attack rose!"),  # duplicate -> ignored
    ]
    _, tracker = _run(script, track_log=True)
    # Boost applied exactly once despite the repeated text.
    assert tracker.state.mons["p1a"].boosts["atk"] == 1


def test_semantically_same_ocr_variants_are_not_applied_twice():
    script = [
        ("ANIMATION", "Gyarados's Attack rose!"),
        ("ANIMATION", "Gyarados Attack rosel"),
    ]
    _, tracker = _run(script, track_log=True)
    assert tracker.state.mons["p1a"].boosts["atk"] == 1


def test_decision_fires_once_per_turn():
    calls = []

    def policy(obs, masks):
        calls.append(obs.shape)
        return None

    script = [
        ("TURN_DECISION", None),
        ("TURN_DECISION", None),  # still same turn -> no second decision
        ("ANIMATION", None),       # leaves decision -> resets gate
        ("TURN_DECISION", None),  # new decision
    ]
    _run(script, policy=policy)
    assert len(calls) == 2


def test_new_log_after_first_is_applied():
    script = [
        ("ANIMATION", "Gyarados's Attack rose!"),
        ("ANIMATION", "The opposing Azumarill's Speed fell!"),
    ]
    _, tracker = _run(script, track_log=True)
    assert tracker.state.mons["p1a"].boosts["atk"] == 1
    assert tracker.state.mons["p2a"].boosts["spe"] == -1


def test_move_selection_recovery_retaps_move():
    from src.cv_bridge.action_executor import Tap

    perception = _FakePerception([("MOVE_SELECTION", None), ("MOVE_SELECTION", None)])
    bridge = _FakeBridge()
    loop = ShadowLoop(bridge=bridge, perception=perception, tracker=_seed_tracker(), execute_taps=True)
    loop.tap_delay = loop.submenu_settle = loop.post_action_delay = 0.0
    loop._pending_move_taps = [Tap(111, 222, "move.move_1")]

    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    perception.step()
    loop.process_frame(frame)
    assert (111, 222) in bridge.taps  # re-tapped the move on the open list


def test_move_selection_recovery_respects_attempt_cap():
    from src.cv_bridge.action_executor import Tap

    perception = _FakePerception([("MOVE_SELECTION", None)] * 10)
    bridge = _FakeBridge()
    loop = ShadowLoop(bridge=bridge, perception=perception, tracker=_seed_tracker(), execute_taps=True)
    loop.tap_delay = loop.submenu_settle = loop.post_action_delay = 0.0
    loop._pending_move_taps = [Tap(111, 222, "move.move_1")]

    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    for _ in range(10):
        perception.step()
        loop.process_frame(frame)
    assert bridge.taps.count((111, 222)) == loop._max_move_recover_attempts


def test_move_selection_no_recovery_in_dry_run():
    from src.cv_bridge.action_executor import Tap

    perception = _FakePerception([("MOVE_SELECTION", None)])
    bridge = _FakeBridge()
    loop = ShadowLoop(bridge=bridge, perception=perception, tracker=_seed_tracker(), execute_taps=False)
    loop._pending_move_taps = [Tap(111, 222, "move.move_1")]

    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    perception.step()
    loop.process_frame(frame)
    assert bridge.taps == []


def test_turn_recovery_resumes_from_highlighted_second_slot_only():
    from src.cv_bridge.action_executor import Tap, TapSequence

    perception = _FakePerception([])
    perception.detect_commanding_slot = lambda _frame: 1
    bridge = _FakeBridge()
    loop = ShadowLoop(
        bridge=bridge,
        perception=perception,
        tracker=_seed_tracker(),
        battle_format="doubles",
        execute_taps=True,
    )
    loop.tap_delay = loop.submenu_settle = loop.post_action_delay = 0.0
    loop._pending_turn_plan = TapSequence(
        [
            Tap(10, 10, "slot0.main.fight"),
            Tap(11, 11, "slot0.move.move_4.select"),
            Tap(12, 12, "target.opp_slot_a"),
            Tap(20, 20, "slot1.main.fight"),
            Tap(21, 21, "slot1.move.move_1.select"),
            Tap(22, 22, "target.opp_slot_a"),
        ]
    )

    result = loop._recover_turn_decision(np.zeros((4, 4, 3), dtype=np.uint8))

    assert result == {"status": "retapped", "attempt": 1, "command_slot": 1}
    assert bridge.taps == [(20, 20), (21, 21), (22, 22)]


def test_slot_aware_turn_recovery_never_redecides_after_retry_limit():
    from src.cv_bridge.action_executor import Tap, TapSequence

    perception = _FakePerception([])
    perception.detect_commanding_slot = lambda _frame: 1
    bridge = _FakeBridge()
    loop = ShadowLoop(
        bridge=bridge,
        perception=perception,
        tracker=_seed_tracker(),
        battle_format="doubles",
        execute_taps=True,
    )
    loop._pending_turn_plan = TapSequence([Tap(20, 20, "slot1.main.fight")])
    loop._turn_recover_attempts = loop._max_turn_recover_attempts
    loop.turn_processed = True

    result = loop._recover_turn_decision(np.zeros((4, 4, 3), dtype=np.uint8))

    assert result is None
    assert loop.turn_processed is True
    assert bridge.taps == []


def test_force_switch_taps_first_alive_slot():
    perception = _FakePerception([("FORCE_SWITCH", None)])
    perception.party_slots = [
        {"slot": 1, "hp": 0, "max_hp": 137, "alive": False},
        {"slot": 2, "hp": 186, "max_hp": 186, "alive": True},
        {"slot": 3, "hp": 185, "max_hp": 185, "alive": True},
    ]
    bridge = _FakeBridge()
    tracker = _seed_tracker()
    tracker.battle_format = "singles"
    _mark_needs_force_switch(tracker)
    loop = ShadowLoop(
        bridge=bridge,
        perception=perception,
        tracker=tracker,
        battle_format="singles",
        execute_taps=True,
        stability_frames=1,
    )
    loop.tap_delay = loop.submenu_settle = loop.post_action_delay = 0.0

    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    perception.step()
    obs = loop.process_frame(frame)

    # Slot 1 is fainted -> picks slot 2; one select tap, then Switch in.
    assert obs["force_switch"]["slot"] == 2
    assert bridge.taps[0] == (258, 436)
    assert len(bridge.taps) == 2


def test_force_switch_uses_model_canonical_species_choice():
    perception = _FakePerception([("FORCE_SWITCH", None)])
    perception.party_slots = [
        {"slot": 1, "hp": 0, "max_hp": 172, "alive": False},
        {"slot": 2, "hp": 186, "max_hp": 186, "alive": True},
        {"slot": 3, "hp": 185, "max_hp": 185, "alive": True},
    ]
    bridge = _FakeBridge()
    tracker = _seed_tracker()
    _mark_needs_force_switch(tracker)
    loop = ShadowLoop(
        bridge=bridge,
        perception=perception,
        tracker=tracker,
        battle_format="doubles",
        policy=lambda _obs, _masks: (3, 0),  # roster index 3 = garchomp
        execute_taps=True,
        stability_frames=1,
    )
    loop.tap_delay = loop.submenu_settle = loop.post_action_delay = 0.0

    perception.step()
    obs = loop.process_frame(np.zeros((4, 4, 3), dtype=np.uint8))

    assert obs["force_switch"]["slot"] == 3
    assert obs["force_switch"]["selection"]["source"] == "model"
    assert obs["force_switch"]["selection"]["canonical_switch"] == 3


def test_switch_confirm_retaps_selected_row_then_confirms_popup_over_summary():
    """Moves & More can remain visible behind a valid row-4 switch popup."""
    perception = _FakePerception([])
    perception.ocr_enabled = True
    perception._get_ocr_reader = lambda: object()
    bridge = _FakeBridge()
    loop = ShadowLoop(bridge=bridge, perception=perception, execute_taps=True)
    loop.tap_delay = loop.popup_settle = 0.0

    popup_checks = iter((False, True))
    loop._party_switch_popup_open = lambda frame, row: next(popup_checks)
    loop._party_summary_open = lambda frame: True
    confirm = loop.executor.switch_row_confirm_taps(4)

    assert loop._tap_switch_confirm(confirm, row=4) is True

    # First tap selects row 4 and updates its summary; the second opens the popup.
    # Once the popup is visible it is confirmed even though the summary remains.
    assert bridge.taps == [(258, 688), (258, 688), (398, 779)]
    assert (1264, 1010) not in bridge.taps  # Hide Summary must not steal the popup.


def test_phased_switch_vetoes_unbrought_roster_member_before_tapping() -> None:
    perception = _FakePerception([])
    bridge = _FakeBridge()
    tracker = LiveBattleTracker(battle_format="doubles", player_side="p1")
    tracker.load_player_team(
        {
            "pokemon": [
                {"species": "incineroar", "max_hp": 202},
                {"species": "ninetalesalola", "max_hp": 150},
                {"species": "ceruledge", "max_hp": 181},
                {"species": "sinistcha", "max_hp": 178},
                {"species": "milotic", "max_hp": 202},
            ]
        }
    )
    tracker.record_brought_ally(
        ["incineroar", "ninetalesalola", "ceruledge", "sinistcha"]
    )
    loop = ShadowLoop(
        bridge=bridge,
        perception=perception,
        tracker=tracker,
        execute_taps=True,
    )

    milotic_index = tracker.state.team_roster["p1"].index("milotic") + 1
    labels = loop._execute_switch_phase(milotic_index, slot=0, suffix="a")

    assert labels == []
    assert bridge.taps == []


def test_phased_switch_vetoes_target_on_greyed_party_row() -> None:
    perception = _FakePerception([])
    perception.party_species = {4: "milotic"}
    perception.party_slots = [
        {"slot": 1, "hp": 202, "max_hp": 202, "alive": True},
        {"slot": 2, "hp": 150, "max_hp": 150, "alive": True},
        {"slot": 3, "hp": 181, "max_hp": 181, "alive": True},
        {"slot": 4, "hp": 0, "max_hp": 0, "alive": False},
    ]
    bridge = _FakeBridge()
    tracker = LiveBattleTracker(battle_format="doubles", player_side="p1")
    tracker.load_player_team(
        {
            "pokemon": [
                {"species": "incineroar", "max_hp": 202},
                {"species": "ninetalesalola", "max_hp": 150},
                {"species": "ceruledge", "max_hp": 181},
                {"species": "sinistcha", "max_hp": 178},
                {"species": "milotic", "max_hp": 202},
            ]
        }
    )
    tracker.record_brought_ally(
        ["incineroar", "ninetalesalola", "ceruledge", "milotic"]
    )
    loop = ShadowLoop(
        bridge=bridge,
        perception=perception,
        tracker=tracker,
        execute_taps=True,
    )
    loop.tap_delay = loop.submenu_settle = loop.party_settle = 0.0

    milotic_index = tracker.state.team_roster["p1"].index("milotic") + 1
    labels = loop._execute_switch_phase(milotic_index, slot=0, suffix="a")

    assert labels == ["switch.open"]
    assert bridge.taps == [(1706, 850)]


def test_switch_popup_visual_fallback_detects_buttons_without_ocr():
    perception = _FakePerception([])
    loop = ShadowLoop(bridge=_FakeBridge(), perception=perception)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    switch_tap = loop.executor._force_popup_tap(3, "switch_in", "switch.switch_in")
    cancel_tap = loop.executor._force_popup_tap(3, "cancel", "switch.cancel")
    x0, x1 = switch_tap.x + 187, switch_tap.x + 217
    for center_y in (switch_tap.y, cancel_tap.y):
        frame[center_y - 40 : center_y + 40, x0:x1] = (190, 90, 100)

    assert loop._party_switch_popup_open(frame, row=3) is True
    frame[:] = 0
    assert loop._party_switch_popup_open(frame, row=3) is False


def test_switch_confirm_closes_stuck_summary_before_final_retry():
    perception = _FakePerception([])
    perception.ocr_enabled = True
    perception._get_ocr_reader = lambda: object()
    bridge = _FakeBridge()
    loop = ShadowLoop(bridge=bridge, perception=perception, execute_taps=True)
    loop.tap_delay = loop.popup_settle = 0.0
    popup_checks = iter((False, False, True))
    loop._party_switch_popup_open = lambda frame, row: next(popup_checks)
    loop._party_summary_open = lambda frame: True

    confirmed = loop._tap_switch_confirm(loop.executor.switch_row_confirm_taps(3), row=3)

    assert confirmed is True
    assert bridge.taps == [
        (258, 562),
        (258, 562),
        (1272, 1016),
        (258, 562),
        (398, 653),
    ]


def test_switch_popup_ocr_reads_calibrated_button_crops(monkeypatch):
    """Clutter outside the buttons must not hide a visible row-3 popup."""
    from src.cv_bridge import ocr_utils

    perception = _FakePerception([])
    perception.ocr_enabled = True
    perception._get_ocr_reader = lambda: object()
    loop = ShadowLoop(bridge=_FakeBridge(), perception=perception)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # Row 3: select=(258,562), Switch in=(398,653), Cancel=(398,740).
    frame[653, 398] = 11
    frame[740, 398] = 22

    def fake_read(crop, reader, *, min_conf=0.0):
        del reader, min_conf
        values = set(np.unique(crop).tolist())
        if 11 in values:
            return "Switch in"
        if 22 in values:
            return "Cancel"
        return ""

    monkeypatch.setattr(ocr_utils, "read_text_lines", fake_read)
    assert loop._party_switch_popup_open(frame, row=3) is True

    frame[:] = 0
    assert loop._party_switch_popup_open(frame, row=3) is False


def test_dual_force_switch_first_attempt_uses_position_left():
    """Simultaneous double-faint: first send-in is Position left, not Switch in."""
    perception = _FakePerception([("FORCE_SWITCH", None)])
    perception.party_slots = [
        {"slot": 1, "hp": 0, "max_hp": 178, "alive": False},
        {"slot": 2, "hp": 0, "max_hp": 181, "alive": False},
        {"slot": 3, "hp": 150, "max_hp": 150, "alive": True},
        {"slot": 4, "hp": 202, "max_hp": 202, "alive": True},
    ]
    perception.party_species = {
        1: "sinistcha",
        2: "ceruledge",
        3: "ninetalesalola",
        4: "milotic",
    }
    tracker = LiveBattleTracker(battle_format="doubles", player_side="p1")
    tracker.load_player_team(
        {
            "pokemon": [
                {"species": "sinistcha", "max_hp": 178, "moves": ["matchagotcha"]},
                {"species": "ceruledge", "max_hp": 181, "moves": ["bitterblade"]},
                {"species": "ninetalesalola", "max_hp": 150, "moves": ["blizzard"]},
                {"species": "milotic", "max_hp": 202, "moves": ["muddywater"]},
            ]
        }
    )
    tracker.record_brought_ally(["sinistcha", "ceruledge", "ninetalesalola", "milotic"])
    tracker._seen_full_side = True
    bridge = _FakeBridge()
    loop = ShadowLoop(
        bridge=bridge,
        perception=perception,
        tracker=tracker,
        battle_format="doubles",
        execute_taps=True,
        stability_frames=1,
    )
    loop.tap_delay = loop.submenu_settle = loop.post_action_delay = loop.popup_settle = 0.0
    loop._dual_force_switch = True
    loop._force_switch_attempts = 0
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    perception.step()
    obs = loop.process_frame(frame)
    assert obs["force_switch"]["status"] == "switched"
    # Row 3 select, then Position left (380, 700) — not Switch in (398, 653).
    assert (258, 562) in bridge.taps
    assert (380, 700) in bridge.taps
    assert (398, 653) not in bridge.taps


def test_dual_force_switch_second_attempt_excludes_first_selection():
    """After Position left, the remaining prompt must select the other bench mon."""
    perception = _FakePerception([("FORCE_SWITCH", None), ("FORCE_SWITCH", None)])
    perception.party_slots = [
        {"slot": 1, "hp": 0, "max_hp": 178, "alive": False},
        {"slot": 2, "hp": 0, "max_hp": 181, "alive": False},
        {"slot": 3, "hp": 150, "max_hp": 150, "alive": True},
        {"slot": 4, "hp": 202, "max_hp": 202, "alive": True},
    ]
    perception.party_species = {
        1: "sinistcha",
        2: "ceruledge",
        3: "ninetalesalola",
        4: "incineroar",
    }
    tracker = LiveBattleTracker(battle_format="doubles", player_side="p1")
    tracker.load_player_team(
        {
            "pokemon": [
                {"species": "sinistcha", "max_hp": 178, "moves": ["matchagotcha"]},
                {"species": "ceruledge", "max_hp": 181, "moves": ["bitterblade"]},
                {"species": "ninetalesalola", "max_hp": 150, "moves": ["blizzard"]},
                {"species": "incineroar", "max_hp": 202, "moves": ["fakeout"]},
            ]
        }
    )
    tracker.record_brought_ally(["sinistcha", "ceruledge", "ninetalesalola", "incineroar"])
    tracker._seen_full_side = True
    bridge = _FakeBridge()
    loop = ShadowLoop(
        bridge=bridge,
        perception=perception,
        tracker=tracker,
        battle_format="doubles",
        execute_taps=True,
        stability_frames=1,
    )
    loop.tap_delay = loop.submenu_settle = loop.post_action_delay = loop.popup_settle = 0.0
    loop._dual_force_switch = True
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    perception.step()
    first = loop.process_frame(frame)
    perception.step()
    second = loop.process_frame(frame)

    assert first["force_switch"]["slot"] == 3
    assert "force_switch.position_left" in first["force_switch"]["taps"]
    assert second["force_switch"]["slot"] == 4
    assert "force_switch.switch_in" in second["force_switch"]["taps"]
    assert bridge.taps.count((258, 562)) == 1
    assert (258, 688) in bridge.taps


def test_persistent_title_screen_stops_active_deploy_without_finalizing(tmp_path):
    perception = _FakePerception([("TITLE_SCREEN", None)] * 3)
    deploy = DeploySession.create(
        tmp_path,
        battle_format="doubles",
        live=True,
        team_path="teams/champions_live_team.json",
        max_battles=5,
    )
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        deploy_session=deploy,
        execute_taps=True,
        save_screenshots=False,
    )
    loop._ensure_battle_started()
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    for _ in range(3):
        perception.step()
        obs = loop.process_frame(frame)

    assert obs["session"]["status"] == "session_interrupted"
    assert loop._stop_after_battles is True
    assert deploy.battles_completed == 0
    assert deploy.current_battle_dir is not None
    issues = (deploy.session_dir / "session_issues.jsonl").read_text(encoding="utf-8")
    assert '"category": "session_interrupted"' in issues


def test_force_switch_skips_reordered_active_row_via_sprite():
    # Party list reorders: an on-field mon (milotic) floats to row 1, so the static
    # brought-order mapping would wrongly pick it. Sprite reading must exclude it.
    tracker = LiveBattleTracker(battle_format="doubles", player_side="p1")
    tracker.load_player_team(
        {
            "pokemon": [
                {"species": "milotic", "max_hp": 202, "moves": ["muddywater"]},
                {"species": "ceruledge", "max_hp": 181, "moves": ["bitterblade"]},
                {"species": "ninetalesalola", "max_hp": 150, "moves": ["blizzard"]},
                {"species": "sinistcha", "max_hp": 178, "moves": ["matchagotcha"]},
            ]
        }
    )
    tracker.record_brought_ally(["milotic", "ceruledge", "ninetalesalola", "sinistcha"])
    tracker.update_from_perception(
        {
            "state": "TURN_DECISION",
            "battle_format": "doubles",
            "ocr": {
                "player_slot_a": {"species_id": "milotic", "hp": 202, "max_hp": 202},
                "player_slot_b": {"species_id": "ceruledge", "hp": 181, "max_hp": 181},
                "opp_slot_a": {"species_id": "incineroar", "hp_percent": 100.0},
                "opp_slot_b": {"species_id": "floetteeternal", "hp_percent": 100.0},
            },
        }
    )
    # One active fainted -> forced replacement; partner milotic still on-field.
    tracker.state.mons["p1b"].fainted = True
    tracker.state.mons["p1b"].active = False
    tracker.state.mons["p1b"].hp = 0
    tracker._seen_full_side = True
    perception = _FakePerception([("FORCE_SWITCH", None)])
    perception.party_slots = [
        {"slot": 1, "hp": 202, "max_hp": 202, "alive": True},   # milotic (ACTIVE)
        {"slot": 2, "hp": 0, "max_hp": 150, "alive": False},    # ninetales (fainted)
        {"slot": 3, "hp": 178, "max_hp": 178, "alive": True},   # sinistcha (bench)
    ]
    perception.party_species = {1: "milotic", 2: "ninetalesalola", 3: "sinistcha"}
    bridge = _FakeBridge()
    loop = ShadowLoop(
        bridge=bridge,
        perception=perception,
        tracker=tracker,
        battle_format="doubles",
        execute_taps=True,
        stability_frames=1,
    )
    loop.tap_delay = loop.submenu_settle = loop.post_action_delay = 0.0

    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    perception.step()
    obs = loop.process_frame(frame)

    # Must NOT pick row 1 (active milotic); picks row 3 (benched sinistcha).
    assert obs["force_switch"]["slot"] == 3
    assert bridge.taps[0] == (258, 562)


def test_force_switch_skips_outgoing_pivot_user_via_transition_latch():
    """Parting Shot's user remains unavailable until its replacement arrives."""
    tracker = LiveBattleTracker(battle_format="doubles", player_side="p1")
    tracker.load_player_team(
        {
            "pokemon": [
                {"species": "gyarados", "max_hp": 172, "moves": ["waterfall"]},
                {"species": "raichu", "max_hp": 137, "moves": ["thunderbolt"]},
                {"species": "sinistcha", "max_hp": 178, "moves": ["matchagotcha"]},
            ]
        }
    )
    tracker.record_brought_ally(["gyarados", "raichu", "sinistcha"])
    tracker.update_from_perception(
        {
            "state": "TURN_DECISION",
            "battle_format": "doubles",
            "ocr": {
                "player_slot_a": {"species_id": "gyarados", "hp": 172, "max_hp": 172},
                "player_slot_b": {"species_id": "raichu", "hp": 137, "max_hp": 137},
            },
        }
    )
    from src.cv_bridge.battle_log_parser import parse_string

    assert tracker.apply_log_event(parse_string("Gyarados went back to Clams!")) is True
    assert tracker.active_species_keys() == {"gyarados", "raichu"}

    perception = _FakePerception([])
    perception.party_slots = [
        {"slot": 1, "hp": 172, "max_hp": 172, "alive": True},
        {"slot": 2, "hp": 178, "max_hp": 178, "alive": True},
        {"slot": 3, "hp": 137, "max_hp": 137, "alive": True},
    ]
    perception.party_species = {1: "gyarados", 2: "sinistcha", 3: "raichu"}
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        tracker=tracker,
        battle_format="doubles",
        execute_taps=False,
    )

    obs = loop._on_force_switch(np.zeros((4, 4, 3), dtype=np.uint8))

    assert obs["slot"] == 2
    assert obs["alive"] == [2]


def test_initial_stable_move_selection_is_captured_once_in_shadow():
    """A brief command HUD can be the first observable decision in a battle."""
    perception = _FakePerception([("MOVE_SELECTION", None), ("MOVE_SELECTION", None)])
    adapter = _FakeShadowAdapter()
    calls = []
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        tracker=_seed_tracker(),
        policy=lambda _obs, _masks: (0, 0),
        shadow_lookahead=adapter,
        execute_taps=False,
        stability_frames=1,
    )
    loop._on_decision = lambda obs, masks: (  # type: ignore[method-assign]
        calls.append(1)
        or {"ca0": 0, "ca1": 0, "sent_taps": []}
    )
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    observations = []
    for _ in range(2):
        perception.step()
        observations.append(loop.process_frame(frame))

    assert observations[0]["decided"] is True
    assert observations[0]["decision"]["decision_index"] == 1
    assert observations[1]["decided"] is False
    assert len(calls) == 1


def test_manual_preview_selection_seeds_tracker_from_numbered_rows_only():
    """No-tap shadow must use the operator's final Bring-4 order, not the model pick."""
    perception = _FakePerception([("TEAM_PREVIEW", None)])
    perception.parse_team_preview = lambda _frame: {
        "ally_team": [
            "staraptor",
            "camerupt",
            "farigiraf",
            "kingambit",
            "blastoise",
            "vanilluxe",
        ],
        "enemy_team": ["pelipper", "archaludon"],
    }
    perception.set_own_team = lambda species: setattr(perception, "own_team_species", list(species))
    perception.read_manual_preview_selection = lambda _frame, expected=4: {
        "status": "ready",
        "required": expected,
        # Physical roster rows 3, 5, 4, 6 were numbered 1, 2, 3, 4 by the user.
        "slots": [3, 5, 4, 6],
        "selected": expected,
    }
    tracker = LiveBattleTracker(battle_format="doubles", player_side="p1")
    tracker.load_player_team(
        {
            "pokemon": [
                {"species": "staraptor", "max_hp": 185},
                {"species": "camerupt", "max_hp": 175},
                {"species": "farigiraf", "max_hp": 202},
                {"species": "kingambit", "max_hp": 175},
                {"species": "blastoise", "max_hp": 185},
                {"species": "vanilluxe", "max_hp": 175},
            ]
        }
    )
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        tracker=tracker,
        shadow_lookahead=_FakeShadowAdapter(),
        preview_policy=lambda _ally, _enemy: [1, 2, 3, 4],
        execute_taps=False,
        stability_frames=1,
    )

    result = loop._on_preview(np.zeros((4, 4, 3), dtype=np.uint8))

    assert result["recommended_brought"] == ["staraptor", "camerupt", "farigiraf", "kingambit"]
    assert result["manual_selection"]["slots"] == [3, 5, 4, 6]
    assert result["manual_selection"]["brought"] == [
        "farigiraf",
        "blastoise",
        "kingambit",
        "vanilluxe",
    ]
    assert result["brought"] == result["manual_selection"]["brought"]
    assert tracker.brought_ally == ["farigiraf", "blastoise", "kingambit", "vanilluxe"]


def test_preview_lead_contradiction_pauses_inference():
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=_FakePerception([]),
        tracker=_seed_tracker(),
        shadow_lookahead=_FakeShadowAdapter(),
        execute_taps=False,
    )
    loop._manual_preview_selection_captured = True
    loop._preview_expected_leads = {"farigiraf", "staraptor"}
    loop._preview_expected_lead_order = ("farigiraf", "staraptor")
    loop.tracker.record_brought_ally(["farigiraf", "staraptor", "camerupt", "kingambit"])

    assert loop._check_preview_lead_consistency(["blastoise"], source="fixture") is False
    assert loop._preview_roster_contradiction is not None
    assert loop._battle_issues[-1]["category"] == "preview_roster_contradiction"


def test_preview_lead_order_mismatch_pauses_even_when_species_set_matches():
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=_FakePerception([]),
        tracker=_seed_tracker(),
        execute_taps=False,
    )
    loop._preview_expected_leads = {"farigiraf", "staraptor"}
    loop._preview_expected_lead_order = ("farigiraf", "staraptor")
    assert loop._check_preview_lead_consistency(
        ["staraptor", "farigiraf"], source="fixture"
    ) is False
    assert loop._preview_roster_contradiction["order_mismatch"] is True


def test_replacement_is_checked_against_brought_roster_not_opening_leads():
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=_FakePerception([]),
        tracker=_seed_tracker(),
        shadow_lookahead=_FakeShadowAdapter(),
        execute_taps=False,
    )
    loop._preview_expected_leads = {"farigiraf", "staraptor"}
    loop._preview_expected_lead_order = ("farigiraf", "staraptor")
    loop.tracker.record_brought_ally(
        ["farigiraf", "staraptor", "camerupt", "kingambit"]
    )

    assert loop._check_preview_lead_consistency(
        ["farigiraf", "staraptor"], source="opening"
    ) is True
    assert loop._opening_leads_checked is True
    assert loop._check_preview_lead_consistency(
        ["camerupt"], source="replacement"
    ) is True
    assert loop._preview_roster_contradiction is None


def test_active_identity_change_rearms_after_missed_replacement():
    perception = _FakePerception([])
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        tracker=_seed_tracker(),
        shadow_lookahead=_FakeShadowAdapter(),
        execute_taps=False,
    )
    loop.turn_processed = True
    loop._seen_post_action = False
    loop._rearm_transition_seen = True
    loop._last_decision_observed_actives = ("gyarados", "", "azumarill", "heracross")
    perception.battle_data["opp_slot_a"] = {
        "species_id": "rotomwash",
        "hp_percent": 72.0,
        "hp_bar_present": True,
    }

    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    loop._maybe_rearm_from_active_board(frame)
    assert loop._seen_post_action is False
    loop._maybe_rearm_from_active_board(frame)

    assert loop._seen_post_action is True


def test_close_finalizes_known_outcome_once(tmp_path):
    deploy = DeploySession.create(
        tmp_path,
        battle_format="doubles",
        live=False,
        team_path="teams/live_profiles/mb_current_camerupt_room_v3.json",
        max_battles=1,
    )
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=_FakePerception([]),
        deploy_session=deploy,
        execute_taps=False,
    )
    loop._ensure_battle_started()
    loop._battle_progressed = True
    loop._battle_outcome = {
        "outcome": "win",
        "message": "You defeated Test!",
        "opponent": "Test",
        "source": "fixture",
    }

    loop.close()
    loop.close()

    assert deploy.battles_completed == 1
    meta = json.loads(
        (deploy.session_dir / "battles" / "battle_001" / "battle_meta.json").read_text(
            encoding="utf-8"
        )
    )
    assert meta["finalization_status"] == "shutdown_recovered"
    assert meta["boundary_reason"] == "shutdown"


def test_manual_preview_selection_is_polled_until_final_badges():
    perception = _FakePerception([("TEAM_PREVIEW", None), ("TEAM_PREVIEW", None)])
    perception.parse_team_preview = lambda _frame: {
        "ally_team": ["staraptor", "camerupt", "farigiraf", "kingambit", "blastoise", "vanilluxe"],
        "enemy_team": [],
    }
    perception.set_own_team = lambda species: setattr(perception, "own_team_species", list(species))
    reads = iter(
        [
            {"status": "pending", "required": 4, "selected": 0},
            {"status": "ready", "required": 4, "selected": 4, "slots": [3, 5, 4, 6]},
        ]
    )
    perception.read_manual_preview_selection = lambda _frame, expected=4: next(reads)
    tracker = LiveBattleTracker(battle_format="doubles", player_side="p1")
    tracker.load_player_team(
        {"pokemon": [{"species": s, "max_hp": 100} for s in [
            "staraptor", "camerupt", "farigiraf", "kingambit", "blastoise", "vanilluxe"
        ]]}
    )
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        tracker=tracker,
        shadow_lookahead=_FakeShadowAdapter(),
        preview_policy=lambda _ally, _enemy: [1, 2, 3, 4],
        execute_taps=False,
        stability_frames=1,
    )
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    perception.step()
    first = loop.process_frame(frame)
    perception.step()
    second = loop.process_frame(frame)

    assert first["preview"]["manual_selection"]["status"] == "pending"
    assert second["preview_selection"]["status"] == "ready"
    assert tracker.brought_ally == ["farigiraf", "blastoise", "kingambit", "vanilluxe"]


def test_manual_preview_selection_latches_on_unstable_preview_frame():
    """A valid 4/4 frame is captured before the preview state is stable again."""
    perception = _FakePerception([("TEAM_PREVIEW", None)])
    perception.read_manual_preview_selection = lambda _frame, expected=4: {
        "status": "ready",
        "required": expected,
        "selected": expected,
        "slots": [3, 5, 4, 6],
    }
    tracker = LiveBattleTracker(battle_format="doubles", player_side="p1")
    roster = ["staraptor", "camerupt", "farigiraf", "kingambit", "blastoise", "vanilluxe"]
    tracker.load_player_team({"pokemon": [{"species": s, "max_hp": 100} for s in roster]})
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        tracker=tracker,
        shadow_lookahead=_FakeShadowAdapter(),
        execute_taps=False,
        stability_frames=2,
    )
    loop.preview_processed = True
    loop._manual_preview_required = True
    loop._preview_ally_resolved = roster
    loop._streak_state = "UNKNOWN"
    loop._streak_count = 1

    perception.step()
    observation = loop.process_frame(np.zeros((4, 4, 3), dtype=np.uint8))

    assert observation["stable"] is False
    assert observation["preview_selection"]["status"] == "ready"
    assert loop._manual_preview_selection_captured is True
    assert tracker.brought_ally == ["farigiraf", "blastoise", "kingambit", "vanilluxe"]


def test_manual_preview_reconciles_later_badge_permutation_before_boundary():
    """The first complete 4/4 read is provisional, not an irreversible latch."""
    perception = _FakePerception([])
    reads = iter(
        [
            {"status": "ready", "required": 4, "selected": 4, "slots": [1, 3, 2, 6], "layout": "pre_confirm"},
            {"status": "ready", "required": 4, "selected": 4, "slots": [1, 3, 2, 4], "layout": "standing_by"},
        ]
    )
    perception.read_manual_preview_selection = lambda _frame, expected=4: next(reads)
    tracker = LiveBattleTracker(battle_format="doubles", player_side="p1")
    roster = ["staraptor", "camerupt", "farigiraf", "kingambit", "blastoise", "vanilluxe"]
    tracker.load_player_team({"pokemon": [{"species": s, "max_hp": 100} for s in roster]})
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        tracker=tracker,
        shadow_lookahead=_FakeShadowAdapter(),
        execute_taps=False,
    )
    loop._preview_ally_resolved = roster
    first = loop._try_capture_manual_preview_selection(np.zeros((4, 4, 3), dtype=np.uint8))
    second = loop._try_capture_manual_preview_selection(np.zeros((4, 4, 3), dtype=np.uint8))
    final = loop._finalize_manual_preview_selection()

    assert first["provisional"] is True
    assert second["slots"] == [1, 3, 2, 4]
    assert tracker.brought_ally == ["staraptor", "farigiraf", "camerupt", "kingambit"]
    assert tracker.state.brought_species["p1"] == {
        "staraptor",
        "farigiraf",
        "camerupt",
        "kingambit",
    }
    assert final["final"] is True
    assert final["provisional"] is False


def test_unresolved_final_preview_does_not_finalize_stale_provisional_roster():
    """A visible deselection after 4/4 must fail closed at the boundary."""
    perception = _FakePerception(
        [("TEAM_PREVIEW", None), ("TEAM_PREVIEW", None), ("LOADING", None)]
    )
    perception.parse_team_preview = lambda _frame: {
        "ally_team": [
            "staraptor",
            "camerupt",
            "farigiraf",
            "kingambit",
            "blastoise",
            "vanilluxe",
        ],
        "enemy_team": [],
    }
    perception.set_own_team = lambda species: setattr(
        perception, "own_team_species", list(species)
    )
    reads = iter(
        [
            {
                "status": "ready",
                "required": 4,
                "selected": 4,
                "slots": [1, 3, 2, 4],
            },
            {
                "status": "pending",
                "required": 4,
                "selected": 3,
                "counter": {"selected": 3, "required": 4},
                "rows": [],
            },
        ]
    )
    perception.read_manual_preview_selection = lambda _frame, expected=4: next(reads)
    tracker = LiveBattleTracker(battle_format="doubles", player_side="p1")
    roster = ["staraptor", "camerupt", "farigiraf", "kingambit", "blastoise", "vanilluxe"]
    tracker.load_player_team({"pokemon": [{"species": s, "max_hp": 100} for s in roster]})
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        tracker=tracker,
        shadow_lookahead=_FakeShadowAdapter(),
        preview_policy=lambda _ally, _enemy: [1, 2, 3, 4],
        execute_taps=False,
        stability_frames=1,
    )
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    for _ in range(3):
        perception.step()
        observation = loop.process_frame(frame)

    assert observation["preview_selection"]["reason"] == "final_preview_selection_unresolved"
    assert loop._manual_preview_selection_unresolved_final is not None
    assert loop._manual_preview_selection["provisional"] is True
    assert loop._finalize_manual_preview_selection() is None


def test_pending_replacement_skips_complete_loop_decision_until_confirmed():
    """A first replacement HUD read must not create a packet for the old mon."""
    perception = _FakePerception(
        [("TURN_DECISION", None), ("TURN_DECISION", None)]
    )
    perception.battle_data["opp_slot_a"] = {
        "species_id": "sinistcha",
        "hp_percent": 100.0,
        "hp_bar_present": True,
    }
    tracker = _seed_tracker()
    assert tracker.apply_log_event(
        parse_string("The opposing Azumarill went back to Trainer!")
    )
    calls = []
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        tracker=tracker,
        policy=lambda _obs, _masks: (calls.append(1) or (0, 0)),
        execute_taps=False,
        stability_frames=1,
    )
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    perception.step()
    first = loop.process_frame(frame)
    perception.step()
    second = loop.process_frame(frame)

    assert first["decision"]["skipped"] == "awaiting_replacement"
    assert first["decided"] is not True
    assert calls == [1]
    assert second["decided"] is True
    assert tracker.state.mons["p2a"].species == "sinistcha"


def test_team_preview_is_hard_boundary_and_resets_mega_and_decision_state(tmp_path):
    perception = _FakePerception(
        [("TEAM_PREVIEW", None), ("TEAM_PREVIEW", None)]
    )
    perception.parse_team_preview = lambda _frame: {"ally_team": [], "enemy_team": []}
    deploy = DeploySession.create(
        tmp_path,
        battle_format="doubles",
        live=False,
        team_path="teams/live_profiles/mb_current_camerupt_room_v3.json",
        max_battles=5,
    )
    tracker = LiveBattleTracker(battle_format="doubles", player_side="p1")
    tracker.load_player_team(
        {
            "pokemon": [
                {"species": "camerupt", "max_hp": 175, "mega": True, "moves": ["protect"]},
                {"species": "blastoise", "max_hp": 185, "moves": ["protect"]},
            ]
        }
    )
    adapter = _FakeShadowAdapter()
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        tracker=tracker,
        shadow_lookahead=adapter,
        deploy_session=deploy,
        execute_taps=False,
        stability_frames=1,
    )
    loop._observe_preview = lambda _frame: {"skipped": "test"}  # type: ignore[method-assign]
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    perception.step()
    first = loop.process_frame(frame)
    assert "battle_boundary" not in first
    assert deploy.current_battle_dir is not None
    assert deploy.current_battle_dir.name == "battle_001"

    # Simulate the state that would otherwise leak when RESULTS was sampled for
    # only one frame.  Preserve an actual win so outcome attribution is tested.
    loop._decision_index = 3
    loop.turn_processed = True
    loop._battle_outcome = {
        "outcome": "win",
        "message": "You defeated Test!",
        "opponent": "Test",
        "source": "battle_log",
    }
    tracker.record_brought_ally(["camerupt", "blastoise"])
    tracker.state.team_mega_used["p1"] = True
    for mon in tracker.state.mons.values():
        if mon.species == "camerupt":
            mon.mega = True
            mon.can_mega = False
    loop._battle_context_active = True

    perception.step()
    boundary = loop.process_frame(frame)

    assert boundary["battle_boundary"]["status"] == "boundary_finalized"
    assert boundary["battle_boundary"]["meta"]["outcome"] == "win"
    assert boundary["battle_boundary"]["meta"]["finalization_status"] == "boundary_recovered"
    assert deploy.battles_completed == 1
    assert deploy.current_battle_dir is not None
    assert deploy.current_battle_dir.name == "battle_002"
    assert loop._decision_index == 0
    assert tracker.state.team_mega_used["p1"] is False

    tracker.record_brought_ally(["camerupt", "blastoise"])
    camerupt = next(mon for mon in tracker.state.mons.values() if mon.species == "camerupt")
    assert camerupt.can_mega is True
    assert adapter.reset_count == 1

    battle_meta = json.loads(
        (deploy.session_dir / "battles" / "battle_001" / "battle_meta.json").read_text(
            encoding="utf-8"
        )
    )
    assert battle_meta["outcome"] == "win"
    assert battle_meta["boundary_reason"] == "new_team_preview"


def test_results_screen_finalizes_only_once_until_stable_exit(tmp_path):
    perception = _FakePerception([("RESULTS", None)] * 3 + [("LOADING", None)])
    bridge = _FakeBridge()
    deploy = DeploySession.create(
        tmp_path,
        battle_format="doubles",
        live=True,
        team_path="teams/champions_live_team.json",
        max_battles=5,
    )
    loop = ShadowLoop(
        bridge=bridge,
        perception=perception,
        deploy_session=deploy,
        execute_taps=True,
        stability_frames=1,
    )
    loop.tap_delay = loop.post_action_delay = 0.0
    loop._ensure_battle_started()
    loop._battle_outcome = {
        "outcome": "win",
        "message": "You defeated Test!",
        "opponent": "Test",
        "source": "battle_log",
    }
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    observations = []
    for _ in range(3):
        perception.step()
        observations.append(loop.process_frame(frame))

    assert "results" in observations[0]
    assert all("results" not in obs for obs in observations[1:])
    assert deploy.battles_completed == 1
    assert len(bridge.taps) == 1
    battle_log = deploy.session_dir / "battles" / "battle_001" / "battle_log.jsonl"
    records = [json.loads(line) for line in battle_log.read_text(encoding="utf-8").splitlines()]
    assert sum(row.get("kind") == "battle_end" for row in records) == 1

    perception.step()
    loop.process_frame(frame)
    assert loop._results_handled is False


def test_results_without_outcome_is_finalized_as_unknown_not_loss(tmp_path):
    perception = _FakePerception([("RESULTS", None)])
    deploy = DeploySession.create(
        tmp_path,
        battle_format="doubles",
        live=False,
        team_path="teams/live_profiles/mb_current_camerupt_room_v3.json",
        max_battles=1,
    )
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        deploy_session=deploy,
        execute_taps=False,
        stability_frames=1,
    )
    loop._ensure_battle_started()
    perception.step()
    observation = loop.process_frame(np.zeros((4, 4, 3), dtype=np.uint8))

    assert observation["results"]["meta"]["outcome"] == "unknown"
    assert observation["results"]["meta"]["outcome_source"] == "unresolved"
    assert observation["results"]["meta"]["outcome_known"] is False
    battle_meta = json.loads(
        (deploy.session_dir / "battles" / "battle_001" / "battle_meta.json").read_text(
            encoding="utf-8"
        )
    )
    assert battle_meta["outcome"] == "unknown"
    assert battle_meta["outcome_known"] is False


def test_phased_switch_taps_live_row_for_target_species():
    # Voluntary switch: the model picks bench index 3 (sinistcha), but the live
    # party list has reordered so sinistcha is now on row 2. The phased executor
    # must open the party, read the sprites, and tap row 2 -- not the stale row 3.
    tracker = LiveBattleTracker(battle_format="doubles", player_side="p1")
    tracker.state.team_roster = {
        "p1": ["milotic", "ninetalesalola", "sinistcha", "ceruledge", "incineroar", "floetteeternal"]
    }
    perception = _FakePerception([("TURN_DECISION", None)])
    perception.party_species = {1: "milotic", 2: "sinistcha", 3: "ninetalesalola"}
    bridge = _FakeBridge()
    loop = ShadowLoop(
        bridge=bridge,
        perception=perception,
        tracker=tracker,
        battle_format="doubles",
        execute_taps=True,
    )
    loop.tap_delay = loop.submenu_settle = loop.post_action_delay = 0.0

    labels = loop._execute_switch_phase(bench_slot=3, slot=0)

    assert "switch.open" in labels[0]
    assert (258, 436) in bridge.taps  # force_switch.slot_2 (sinistcha's live row)
    assert (258, 562) not in bridge.taps  # stale brought-order row 3 must NOT be tapped
    assert tracker._pending_commanded_switches == {"a": "sinistcha"}


def test_unconfirmed_voluntary_switch_is_not_committed_to_tracker():
    tracker = LiveBattleTracker(battle_format="doubles", player_side="p1")
    tracker.state.team_roster = {"p1": ["incineroar", "sinistcha"]}
    tracker.record_brought_ally(["incineroar", "sinistcha"])
    perception = _FakePerception([])
    perception.party_species = {2: "sinistcha"}
    bridge = _FakeBridge()
    loop = ShadowLoop(
        bridge=bridge,
        perception=perception,
        tracker=tracker,
        battle_format="doubles",
        execute_taps=True,
    )
    loop.tap_delay = loop.submenu_settle = loop.party_settle = 0.0
    loop._tap_switch_confirm = lambda confirm, *, row: False

    loop._execute_switch_phase(bench_slot=2, slot=0, suffix="a")

    assert tracker._pending_commanded_switches == {}


def test_three_same_turn_no_tap_redecisions_infer_one_input_timeout():
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=_FakePerception([]),
        execute_taps=True,
    )
    loop._decision_index = 9

    for _ in range(loop._max_turn_recover_attempts + 2):
        loop._track_no_tap_redecision(advance=False, sent_taps=[])

    assert loop._input_timeout_count == 1
    assert loop._no_tap_timeout_recorded is True
    assert loop._battle_issues[-1]["category"] == "input_timeout"
    assert loop._battle_issues[-1]["source"] == "same_turn_no_tap"

    # A genuine new turn rearms the detector without incrementing it.
    loop._track_no_tap_redecision(advance=True, sent_taps=[])
    assert loop._no_tap_redecision_streak == 0
    assert loop._no_tap_timeout_recorded is False


def test_same_turn_redecision_does_not_double_push_trajectory():
    # Recovery can clear the turn gate and re-decide the SAME turn without the state
    # ever leaving TURN_DECISION. That re-decision must not push a duplicate frame
    # into the rolling trajectory history (training appends once per game turn).
    calls = []

    def policy(obs, masks):
        calls.append(1)
        return (0, 0)  # pass / pass

    perception = _FakePerception([("TURN_DECISION", None), ("TURN_DECISION", None)])
    tracker = _seed_tracker()
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        tracker=tracker,
        policy=policy,
        battle_format="doubles",
    )
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    perception.step()
    loop.process_frame(frame)
    assert len(tracker._history) == 1

    # Simulate recovery re-opening the gate for the same turn (state unchanged).
    loop.turn_processed = False
    perception.step()
    loop.process_frame(frame)
    assert len(calls) == 2  # decided again
    assert len(tracker._history) == 1  # but no duplicate trajectory frame


def test_search_shadow_waits_for_battle_event_before_rearming_manual_turn():
    class RankedPolicy:
        def __init__(self):
            self.calls = 0

        @staticmethod
        def _pair(masks):
            a = int(np.flatnonzero(masks["slot_a"])[0])
            b = int(np.flatnonzero(masks["slot_b"])[0])
            return a, b

        def __call__(self, _obs, masks):
            self.calls += 1
            return self._pair(masks)

        def rank_joint_actions(self, _obs, masks, *, top_k):
            a, b = self._pair(masks)
            return [JointActionSelection(a, b, 0.0, 1)]

    script = [
        ("TURN_DECISION", None),
        ("MOVE_SELECTION", None),
        ("TURN_DECISION", None),
        ("ANIMATION", "Gyarados used Waterfall!"),
        ("TURN_DECISION", None),
    ]
    perception = _FakePerception(script)
    tracker = _seed_tracker()
    policy = RankedPolicy()
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        tracker=tracker,
        policy=policy,
        shadow_lookahead=LiveShadowLookahead(),
        battle_format="doubles",
        execute_taps=False,
        stability_frames=1,
    )
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    observations = []
    for _ in script:
        perception.step()
        observations.append(loop.process_frame(frame))

    assert observations[0]["decided"] is True
    assert observations[1]["decided"] is False
    assert observations[2]["decided"] is False
    assert observations[4]["decided"] is True
    assert policy.calls == 2
    assert len(tracker._history) == 2


def test_search_shadow_uses_rearmed_move_list_when_command_hud_was_missed():
    class RankedPolicy:
        def __init__(self):
            self.calls = 0

        @staticmethod
        def _pair(masks):
            return tuple(int(np.flatnonzero(masks[key])[0]) for key in ("slot_a", "slot_b"))

        def __call__(self, _obs, masks):
            self.calls += 1
            return self._pair(masks)

        def rank_joint_actions(self, _obs, masks, *, top_k):
            a, b = self._pair(masks)
            return [JointActionSelection(a, b, 0.0, 1)]

    script = [
        ("TURN_DECISION", None),
        ("ANIMATION", "Gyarados used Waterfall!"),
        ("MOVE_SELECTION", None),
    ]
    perception = _FakePerception(script)
    policy = RankedPolicy()
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        tracker=_seed_tracker(),
        policy=policy,
        shadow_lookahead=LiveShadowLookahead(),
        battle_format="doubles",
        execute_taps=False,
        stability_frames=1,
    )
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    observations = []
    for _ in script:
        perception.step()
        observations.append(loop.process_frame(frame))

    assert observations[0]["decided"] is True
    assert observations[2]["decided"] is True
    assert policy.calls == 2
    assert len(loop.tracker._history) == 2


def test_force_switch_shadow_observation_never_times_out_or_commits():
    perception = _FakePerception([])
    perception.party_slots = [
        {"slot": 1, "hp": 0, "max_hp": 172, "alive": False},
        {"slot": 2, "hp": 178, "max_hp": 178, "alive": True},
    ]
    tracker = _seed_tracker()
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        tracker=tracker,
        battle_format="doubles",
        execute_taps=False,
    )
    committed = []
    tracker.record_committed_switch = lambda *args: committed.append(args)
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    first = loop._on_force_switch(frame)
    repeats = [loop._on_force_switch(frame) for _ in range(5)]

    assert first["status"] == "dry_run"
    assert all(row["status"] == "shadow_observe_repeat" for row in repeats)
    assert loop._force_switch_attempts == 0
    assert loop._input_timeout_count == 0
    assert committed == []


def test_log_line_applied_once_per_window_despite_flicker():
    # At the higher frame rate a line is re-OCR'd many frames and can flicker out
    # and back; a stat boost must be applied exactly once per post-action window.
    script = [
        ("ANIMATION", "Gyarados's Attack rose!"),
        ("ANIMATION", None),
        ("ANIMATION", "Gyarados's Attack rose!"),
    ]
    loop, tracker = _run(script, track_log=True)
    assert tracker.state.mons["p1a"].boosts.get("atk") == 1


def test_force_switch_no_alive_does_not_tap():
    perception = _FakePerception([("FORCE_SWITCH", None)])
    perception.party_slots = [{"slot": 1, "hp": 0, "max_hp": 137, "alive": False}]
    bridge = _FakeBridge()
    tracker = _seed_tracker()
    tracker.battle_format = "singles"
    _mark_needs_force_switch(tracker)
    loop = ShadowLoop(
        bridge=bridge,
        perception=perception,
        tracker=tracker,
        battle_format="singles",
        execute_taps=True,
        stability_frames=1,
    )
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    perception.step()
    obs = loop.process_frame(frame)
    assert obs["force_switch"]["status"] == "no_alive_slots"
    assert bridge.taps == []


def test_force_switch_respects_attempt_cap():
    perception = _FakePerception([("FORCE_SWITCH", None)] * 10)
    perception.party_slots = [
        {"slot": 1, "hp": 0, "max_hp": 137, "alive": False},
        {"slot": 2, "hp": 186, "max_hp": 186, "alive": True},
    ]
    bridge = _FakeBridge()
    tracker = _seed_tracker()
    tracker.battle_format = "singles"
    _mark_needs_force_switch(tracker)
    loop = ShadowLoop(
        bridge=bridge,
        perception=perception,
        tracker=tracker,
        battle_format="singles",
        execute_taps=True,
        stability_frames=1,
    )
    loop.tap_delay = loop.submenu_settle = loop.post_action_delay = 0.0
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    for _ in range(10):
        perception.step()
        loop.process_frame(frame)
    # With popup perception unavailable, the legacy optimistic confirmation path
    # still respects the global retry cap.
    assert bridge.taps.count((258, 436)) == loop._max_force_switch_attempts


def test_unconfirmed_force_switch_counts_one_control_timeout(tmp_path):
    perception = _FakePerception([("FORCE_SWITCH", None)] * 3)
    perception.party_slots = [
        {"slot": 1, "hp": 0, "max_hp": 137, "alive": False},
        {"slot": 2, "hp": 186, "max_hp": 186, "alive": True},
    ]
    perception.ocr_enabled = True
    perception._get_ocr_reader = lambda: object()
    tracker = _seed_tracker()
    tracker.battle_format = "singles"
    _mark_needs_force_switch(tracker)
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        tracker=tracker,
        battle_format="singles",
        execute_taps=True,
        save_battle_log=True,
        stability_frames=1,
    )
    loop._battle_log_path_override = tmp_path / "battle_log.jsonl"
    loop.tap_delay = loop.popup_settle = loop.post_action_delay = 0.0
    loop._party_switch_popup_open = lambda frame, row: False
    loop._party_summary_open = lambda frame: False
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    for _ in range(3):
        perception.step()
        observation = loop.process_frame(frame)

    assert observation["force_switch"]["status"] == "exhausted"
    assert loop._input_timeout_count == 1
    assert [issue["category"] for issue in loop._battle_issues].count("input_timeout") == 1
    records = [
        json.loads(line)
        for line in (tmp_path / "battle_log.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    notices = [row for row in records if row.get("notice") == "force_switch_timeout"]
    assert len(notices) == 1


def test_force_switch_rejected_row_falls_back_to_another_living_row():
    perception = _FakePerception([])
    perception.party_slots = [
        {"slot": 1, "hp": 27, "max_hp": 150, "alive": True},
        {"slot": 2, "hp": 138, "max_hp": 178, "alive": True},
        {"slot": 3, "hp": 0, "max_hp": 181, "alive": False},
        {"slot": 4, "hp": 202, "max_hp": 202, "alive": True},
    ]
    bridge = _FakeBridge()
    loop = ShadowLoop(
        bridge=bridge,
        perception=perception,
        tracker=LiveBattleTracker(battle_format="doubles", player_side="p1"),
        battle_format="doubles",
        execute_taps=True,
    )
    loop.tap_delay = loop.post_action_delay = 0.0
    confirmations = iter((False, True))
    loop._tap_switch_confirm = lambda taps, row: next(confirmations)
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    first = loop._on_force_switch(frame)
    second = loop._on_force_switch(frame)

    assert first["slot"] == 1
    assert first["status"] == "confirmation_unverified"
    assert second["slot"] == 2
    assert second["status"] == "switched"
    assert second["rejected_rows"] == [1]


def test_voluntary_party_screen_dismisses_instead_of_auto_switch():
    """Party UI with all actives alive is voluntary — Back, not Switch in."""
    perception = _FakePerception([("FORCE_SWITCH", None), ("FORCE_SWITCH", None)])
    perception.party_slots = [
        {"slot": 1, "hp": 178, "max_hp": 178, "alive": True},
        {"slot": 2, "hp": 150, "max_hp": 150, "alive": True},
        {"slot": 3, "hp": 181, "max_hp": 181, "alive": True},
        {"slot": 4, "hp": 202, "max_hp": 202, "alive": True},
    ]
    tracker = LiveBattleTracker(battle_format="doubles", player_side="p1")
    tracker.load_player_team(
        {
            "pokemon": [
                {"species": "sinistcha", "max_hp": 178, "moves": ["matchagotcha"]},
                {"species": "ninetalesalola", "max_hp": 150, "moves": ["blizzard"]},
                {"species": "ceruledge", "max_hp": 181, "moves": ["bitterblade"]},
                {"species": "incineroar", "max_hp": 202, "moves": ["flareblitz"]},
            ]
        }
    )
    tracker.update_from_perception(
        {
            "state": "TURN_DECISION",
            "battle_format": "doubles",
            "ocr": {
                "player_slot_a": {"species_id": "sinistcha", "hp": 178, "max_hp": 178},
                "player_slot_b": {"species_id": "ninetalesalola", "hp": 150, "max_hp": 150},
                "opp_slot_a": {"species_id": "raichu", "hp_percent": 49.0},
            },
        }
    )
    assert tracker.needs_force_switch() is False
    bridge = _FakeBridge()
    loop = ShadowLoop(
        bridge=bridge,
        perception=perception,
        tracker=tracker,
        battle_format="doubles",
        execute_taps=True,
        stability_frames=1,
    )
    loop.tap_delay = loop.submenu_settle = loop.post_action_delay = 0.0
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    perception.step()
    obs = loop.process_frame(frame)
    assert obs["force_switch"]["status"] == "dismissed_voluntary"
    assert obs["force_switch"]["taps"] == ["switch.back"]
    # Back button, not a row / Switch-in confirm.
    assert bridge.taps == [(1827, 1017)]


def test_party_screen_0hp_active_is_force_switch_not_dismiss():
    """Missed faint log: party list shows 0 HP on an active — must replace, not Back."""
    perception = _FakePerception([("FORCE_SWITCH", None)])
    # Sinistcha (178) is fainted on the party list; others alive.
    perception.party_slots = [
        {"slot": 1, "hp": 0, "max_hp": 178, "alive": False},
        {"slot": 2, "hp": 181, "max_hp": 181, "alive": True},
        {"slot": 3, "hp": 150, "max_hp": 150, "alive": True},
        {"slot": 4, "hp": 202, "max_hp": 202, "alive": True},
    ]
    perception.party_species = {
        1: "sinistcha",
        2: "ceruledge",
        3: "ninetalesalola",
        4: "incineroar",
    }
    tracker = LiveBattleTracker(battle_format="doubles", player_side="p1")
    tracker.load_player_team(
        {
            "pokemon": [
                {"species": "sinistcha", "max_hp": 178, "moves": ["matchagotcha"]},
                {"species": "ceruledge", "max_hp": 181, "moves": ["bitterblade"]},
                {"species": "ninetalesalola", "max_hp": 150, "moves": ["blizzard"]},
                {"species": "incineroar", "max_hp": 202, "moves": ["flareblitz"]},
            ]
        }
    )
    tracker.record_brought_ally(["sinistcha", "ceruledge", "ninetalesalola", "incineroar"])
    tracker.update_from_perception(
        {
            "state": "TURN_DECISION",
            "battle_format": "doubles",
            "ocr": {
                # Tracker still thinks Sinistcha is alive (missed faint log).
                "player_slot_a": {"species_id": "sinistcha", "hp": 178, "max_hp": 178},
                "player_slot_b": {"species_id": "ceruledge", "hp": 181, "max_hp": 181},
            },
        }
    )
    assert tracker.needs_force_switch() is False
    bridge = _FakeBridge()
    loop = ShadowLoop(
        bridge=bridge,
        perception=perception,
        tracker=tracker,
        battle_format="doubles",
        execute_taps=True,
        stability_frames=1,
    )
    loop.tap_delay = loop.submenu_settle = loop.post_action_delay = 0.0
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    perception.step()
    obs = loop.process_frame(frame)
    assert tracker.state.mons["p1a"].fainted is True
    assert tracker.needs_force_switch() is True
    assert obs["force_switch"]["status"] in {"switched", "dry_run"}
    # Must not tap Back.
    assert (1827, 1017) not in bridge.taps
    # Picks a living non-active row (ninetales or incineroar), not ceruledge.
    assert obs["force_switch"]["slot"] in {3, 4}


def test_ability_popup_reveals_ability():
    perception = _FakePerception([("ANIMATION", None)])
    perception.popups = ["Gyarados's Intimidate"]
    tracker = _seed_tracker()
    loop = ShadowLoop(bridge=_FakeBridge(), perception=perception, tracker=tracker)
    loop._track_log = True  # post-action window (animations only follow a move)
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    perception.step()
    obs = loop.process_frame(frame)
    assert obs["popups"][0]["subtype"] == "ability"
    assert tracker.state.mons["p1a"].ability == "intimidate"
    assert tracker.state.mons["p1a"].ability_revealed


def test_item_popup_reveals_opponent_item_by_species():
    perception = _FakePerception([("ANIMATION", None)])
    perception.popups = ["Azumarill's Sitrus Berry"]
    tracker = _seed_tracker()
    loop = ShadowLoop(bridge=_FakeBridge(), perception=perception, tracker=tracker)
    loop._track_log = True  # post-action window (animations only follow a move)
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    perception.step()
    obs = loop.process_frame(frame)
    assert obs["popups"][0]["subtype"] == "item"
    # Azumarill is the active opponent (p2a) in the seeded tracker.
    assert tracker.state.mons["p2a"].item == "sitrusberry"
    assert tracker.state.mons["p2a"].item_revealed


def test_popup_processed_once_while_it_lingers():
    perception = _FakePerception([("ANIMATION", None), ("ANIMATION", None)])
    perception.popups = ["Gyarados's Intimidate"]
    loop = ShadowLoop(bridge=_FakeBridge(), perception=perception, tracker=_seed_tracker())
    loop._track_log = True  # post-action window (animations only follow a move)
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    perception.step()
    first = loop.process_frame(frame)
    perception.step()
    second = loop.process_frame(frame)
    assert "popups" in first
    assert "popups" not in second  # same banner still on screen -> not re-fired


def test_visible_log_state_is_processed_even_when_window_unarmed():
    # Animation states expose the real log box, so important lines are processed
    # even if a menu flicker previously cleared the post-action window flag.
    perception = _FakePerception([("ANIMATION", "The opposing Azumarill fainted!")])
    tracker = _seed_tracker()
    loop = ShadowLoop(bridge=_FakeBridge(), perception=perception, tracker=tracker)
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    perception.step()
    obs = loop.process_frame(frame)
    assert obs["track_log"] is False
    assert obs["log_text"] == "The opposing Azumarill fainted!"
    assert tracker.state.mons["p2a"].fainted is True


def test_rank_up_reward_is_closed_without_finalizing_battle():
    perception = _FakePerception([("RANK_UP_REWARD", None)])
    bridge = _FakeBridge()
    loop = ShadowLoop(
        bridge=bridge,
        perception=perception,
        tracker=_seed_tracker(),
        execute_taps=True,
    )
    loop.tap_delay = loop.post_action_delay = 0.0
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    perception.step()

    obs = loop.process_frame(frame)

    close = loop.executor.coords["shared"]["post_battle"]["rank_up_reward_close"]
    assert bridge.taps == [tuple(close)]
    assert obs["post_battle_modal"] == {
        "status": "close_sent",
        "modal": "rank_up_reward",
        "attempt": 1,
        "executed": True,
    }
    assert loop._results_handled is False


def test_decision_point_closes_log_window():
    # A fresh decision point ends the previous turn's window (timer overlaps log box).
    perception = _FakePerception([("TURN_DECISION", "ignored 06:48")])
    loop = ShadowLoop(bridge=_FakeBridge(), perception=perception, tracker=_seed_tracker())
    loop._track_log = True
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    perception.step()
    obs = loop.process_frame(frame)
    assert obs["track_log"] is False
    assert obs["log_text"] is None


def test_screenshots_saved_at_interval_with_jsonl(tmp_path):
    script = [("ANIMATION", "Gyarados's Attack rose!")]
    perception = _FakePerception(script)
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        tracker=_seed_tracker(),
        save_screenshots=True,
        screenshot_dir=tmp_path,
        screenshot_interval=0.0,  # save every iteration
    )
    loop._track_log = True  # post-action window (animations only follow a move)
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    perception.step()
    obs = loop.process_frame(frame)
    loop._save_screenshot(frame, obs)

    pngs = list(tmp_path.glob("*.png"))
    assert len(pngs) == 1
    jsonl = tmp_path / "shadow_log.jsonl"
    assert jsonl.exists()
    line = json.loads(jsonl.read_text().strip())
    assert line["state"] == "ANIMATION"
    assert line["log_text"] == "Gyarados's Attack rose!"
    assert line["event"]["type"] == "stat_boost"


def test_battle_log_saved_without_screenshots(tmp_path):
    """Every OCR'd log line is persisted to battle_log.jsonl, independent of screenshots."""
    script = [("ANIMATION", "Gyarados's Attack rose!")]
    perception = _FakePerception(script)
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        tracker=_seed_tracker(),
        save_screenshots=False,
        save_battle_log=True,
        screenshot_dir=tmp_path,
    )
    loop._ensure_battle_log_session()
    loop._track_log = True
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    perception.step()
    loop.process_frame(frame)

    assert not list(tmp_path.glob("*.png"))
    log_path = tmp_path / "battle_log.jsonl"
    assert log_path.exists()
    lines = [json.loads(row) for row in log_path.read_text().strip().splitlines()]
    assert lines[0]["kind"] == "session_start"
    assert lines[1]["kind"] == "log"
    assert lines[1]["text"] == "Gyarados's Attack rose!"
    assert lines[1]["event"]["type"] == "stat_boost"
    assert lines[1]["applied"] is True


def test_authoritative_decision_and_sent_taps_are_saved(tmp_path):
    perception = _FakePerception([("TURN_DECISION", None)])
    bridge = _FakeBridge()
    loop = ShadowLoop(
        bridge=bridge,
        perception=perception,
        tracker=_seed_tracker(),
        policy=lambda obs, masks: (9, 0),
        execute_taps=True,
        save_battle_log=True,
        save_screenshots=False,
        screenshot_dir=tmp_path,
    )
    loop.tap_delay = loop.submenu_settle = loop.post_action_delay = 0.0
    loop._ensure_battle_log_session()
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    perception.step()
    loop.process_frame(frame)

    rows = [json.loads(row) for row in (tmp_path / "battle_log.jsonl").read_text().splitlines()]
    decision = next(row for row in rows if row["kind"] == "decision")
    assert decision["decision_index"] == 1
    assert decision["ca0"] == 9
    assert decision["ca1"] == 0
    assert decision["sent_taps"]
    assert decision["sent_taps"][0]["label"] == "slot0.main.fight"
    assert decision["sent_taps"][0]["x"] == decision["tap_plan"][0]["x"]
    assert decision["sent_taps"][0]["y"] == decision["tap_plan"][0]["y"]
    assert "duration_s" in decision


def test_recovery_tap_coordinates_are_saved(tmp_path):
    from src.cv_bridge.action_executor import Tap

    perception = _FakePerception([("MOVE_SELECTION", None)])
    bridge = _FakeBridge()
    loop = ShadowLoop(
        bridge=bridge,
        perception=perception,
        tracker=_seed_tracker(),
        execute_taps=True,
        save_battle_log=True,
        save_screenshots=False,
        screenshot_dir=tmp_path,
    )
    loop.tap_delay = loop.submenu_settle = loop.post_action_delay = 0.0
    loop._pending_move_taps = [Tap(111, 222, "move.move_1")]
    loop._ensure_battle_log_session()
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    perception.step()
    loop.process_frame(frame)

    rows = [json.loads(row) for row in (tmp_path / "battle_log.jsonl").read_text().splitlines()]
    recovery = next(row for row in rows if row["kind"] == "recovery")
    assert recovery["phase"] == "move"
    assert recovery["status"] == "retapped"
    assert recovery["sent_taps"][0]["label"] == "move.move_1"
    assert recovery["sent_taps"][0]["x"] == 111
    assert recovery["sent_taps"][0]["y"] == 222


def test_no_usable_moves_then_struggle_is_logged_as_automatic(tmp_path):
    script = [
        ("ANIMATION", "Ninetales has no moves left that it can use!"),
        ("ANIMATION", "Ninetales used Struggle!"),
    ]
    perception = _FakePerception(script)
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        tracker=_seed_tracker(),
        save_battle_log=True,
        save_screenshots=False,
        screenshot_dir=tmp_path,
    )
    loop._ensure_battle_log_session()
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    for _ in script:
        perception.step()
        loop.process_frame(frame)

    rows = [json.loads(row) for row in (tmp_path / "battle_log.jsonl").read_text().splitlines()]
    automatic = next(row for row in rows if row["kind"] == "automatic_struggle")
    assert automatic["event"]["automatic_reason"] == "no_usable_moves"


def test_input_timeout_is_a_control_failure_not_automatic_struggle(tmp_path):
    perception = _FakePerception(
        [
            (
                "ANIMATION",
                "The server did not receive your input, so a move was automatically chosen.",
            )
        ]
    )
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=perception,
        tracker=_seed_tracker(),
        save_battle_log=True,
        save_screenshots=False,
        screenshot_dir=tmp_path,
    )
    loop._ensure_battle_log_session()
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    perception.step()
    loop.process_frame(frame)

    rows = [json.loads(row) for row in (tmp_path / "battle_log.jsonl").read_text().splitlines()]
    notice = next(row for row in rows if row["kind"] == "control_notice")
    issue = next(row for row in rows if row["kind"] == "issue")
    assert notice["notice"] == "input_timeout"
    assert issue["category"] == "input_timeout"
    assert not any(row["kind"] == "automatic_struggle" for row in rows)


def test_screenshot_thread_can_start_and_stop(tmp_path):
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=_FakePerception([]),
        tracker=_seed_tracker(),
        save_screenshots=True,
        screenshot_dir=tmp_path,
        screenshot_interval=999.0,
    )
    loop._start_screenshot_thread()
    assert loop._screenshot_thread is not None
    loop._stop_screenshot_thread()
    assert loop._screenshot_thread is None


def test_screenshots_pruned_to_keep_limit(tmp_path):
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=_FakePerception([]),
        tracker=_seed_tracker(),
        save_screenshots=True,
        screenshot_dir=tmp_path,
        screenshot_interval=0.0,  # save every call
        screenshot_keep=3,
    )
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    obs = {"state": "ANIMATION", "log_text": None, "event": None, "decided": False}
    for _ in range(10):
        loop._save_screenshot(frame, obs)
    assert len(list(tmp_path.glob("*.png"))) == 3


def test_screenshot_thread_stays_off_when_disabled(tmp_path):
    loop = ShadowLoop(
        bridge=_FakeBridge(),
        perception=_FakePerception([]),
        tracker=_seed_tracker(),
        save_screenshots=False,
        screenshot_dir=tmp_path,
    )
    loop._start_screenshot_thread()
    assert loop._screenshot_thread is None
    assert list(tmp_path.glob("*.png")) == []
