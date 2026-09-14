from collections import deque

import pytest

from src.cv_bridge.action_acknowledgement import AcknowledgedActions, ActionAcknowledgementError, ScreenEvidence
from src.cv_bridge.action_executor import Tap


def harness(states, max_reads=3):
    clock = [10.0]
    reads = deque(states)
    sent, records = [], []
    def pause(seconds):
        clock[0] += seconds
    runner = AcknowledgedActions(read=lambda: reads.popleft() if reads else None,
                                 send=sent.append, record=records.append,
                                 clock=lambda: clock[0], pause=pause, max_reads=max_reads)
    return runner, sent, records


def test_sent_tap_needs_post_send_frame_and_matching_transition():
    runner, sent, rows = harness([
        ScreenEvidence(1, 9, "TURN_DECISION", 0),
        ScreenEvidence(1, 11, "MOVE_SELECTION", 0),  # cached ID
        ScreenEvidence(2, 9, "MOVE_SELECTION", 0),  # capture began before send
        ScreenEvidence(3, 11, "MOVE_SELECTION", 0),
    ])
    result = runner.perform("open", [Tap(1, 2, "fight")],
                            before=lambda e: e.state == "TURN_DECISION", after=lambda e: e.state == "MOVE_SELECTION")
    assert result.frame_id == 3
    assert len(sent) == 1
    assert [r["status"] for r in rows] == ["requested", "sent", "acknowledged"]


def test_confirm_is_never_retried_and_unchanged_screen_fails():
    runner, sent, rows = harness([ScreenEvidence(i, 11, "TARGET_SELECTION", 0) for i in range(1, 5)])
    with pytest.raises(ActionAcknowledgementError):
        runner.perform("target", [Tap(1, 2, "target")],
                       before=lambda e: e.state == "TARGET_SELECTION", after=lambda e: e.state == "COMMUNICATING")
    assert len(sent) == 1
    assert rows[-1]["status"] == "unacknowledged"


def test_safe_opener_retry_requires_same_state_and_same_command_slot():
    runner, sent, rows = harness([
        ScreenEvidence(1, 9, "TURN_DECISION", 0),
        ScreenEvidence(2, 11, "TURN_DECISION", 0),
        ScreenEvidence(3, 12, "MOVE_SELECTION", 0),
    ], max_reads=1)
    runner.perform("open", [Tap(1, 2, "fight")], before=lambda e: e.state == "TURN_DECISION",
                   after=lambda e: e.state == "MOVE_SELECTION", retry_opener=True)
    assert len(sent) == 2
    runner, sent, _ = harness([ScreenEvidence(1, 9, "TURN_DECISION", 0),
                              ScreenEvidence(2, 11, "TURN_DECISION", 1)], max_reads=1)
    with pytest.raises(ActionAcknowledgementError):
        runner.perform("open", [Tap(1, 2, "fight")], before=lambda e: e.state == "TURN_DECISION",
                       after=lambda e: e.state == "MOVE_SELECTION", retry_opener=True)
    assert len(sent) == 1


def test_unknown_precondition_never_sends_input():
    runner, sent, rows = harness([ScreenEvidence(1, 9, "UNKNOWN")])
    with pytest.raises(ActionAcknowledgementError):
        runner.perform("open", [Tap(1, 2, "fight")], before=lambda e: e.state == "TURN_DECISION", after=lambda e: True)
    assert sent == []
    assert rows[-1]["status"] == "rejected"


def test_transport_exception_is_unacknowledged_not_success():
    runner, _, rows = harness([ScreenEvidence(1, 9, "TURN_DECISION", 0)])
    def fail(_tap):
        raise OSError("device disconnected")
    runner.send = fail
    with pytest.raises(ActionAcknowledgementError, match="transport"):
        runner.perform("open", [Tap(1, 2, "fight")], before=lambda e: True, after=lambda e: True)
    assert rows[-1]["reason"] == "transport_or_perception_error"


def test_slow_read_cannot_acknowledge_after_deadline():
    runner, sent, records = harness([])
    reads = [0]
    def read():
        reads[0] += 1
        if reads[0] == 1:
            return ScreenEvidence(1, 9, "TURN_DECISION")
        runner.pause(4)
        return ScreenEvidence(2, 11, "MOVE_SELECTION")
    runner.read = read
    with pytest.raises(ActionAcknowledgementError):
        runner.perform("open", [Tap(1, 2, "fight")], before=lambda e: True,
                       after=lambda e: e.state == "MOVE_SELECTION")
    assert len(sent) == 1
    assert records[-1]["status"] == "unacknowledged"


def test_real_move_plan_commits_only_after_target_acknowledgement(tmp_path):
    from src.cv_bridge.shadow_loop import ShadowLoop
    from src.core.data.perspective import MonPerspective
    from src.cv_bridge.frame_replay import ReplayBridge

    loop = ShadowLoop(bridge=ReplayBridge(), perception=object(), temporal_control=True,
                      execute_taps=True, save_screenshots=False, save_battle_log=False, screenshot_dir=tmp_path)
    loop.tracker.state.mons["p1a"] = MonPerspective(slot="p1a", species="gyarados", hp=100, max_hp=100, active=True)
    loop._active_move_order = lambda _suffix: ["protect", "waterfall", "taunt", "earthquake"]
    committed = []
    loop._record_committed_moves = lambda *args: committed.append(args)
    # Canonical index 7 is the first move with target offset 0.
    runner, sent, records = harness([
        ScreenEvidence(1, 9, "TURN_DECISION", 0), ScreenEvidence(2, 11, "MOVE_SELECTION", 0),
        ScreenEvidence(3, 11, "MOVE_SELECTION", 0), ScreenEvidence(4, 12, "TARGET_SELECTION", 0),
        ScreenEvidence(5, 12, "TARGET_SELECTION", 0), ScreenEvidence(6, 13, "COMMUNICATING"),
    ])
    loop._ack_actions = runner
    loop._execute_acknowledged_turn(7, 0)
    assert committed == [(7, None)]
    assert len(sent) == 4
    assert len([r for r in records if r["status"] == "acknowledged"]) == 3
    committed.clear()
    runner, _, _ = harness([
        ScreenEvidence(1, 9, "TURN_DECISION", 0), ScreenEvidence(2, 11, "MOVE_SELECTION", 0),
        ScreenEvidence(3, 11, "MOVE_SELECTION", 0), ScreenEvidence(4, 12, "TARGET_SELECTION", 0),
        ScreenEvidence(5, 12, "TARGET_SELECTION", 0),
    ])
    loop._ack_actions = runner
    with pytest.raises(ActionAcknowledgementError):
        loop._execute_acknowledged_turn(7, 0)
    assert committed == []


def test_switch_popup_alone_does_not_confirm_replacement(tmp_path):
    from src.cv_bridge.shadow_loop import ShadowLoop
    from src.cv_bridge.frame_replay import ReplayBridge
    loop = ShadowLoop(bridge=ReplayBridge(), perception=object(), temporal_control=True,
                      execute_taps=True, save_screenshots=False, save_battle_log=False, screenshot_dir=tmp_path)
    loop._party_switch_popup_open = lambda frame, _row: frame == "popup"
    runner, sent, rows = harness([
        ScreenEvidence(1, 9, "FORCE_SWITCH", frame="party"),
        ScreenEvidence(2, 11, "FORCE_SWITCH", frame="popup"),
        ScreenEvidence(3, 11, "FORCE_SWITCH", frame="popup"),
        ScreenEvidence(4, 12, "FORCE_SWITCH", frame="popup"),
    ])
    loop._ack_actions = runner
    with pytest.raises(ActionAcknowledgementError):
        loop._acknowledge_switch_row(1)
    assert rows[-1]["name"] == "replacement.confirm"
    assert rows[-1]["status"] == "unacknowledged"
    assert len([t for t in sent if "switch_in" in t.label]) == 1
