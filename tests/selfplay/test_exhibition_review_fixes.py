"""Regression tests for the final-review fixes (2026-12-10): result durability, expiry before forfeit,
closed-sheet identifiers, ticket claims vs. the create quota, and a lock-free health check."""
from __future__ import annotations

from pathlib import Path
import sqlite3
import threading
import time

import pytest

from src.doubles.exhibition.service import ExhibitionConfig, ExhibitionService


@pytest.fixture
def svc(tmp_path: Path):
    service = ExhibitionService(ExhibitionConfig(db_path=tmp_path / 'r.sqlite', pool_size=6, device='cpu',
                                                 allow_test_controls=True, create_burst_per_ip=2,
                                                 max_active_battles=1))
    yield service
    service.close()


def _events(service, battle_id):
    with sqlite3.connect(service.cfg.db_path) as conn:
        return conn.execute('SELECT winner, terminal_reason, scored FROM terminal_events WHERE battle_id=?',
                            (battle_id,)).fetchall()


def _start(service, **kw):
    res = service.create_battle(human_team_id=service.pool[0]['team_id'], sheet_mode=kw.pop('sheet_mode', 'ots'),
                                client_ip=kw.pop('client_ip', None), **kw)
    return res['player_token'], res['battle']


def test_failed_replay_read_still_records_the_result(svc):
    token, battle = _start(svc)
    real_call = svc._bridge.call

    def flaky(op, **kw):
        if op.get('op') == 'full_log':
            raise RuntimeError('simulated replay failure')
        return real_call(op, **kw)

    svc._bridge.call = flaky
    try:
        battle = svc.submit_action(battle['battle_id'], token, decision_id=battle['ui']['decision_id'], order=[0, 1, 2, 3])
        ended = svc.forfeit_battle(battle['battle_id'], token)
    finally:
        svc._bridge.call = real_call
    assert ended['status'] == 'terminal'
    assert _events(svc, battle['battle_id']) == [('bot', 'human_forfeit', 1)]
    assert svc.get_battle(battle['battle_id'], token)['status'] == 'terminal'


def test_forfeit_after_the_idle_timeout_is_abandoned_not_scored(svc):
    token, battle = _start(svc)
    battle = svc.submit_action(battle['battle_id'], token, decision_id=battle['ui']['decision_id'], order=[0, 1, 2, 3])
    svc._rooms[battle['battle_id']]['last_activity_at'] = time.time() - svc.cfg.abandon_timeout_seconds - 5
    ended = svc.forfeit_battle(battle['battle_id'], token)
    assert ended['terminal_reason'] == 'abandoned_disconnect'
    assert _events(svc, battle['battle_id']) == [('none', 'abandoned_disconnect', 0)]


def test_live_closed_sheet_battle_hides_the_bot_team_id(svc):
    token, battle = _start(svc, sheet_mode='cts')
    assert battle['bot_team_id'] is None
    assert svc.get_battle(battle['battle_id'], token)['bot_team_id'] is None
    ended = svc.forfeit_battle(battle['battle_id'], token)
    assert ended['bot_team_id']  # revealed once the battle is over


def test_claiming_a_ready_ticket_does_not_spend_the_create_quota(svc):
    ip = '203.0.113.7'
    token, first = _start(svc, client_ip=ip)                       # create quota 1 of 2
    queued = svc.create_battle(human_team_id=svc.pool[1]['team_id'], client_ip=ip)  # quota 2 of 2, queued
    assert queued['queued'] is True
    svc.forfeit_battle(first['battle_id'], token)                  # preview cancel frees the slot
    assert svc.queue_status(queued['ticket'])['ready'] is True
    claimed = svc.create_battle(ticket=queued['ticket'], client_ip=ip)
    assert claimed['battle']['status'] == 'active'


def test_health_answers_while_the_battle_lock_is_held(svc):
    held, release = threading.Event(), threading.Event()

    def hold():
        with svc._lock:
            held.set()
            release.wait(5)

    worker = threading.Thread(target=hold)
    worker.start()
    held.wait(5)
    try:
        t0 = time.perf_counter()
        health = svc.health()
        assert health['ok'] is True and time.perf_counter() - t0 < 0.5
    finally:
        release.set()
        worker.join()


def test_change_team_after_the_battle_started_is_refused_and_records_nothing(svc):
    token, battle = _start(svc)
    battle = svc.submit_action(battle['battle_id'], token, decision_id=battle['ui']['decision_id'], order=[0, 1, 2, 3])
    from src.doubles.exhibition.capacity import ExhibitionError
    with pytest.raises(ExhibitionError) as exc:
        svc.forfeit_battle(battle['battle_id'], token, cancel_preview=True)
    assert exc.value.code == 'stale_decision' and exc.value.status == 409
    assert _events(svc, battle['battle_id']) == []
    assert svc.get_battle(battle['battle_id'], token)['status'] == 'active'


def test_change_team_during_preview_is_an_unscored_cancel(svc):
    token, battle = _start(svc)
    ended = svc.forfeit_battle(battle['battle_id'], token, cancel_preview=True)
    assert ended['terminal_reason'] == 'preview_cancel'
    assert _events(svc, battle['battle_id']) == [('none', 'preview_cancel', 0)]


def test_a_failed_final_channel_read_still_records_the_finished_game(svc, monkeypatch):
    recorded = []
    room = {'battle_id': 'exh-test', 'views': [{'request': {'phase': 'terminal'}}, {'request': {'phase': 'terminal'}}]}

    def broken_drain(r):
        raise RuntimeError('bridge timeout')

    monkeypatch.setattr(svc, '_drain_human_channel', broken_drain)
    monkeypatch.setattr(svc, '_finalize_from_rewards_locked', lambda r, rewards: recorded.append(rewards))
    assert svc._drain_unless_finished(room, {'rewards': [1.0, -1.0]}) is True
    assert recorded == [[1.0, -1.0]]
