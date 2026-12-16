from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import sqlite3
import threading
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from scripts.run_exhibition_server import create_server
from src.doubles.exhibition.service import ExhibitionConfig


class Clock:
    now = 1000

    def __call__(self):
        return self.now


class Client:
    def __init__(self, server, service):
        self.base = f'http://127.0.0.1:{server.server_port}/api'
        self.team = service.pool[0]['team_id']
        self.service = service

    def request(self, path, *, method='GET', body=None, headers=None, admin=False):
        headers = dict(headers or {})
        if admin:
            headers['X-Admin-Token'] = 'test-admin'
        req = Request(self.base + path, method=method, headers=headers,
                      data=json.dumps(body).encode() if body is not None else None)
        try:
            response = urlopen(req, timeout=10)
        except HTTPError as exc:
            response = exc
        with response:
            raw = response.read()
            return response.status, json.loads(raw) if raw else None, response.headers

    def create(self, *, admin=True, headers=None, **options):
        body = options if 'ticket' in options else {'team_id': self.team, **options}
        return self.request('/battles', method='POST', body=body, admin=admin, headers=headers)

    def command(self, game, command='forfeit', **body):
        return self.request(f'/battles/{game["battle"]["battle_id"]}/{command}', method='POST', body=body,
                            headers={'X-Player-Token': game['player_token']}, admin=True)

    def poll(self, ticket):
        return self.request('/queue/' + ticket)


@contextmanager
def running(db, clock=None, **limits):
    cfg = ExhibitionConfig(db_path=db, device='cpu', torch_threads=2, admin_token='test-admin', **limits)
    server, service = create_server('127.0.0.1', 0, cfg, clock=clock or Clock())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield Client(server, service)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        service.close()


def test_fifo_claim_stored_create_cancel_and_health(tmp_path):
    clock = Clock()
    with running(tmp_path / 'db', clock, max_active_battles=2, max_search_battles=1) as c:
        first = c.create()[1]
        assert c.create()[0] == 201
        status, queued, _ = c.create(sheet_mode='cts', is_test=True)
        assert status == 202 and len(queued['ticket']) == 32
        key = queued['ticket']
        assert queued == dict(queued=True, ticket=key, kind='standard', position=1, eta_seconds=300)
        assert c.create(ticket=key)[0] == 202
        clock.now += 9
        assert c.command(first)[0] == 200
        assert c.poll(key)[1] == dict(ready=True, position=0, eta_seconds=0)
        # With a held reservation an unrelated, non-admin arrival cannot jump the line.
        status, late, _ = c.create(admin=False)
        assert status == 202 and late['eta_seconds'] == 9
        health = c.request('/health')[1]
        assert {k: health[k] for k in ('active_battles', 'active_search_battles', 'max_active_battles',
                                       'max_search_battles', 'queue_depth', 'uptime_s')} == dict(
            active_battles=1, active_search_battles=0, max_active_battles=2, max_search_battles=1,
            queue_depth={'standard': 1, 'expert': 0}, uptime_s=9)
        status, claimed, _ = c.create(ticket=key, sheet_mode='ots', is_test=False)
        assert status == 201 and claimed['battle']['sheet_mode'] == 'cts' and claimed['battle']['is_test']
        assert c.create(ticket=key)[1]['code'] == 'ticket_not_found'
        status, body, headers = c.request('/queue/' + late['ticket'], method='DELETE')
        assert status == 204 and body is None and 'DELETE' in headers['Access-Control-Allow-Methods']
        assert c.poll(late['ticket'])[:2] == (404, {'error': 'Unknown or expired ticket', 'code': 'ticket_not_found'})


def test_idle_and_fixed_hold_expiry(tmp_path):
    clock = Clock()
    with running(tmp_path / 'db', clock, max_active_battles=1, queue_hold_seconds=5, ticket_idle_seconds=10) as c:
        first = c.create()[1]
        idle = c.create()[1]['ticket']
        clock.now += 10
        assert c.poll(idle)[0] == 404
        a, b = [c.create()[1]['ticket'] for _ in range(2)]
        assert c.poll(b)[1]['position'] == 2
        c.command(first)
        clock.now += 4
        assert c.poll(a)[1]['ready']
        clock.now += 1
        assert c.poll(b)[1]['ready'] and c.poll(a)[0] == 404
        assert c.create(ticket=b)[0] == 201


def test_eta_uses_last_fifty_finishes_of_requested_kind(tmp_path):
    clock = Clock()
    with running(tmp_path / 'db', clock, max_active_battles=2, max_search_battles=1) as c:
        service = c.service
        for duration in [1000] + [1, 4] * 25:
            game = service.create_battle(human_team_id=c.team)
            clock.now += duration
            service.forfeit_battle(game['battle']['battle_id'], game['player_token'])
        assert c.create()[0] == c.create()[0] == 201
        for position, eta in [(1, 2.5), (2, 2.5), (3, 5)]:
            st, body, _ = c.create()
            assert (st, body['position'], body['eta_seconds']) == (202, position, eta)
        assert c.create(model_version=service.search_model_version)[1]['eta_seconds'] == 300


def test_expert_capacity_and_queues(tmp_path):
    with running(tmp_path / 'db', max_active_battles=2, max_search_battles=1, queue_max=1) as c:
        expert = c.service.search_model_version
        first = c.create(model_version=expert)[1]
        status, e, _ = c.create(model_version=expert)
        assert status == 202 and e['kind'] == 'expert' and e['position'] == 1
        standard = c.create()[1]
        status, s, _ = c.create()
        assert status == 202 and s['kind'] == 'standard' and s['position'] == 1
        assert c.create()[0] == 429
        assert c.request('/health')[1]['queue_depth'] == dict(standard=1, expert=1)
        assert c.request('/health')[1]['active_search_battles'] == 1
        c.command(standard)
        assert c.poll(s['ticket'])[1]['ready'] and not c.poll(e['ticket'])[1]['ready']
        c.command(first)
        assert c.poll(e['ticket'])[1]['ready']
    with running(tmp_path / 'off', max_search_battles=0, enable_search=True) as c:
        models = c.request('/config')[1]['models']
        expert = next(m for m in models if m['kind'] == 'expert')
        assert not expert['available']
        st, body, _ = c.create(model_version=expert['model_version'])
        assert (st, body['code']) == (400, 'expert_unavailable')


@pytest.mark.parametrize('trust_proxy', [True, False])
def test_proxy_create_windows_and_admin(tmp_path, trust_proxy):
    clock = Clock()
    with running(tmp_path / 'db', clock, trust_proxy=trust_proxy, create_burst_per_ip=1, create_per_ip_per_hour=2,
                 max_active_per_ip=10, max_active_battles=8, allow_test_controls=True) as c:
        h = {'CF-Connecting-IP': '192.0.2.1', 'X-Forwarded-For': '192.0.2.5, 192.0.2.9'}
        assert c.create(admin=False, headers=h)[0] == 201
        status, body, headers = c.create(admin=False, headers={**h, 'X-Admin-Token': 'wrong'})
        assert (status, body['code'], headers['Retry-After']) == (429, 'rate_limited', '60')
        assert c.create(admin=False, headers={**h, 'CF-Connecting-IP': '192.0.2.2'})[0] == (201 if trust_proxy else 429)
        assert c.create(admin=False, headers={'X-Forwarded-For': '192.0.2.1, 192.0.2.3'})[0] == 429
        assert c.create()[0] == 201
        clock.now += 60
        assert c.create(admin=False, headers=h)[0] == 201
        clock.now += 60
        assert c.create(admin=False, headers=h)[2]['Retry-After'] == '3480'


def test_action_bucket_and_active_ip_limit(tmp_path):
    clock = Clock()
    with running(tmp_path / 'db', clock, max_active_per_ip=1, allow_test_controls=True) as c:
        game = c.create(admin=False)[1]
        assert c.create(admin=False)[0] == 429
        path = '/battles/' + game['battle']['battle_id']
        token = {'X-Player-Token': game['player_token']}
        for _ in range(10):
            assert c.request(path, headers=token)[0] == 200
        for endpoint in ('/action', '/forfeit'):
            st, body, headers = c.request(path + endpoint, method='POST', headers=token, body={})
            assert (st, body['code'], headers['Retry-After']) == (429, 'rate_limited', '1')
        assert c.request(path, headers=token, admin=True)[0] == 200
        clock.now += 1
        assert c.request(path + '/forfeit', method='POST', headers=token, body={})[0] == 200
        assert c.create(admin=False)[0] == 201


def test_recover_previous_instance_once(tmp_path):
    db = tmp_path / 'db'
    with running(db, max_active_battles=1) as c:
        game = c.create()[1]
        ticket = c.create()[1]['ticket']
    bid = game['battle']['battle_id']
    for _ in range(2):
        with running(db) as c:
            with sqlite3.connect(db) as conn:
                assert conn.execute('SELECT status FROM battles WHERE battle_id=?', (bid,)).fetchone() == ('terminal',)
                assert conn.execute('SELECT terminal_reason,scored FROM terminal_events').fetchall() == [('abandoned_disconnect', 0)]
            state = c.request('/battles/' + bid, headers={'X-Player-Token': game['player_token']})[1]
            assert state['winner'] == 'none' and state['status'] == 'terminal' and not state['ui']['requires_action']
            assert c.poll(ticket)[1]['code'] == 'ticket_not_found'


def test_recovery_keeps_result_recorded_before_interrupted_state_save(tmp_path):
    db = tmp_path / 'db'
    with running(db) as c:
        game = c.create()[1]
        assert c.command(game, 'action', order=[0, 1, 2, 3])[0] == 200
        bid = game['battle']['battle_id']
        with sqlite3.connect(db) as conn:
            active = conn.execute('SELECT state_json FROM battles WHERE battle_id=?', (bid,)).fetchone()[0]
        c.command(game)
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE battles SET status='active', state_json=? WHERE battle_id=?", (active, bid))
    with running(db) as c:
        state = c.request('/battles/' + bid, headers={'X-Player-Token': game['player_token']})[1]
        assert (state['status'], state['winner'], state['terminal_reason']) == ('terminal', 'bot', 'human_forfeit')
        stats = c.request('/scoreboard')[1]['lifetime']
        assert stats['total_terminal_events'] == stats['bot_wins'] == 1 and stats['abandoned_disconnects'] == 0


def test_preview_scoring_and_scoreboard_cache(tmp_path):
    db = tmp_path / 'db'
    clock = Clock()
    with running(db, clock) as c, patch.object(c.service, '_scoreboard_from_db',
                                              wraps=c.service._scoreboard_from_db) as query:
        game = c.create()[1]
        for _ in range(2):
            assert c.request('/scoreboard')[1]['lifetime']['total_terminal_events'] == 0
        assert query.call_count == 1
        clock.now += 3
        c.request('/scoreboard')
        assert query.call_count == 2
        for _ in range(2):
            state = c.command(game)[1]
            assert (state['winner'], state['terminal_reason']) == ('none', 'preview_cancel')
        stats = c.request('/scoreboard')[1]['lifetime']
        assert stats['total_terminal_events'] == 1 and query.call_count == 3
        assert stats['adjudicated_human_games'] == stats['bot_wins'] == stats['bot_losses'] == stats['abandoned_disconnects'] == 0
        game = c.create()[1]
        ui = game['battle']['ui']
        assert c.command(game, 'action', decision_id=ui['decision_id'], order=ui['preview_orders'][0])[0] == 200
        assert c.command(game)[1]['terminal_reason'] == 'human_forfeit'
        assert c.request('/scoreboard')[1]['lifetime']['bot_wins'] == 1
        with sqlite3.connect(db) as conn:
            assert dict(conn.execute('SELECT terminal_reason, scored FROM terminal_events')) == {'preview_cancel': 0, 'human_forfeit': 1}


def test_busy_semaphore_and_health_exemption(tmp_path):
    with running(tmp_path / 'db', max_inflight_requests=1) as c:
        entered, release = threading.Event(), threading.Event()
        def blocked():
            entered.set()
            assert release.wait(8)
            return {}
        with patch.object(c.service, 'public_config', blocked), ThreadPoolExecutor(1) as pool:
            pending = pool.submit(c.request, '/config')
            try:
                assert entered.wait(5)
                assert c.request('/health')[0] == 200
                st, body, headers = c.create()
                assert (st, body['code'], headers['Retry-After']) == (503, 'server_busy', '2')
            finally:
                release.set()
            assert pending.result()[0] == 200
        assert c.create()[0] == 201
