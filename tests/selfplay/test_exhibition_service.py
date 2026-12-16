"""End-to-end tests for the personal-site Showdown-like VGC exhibition service & HTTP API.

Verifies:
1. Pool-team validation (rejects unknown team_id, bad sheet_mode, bad player token).
2. Strict channel privacy (CTS hides opponent moves/items/abilities; human state never exposes bot private request).
3. Complete HTTP battle from pool pick -> bring-4 preview -> simultaneous turns -> terminal KO,
   including mid-battle refresh/resume (GET /api/battles/<id>) and duplicate decision_id idempotency.
4. Terminal event written EXACTLY ONCE across retries/refreshes/forfeits (SQLite PRIMARY KEY guarantee).
5. Scoreboard reconciliation against raw SQLite terminal_events: normal KO + valid forfeit + abandoned disconnect
   + automated test (is_test=True), verifying tests and abandoned disconnects are excluded from scored denominator.
6. Replay HTML export endpoint renders a valid standalone Showdown replay.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
from http.client import HTTPConnection
import json
from pathlib import Path
import sqlite3
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from config.regulation import REGULATION
from scripts.run_exhibition_server import create_server
from src.doubles.exhibition.service import ExhibitionConfig


def _http_json(base: str, path: str, *, method: str = 'GET', body: dict | None = None, token: str | None = None,
               headers: dict | None = None):
    headers = {'Content-Type': 'application/json', **(headers or {})}
    if token:
        headers['X-Player-Token'] = token
    data = json.dumps(body).encode('utf-8') if body is not None else None
    req = Request(f'{base}{path}', data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode('utf-8'))
    except HTTPError as e:
        return e.code, json.loads(e.read().decode('utf-8'))


def _http_text(base: str, path: str):
    with urlopen(f'{base}{path}', timeout=30) as resp:
        return resp.status, resp.read().decode('utf-8')


@contextmanager
def _server(db_path, **kwargs):
    httpd, service = create_server('127.0.0.1', 0, ExhibitionConfig(db_path=db_path, device='cpu', **kwargs))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{httpd.server_port}', service
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()
        service.close()


@pytest.fixture(scope='module')
def api(tmp_path_factory):
    with _server(tmp_path_factory.mktemp('api') / 'test.sqlite', admin_token='test-admin',
                 create_burst_per_ip=12) as server:
        yield server


def _private_ids(mons):
    return {key for m in mons for key in (m['item_id'], m['ability_id'], *m['move_ids']) if key}


@pytest.mark.parametrize('lang', ['en', 'zh-Hans', 'zh-Hant', 'ja', 'unknown'])
def test_dex_locales_and_cache(api, lang):
    base, service = api
    url = f'{base}/api/dex?lang={lang}'
    with urlopen(url) as response:
        body = response.read()
        etag = response.headers['ETag']
        assert etag == '"' + hashlib.sha256(body).hexdigest() + '"'
        assert response.headers['Cache-Control'] == 'public, max-age=86400'
    with pytest.raises(HTTPError) as cached:
        urlopen(Request(url, headers={'If-None-Match': etag}))
    assert cached.value.code == 304 and cached.value.read() == b''
    dex = json.loads(body)
    assert dex['schema'] == 'exhibition-dex-v1' and dex['regulation'] == REGULATION.code
    assert dex['lang'] == ('en' if lang == 'unknown' else lang)
    assert dex['unresolved'] == {k: [] for k in ('species', 'moves', 'items', 'abilities')}
    assert len(dex['types']) == 18 and set(dex['type_chart']) == set(dex['types'])
    for row in dex['type_chart'].values():
        assert set(row) == set(dex['types']) and set(row.values()) <= {0, 0.5, 1, 2}
    assert dex['type_chart']['Ground']['Flying'] == 0 and dex['type_chart']['Electric']['Water'] == 2
    assert dex['immunity_abilities']['levitate'] == 'Ground' and len(dex['immunity_abilities']) == 11
    for group in ('species', 'moves', 'items', 'abilities'):
        for entry in dex[group].values():
            assert entry['name'] and entry['name_en']
            if dex['lang'] == 'en':
                assert entry['name'] == entry['name_en']
    mons = [m for t in service.pool for m in t['mons']]
    for mon in mons:
        assert mon['species_id'] in dex['species'] and mon['ability_id'] in dex['abilities']
        assert mon['item_id'] in dex['items'] and set(mon['move_ids']) <= dex['moves'].keys()
    for holders in service.dex.stones.values():
        for mon in mons:
            mega = holders.get(mon['species_id'])
            if mega:
                assert mega in dex['species']
                assert set(service.dex.raw['species'][mega]['abilities']) <= dex['abilities'].keys()
    assert {'sandstorm', 'quickguard', 'hail', 'struggle', 'safeguard'} <= dex['moves'].keys()
    assert dex['moves']['knockoff'] == {
        'name': dex['moves']['knockoff']['name'], 'name_en': 'Knock Off', 'type': 'Dark',
        'category': 'Physical', 'accuracy': 100, 'base_power': 65, 'priority': 0, 'pp': 20, 'target': 'normal',
    }
    if lang == 'ja':
        for key, name in {'tyranitar': 'バンギラス', 'tyranitarmega': 'メガバンギラス',
                          'charizardmegay': 'メガリザードンY', 'arcaninehisui': 'ウインディ（ヒスイ）'}.items():
            assert dex['species'][key]['name'] == name
    if lang == 'zh-Hans':
        assert dex['species']['flamigo']['name'] == '缠红鹤'


def test_public_pool_config(api):
    base, service = api
    _, config = _http_json(base, '/api/config')
    assert config['languages'] == ['en', 'zh-Hans', 'zh-Hant', 'ja']
    assert config['regulation_display'] == REGULATION.display
    assert config['scoring'] == {k: config['disconnect_policy'][k] for k in (
        'reconnect_grace_seconds', 'abandon_timeout_seconds')}
    assert {(m['kind'], m['ots_only'], m['available']) for m in config['models']} == {
        ('standard', False, True), ('expert', True, True)}
    source = json.loads(service.cfg.roster_path.read_text(encoding='utf-8'))['teams']
    assert any(not e['pokepaste_url'] for e in source)
    for team, original in zip(config['pool_teams'], source, strict=True):
        for key in ('player', 'tournament', 'pokepaste_url', 'source_url'):
            assert team[key] == (original[key] or None)
        assert team['date'] == (original['date'][:10] or None)
        for i, mon in enumerate(team['mons']):
            assert mon['roster_id'] == f'r{i}' and mon['species_id'] and mon['ability_id']
            assert len(mon['moves']) == len(mon['move_ids']) and mon['types'] and len(mon['base_stats']) == 6
            mega = service.dex.stones.get(mon['item_id'], {}).get(mon['species_id'])
            if mega:
                data = service.dex.raw['species'][mega]
                assert mon['mega'] == {'species_id': mega, 'types': data['types'], 'base_stats': data['baseStats']}
            else:
                assert mon['mega'] is None
    tyranitar = config['pool_teams'][0]['mons'][0]
    assert (tyranitar['species_id'], tyranitar['item_id'], tyranitar['mega']['species_id']) == (
        'tyranitar', 'tyranitarite', 'tyranitarmega')
    assert service.dex.mon_fields({**tyranitar, 'item': 'Charizardite Y'})['mega'] is None


def test_public_controls_and_error_codes(api, monkeypatch):
    base, service = api
    team = service.pool[0]['team_id']
    def create(body, **kwargs):
        return _http_json(base, '/api/battles', method='POST', body=body, **kwargs)
    for field, value in [('is_test', True), ('seed', [1, 2, 3, 4]), ('bot_policy_seed', 0), ('bot_team_id', team)]:
        st, error = create({'team_id': team, field: value}, headers={'X-Admin-Token': 'wrong'})
        assert (st, error['code']) == (400, 'test_controls_disabled')
    st, created = create({'team_id': team, 'is_test': True}, headers={'X-Admin-Token': 'test-admin'})
    assert st == 201 and created['battle']['is_test']
    st, created = create({'team_id': team, 'is_test': False, 'seed': None, 'bot_policy_seed': False})
    assert st == 201 and not created['battle']['is_test']
    for data, code in [({}, 'bad_request'), ({'team_id': 'unknown'}, 'invalid_team'),
                       ({'team_id': team, 'sheet_mode': 'other'}, 'invalid_sheet_mode'),
                       ({'team_id': team, 'model_version': 'other'}, 'unknown_model'),
                       ({'team_id': team, 'model_version': service.search_model_version, 'sheet_mode': 'cts'},
                        'expert_requires_open')]:
        st, error = create(data)
        assert (st, error['code']) == (400, code)
    st, error = _http_json(base, '/api/battles/reap', method='POST')
    assert (st, error['code']) == (404, 'not_found')
    st, _ = _http_json(base, '/api/battles/reap', method='POST', headers={'X-Admin-Token': 'test-admin'})
    assert st == 200
    st, error = _http_json(base, '/api/battles/unknown')
    assert (st, error['code']) == (404, 'battle_not_found')
    st, error = _http_json(base, '/api/battles/' + created['battle']['battle_id'])
    assert (st, error['code']) == (403, 'invalid_token')

    def fail():
        raise RuntimeError('private traceback text')
    monkeypatch.setattr(service, 'public_config', fail)
    assert _http_json(base, '/api/config') == (500, {'error': 'Internal server error', 'code': 'server_error'})


def test_oversized_body_rejected_before_read(api):
    base, _ = api
    conn = HTTPConnection(base.removeprefix('http://'), timeout=3)
    try:
        conn.request('POST', '/api/battles', headers={'Content-Length': str(20 * 1024)})
        response = conn.getresponse()
        assert response.status == 413 and json.load(response)['code'] == 'payload_too_large'
    finally:
        conn.close()
    st, error = _http_json(base, '/api/battles', method='POST', body={'padding': 'x' * (20 * 1024)})
    assert (st, error['code']) == (413, 'payload_too_large')


def test_cts_unrevealed_ids_absent_from_whole_state(tmp_path):
    # The live pool shares moves such as Protect. Remove shared human moves in this fixture so
    # a search over the entire response can distinguish a leak from the human's own legal set.
    teams = json.loads(ExhibitionConfig.roster_path.read_text(encoding='utf-8'))['teams']
    human, bot = teams[3], teams[5]
    bot_moves = {move.lower() for mon in bot['packed_team'].split(']') for move in mon.split('|')[4].split(',')}
    sets = []
    for mon in human['packed_team'].split(']'):
        fields = mon.split('|')
        fields[4] = ','.join(m for m in fields[4].split(',') if m.lower() not in bot_moves)
        assert fields[4]
        sets.append('|'.join(fields))
    human['packed_team'] = ']'.join(sets)
    roster = tmp_path / 'pool.json'
    roster.write_text(json.dumps({'teams': [human, bot]}), encoding='utf-8')
    with _server(tmp_path / 'battle.sqlite', roster_path=roster, allow_test_controls=True) as (base, service):
        human, bot = service.pool
        assert _private_ids(human['mons']).isdisjoint(_private_ids(bot['mons']))
        st, created = _http_json(base, '/api/battles', method='POST', body={
            'team_id': human['team_id'], 'bot_team_id': bot['team_id'], 'sheet_mode': 'cts', 'is_test': True})
        assert st == 201
        state = json.dumps(created['battle']).lower()
        assert all(key not in state for key in _private_ids(bot['mons']))


def test_exhibition_full_lifecycle_refresh_idempotency_and_reconciliation(tmp_path: Path):
    db_path = tmp_path / 'exhibition_test.sqlite'
    cfg = ExhibitionConfig(db_path=db_path, pool_size=6, abandon_timeout_seconds=10, device='cpu',
                           allow_test_controls=True, create_burst_per_ip=12, actions_per_ip_per_second=10000)
    httpd, service = create_server('127.0.0.1', 0, cfg)
    port = httpd.server_address[1]
    base = f'http://127.0.0.1:{port}'
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        # 1. Static UI & Config endpoint
        st, html_index = _http_text(base, '/')
        assert st == 200 and 'Pokémon Champions VGC Exhibition' in html_index
        st, config = _http_json(base, '/api/config')
        assert st == 200
        assert config['regulation'] == REGULATION.code
        assert config['format_id'] == REGULATION.doubles_format
        assert len(config['pool_teams']) == 6

        t0 = config['pool_teams'][0]['team_id']
        t1 = config['pool_teams'][1]['team_id']

        # Reject invalid team_id and sheet_mode
        st_bad, _ = _http_json(base, '/api/battles', method='POST', body={'team_id': 'nonexistent', 'sheet_mode': 'ots'})
        assert st_bad == 400
        st_bad2, _ = _http_json(base, '/api/battles', method='POST', body={'team_id': t0, 'sheet_mode': 'invalid'})
        assert st_bad2 == 400

        # 2. Complete human-scored OTS battle with mid-battle refresh + duplicate decision_id idempotency
        st, created = _http_json(
            base, '/api/battles', method='POST',
            body={'team_id': t0, 'bot_team_id': t1, 'sheet_mode': 'ots', 'seed': [11, 22, 33, 44], 'bot_policy_seed': 101},
        )
        assert st == 201
        tok = created['player_token']
        b = created['battle']
        bid = b['battle_id']
        assert b['phase'] == 'preview'
        assert len(b['opponent_sheet']) == 6
        assert 'moves' in b['opponent_sheet'][0]  # OTS shows moves

        # Wrong token rejected with 403
        st_403, _ = _http_json(base, f'/api/battles/{bid}', token='wrong-token')
        assert st_403 == 403

        # Submit bring-4 preview order [0, 1, 2, 3]
        dec0 = b['ui']['decision_id']
        st, b = _http_json(
            base, f'/api/battles/{bid}/action', method='POST', token=tok,
            body={'decision_id': dec0, 'order': [0, 1, 2, 3]},
        )
        assert st == 200
        assert b['phase'] == 'move'
        assert b['model_kind'] == 'standard'
        assert b['log_total'] == len(b['public_log']) and b['log_offset'] == 0
        assert b['human_team'] == [{k: v for k, v in mon.items() if k != 'nature'}
                                   for mon in config['pool_teams'][0]['mons']]
        ui = b['ui']
        assert len(ui['slots']) == 2
        assert [option['codes'] for option in ui['joint_options']] == ui['legal_pairs']
        for a, c in ui['legal_pairs']:
            assert a in {row['code'] for row in ui['slots'][0]}
            assert c in {row['code'] for row in ui['slots'][1]}
        for offset in (0, 3, b['log_total'], b['log_total'] + 5):
            st, page = _http_json(base, f'/api/battles/{bid}?since={offset}', token=tok)
            assert st == 200 and page['public_log'] == b['public_log'][offset:]
            assert (page['log_offset'], page['log_total']) == (offset, b['log_total'])
        st, error = _http_json(base, f'/api/battles/{bid}/action', method='POST', token=tok,
                               body={'decision_id': 'old', 'command_index': 0})
        assert (st, error['code']) == (409, 'stale_decision')
        st, error = _http_json(base, f'/api/battles/{bid}/action', method='POST', token=tok,
                               body={'decision_id': ui['decision_id'], 'command_index': -1})
        assert (st, error['code']) == (400, 'illegal_action')

        # Duplicate retry with previous decision_id is idempotent (does not advance or error!)
        st_dup, b_dup = _http_json(
            base, f'/api/battles/{bid}/action', method='POST', token=tok,
            body={'decision_id': dec0, 'order': [0, 1, 2, 3], 'log_since': 3},
        )
        assert st_dup == 200
        assert b_dup['public_log'] == b['public_log'][3:] and b_dup['log_offset'] == 3
        assert b_dup['turn'] == b['turn'] and b_dup['phase'] == b['phase']

        # Simulate page refresh mid-battle via GET /api/battles/<id>
        st_ref, b_ref = _http_json(base, f'/api/battles/{bid}', token=tok)
        assert st_ref == 200
        assert b_ref['battle_id'] == bid and b_ref['turn'] == b['turn']
        assert b_ref['public_log'] == b['public_log']

        # Play to terminal using valid joint commands
        steps = 0
        while b['status'] == 'active' and steps < 120:
            steps += 1
            ui = b['ui']
            assert ui['requires_action'] and len(ui['joint_options']) > 0
            st, b = _http_json(
                base, f'/api/battles/{bid}/action', method='POST', token=tok,
                body={'decision_id': ui['decision_id'], 'command_index': 0},
            )
            assert st == 200
        assert b['status'] == 'terminal'
        assert b['winner'] in ('bot', 'human', 'draw')
        assert b['terminal_reason'] in ('normal_ko', 'draw')

        # Duplicate refresh + forfeit after terminal MUST NOT write a second terminal event
        _http_json(base, f'/api/battles/{bid}', token=tok)
        _http_json(base, f'/api/battles/{bid}/forfeit', method='POST', token=tok, body={})

        # Standalone replay export works
        st_rep, rep_html = _http_text(base, f'/api/battles/{bid}/replay')
        assert st_rep == 200 and 'battle-log-data' in rep_html
        assert 'href="/">&larr; Back to the exhibition</a>' in rep_html

        # 3. CTS privacy check + valid human forfeit (scored = 1, counted under valid_forfeits_human)
        st, cts_created = _http_json(
            base, '/api/battles', method='POST',
            body={'team_id': t1, 'bot_team_id': t0, 'sheet_mode': 'cts', 'seed': [55, 66, 77, 88], 'bot_policy_seed': 202},
        )
        assert st == 201
        cts_b = cts_created['battle']
        for mon in cts_b['opponent_sheet']:
            assert set(mon) == {'level', 'species', 'species_id', 'types', 'base_stats'}
        private_ids = _private_ids(config['pool_teams'][0]['mons'])
        assert all(key not in json.dumps(cts_b).lower() for key in private_ids - _private_ids(cts_b['human_team']))
        st, cts_b = _http_json(base, f'/api/battles/{cts_b["battle_id"]}/action', method='POST',
                               token=cts_created['player_token'],
                               body={'decision_id': cts_b['ui']['decision_id'], 'order': [0, 1, 2, 3]})
        assert st == 200 and cts_b['phase'] == 'move'
        st_f, forfeited = _http_json(
            base, f'/api/battles/{cts_b["battle_id"]}/forfeit', method='POST',
            token=cts_created['player_token'], body={'log_since': cts_b['log_total']},
        )
        assert st_f == 200 and forfeited['terminal_reason'] == 'human_forfeit' and forfeited['winner'] == 'bot'
        assert forfeited['log_offset'] == cts_b['log_total'] and len(forfeited['public_log']) == 1

        # 4. Abandoned disconnect battle (excluded from scored denominator!)
        st, ab_created = _http_json(
            base, '/api/battles', method='POST',
            body={'team_id': t0, 'bot_team_id': t1, 'sheet_mode': 'ots', 'seed': [1, 2, 3, 4], 'bot_policy_seed': 303},
        )
        assert st == 201
        ab_id = ab_created['battle']['battle_id']
        # Force inactivity past abandon_timeout_seconds and reap
        service._rooms[ab_id]['last_activity_at'] = time.time() - 999.0
        reaped = service.reap_abandoned()
        assert reaped == 1

        # 5. Automated test battle (is_test=True -> excluded from scored denominator!)
        st, tst_created = _http_json(
            base, '/api/battles', method='POST',
            body={'team_id': t0, 'bot_team_id': t1, 'sheet_mode': 'ots', 'is_test': True, 'seed': [9, 8, 7, 6], 'bot_policy_seed': 404},
        )
        assert st == 201
        _http_json(
            base, f'/api/battles/{tst_created["battle"]["battle_id"]}/forfeit', method='POST',
            token=tst_created['player_token'], body={},
        )

        # 6. Reconcile scoreboard against raw SQLite terminal_events table!
        st, sb = _http_json(base, '/api/scoreboard')
        assert st == 200
        lt = sb['lifetime']
        assert lt['adjudicated_human_games'] == 2  # battle #1 (normal KO) + battle #2 (valid forfeit)
        assert lt['valid_forfeits_human'] == 1
        assert lt['abandoned_disconnects'] == 1
        assert lt['automated_test_games'] == 1
        assert lt['total_terminal_events'] == 4
        assert lt['bot_wins'] + lt['bot_losses'] + lt['draws'] == 2

        with sqlite3.connect(str(db_path)) as conn:
            raw_count = conn.execute('SELECT COUNT(*) FROM terminal_events').fetchone()[0]
            scored_count = conn.execute('SELECT COUNT(*) FROM terminal_events WHERE scored = 1').fetchone()[0]
            distinct_ids = conn.execute('SELECT COUNT(DISTINCT battle_id) FROM terminal_events').fetchone()[0]
        assert raw_count == 4 and distinct_ids == 4 and scored_count == 2
    finally:
        httpd.shutdown()
        httpd.server_close()
        service.close()
