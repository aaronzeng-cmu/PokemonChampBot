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


def _http_json(base: str, path: str, *, method: str = 'GET', body: dict | None = None, token: str | None = None):
    headers = {'Content-Type': 'application/json'}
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


def test_exhibition_full_lifecycle_refresh_idempotency_and_reconciliation(tmp_path: Path):
    db_path = tmp_path / 'exhibition_test.sqlite'
    cfg = ExhibitionConfig(db_path=db_path, pool_size=6, abandon_timeout_seconds=10, device='cpu')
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
        assert b['phase'] in ('move', 'switch', 'terminal')

        # Duplicate retry with previous decision_id is idempotent (does not advance or error!)
        st_dup, b_dup = _http_json(
            base, f'/api/battles/{bid}/action', method='POST', token=tok,
            body={'decision_id': dec0, 'order': [0, 1, 2, 3]},
        )
        assert st_dup == 200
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

        # 3. CTS privacy check + valid human forfeit (scored = 1, counted under valid_forfeits_human)
        st, cts_created = _http_json(
            base, '/api/battles', method='POST',
            body={'team_id': t1, 'bot_team_id': t0, 'sheet_mode': 'cts', 'seed': [55, 66, 77, 88], 'bot_policy_seed': 202},
        )
        assert st == 201
        cts_b = cts_created['battle']
        assert 'moves' not in cts_b['opponent_sheet'][0] and 'item' not in cts_b['opponent_sheet'][0]
        st_f, forfeited = _http_json(
            base, f'/api/battles/{cts_b["battle_id"]}/forfeit', method='POST',
            token=cts_created['player_token'], body={},
        )
        assert st_f == 200 and forfeited['terminal_reason'] == 'human_forfeit' and forfeited['winner'] == 'bot'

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
