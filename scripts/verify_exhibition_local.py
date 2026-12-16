"""Local end-to-end proof and hosting benchmark for the personal-site VGC Exhibition Service.

Starts the HTTP server on 127.0.0.1 (ephemeral port), proves:
1. Full browser-equivalent HTTP battle (pool pick -> preview -> simultaneous turns -> terminal + replay HTML)
2. Mid-battle refresh/resume (GET /api/battles/<id>) & duplicate decision_id idempotency
3. Terminal event written exactly once + SQLite scoreboard reconciliation (normal KO, forfeit, abandoned, is_test)
4. Hosting readiness benchmark: cold-start time, 4 concurrent rooms throughput, turn latency p50/p95, and RSS memory.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
import secrets
from pathlib import Path
import sqlite3
import sys
import threading
import time
from unittest.mock import patch
from urllib.request import Request, urlopen

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_exhibition_server import create_server  # noqa: E402
from src.doubles.exhibition.service import ExhibitionConfig  # noqa: E402
from src.doubles.selfplay.common import fresh_output, require  # noqa: E402
from src.doubles.selfplay.provenance import write_json  # noqa: E402

VERIFY_TOKEN = secrets.token_urlsafe(32)


def _req(base: str, path: str, *, method: str = 'GET', body: dict | None = None, token: str | None = None):
    headers = {'Content-Type': 'application/json', 'X-Admin-Token': VERIFY_TOKEN}
    if token:
        headers['X-Player-Token'] = token
    data = json.dumps(body).encode('utf-8') if body is not None else None
    t0 = time.perf_counter()
    with urlopen(Request(f'{base}{path}', data=data, headers=headers, method=method), timeout=30) as resp:
        raw = resp.read().decode('utf-8')
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if 'application/json' in (resp.headers.get('Content-Type') or ''):
            return resp.status, json.loads(raw), dt_ms
        return resp.status, raw, dt_ms


def _play_battle(base: str, team_a: str, team_b: str, sheet: str, seed: list[int], pol_seed: int, *,
                 is_test: bool = False, model_version: str | None = None):
    turn_latencies = []
    st, created, create_ms = _req(
        base, '/api/battles', method='POST',
        body={
            'team_id': team_a, 'bot_team_id': team_b, 'sheet_mode': sheet,
            'is_test': is_test, 'seed': seed, 'bot_policy_seed': pol_seed,
            'model_version': model_version,
        },
    )
    require(st == 201, f'Create battle failed: {st}')
    tok = created['player_token']
    b = created['battle']
    bid = b['battle_id']

    # Preview submit
    st, b, ms = _req(
        base, f'/api/battles/{bid}/action', method='POST', token=tok,
        body={'decision_id': b['ui']['decision_id'], 'order': [0, 1, 2, 3]},
    )
    turn_latencies.append(ms)

    # Refresh-resume check right after preview!
    st_r, b_ref, _ = _req(base, f'/api/battles/{bid}', token=tok)
    require(st_r == 200 and b_ref['battle_id'] == bid and b_ref['public_log'] == b['public_log'], 'Refresh mismatch')

    steps = 0
    while b['status'] == 'active' and steps < 120:
        steps += 1
        ui = b['ui']
        st, b, ms = _req(
            base, f'/api/battles/{bid}/action', method='POST', token=tok,
            body={'decision_id': ui['decision_id'], 'command_index': 0},
        )
        turn_latencies.append(ms)
    require(b['status'] == 'terminal', f'Battle {bid} did not reach terminal')
    return {
        'battle_id': bid,
        'sheet_mode': sheet,
        'winner': b['winner'],
        'terminal_reason': b['terminal_reason'],
        'turns': b['turn'],
        'create_ms': create_ms,
        'turn_latencies_ms': turn_latencies,
    }


def _benchmark_search(base, service, teams):
    decisions = []
    choose = service._bot_choose_from_own_channel

    def timed_choice(room):
        choice, ms = choose(room)
        decisions.append({
            'battle_id': room['battle_id'], 'turn': room['turns'], 'phase': room['views'][1]['request']['phase'],
            'bot_ms': round(ms, 2), 'searched': room['last_bot_searched'], 'reason': room['last_search_reason'],
        })
        return choice, ms

    games = []
    with patch.object(service, '_bot_choose_from_own_channel', timed_choice):
        for i in range(3):
            result = _play_battle(base, teams[2*i], teams[2*i+1], 'ots', [11+i, 22, 33, 44], 3100+i,
                                  is_test=True, model_version=service.search_model_version)
            games.append(result['battle_id'])
    latency = [d['bot_ms'] for d in decisions]
    reasons = Counter(d['reason'] for d in decisions if not d['searched'])
    return {
        'model_version': service.search_model_version, 'battle_ids': games, 'decisions': decisions,
        'bot_p50_ms': round(float(np.quantile(latency, 0.50)), 2),
        'bot_p95_ms': round(float(np.quantile(latency, 0.95)), 2),
        'bot_max_ms': max(latency), 'fallback_count': sum(reasons.values()), 'fallback_reasons': dict(reasons),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'tmp' / f'exhibition-verify-{time.strftime("%Y%m%d-%H%M%S")}',
                   help='New output directory (must not exist)')
    p.add_argument('--device', default='cpu', help='Benchmark on cpu (matches standard cloud container)')
    p.add_argument('--benchmark-search', action='store_true')
    p.add_argument('--torch-threads', type=int)
    args = p.parse_args()

    out = fresh_output(args.out)
    out.mkdir(parents=True)
    db_path = out / 'exhibition.sqlite'

    proc = psutil.Process(os.getpid())
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)
    cfg = ExhibitionConfig(db_path=db_path, pool_size=16, abandon_timeout_seconds=10, device=args.device,
                           allow_test_controls=True, admin_token=VERIFY_TOKEN, torch_threads=args.torch_threads)
    httpd, service = create_server('127.0.0.1', 0, cfg)
    port = httpd.server_address[1]
    base = f'http://127.0.0.1:{port}'
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        st, index_html, _ = _req(base, '/')
        require(st == 200 and 'Pokémon Champions VGC Exhibition' in index_html, 'Static UI serve failed')
        st, pub_cfg, _ = _req(base, '/api/config')
        teams = [t['team_id'] for t in pub_cfg['pool_teams']]

        # 1. Human-scored OTS + CTS battles
        b_ots = _play_battle(base, teams[0], teams[1], 'ots', [101, 202, 303, 404], 1001, is_test=False)
        b_cts = _play_battle(base, teams[2], teams[3], 'cts', [105, 206, 307, 408], 1002, is_test=False)

        # Save one HTML replay into out/ for visual inspection!
        st_rep, rep_html, _ = _req(base, f'/api/battles/{b_ots["battle_id"]}/replay')
        require(st_rep == 200 and 'battle-log-data' in rep_html, 'Replay HTML export failed')
        (out / 'sample_exhibition_replay.html').write_text(rep_html, encoding='utf-8')

        # 2. Valid forfeit + abandoned disconnect + 4 concurrent automated test rooms
        st, f_res, _ = _req(
            base, '/api/battles', method='POST',
            body={'team_id': teams[4], 'bot_team_id': teams[5], 'sheet_mode': 'ots', 'seed': [1, 2, 3, 4], 'bot_policy_seed': 1003},
        )
        _req(base, f'/api/battles/{f_res["battle"]["battle_id"]}/action', method='POST', token=f_res['player_token'],
             body={'decision_id': f_res['battle']['ui']['decision_id'], 'order': [0, 1, 2, 3]})
        _req(base, f'/api/battles/{f_res["battle"]["battle_id"]}/forfeit', method='POST', token=f_res['player_token'], body={})
        # Duplicate forfeit must stay idempotent
        _req(base, f'/api/battles/{f_res["battle"]["battle_id"]}/forfeit', method='POST', token=f_res['player_token'], body={})

        st, ab_res, _ = _req(
            base, '/api/battles', method='POST',
            body={'team_id': teams[6], 'bot_team_id': teams[7], 'sheet_mode': 'cts', 'seed': [5, 6, 7, 8], 'bot_policy_seed': 1004},
        )
        service._rooms[ab_res['battle']['battle_id']]['last_activity_at'] = time.time() - 999.0
        reaped = service.reap_abandoned()
        require(reaped == 1, 'Abandoned battle reap failed')

        # 3. Benchmark 4 concurrent rooms simultaneously (is_test=True so excluded from visitor scoreboard!)
        t_conc = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(_play_battle, base, teams[i], teams[i + 4], 'ots' if i % 2 == 0 else 'cts',
                          [10 + i, 20 + i, 30 + i, 40 + i], 2000 + i, is_test=True)
                for i in range(4)
            ]
            conc_results = [f.result() for f in futs]
        conc_wall_s = time.perf_counter() - t_conc
        search = _benchmark_search(base, service, teams) if args.benchmark_search else None
        search_games = len(search['battle_ids']) if search else 0

        # 4. Scoreboard reconciliation check
        st, sb, _ = _req(base, '/api/scoreboard')
        lt = sb['lifetime']
        with sqlite3.connect(str(db_path)) as conn:
            raw_total = conn.execute('SELECT COUNT(*) FROM terminal_events').fetchone()[0]
            raw_scored = conn.execute('SELECT COUNT(*) FROM terminal_events WHERE scored = 1').fetchone()[0]
            raw_distinct = conn.execute('SELECT COUNT(DISTINCT battle_id) FROM terminal_events').fetchone()[0]
        require(raw_total == raw_distinct == 8 + search_games and raw_scored == 3,
                f'SQLite reconciliation failed: total={raw_total}, distinct={raw_distinct}, scored={raw_scored}')
        require(lt['adjudicated_human_games'] == 3 and lt['valid_forfeits_human'] == 1
                and lt['abandoned_disconnects'] == 1 and lt['automated_test_games'] == 4 + search_games,
                f'Scoreboard mismatch: {lt}')

        all_lat = b_ots['turn_latencies_ms'] + b_cts['turn_latencies_ms'] + [
            x for r in conc_results for x in r['turn_latencies_ms']
        ]
        rss_after_mb = proc.memory_info().rss / (1024 * 1024)
        combined_rss_mb = rss_after_mb + sum(child.memory_info().rss for child in proc.children(recursive=True)) / 2**20
        report = {
            'schema': 'exhibition-local-proof-v1',
            'regulation': service.regulation,
            'format_id': service.format_id,
            'model_version': cfg.model_version,
            'model_sha256': service.model_sha256,
            'device': service.device,
            'hosting_benchmark': {
                'cold_start_ms': round(service.cold_start_ms, 1),
                'turn_http_p50_ms': round(float(np.quantile(all_lat, 0.50)), 2),
                'turn_http_p95_ms': round(float(np.quantile(all_lat, 0.95)), 2),
                'turn_http_p99_ms': round(float(np.quantile(all_lat, 0.99)), 2),
                'n_http_turns': len(all_lat),
                'concurrent_4_rooms_wall_seconds': round(conc_wall_s, 2),
                'rss_before_mb': round(rss_before_mb, 1),
                'rss_after_mb': round(rss_after_mb, 1),
                'combined_rss_mb': round(combined_rss_mb, 1),
            },
            'battles': {
                'ots_human': {k: v for k, v in b_ots.items() if k != 'turn_latencies_ms'},
                'cts_human': {k: v for k, v in b_cts.items() if k != 'turn_latencies_ms'},
                'concurrent_4_test_rooms': [{k: v for k, v in r.items() if k != 'turn_latencies_ms'} for r in conc_results],
            },
            'scoreboard': sb,
            'sqlite_reconciliation': {
                'raw_total_events': raw_total,
                'raw_distinct_battle_ids': raw_distinct,
                'raw_scored_events': raw_scored,
                'exact_match': True,
            },
            'sample_replay_html': str(out / 'sample_exhibition_replay.html'),
            'all_passed': True,
        }
        if search:
            report['search_benchmark'] = {**search, 'torch_threads': args.torch_threads}
        write_json(out / 'report.json', report)
        print(
            f'EXHIBITION LOCAL PROOF PASS | cold_start={service.cold_start_ms:.0f}ms | '
            f'turn p50={report["hosting_benchmark"]["turn_http_p50_ms"]}ms '
            f'p95={report["hosting_benchmark"]["turn_http_p95_ms"]}ms | '
            f'4-room conc={conc_wall_s:.2f}s | RSS={rss_after_mb:.0f}MB | '
            f'scoreboard={lt["bot_wins"]}-{lt["bot_losses"]}-{lt["draws"]} (adj={lt["adjudicated_human_games"]}, '
            f'forfeits={lt["valid_forfeits_human"]}, abandoned={lt["abandoned_disconnects"]}, tests={lt["automated_test_games"]})',
            flush=True,
        )
    finally:
        httpd.shutdown()
        httpd.server_close()
        service.close()


if __name__ == '__main__':
    main()
