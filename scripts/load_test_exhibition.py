"""Play concurrent test games against an exhibition server and print a JSON load report."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import statistics
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import psutil


def percentiles(samples):
    ordered = sorted(samples)
    return {f'p{p}': round(ordered[math.ceil(p * len(ordered) / 100) - 1], 2) if ordered else None
            for p in (50, 95, 99)}


class LoadTest:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.statuses = Counter()
        self.latencies = {'standard': [], 'expert': []}
        self.waits = []
        self.finished = self.max_position = self.peak_active = self.peak_rss = 0
        self.errors = []
        self.process = psutil.Process(args.server_pid) if args.server_pid else None
        self.leftovers = []

    def request(self, path, *, method='GET', body=None, token=None):
        headers = {'X-Admin-Token': self.args.admin_token, 'Content-Type': 'application/json'}
        if token:
            headers['X-Player-Token'] = token
        data = json.dumps(body).encode() if body is not None else None
        req = Request(self.args.base.rstrip('/') + path, data=data, headers=headers, method=method)
        start = time.perf_counter()
        try:
            response = urlopen(req, timeout=30)
        except HTTPError as exc:
            response = exc
        with response:
            raw = response.read()
            elapsed = (time.perf_counter() - start) * 1000
            with self.lock:
                self.statuses[response.status] += 1
            return response.status, json.loads(raw) if raw else {}, elapsed, int(response.headers.get('Retry-After', 2))

    def pause(self, seconds):
        time.sleep(max(0, min(seconds, self.end - time.monotonic())))

    def retry(self, path, **kwargs):
        while time.monotonic() < self.end:
            status, result, ms, retry_after = self.request(path, **kwargs)
            if status in (429, 503):
                if status == 503 and result.get('code') != 'server_busy':
                    raise RuntimeError(f'Unexpected 503 on {path}: {result}')
                self.pause(retry_after)
                continue
            if status >= 400 and result.get('code') != 'ticket_not_found':
                raise RuntimeError(f'{path}: HTTP {status} {result}')
            return status, result, ms
        return None, {}, None

    def player(self, index):
        rng = random.Random(self.args.seed + index)
        ticket = battle = token = None
        try:
            while time.monotonic() < self.end:
                kind = 'expert' if rng.random() < self.args.expert_share else 'standard'
                team, opponent = rng.sample(self.teams, 2) if len(self.teams) > 1 else self.teams * 2
                options = dict(team_id=team, bot_team_id=opponent, model_version=self.models[kind], is_test=True,
                               seed=[rng.randrange(65536) for _ in range(4)], bot_policy_seed=rng.randrange(2**30))
                status, result, _ = self.retry('/api/battles', method='POST', body=options)
                queued_at = time.monotonic()
                while status == 202:
                    ticket = result['ticket']
                    with self.lock:
                        self.max_position = max(self.max_position, result['position'])
                    self.pause(3)
                    poll, info, _ = self.retry('/api/queue/' + ticket)
                    if poll in (404, None):
                        status = poll
                        break
                    if info['ready']:
                        status, result, _ = self.retry('/api/battles', method='POST',
                                                       body={'ticket': ticket, 'is_test': True})
                if status is None:
                    break
                if status == 404:
                    ticket = None
                    continue
                if status != 201:
                    raise RuntimeError(f'Unexpected create status {status}')
                if ticket:
                    with self.lock:
                        self.waits.append(time.monotonic() - queued_at)
                    ticket = None
                token, state = result['player_token'], result['battle']
                battle = '/api/battles/' + state['battle_id']
                if not state['is_test']:
                    raise RuntimeError('Server did not mark the game as a test')
                while state['status'] == 'active':
                    ui = state['ui']
                    body = dict(decision_id=ui['decision_id'], log_since=state['log_total'])
                    if ui['phase'] == 'preview':
                        body['order'] = rng.choice(ui['preview_orders'])
                    else:
                        self.pause(rng.uniform(1, 4))
                        body['command_index'] = rng.choice(ui['joint_options'])['index']
                    status, state, ms = self.retry(battle + '/action', method='POST', body=body, token=token)
                    if status is None:
                        return
                    with self.lock:
                        self.latencies[kind].append(ms)
                with self.lock:
                    self.finished += 1
                battle = None
        except Exception as exc:
            with self.lock:
                self.errors.append(str(exc))
        finally:
            with self.lock:
                if ticket or battle:
                    self.leftovers.append((ticket, battle, token))

    def run(self):
        status, config, _, _ = self.request('/api/config')
        if status != 200:
            raise RuntimeError(f'Cannot read config: HTTP {status}')
        self.teams = [t['team_id'] for t in config['pool_teams']]
        self.models = {m['kind']: m['model_version'] for m in config['models'] if m['available']}
        self.end = time.monotonic() + self.args.duration
        with ThreadPoolExecutor(max_workers=self.args.players) as pool:
            workers = [pool.submit(self.player, i) for i in range(self.args.players)]
            while time.monotonic() < self.end:
                next_poll = time.monotonic() + 2
                status, health, _, _ = self.request('/api/health')
                if status == 200:
                    self.peak_active = max(self.peak_active, health['active_battles'])
                else:
                    self.errors.append(f'Health returned HTTP {status}')
                if self.process:
                    rss = self.process.memory_info().rss
                    for child in self.process.children(recursive=True):
                        try:
                            rss += child.memory_info().rss
                        except psutil.NoSuchProcess:
                            pass
                    self.peak_rss = max(self.peak_rss, rss)
                self.pause(max(0, next_poll - time.monotonic()))
            for worker in workers:
                worker.result()

        # End the measurement before releasing unfinished games and tickets.
        statuses = self.statuses.copy()
        for ticket, battle, token in self.leftovers:
            if ticket:
                self.request('/api/queue/' + ticket, method='DELETE')
            elif battle:
                self.request(battle + '/forfeit', method='POST', body={}, token=token)
        samples = self.latencies['standard'] + self.latencies['expert']
        return dict(players=self.args.players, duration_s=self.args.duration, expert_share=self.args.expert_share,
                    seed=self.args.seed, games_finished=self.finished, action_latency_ms=percentiles(samples),
                    action_latency_ms_by_kind={k: percentiles(v) for k, v in self.latencies.items()},
                    action_samples={k: len(v) for k, v in self.latencies.items()},
                    responses_5xx=sum(n for s, n in statuses.items() if 500 <= s < 600),
                    responses_429=statuses[429], responses_503=statuses[503], max_queue_position=self.max_position,
                    queue_admissions=len(self.waits), mean_queue_wait_s=round(statistics.mean(self.waits), 2) if self.waits else None,
                    peak_active_battles=self.peak_active, peak_combined_rss_bytes=self.peak_rss if self.process else None,
                    errors=self.errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True)
    parser.add_argument('--players', type=int, required=True)
    parser.add_argument('--duration', type=float, required=True)
    parser.add_argument('--admin-token', required=True)
    parser.add_argument('--expert-share', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--server-pid', type=int)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.players < 1 or args.duration <= 0 or not 0 <= args.expert_share <= 1:
        parser.error('Expected positive players and duration and expert share between 0 and 1')
    report = LoadTest(args).run()
    output = json.dumps(report, indent=2)
    print(output)
    if args.out:
        args.out.write_text(output + '\n', encoding='utf-8')
    return bool(report['errors'] or report['responses_5xx'] > report['responses_503'])


if __name__ == '__main__':
    raise SystemExit(main())
