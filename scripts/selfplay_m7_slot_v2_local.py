"""Milestone 7 step 1: verify confirmed NativeSlotPolicyV2 release over live local Showdown protocol.

Starts the pinned local Showdown server (tmp/showdown-server-aa6d5f0 on 127.0.0.1:8123),
runs 10 games vs heuristic, 10 games vs Pikapro's independent simple_heuristics, and the
9-game robustness suite (timer, live websocket reconnect, forfeit-self, forfeit-opp, stall),
then shuts down the server cleanly. Uses only spent training teams (zero dev/final exposure).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from scripts.selfplay_cluster_eval import load_cluster_model  # noqa: E402
from scripts.selfplay_showdown_robustness import Hooked as HookedOpp  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, pikapro_env as P  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.diverse_opponents import JointHeuristic  # noqa: E402
from src.doubles.selfplay.diverse_projector import Projector  # noqa: E402
from src.doubles.selfplay.native_slot_policy import SlotObservation  # noqa: E402
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2  # noqa: E402
from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.showdown_agent import PolicyHandler  # noqa: E402
from src.doubles.selfplay.slot_v2_showdown_handler import HookedSlotV2Handler, SlotV2ShowdownHandler  # noqa: E402


SERVER_DIR = ROOT / 'tmp/showdown-server-aa6d5f0'
DEFAULT_RELEASE = ROOT / 'tmp/m6-goal-slot-v2-release-01/release-manifest.json'
PORT = 8123


def _wait_port(host: str, port: int, timeout: float = 30.0) -> None:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.25)
    raise RuntimeError(f'Local Showdown server did not open {host}:{port} within {timeout}s')


def _model_sha256(model) -> str:
    h = hashlib.sha256()
    sd = model.state_dict()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode('utf-8'))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


class RecordingSlotV2Handler(SlotV2ShowdownHandler):
    """Records exact protocol line batches and chosen decisions for sampling-law replay verification."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.recorded_batches: list[list[str]] = []
        self.recorded_decisions: list[dict] = []

    def feed(self, room, lines: list[str]) -> bool:
        self.recorded_batches.append(list(lines))
        return super().feed(room, lines)

    def _choose(self, room) -> str | None:
        before = len(self.log)
        choice = super()._choose(room)
        if choice is not None and len(self.log) > before:
            self.recorded_decisions.append({
                'batch_index': len(self.recorded_batches) - 1,
                'choice': choice,
                'log_prob': self.log[-1]['log_prob'],
                'phase': self.log[-1]['phase'],
            })
        return choice


def _verify_saved_action_reproduction(model, layout, packed_team: str, fmt: str, username: str,
                                      seed: int, batches: list[list[str]], expected: list[dict]) -> dict:
    """Replay saved Showdown protocol lines through a fresh handler under the same seed and verify 100% match."""
    class _DummyRoom:
        def __init__(self, rid: str):
            self.id = rid
            self.state = None

    fresh_log = []
    handler = SlotV2ShowdownHandler(model, layout, packed_team, fmt, username, seed=seed, log=fresh_log)
    room = _DummyRoom(f'replay-{username}')
    handler.open(room)

    decision_at = {d['batch_index']: d for d in expected}
    matched = 0
    max_lp_diff = 0.0
    for idx, batch in enumerate(batches):
        needs = handler.feed(room, batch)
        if idx in decision_at:
            require(needs, f'Replay handler did not request action at batch {idx}')
            got = handler._choose(room)
            exp = decision_at[idx]
            require(got == exp['choice'], f'Action mismatch at batch {idx}: got={got!r} exp={exp["choice"]!r}')
            lp_diff = abs(fresh_log[-1]['log_prob'] - exp['log_prob'])
            max_lp_diff = max(max_lp_diff, lp_diff)
            require(lp_diff < 1e-4, f'Log-prob drift {lp_diff} at batch {idx}')
            matched += 1
    require(matched == len(expected) and matched > 0, f'Expected {len(expected)} reproduced decisions, got {matched}')
    return {'decisions_reproduced': matched, 'max_log_prob_diff': max_lp_diff, 'exact_match': True}


def _load_release(manifest_path: Path | None, ckpt_path: Path | None = None, device: str = 'cpu'):
    pk = load_pikapro()
    from pikapro.rl import VecEnv, action_table

    corpus_train = json.loads((ROOT / 'tmp/selfplay-p1b-build-05/corpus-train.json').read_text(encoding='utf-8'))['teams']
    probe = VecEnv(FORMAT, n=1, teams=((corpus_train[0]['packed_team'], corpus_train[1]['packed_team']),),
                   threads=1, masks='joint', opponent='external')
    layout = SlotObservation.from_columns(probe.observation['columns'])
    slot_size = pk.ActionSpace(FORMAT).slot_size
    del probe

    if ckpt_path is not None:
        model, meta, _ = load_cluster_model(ckpt_path, pk, layout, slot_size, device)
        manifest = {
            'source': 'checkpoint',
            'checkpoint': str(ckpt_path),
            'checkpoint_sha256': file_hash(ckpt_path),
            'model_sha256': _model_sha256(model),
            'meta': {k: v for k, v in meta.items() if isinstance(v, (int, float, str, bool))},
            'device': device,
        }
        return manifest, model, layout

    assert manifest_path is not None
    manifest = archive.strict_json(manifest_path)
    require(manifest['confirmed'] is True, 'Release manifest must be Milestone 6 confirmed')
    ckpt = archive.checked(manifest['checkpoint'])
    cfg = archive.strict_json(archive.checked(manifest['inference_config']))
    model = NativeSlotPolicyV2(layout, action_table(FORMAT), slot_size,
                               width=cfg['width'], cond_dim=cfg['cond_dim']).to(cfg['device']).eval()
    loaded = torch.load(ckpt, weights_only=True, map_location='cpu')
    model.load_state_dict(loaded['model'], strict=True)
    manifest['model_sha256'] = _model_sha256(model)
    return manifest, model, layout


async def _run_all(out: Path, manifest_path: Path | None, ckpt_path: Path | None, device: str,
                   server_addr: str, games_per_series: int, stall_seconds: float):
    from pikapro.showdown import SessionHandler, ShowdownClient

    manifest, model, layout = _load_release(manifest_path, ckpt_path=ckpt_path, device=device)
    _, _, proposal, corpora = assets(open_corpora=True)
    dex = archive.strict_json(archive.checked(proposal['dex']))
    build = archive.strict_json(archive.checked(proposal['build']))
    train = proposal['pool']['selected']['train']
    fmt = REGULATION.doubles_format

    bridge = P.ViewBridge(build['engine_root'])
    projector = Projector(dex)
    rng = random.Random(2026112907)
    all_log = []
    series_results = {}
    sheet_repro = {}

    try:
        # 0. CTS and OTS saved-action reproduction under the release's exact sampling law!
        for sheet_name, chal_fmt in (('cts', fmt), ('ots', f'{fmt}@@@Force Open Team Sheets')):
            a, b = rng.sample(range(len(train)), 2)
            packed = bridge.call({'op': 'pack', 'format_id': fmt,
                                  'teams': [corpora['train'].runtime_team(train[a]),
                                            corpora['train'].runtime_team(train[b])]})['packed']
            u_me = f'slotv2-rep-{sheet_name}'
            u_opp = f'opprep-{sheet_name}'
            seed = 6100 if sheet_name == 'cts' else 6200
            me = RecordingSlotV2Handler(model, layout, packed[0], fmt, u_me, seed=seed, log=all_log)
            opp = SessionHandler('simple_heuristics')
            async with ShowdownClient(u_me, server=server_addr, handler=me) as A, \
                       ShowdownClient(u_opp, server=server_addr, handler=opp) as B:
                accept = asyncio.create_task(B.accept_challenges(u_me, n=1, team=packed[1], format=chal_fmt))
                ra = (await A.challenge(u_opp, chal_fmt, packed[0], n=1))[0]
                await accept
            has_showteam = any(line.startswith('|showteam|') for batch in me.recorded_batches for line in batch)
            if sheet_name == 'ots':
                require(has_showteam, 'OTS challenge did not receive |showteam| protocol line!')
            repro = _verify_saved_action_reproduction(
                model, layout, packed[0], fmt, u_me, seed, me.recorded_batches, me.recorded_decisions
            )
            sheet_repro[sheet_name] = {
                'challenge_format': chal_fmt,
                'has_showteam': has_showteam,
                'won': getattr(ra, 'won', None),
                'turns': getattr(ra, 'turns', None),
                'invalid': (getattr(ra, 'extras', None) or {}).get('invalid', 0),
                'fallbacks': getattr(ra, 'fallbacks', 0),
                **repro,
            }
            print(f'M7 {sheet_name.upper()} saved-action reproduction: {repro["decisions_reproduced"]} decisions '
                  f'exact_match={repro["exact_match"]} max_lp_diff={repro["max_log_prob_diff"]:.2e} '
                  f'showteam={has_showteam}', flush=True)
        # 1. Play 10 live Showdown games vs heuristic and 10 vs independent simple_heuristics.
        for opp_name in ('heuristic', 'simple_heuristics'):
            rows = []
            for g in range(games_per_series):
                a, b = rng.sample(range(len(train)), 2)
                packed = bridge.call({'op': 'pack', 'format_id': fmt,
                                      'teams': [corpora['train'].runtime_team(train[a]),
                                                corpora['train'].runtime_team(train[b])]})['packed']
                u_me = f'slotv2-{opp_name[:3]}-{g}'
                u_opp = f'opp-{opp_name[:3]}-{g}'
                me = SlotV2ShowdownHandler(model, layout, packed[0], fmt, u_me, seed=7000 + g, log=all_log)
                if opp_name == 'heuristic':
                    h = JointHeuristic(dex)
                    opp = PolicyHandler(bridge, projector, lambda actor, h=h: h.decision(actor).candidate,
                                        packed[1], packed[1], fmt, dex, log=all_log)
                else:
                    opp = SessionHandler('simple_heuristics')
                t0 = time.perf_counter()
                async with ShowdownClient(u_me, server=server_addr, handler=me) as A, \
                           ShowdownClient(u_opp, server=server_addr, handler=opp) as B:
                    accept = asyncio.create_task(B.accept_challenges(u_me, n=1, team=packed[1], format=fmt))
                    ra = (await A.challenge(u_opp, fmt, packed[0], n=1))[0]
                    rb = (await accept)[0]
                row = {
                    'game': g, 'teams': [train[a], train[b]], 'won': getattr(ra, 'won', None),
                    'opponent_won': getattr(rb, 'won', None), 'turns': getattr(ra, 'turns', None),
                    'fallbacks': getattr(ra, 'fallbacks', None), 'invalid': getattr(ra, 'invalid', None),
                    'extras': getattr(ra, 'extras', None), 'error': str(getattr(ra, 'error', None)),
                    'seconds': time.perf_counter() - t0,
                }
                rows.append(row)
            wins = sum(1 for r in rows if r['won'] is True)
            invalids = sum((r['extras'] or {}).get('invalid', 0) for r in rows)
            unavail = sum((r['extras'] or {}).get('unavailable', 0) for r in rows)
            fallbacks = sum(r['fallbacks'] or 0 for r in rows)
            series_results[opp_name] = {
                'games': len(rows), 'completed': sum(1 for r in rows if r['won'] in (True, False)),
                'wins': wins, 'invalid': invalids, 'unavailable': unavail, 'fallbacks': fallbacks, 'rows': rows,
            }
            print(f'M7 series vs {opp_name}: {len(rows)} games, wins={wins}, invalid={invalids}, '
                  f'unavail={unavail}, fallbacks={fallbacks}', flush=True)

        # 2. Robustness scenarios: timer, reconnect, forfeit-self, forfeit-opp, stall.
        plan = [('timer', 2), ('reconnect', 2), ('forfeit-self', 2), ('forfeit-opp', 2), ('stall', 1)]
        robust_rows = []
        idx = 0
        for scenario, count in plan:
            for g in range(count):
                a, b = rng.sample(range(len(train)), 2)
                packed = bridge.call({'op': 'pack', 'format_id': fmt,
                                      'teams': [corpora['train'].runtime_team(train[a]),
                                                corpora['train'].runtime_team(train[b])]})['packed']
                u_me = f'slotv2-r{idx}'
                u_opp = f'oppr-{idx}'
                mine = {'reconnect': 'reconnect', 'forfeit-self': 'forfeit', 'stall': 'stall'}.get(scenario)
                at_step = 2 if scenario == 'reconnect' else 3
                me = HookedSlotV2Handler(model, layout, packed[0], fmt, u_me, seed=9000 + idx, log=all_log,
                                         action=mine, at=at_step, stall=stall_seconds)
                h = JointHeuristic(dex)
                opp = HookedOpp(bridge, projector, lambda actor, h=h: h.decision(actor).candidate,
                                packed[1], packed[1], fmt, dex, log=all_log,
                                action='forfeit' if scenario == 'forfeit-opp' else None, at=3)
                timer = scenario in ('timer', 'stall')
                t0 = time.perf_counter()
                async with ShowdownClient(u_me, server=server_addr, handler=me, timer=timer) as A, \
                           ShowdownClient(u_opp, server=server_addr, handler=opp, timer=timer) as B:
                    me.client, opp.client = A, B
                    accept = asyncio.create_task(B.accept_challenges(u_me, n=1, team=packed[1], format=fmt))
                    ra = (await A.challenge(u_opp, fmt, packed[0], n=1))[0]
                    rb = (await accept)[0]
                row = {
                    'scenario': scenario, 'game': g, 'won': getattr(ra, 'won', None),
                    'opponent_won': getattr(rb, 'won', None), 'turns': getattr(ra, 'turns', None),
                    'fallbacks': getattr(ra, 'fallbacks', None), 'invalid': getattr(ra, 'invalid', None),
                    'extras': getattr(ra, 'extras', None), 'fired': me.fired + opp.fired,
                    'opens': dict(me.opens), 'seconds': time.perf_counter() - t0,
                }
                robust_rows.append(row)
                print(f'M7 robustness {scenario}[{g}]: won={row["won"]} opp_won={row["opponent_won"]} '
                      f'opens={row["opens"]} fallbacks={row["fallbacks"]} invalid={(row["extras"] or {}).get("invalid", 0)} '
                      f'({row["seconds"]:.1f}s)', flush=True)
                idx += 1
    finally:
        bridge.close()

    lat_ms = [e['ms'] for e in all_log if 'ms' in e]
    report = {
        'schema': 'm7-local-protocol-slot-v2-v2',
        'regulation': REGULATION.code,
        'format_id': fmt,
        'release_manifest': binding(manifest_path) if manifest_path is not None else None,
        'checkpoint': manifest.get('checkpoint'),
        'checkpoint_sha256': manifest.get('checkpoint_sha256'),
        'model_sha256': manifest.get('model_sha256'),
        'server': server_addr,
        'sheet_reproduction': sheet_repro,
        'series': series_results,
        'robustness': robust_rows,
        'decisions_logged': len(lat_ms),
        'decision_p95_ms': float(np.quantile(lat_ms, 0.95)) if lat_ms else None,
        'decision_p99_ms': float(np.quantile(lat_ms, 0.99)) if lat_ms else None,
        'total_invalid': sum(s['invalid'] for s in series_results.values())
                         + sum((r['extras'] or {}).get('invalid', 0) for r in robust_rows)
                         + sum(sr['invalid'] for sr in sheet_repro.values()),
        'total_unavailable': sum(s['unavailable'] for s in series_results.values())
                             + sum((r['extras'] or {}).get('unavailable', 0) for r in robust_rows),
        'total_fallbacks': sum(s['fallbacks'] for s in series_results.values())
                           + sum(r['fallbacks'] or 0 for r in robust_rows)
                           + sum(sr['fallbacks'] or 0 for sr in sheet_repro.values()),
        'all_passed': (
            all(sr['exact_match'] and sr['invalid'] == 0 and (sr['fallbacks'] or 0) == 0 for sr in sheet_repro.values())
            and all(s['completed'] == s['games'] and s['invalid'] == 0 and s['unavailable'] == 0 and s['fallbacks'] == 0
                    for s in series_results.values())
            and all(r['won'] in (True, False) and (r['extras'] or {}).get('invalid', 0) == 0
                    and (r['fallbacks'] or 0) == 0 for r in robust_rows)
        ),
    }
    write_json(out / 'report.json', report)
    write_json(out / 'decisions.json', all_log)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'tmp/m7-goal-slot-v2-local-01')
    p.add_argument('--release', type=Path, default=DEFAULT_RELEASE)
    p.add_argument('--ckpt', type=Path, default=None, help='Load a cluster checkpoint directly (e.g. w256_10m_seed0/final.pt)')
    p.add_argument('--device', default='cpu')
    p.add_argument('--games', type=int, default=10)
    p.add_argument('--stall', type=float, default=150.0)
    args = p.parse_args()

    out = fresh_output(args.out)
    out.mkdir(parents=True)
    server = subprocess.Popen(
        ['node', 'pokemon-showdown', 'start', '--no-security', str(PORT)],
        cwd=str(SERVER_DIR), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        _wait_port('127.0.0.1', PORT, timeout=30.0)
        rel = None if args.ckpt is not None else args.release
        report = asyncio.run(_run_all(out, rel, args.ckpt, args.device, f'localhost:{PORT}', args.games, args.stall))
        print('M7 LOCAL PROTOCOL ALL_PASSED:', report['all_passed'],
              'p95_ms:', round(report['decision_p95_ms'], 2), flush=True)
        require(report['all_passed'], 'One or more Milestone 7 local protocol checks failed')
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == '__main__':
    main()
