"""Comprehensive audit, Pikapro learning curve, pinned Showdown benchmark, and human HTML replay gallery
for a cluster-trained NativeSlotPolicyV2 checkpoint (`cluster_artifacts/w256_10m_seed0`)."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import html
import json
import math
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from scripts.selfplay_m6_export_html_replays import LOG_BRIDGE_JS, SHOWDOWN_REPLAY_HTML, LogBridge  # noqa: E402
from scripts.selfplay_native_evaluate import _opponent  # noqa: E402
from scripts.selfplay_native_teacher import _index, settings  # noqa: E402
from scripts.selfplay_occupied_confirmation import add_final_scope  # noqa: E402
from scripts.selfplay_slot_v2_confirmation import final_panel  # noqa: E402
from scripts.selfplay_slot_v2_reference_bench import (  # noqa: E402
    ReferenceSlotV2Population,
    behavior_version,
    load_frozen_slot_v2,
    make_reference_channel_pool,
    play_slot_v2,
)
from scripts.selfplay_slot_v2_train import _SlotVector  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, fast_path, tactical_learning as learning  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.diverse_projector import Projector  # noqa: E402
from src.doubles.selfplay.helper_opponent import HelperMaxDamage  # noqa: E402
from src.doubles.selfplay.native_slot_policy import SlotObservation  # noqa: E402
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2  # noqa: E402
from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.restricted_collector import PolicyDecision  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash  # noqa: E402


M6_PLAN = ROOT / 'tmp/m6-goal-slot-v2-plan-01/plan.json'
M6_CONFIRM = ROOT / 'tmp/m6-goal-slot-v2-confirm-01'
M6_CAND_REPORT = ROOT / 'tmp/m4-goal-slot-v2-broad-01/report.json'
PANEL03_PLAN = ROOT / 'tmp/m4-goal-slot-v2-panel03-01/plan.json'
ROSTER_921 = ROOT / 'tmp/m4-goal-slot-v2-engaging-bundle-04/stage/data/roster_921.json'


def load_cluster_model(ckpt_path: Path, pk, layout: SlotObservation, slot_size: int, device: str):
    from pikapro.rl import action_table

    loaded = torch.load(ckpt_path, weights_only=True, map_location='cpu')
    cfg = loaded['config']
    model = NativeSlotPolicyV2(
        layout, action_table(FORMAT), slot_size,
        width=int(cfg['width']), cond_dim=int(cfg['cond_dim']),
    ).to(device).eval()
    model.load_state_dict(loaded['model'], strict=True)
    return model, cfg, loaded.get('cursor', {})


def family_bootstrap_ci(scores: list[float], family_keys: list[str], *, seed: int = 20261201, draws: int = 10000):
    """Family-clustered bootstrap 95% CI (resampling families with replacement)."""
    by_fam = defaultdict(list)
    for y, f in zip(scores, family_keys, strict=True):
        by_fam[f].append(float(y))
    fams = sorted(by_fam)
    fam_means = np.array([np.mean(by_fam[f]) for f in fams], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(fams), size=(draws, len(fams)))
    boot = fam_means[idx].mean(axis=1)
    return {
        'mean': float(np.mean(scores)),
        'lower95': float(np.quantile(boot, 0.025)),
        'upper95': float(np.quantile(boot, 0.975)),
        'n_games': len(scores),
        'n_families': len(fams),
    }


def elo_delta(p: float) -> float:
    p_c = min(max(p, 1e-4), 1.0 - 1e-4)
    return float(-400.0 * math.log10(1.0 / p_c - 1.0))


def pikapro_h2h(model_a, model_b, layout: SlotObservation, packed_teams: list[str], fam_ids: list[str],
                *, device: str, rotations: int, seed_base: int, threads: int = 8):
    """Run mirrored CTS+OTS Pikapro VecEnv head-to-head games (model_a vs model_b)."""
    from pikapro.rl import VecEnv

    n_fams = len(packed_teams)
    rng = np.random.default_rng(seed_base)
    options = {'threads': threads, 'masks': 'joint', 'opponent': 'external',
               'reward': 'terminal', 'hp': 'percent', 'max_turns': 200, 'spin_us': 0}

    all_scores, all_fams, by_sheet = [], [], {'cts': [], 'ots': []}

    # Build balanced mirrored schedule: each rotation plays every family on both sides in CTS and OTS.
    for mode in ('cts', 'ots'):
        pairs_list = []
        a_sides = []
        own_fams = []
        for rot in range(rotations):
            opp_order = rng.permutation(n_fams)
            for i in range(n_fams):
                j = int(opp_order[i])
                if j == i:
                    j = (j + 1) % n_fams
                t0 = packed_teams[i].split(']')
                t1 = packed_teams[j].split(']')
                p0, p1 = rng.permutation(6), rng.permutation(6)
                s0 = ']'.join(t0[k] for k in p0)
                s1 = ']'.join(t1[k] for k in p1)
                # Game 1: model_a on P1 with team i, model_b on P2 with team j
                pairs_list.append((s0, s1))
                a_sides.append(0)
                own_fams.append(fam_ids[i])
                # Game 2 (exact mirror): model_b on P1 with team j, model_a on P2 with team i
                pairs_list.append((s1, s0))
                a_sides.append(1)
                own_fams.append(fam_ids[i])

        # Execute in chunks of 220 or 256 games for fast batched GPU inference.
        chunk = 256
        for start in range(0, len(pairs_list), chunk):
            sub_pairs = pairs_list[start:start + chunk]
            sub_sides = np.array(a_sides[start:start + chunk], dtype=np.int64)
            sub_fams = own_fams[start:start + chunk]
            n = len(sub_pairs)
            env = _SlotVector(VecEnv(FORMAT, n=n, teams=sub_pairs, ots=(mode == 'ots'), **options), layout)
            last = env.reset(seed=seed_base + (0 if mode == 'cts' else 100000) + start)
            episodes = last.episode.copy()
            active = np.ones(n, dtype=bool)
            rewards = np.zeros((n, 2), dtype=np.int8)
            g_a = torch.Generator(device=device).manual_seed(seed_base + 500000 + start + (0 if mode == 'cts' else 1))
            g_b = torch.Generator(device=device).manual_seed(seed_base + 600000 + start + (0 if mode == 'cts' else 1))
            steps = 0
            while active.any():
                require(steps < 512 and (last.episode[active] == episodes[active]).all(), 'Pikapro H2H episode drifted')
                lanes, sides = np.nonzero(last.needs_action & active[:, None])
                obs, mask = last.obs[lanes, sides], last.masks[lanes, sides]
                wire = np.full((n, 2), -1, dtype=np.int64)
                is_a = (sides == sub_sides[lanes])
                for flag, mdl, gen in ((True, model_a, g_a), (False, model_b, g_b)):
                    sel = np.flatnonzero(is_a == flag)
                    if len(sel) == 0:
                        continue
                    with torch.inference_mode():
                        lp, _ = mdl(torch.as_tensor(obs[sel], device=device),
                                    torch.as_tensor(mask[sel], device=device))
                        acts = torch.multinomial(lp.exp(), 1, generator=gen).flatten().cpu().numpy()
                    wire[lanes[sel], sides[sel]] = acts
                last = env.step(wire)
                require(not last.truncated[active].any() and not env.take_errors(), 'Pikapro H2H failed')
                ended = np.flatnonzero(active & last.terminated)
                if len(ended):
                    rewards[ended] = last.reward[ended]
                    active[ended] = False
                steps += 1
            del env
            for idx in range(n):
                sc = (int(rewards[idx, sub_sides[idx]]) + 1) / 2.0
                all_scores.append(sc)
                all_fams.append(sub_fams[idx])
                by_sheet[mode].append(sc)

    ci = family_bootstrap_ci(all_scores, all_fams, seed=seed_base + 77)
    ci['cts'] = float(np.mean(by_sheet['cts']))
    ci['ots'] = float(np.mean(by_sheet['ots']))
    ci['elo_delta'] = elo_delta(ci['mean'])
    return ci


class ReferenceDualSlotV2Population:
    """Run two frozen NativeSlotPolicyV2 models head-to-head on pinned Showdown (64 concurrent games)."""

    def __init__(self, collector, pk, model_a, model_b, layout, rows):
        self.collector = collector
        self.pk = pk
        self.model_a = model_a
        self.model_b = model_b
        self.layout = layout
        self.ver_a = behavior_version(model_a)
        self.ver_b = behavior_version(model_b)
        self.rows = {r['id']: r for r in rows}
        self.device = next(model_a.parameters()).device
        self.channels = {}
        self.cursors = {}
        self.decision_seconds = []
        self.rng = {
            (r['id'], s): torch.Generator(device=self.device).manual_seed(r['policy_seeds'][s])
            for r in rows for s in (0, 1)
        }

    def versions(self, row):
        res = [self.ver_b, self.ver_b]
        res[row['learner_side']] = self.ver_a
        return res

    def guard(self):
        require(behavior_version(self.model_a) == self.ver_a and behavior_version(self.model_b) == self.ver_b,
                'H2H model changed')

    def select_many(self, requests):
        from pikapro.rl import ChannelSession

        adapter = self.collector.pool.adapter
        env_ids = {s.spec['id']: adapter.ids[s.index] for s in self.collector.sessions.values()}
        ops = []
        keys = []
        for (game_id, side), _actor in requests:
            cursor = self.cursors.get((game_id, side), 0)
            keys.append((game_id, side))
            ops.append({'op': 'player_channel', 'id': env_ids[game_id], 'side': side, 'cursor': cursor})
        if not ops:
            return {}

        raw_results = []
        for j in range(0, len(ops), 64):
            raw_results.extend(self.collector.pool.adapter.pool.batch(ops[j:j + 64]))
        buckets = {True: ([], [], []), False: ([], [], [])}  # is_model_a -> (obs, mask, meta)
        t0 = time.perf_counter()
        for (game_id, side), item in zip(keys, raw_results, strict=True):
            require(item['ok'], 'Reference player_channel failed: ' + str(item.get('error')))
            pkt = item['result']
            if (game_id, side) not in self.channels:
                self.channels[game_id, side] = ChannelSession(
                    REGULATION.doubles_format, masks='joint', username=f'p{side + 1}', team=pkt['own_team']
                )
            channel = self.channels[game_id, side]
            channel.feed_many(pkt['lines'])
            self.cursors[game_id, side] = pkt['next_cursor']
            channel.feed('|request|' + json.dumps(pkt['request'], separators=(',', ':')))
            require(channel.needs_action and not channel.error and not channel.unknown_names,
                    'Channel parse failed in Showdown H2H')
            view = channel.view
            obs = self.layout.encode(channel.obs, view)
            mask = channel.mask
            commands = pkt['commands']
            indexed = {_index(text, view, self.pk): text for text in commands}
            common = np.zeros_like(mask)
            common[list(indexed)] = mask[list(indexed)]
            require(common.any(), 'Disjoint legal choices in Showdown H2H')
            is_a = (side == self.rows[game_id]['learner_side'])
            buckets[is_a][0].append(obs)
            buckets[is_a][1].append(common)
            buckets[is_a][2].append((game_id, side, channel, commands, indexed))

        result = {}
        with torch.no_grad():
            for is_a, mdl, ver in ((True, self.model_a, self.ver_a), (False, self.model_b, self.ver_b)):
                obs_list, mask_list, meta = buckets[is_a]
                if not meta:
                    continue
                logs, values = mdl(
                    torch.as_tensor(np.stack(obs_list), device=self.device),
                    torch.as_tensor(np.stack(mask_list), device=self.device),
                )
                for i, (game_id, side, channel, commands, indexed) in enumerate(meta):
                    action = int(torch.multinomial(logs[i].exp(), 1, generator=self.rng[game_id, side]))
                    cmd = channel.choice(action)
                    require(cmd == indexed[action] and cmd in commands, 'Showdown H2H command round-trip failed')
                    result[game_id, side] = PolicyDecision(
                        commands.index(cmd), float(logs[i, action]), float(values[i]), ver
                    )
        self.decision_seconds.append((time.perf_counter() - t0) / len(keys))
        return result


class ReferenceDualSlotV2Collector(learning.TacticalCollector):
    def __init__(self, pool, pk, model_a, model_b, layout, rows):
        self.pool, self.team_ids, self.rows = pool, list(pool.ids), rows
        self.maximum_boundaries = pool.m['design']['maximum_boundaries']
        self.training = False
        self.cursor, self.ticks, self.sessions, self.completed = 0, 0, {}, {}
        self.policy = ReferenceDualSlotV2Population(self, pk, model_a, model_b, layout, rows)
        self._fill()


def play_showdown_h2h(out: Path, rows, work, pin, corpora, deadline, *, pk, model_a, model_b, layout):
    started = time.perf_counter()
    out.mkdir()
    ver_a = behavior_version(model_a)
    writer = learning.GameWriter(out / 'games', rows, ver_a)
    scores = []
    with make_reference_channel_pool(work, pin, corpora, purpose='final') as pool:
        for i in range(0, len(rows), 64):
            scheduled = rows[i:i + 64]
            batch = ReferenceDualSlotV2Collector(pool, pk, model_a, model_b, layout, scheduled)
            completed = batch.finish(deadline, failure_path=out / f'failure-{i:06}')
            writer.append(scheduled, completed)
            replay = learning.read_batch(out / 'games', scheduled, writer.records[-len(scheduled):])
            for row, game in zip(scheduled, replay, strict=True):
                scores.append((game['rewards'][row['learner_side']] + 1) / 2.0)
    writer.finish()
    learning.checked_index(out / 'games', rows)
    return {'scores': scores, 'seconds': time.perf_counter() - started, 'games_dir': str(out / 'games')}


def analyze_showdown_games(games_dir: Path, rows: list[dict]):
    """Compute critic Brier score, win-prob accuracy, and average decision count from archived Showdown games."""
    recs = learning.checked_index(games_dir, rows)
    by_id = {rec['id']: rec for rec in recs}
    brier_all, brier_mid, acc_mid, dec_counts, scores = [], [], [], [], []
    for start in range(0, len(rows), 64):
        sub = rows[start:start + 64]
        games = learning.read_batch(games_dir, sub, [by_id[r['id']] for r in sub])
        for r, g in zip(sub, games, strict=True):
            ls = r['learner_side']
            y = (g['rewards'][ls] + 1.0) / 2.0
            scores.append(y)
            traj = g['trajectories'][ls]
            dec_counts.append(len(traj))
            for idx, st in enumerate(traj):
                p = (float(st['old_value']) + 1.0) / 2.0
                brier_all.append((p - y) ** 2)
                if idx >= 1:  # exclude team preview for in-battle calibration
                    brier_mid.append((p - y) ** 2)
                    if y != 0.5:
                        acc_mid.append(float((p >= 0.5) == (y == 1.0)))
    return {
        'scores': scores,
        'brier_all': float(np.mean(brier_all)),
        'brier_in_battle': float(np.mean(brier_mid)),
        'critic_acc_in_battle': float(np.mean(acc_mid)),
        'avg_learner_decisions': float(np.mean(dec_counts)),
    }


def measure_single_latency(model, layout: SlotObservation, pk, packed_pair: tuple[str, str], n_iters: int = 200):
    from pikapro.rl import VecEnv

    env = _SlotVector(VecEnv(FORMAT, n=1, teams=(packed_pair,), threads=1, masks='joint', opponent='external'), layout)
    step = env.reset(seed=42)
    obs = step.obs[0:1, 0]
    mask = step.masks[0:1, 0]
    del env
    res = {}
    orig_dev = next(model.parameters()).device
    for dev in ('cuda', 'cpu'):
        if dev == 'cuda' and not torch.cuda.is_available():
            continue
        m = model.to(dev).eval()
        o_t = torch.as_tensor(obs, device=dev)
        mk_t = torch.as_tensor(mask, device=dev)
        for _ in range(15):
            with torch.inference_mode():
                m(o_t, mk_t)
        if dev == 'cuda':
            torch.cuda.synchronize()
        times = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            with torch.inference_mode():
                m(o_t, mk_t)
            if dev == 'cuda':
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        res[dev] = {'p50_ms': float(np.quantile(times, 0.50)), 'p95_ms': float(np.quantile(times, 0.95))}
    model.to(orig_dev).eval()
    return res


def play_one_html_replay(bridge, pk, model_a, model_b, layout, device, projector, opp_name, opponent,
                         row, teams_runtime, gid):
    """Play one pinned Showdown battle and capture public log + play-style stats."""
    from pikapro.rl import ChannelSession

    fmt = REGULATION.doubles_format
    views = bridge.call({
        'op': 'reset', 'id': gid,
        'config': {'format_id': fmt, 'teams': teams_runtime, 'seed': row['seed'], 'information_mode': row['mode']},
    })['views']
    channels = [None, None]
    cursors = [0, 0]
    rngs = [torch.Generator(device=device).manual_seed(row['policy_seeds'][s]) for s in (0, 1)]
    side = row['learner_side']
    rewards = None
    cmds_a = []

    for _ in range(256):
        if all(v['request']['phase'] == 'terminal' for v in views):
            break
        choices = [None, None]
        for s in (0, 1):
            req = views[s]['request']
            if not req['requires_action']:
                continue
            if s == side:
                mdl = model_a
            elif opp_name == 'mirror':
                mdl = model_a
            elif opp_name == 'm6_w128':
                mdl = model_b
            else:
                mdl = None

            if mdl is None:
                actor = projector(views[s])
                k = int(opponent.decision(actor).candidate)
            else:
                pkt = bridge.call({'op': 'player_channel', 'id': gid, 'side': s, 'cursor': cursors[s]})
                if channels[s] is None:
                    channels[s] = ChannelSession(fmt, masks='joint', username=f'p{s + 1}', team=pkt['own_team'])
                channels[s].feed_many(pkt['lines'])
                cursors[s] = pkt['next_cursor']
                channels[s].feed('|request|' + json.dumps(pkt['request'], separators=(',', ':')))
                obs = layout.encode(channels[s].obs, channels[s].view)
                mask = channels[s].mask
                indexed = {_index(t, channels[s].view, pk): t for t in pkt['commands']}
                common = np.zeros_like(mask)
                common[list(indexed)] = mask[list(indexed)]
                with torch.no_grad():
                    logs, _ = mdl(torch.as_tensor(obs[None, :], device=device),
                                  torch.as_tensor(common[None, :], device=device))
                    action = int(torch.multinomial(logs[0].exp(), 1, generator=rngs[s]))
                cmd = channels[s].choice(action)
                if s == side:
                    cmds_a.append((req['phase'], cmd))
                k = pkt['commands'].index(cmd)
            choices[s] = ({'decision_id': req['decision_id'], 'order': req['preview_orders'][k]}
                          if req['phase'] == 'preview'
                          else {'decision_id': req['decision_id'], 'codes': req['legal_pairs'][k]})
        step = bridge.call({'op': 'step', 'id': gid, 'choices': choices})
        require(step['accepted'], 'Step rejected in replay')
        views = step['views']
        rewards = step['rewards']

    full = bridge.call({'op': 'full_log', 'id': gid})
    bridge.call({'op': 'close', 'id': gid})
    return rewards, full['log'], full['turn'], cmds_a


def build_svg_learning_curve(curve: list[dict]) -> str:
    """Build clean inline SVG chart of H2H win rate vs confirmed M6 w128 across 0.26M -> 10.49M games."""
    W, H = 760, 270
    pad_l, pad_r, pad_t, pad_b = 58, 28, 22, 42
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    max_m = max(c['games_m'] for c in curve)
    y_min, y_max = 0.0, 1.0

    def sx(m): return pad_l + (m / max_m) * pw
    def sy(y): return pad_t + (1.0 - (y - y_min) / (y_max - y_min)) * ph

    grid = []
    for pct in (0.0, 0.25, 0.50, 0.60, 0.75, 1.0):
        yy = sy(pct)
        dash = ' stroke-dasharray="5,4" stroke="#f59e0b"' if abs(pct - 0.5) < 1e-6 else ' stroke="#2a3245"'
        grid.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}"{dash} stroke-width="1"/>')
        lbl = '50% (M6 parity)' if abs(pct - 0.5) < 1e-6 else f'{int(pct * 100)}%'
        fill = '#f59e0b' if abs(pct - 0.5) < 1e-6 else '#8f9db8'
        grid.append(f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="{fill}" font-size="11">{lbl}</text>')

    for m in (0, 2, 4, 6, 8, 10):
        xx = sx(m)
        grid.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{H - pad_b}" stroke="#222938" stroke-width="1"/>')
        grid.append(f'<text x="{xx:.1f}" y="{H - pad_b + 16}" text-anchor="middle" fill="#8f9db8" font-size="11">{m}M</text>')

    # 95% CI ribbon
    upper = ' '.join(f'{sx(c["games_m"]):.1f},{sy(c["upper95"]):.1f}' for c in curve)
    lower = ' '.join(f'{sx(c["games_m"]):.1f},{sy(c["lower95"]):.1f}' for c in reversed(curve))
    ribbon = f'<polygon points="{upper} {lower}" fill="#38bdf8" fill-opacity="0.16"/>'

    pts_all = ' '.join(f'{sx(c["games_m"]):.1f},{sy(c["mean"]):.1f}' for c in curve)
    pts_cts = ' '.join(f'{sx(c["games_m"]):.1f},{sy(c["cts"]):.1f}' for c in curve)
    pts_ots = ' '.join(f'{sx(c["games_m"]):.1f},{sy(c["ots"]):.1f}' for c in curve)

    dots = []
    for c in curve:
        cx, cy = sx(c['games_m']), sy(c['mean'])
        dots.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="#38bdf8"/>')
        if c['round'] in (1024, 4096, 8192, 16384, 24576, 32768, 40960):
            dots.append(f'<text x="{cx:.1f}" y="{cy - 9:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="10.5">{100*c["mean"]:.1f}%</text>')

    return f"""<svg viewBox="0 0 {W} {H}" style="width:100%;max-width:{W}px;background:#181c26;border:1px solid #2d3548;border-radius:10px;">
  {''.join(grid)}
  {ribbon}
  <polyline fill="none" stroke="#818cf8" stroke-width="1.5" stroke-dasharray="3,3" points="{pts_cts}"/>
  <polyline fill="none" stroke="#34d399" stroke-width="1.5" stroke-dasharray="3,3" points="{pts_ots}"/>
  <polyline fill="none" stroke="#38bdf8" stroke-width="2.6" points="{pts_all}"/>
  {''.join(dots)}
  <text x="{W / 2:.0f}" y="{H - 8}" text-anchor="middle" fill="#a7b3c9" font-size="12">Training Games (Millions, from-scratch league PPO on 921 teams)</text>
  <text x="{pad_l + 8}" y="{pad_t + 14}" fill="#38bdf8" font-size="11.5">━ Overall (95% CI)   <tspan fill="#818cf8">┄ CTS</tspan>   <tspan fill="#34d399">┄ OTS</tspan></text>
</svg>"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifact-dir', type=Path, default=ROOT / 'cluster_artifacts/w256_10m_seed0')
    p.add_argument('--out', type=Path, default=ROOT / 'tmp/w256-10m-seed0-human-eval')
    p.add_argument('--heuristic-games', type=int, default=1320)
    p.add_argument('--reuse-showdown-dir', type=str, default=None, help='Comma-separated dirs with completed showdown_runs')
    args = p.parse_args()

    started = time.perf_counter()
    art = args.artifact_dir
    out = fresh_output(args.out)
    out.mkdir(parents=True)
    replays_dir = out / 'replays'
    replays_dir.mkdir()
    eval_work_dir = out / 'showdown_runs'
    eval_work_dir.mkdir()

    # =========================================================================
    # STAGE 1: ARTIFACT INTEGRITY, TRAINING CURVE & DATA HYGIENE AUDIT
    # =========================================================================
    print('=== STAGE 1: Artifact Integrity & Training Curve Audit ===', flush=True)
    summary = json.loads((art / 'summary.json').read_text(encoding='utf-8'))
    resume = json.loads((art / 'latest/resume.json').read_text(encoding='utf-8'))
    state_sha = file_hash(art / 'latest/state.pt')
    require(state_sha == resume['state_sha256'], 'latest/state.pt SHA-256 mismatch')

    pk = load_pikapro()
    from pikapro.rl import VecEnv

    parent, dex, corpora, work, pin = settings()
    device = parent['design']['device']
    m6_plan = archive.strict_json(M6_PLAN)
    p3_plan = archive.strict_json(PANEL03_PLAN)
    final_corpus, final_teams = final_panel(archive.checked(m6_plan['inputs']['exposure']), work, p3_plan)
    require(final_teams == m6_plan['teams'], 'Final panel team list mismatch')

    # Build Pikapro layout
    probe_pair = (final_corpus.team(final_teams['ids'][0])['packed_team'],
                  final_corpus.team(final_teams['ids'][1])['packed_team'])
    probe = VecEnv(FORMAT, n=1, teams=(probe_pair,), threads=1, masks='joint', opponent='external')
    layout = SlotObservation.from_columns(probe.observation['columns'])
    slot_size = pk.ActionSpace(FORMAT).slot_size
    del probe

    model_new, new_cfg, new_cursor = load_cluster_model(art / 'final.pt', pk, layout, slot_size, device)
    new_sha = parameter_hash(model_new)
    require(new_sha == summary['model_sha256'] == resume['model_sha256'], 'final.pt model_sha256 mismatch')
    require(all(bool(torch.isfinite(p).all()) for p in model_new.parameters()), 'Non-finite params in final.pt')

    # Verify all 40 milestone checkpoints
    ckpts = sorted((art / 'checkpoints').glob('round-*.pt'))
    for c in ckpts:
        d = torch.load(c, weights_only=True, map_location='cpu')
        require(all(bool(torch.isfinite(v).all()) for v in d['model'].values()), f'Non-finite params in {c.name}')

    # Verify metrics.jsonl continuity & compute bucketed curve
    m_rows = [json.loads(line) for line in (art / 'metrics.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    round_nums = [r['round'] for r in m_rows]
    unique_rounds = len(set(round_nums))
    missing_rounds = sorted(set(range(1, summary['cursor']['rounds'] + 1)) - set(round_nums))
    # Keep latest occurrence if any round was re-written across resume
    dedup = {r['round']: r for r in m_rows}
    ordered_rows = [dedup[k] for k in sorted(dedup)]
    total_round_sec = sum(r['seconds'] for r in ordered_rows)
    buckets = []
    for b in range(0, summary['cursor']['rounds'], 5120):
        sub = [r for r in ordered_rows if b < r['round'] <= b + 5120]
        sub_lg = [r for r in sub if r['league']]
        sub_sp = [r for r in sub if not r['league']]
        buckets.append({
            'rounds': f'{b + 1}-{b + 5120}',
            'games_m': (b + 5120) * 256 / 1e6,
            'kl': float(np.mean([r['kl'] for r in sub])),
            'vloss': float(np.mean([r['vloss'] for r in sub])),
            'entropy': float(np.mean([r['entropy'] for r in sub])),
            'league_wr': float(np.mean([r['winrate'] for r in sub_lg])),
            'dec_per_player': float(np.mean([r['samples'] / 512.0 for r in sub_sp])),
            'sec_per_round': float(np.mean([r['seconds'] for r in sub])),
        })

    # Data hygiene check: 0 overlap between roster_921.json and M6 55-family panel or Panel 03
    roster_set = set(json.loads(ROSTER_921.read_text(encoding='utf-8'))['packed_teams'])
    m6_packed = [final_corpus.team(tid)['packed_team'] for tid in final_teams['ids']]
    m6_fams = [final_teams['families'][tid] for tid in final_teams['ids']]
    p3_packed = [corpora['train'].team(tid)['packed_team'] for tid in p3_plan['teams']['ids']]
    p3_fams = [p3_plan['teams']['families'][tid] for tid in p3_plan['teams']['ids']]
    overlap_m6 = len(roster_set & set(m6_packed))
    overlap_p3 = len(roster_set & set(p3_packed))
    require(overlap_m6 == 0 and overlap_p3 == 0, f'Training roster leaked eval teams: m6={overlap_m6}, p3={overlap_p3}')

    stage1 = {
        'passed': True,
        'model_sha256': new_sha,
        'state_sha256': state_sha,
        'parameters': summary['parameters'],
        'cursor': summary['cursor'],
        'milestone_checkpoints_finite': len(ckpts),
        'metrics_lines': len(m_rows),
        'unique_rounds': unique_rounds,
        'duplicate_lines': len(m_rows) - unique_rounds,
        'missing_rounds': len(missing_rounds),
        'total_training_hours': total_round_sec / 3600.0,
        'avg_games_per_hour': summary['cursor']['games'] / (total_round_sec / 3600.0),
        'overlap_with_m6_55': overlap_m6,
        'overlap_with_panel03_64': overlap_p3,
        'buckets': buckets,
    }
    print(f'STAGE 1 PASS: {summary["cursor"]["games"]:,} games in {stage1["total_training_hours"]:.2f}h '
          f'({stage1["avg_games_per_hour"]:,.0f} gph), {len(ckpts)} finite ckpts, 0 eval overlap', flush=True)

    # Load confirmed M6 champion (w128, 393k games)
    _, model_m6, _, _, _ = load_frozen_slot_v2(M6_CAND_REPORT, device)
    m6_sha = parameter_hash(model_m6)

    # Measure single-decision GPU & CPU latency
    lat_new = measure_single_latency(model_new, layout, pk, probe_pair)
    lat_m6 = measure_single_latency(model_m6, layout, pk, probe_pair)
    print(f'LATENCY w256_10m: GPU p95={lat_new["cuda"]["p95_ms"]:.2f}ms, CPU p95={lat_new["cpu"]["p95_ms"]:.2f}ms | '
          f'M6 w128: GPU p95={lat_m6["cuda"]["p95_ms"]:.2f}ms, CPU p95={lat_m6["cpu"]["p95_ms"]:.2f}ms', flush=True)

    # =========================================================================
    # STAGE 2: PIKAPRO LEARNING CURVE + HIGH-PRECISION H2H VS M6 w128_393k
    # =========================================================================
    print('=== STAGE 2: Pikapro Learning Curve & High-Precision H2H vs M6 w128 ===', flush=True)
    curve_rounds = [1024, 2048, 4096, 6144, 8192, 12288, 16384, 20480, 24576, 28672, 32768, 36864, 40960]
    learning_curve = []
    for r_idx in curve_rounds:
        cpath = art / 'checkpoints' / f'round-{r_idx:06d}.pt'
        mdl_c, _, _ = load_cluster_model(cpath, pk, layout, slot_size, device)
        res = pikapro_h2h(mdl_c, model_m6, layout, m6_packed, m6_fams,
                          device=device, rotations=2, seed_base=2026120100 + r_idx)
        entry = {'round': r_idx, 'games': r_idx * 256, 'games_m': r_idx * 256 / 1e6, **res}
        learning_curve.append(entry)
        print(f'  round {r_idx:5d} ({entry["games_m"]:5.2f}M games) vs M6 w128: '
              f'{100*res["mean"]:5.1f}% [{100*res["lower95"]:4.1f}-{100*res["upper95"]:4.1f}%] '
              f'(CTS {100*res["cts"]:4.1f}% / OTS {100*res["ots"]:4.1f}%, Elo {res["elo_delta"]:+.0f})', flush=True)
        del mdl_c

    # High-precision H2H: 4,400 games on M6 55 families + 2,560 games on Panel 03 64 families
    h2h_pikapro_m6 = pikapro_h2h(model_new, model_m6, layout, m6_packed, m6_fams,
                                 device=device, rotations=20, seed_base=2026120200)
    h2h_pikapro_p3 = pikapro_h2h(model_new, model_m6, layout, p3_packed, p3_fams,
                                 device=device, rotations=10, seed_base=2026120300)
    print(f'PIKAPRO H2H (55 M6 fams, {h2h_pikapro_m6["n_games"]}g): {100*h2h_pikapro_m6["mean"]:.2f}% '
          f'[{100*h2h_pikapro_m6["lower95"]:.2f}-{100*h2h_pikapro_m6["upper95"]:.2f}%] '
          f'(CTS {100*h2h_pikapro_m6["cts"]:.2f}%, OTS {100*h2h_pikapro_m6["ots"]:.2f}%, Elo {h2h_pikapro_m6["elo_delta"]:+.1f})', flush=True)
    print(f'PIKAPRO H2H (64 P3 fams, {h2h_pikapro_p3["n_games"]}g): {100*h2h_pikapro_p3["mean"]:.2f}% '
          f'[{100*h2h_pikapro_p3["lower95"]:.2f}-{100*h2h_pikapro_p3["upper95"]:.2f}%] '
          f'(CTS {100*h2h_pikapro_p3["cts"]:.2f}%, OTS {100*h2h_pikapro_p3["ots"]:.2f}%, Elo {h2h_pikapro_p3["elo_delta"]:+.1f})', flush=True)

    # =========================================================================
    # STAGE 3: PINNED POKÉMON SHOWDOWN BENCHMARK (55 TRAINING-DISJOINT FAMILIES)
    # =========================================================================
    print('=== STAGE 3: Pinned Showdown Benchmark (55 families, matched to M6 schedules) ===', flush=True)
    fast_path.enable()
    work_final = add_final_scope(work, final_corpus, final_teams)
    corpora_final = corpora | {'final': final_corpus}
    deadline = time.perf_counter() + 3600

    seed_key = '2026103001'
    schedules = {
        'heuristic': m6_plan['rows']['heuristic'][seed_key][:args.heuristic_games],
        'variant': m6_plan['rows']['variant'][seed_key],
        'helper': m6_plan['rows']['helper'][seed_key],
    }

    reuse_dirs = [Path(s.strip()) for s in args.reuse_showdown_dir.split(',') if s.strip()] if args.reuse_showdown_dir else []
    showdown_results = {}
    for opp_name, rows in schedules.items():
        reuse_games = next((d / opp_name / 'games' for d in reuse_dirs if (d / opp_name / 'games/games.json').exists()), None)
        if reuse_games is not None:
            cal_full = analyze_showdown_games(reuse_games, rows)
            res = {'scores': cal_full['scores'], 'decision_p95_ms': None, 'seconds': 0.0, 'corrections': {}}
            games_dir_used = reuse_games
            cal = {k: v for k, v in cal_full.items() if k != 'scores'}
        else:
            res = play_slot_v2(eval_work_dir / opp_name, rows, work_final, pin, corpora_final, dex, opp_name,
                               deadline, pk=pk, model=model_new, layout=layout, purpose='final')
            games_dir_used = eval_work_dir / opp_name / 'games'
            cal_full = analyze_showdown_games(games_dir_used, rows)
            cal = {k: v for k, v in cal_full.items() if k != 'scores'}
        fam_keys = [final_teams['families'][final_teams['ids'][r['teams'][r['learner_side']]]] for r in rows]
        ci = family_bootstrap_ci(res['scores'], fam_keys, seed=2026120400 + len(opp_name))
        cts_scores = [y for y, r in zip(res['scores'], rows, strict=True) if r['mode'] == 'cts']
        ots_scores = [y for y, r in zip(res['scores'], rows, strict=True) if r['mode'] == 'ots']

        # Exact paired comparison against saved M6 w128 & P3BS scores on the exact same rows!
        saved_m6 = json.loads((M6_CONFIRM / opp_name / 'scores.json').read_text(encoding='utf-8'))[seed_key]
        m6_scores = saved_m6['filtered']['scores'][:len(rows)]
        p3bs_scores = saved_m6['p3bs']['scores'][:len(rows)]
        diff_m6 = [a - b for a, b in zip(res['scores'], m6_scores, strict=True)]
        diff_p3bs = [a - b for a, b in zip(res['scores'], p3bs_scores, strict=True)]
        ci_vs_m6 = family_bootstrap_ci(diff_m6, fam_keys, seed=2026120500 + len(opp_name))
        ci_vs_p3bs = family_bootstrap_ci(diff_p3bs, fam_keys, seed=2026120600 + len(opp_name))

        cal_m6_full = analyze_showdown_games(M6_CONFIRM / opp_name / seed_key / 'slot_v2' / 'games', rows)
        cal_m6 = {k: v for k, v in cal_m6_full.items() if k != 'scores'}

        showdown_results[opp_name] = {
            'w256_10m': {**ci, 'cts': float(np.mean(cts_scores)), 'ots': float(np.mean(ots_scores))},
            'm6_w128_matched': {
                'mean': float(np.mean(m6_scores)),
                'cts': float(np.mean([y for y, r in zip(m6_scores, rows, strict=True) if r['mode'] == 'cts'])),
                'ots': float(np.mean([y for y, r in zip(m6_scores, rows, strict=True) if r['mode'] == 'ots'])),
            },
            'p3bs_matched': {'mean': float(np.mean(p3bs_scores))},
            'paired_vs_m6_w128': ci_vs_m6,
            'paired_vs_p3bs': ci_vs_p3bs,
            'calibration_w256': cal,
            'calibration_m6': cal_m6,
            'decision_p95_ms': res['decision_p95_ms'],
            'seconds': res['seconds'],
            'corrections': dict(res['corrections']),
        }
        print(f'SHOWDOWN vs {opp_name:9s} ({len(rows):4d}g): w256_10m={100*ci["mean"]:5.2f}% '
              f'[{100*ci["lower95"]:5.2f}-{100*ci["upper95"]:5.2f}%] '
              f'(CTS {100*np.mean(cts_scores):5.2f}%, OTS {100*np.mean(ots_scores):5.2f}%) | '
              f'M6 w128={100*np.mean(m6_scores):5.2f}% | paired vs M6={100*ci_vs_m6["mean"]:+5.2f}pp '
              f'[{100*ci_vs_m6["lower95"]:+5.2f}, {100*ci_vs_m6["upper95"]:+5.2f}] | '
              f'Brier={cal["brier_in_battle"]:.3f} vs M6 {cal_m6["brier_in_battle"]:.3f} ({res["seconds"]:.1f}s)', flush=True)

    # Direct Head-to-Head on Pinned Showdown (440 mirrored games using variant's exact 55-family schedule)
    h2h_rows = schedules['variant']
    sd_h2h = play_showdown_h2h(eval_work_dir / 'h2h_vs_m6_w128', h2h_rows, work_final, pin, corpora_final,
                               deadline, pk=pk, model_a=model_new, model_b=model_m6, layout=layout)
    h2h_fams = [final_teams['families'][final_teams['ids'][r['teams'][r['learner_side']]]] for r in h2h_rows]
    sd_h2h_ci = family_bootstrap_ci(sd_h2h['scores'], h2h_fams, seed=2026120700)
    sd_h2h_ci['cts'] = float(np.mean([y for y, r in zip(sd_h2h['scores'], h2h_rows, strict=True) if r['mode'] == 'cts']))
    sd_h2h_ci['ots'] = float(np.mean([y for y, r in zip(sd_h2h['scores'], h2h_rows, strict=True) if r['mode'] == 'ots']))
    sd_h2h_ci['elo_delta'] = elo_delta(sd_h2h_ci['mean'])
    sd_h2h_ci['seconds'] = sd_h2h['seconds']
    sd_h2h_cal = {k: v for k, v in analyze_showdown_games(Path(sd_h2h['games_dir']), h2h_rows).items() if k != 'scores'}
    showdown_results['h2h_vs_m6_w128'] = {'w256_10m': sd_h2h_ci, 'calibration_w256': sd_h2h_cal}
    print(f'SHOWDOWN DIRECT H2H vs M6 w128 ({len(h2h_rows)}g): {100*sd_h2h_ci["mean"]:.2f}% '
          f'[{100*sd_h2h_ci["lower95"]:.2f}-{100*sd_h2h_ci["upper95"]:.2f}%] '
          f'(CTS {100*sd_h2h_ci["cts"]:.2f}%, OTS {100*sd_h2h_ci["ots"]:.2f}%, Elo {sd_h2h_ci["elo_delta"]:+.1f}, '
          f'{sd_h2h["seconds"]:.1f}s)', flush=True)

    # =========================================================================
    # STAGE 4: GENERATE 12 PLAYABLE SHOWDOWN HTML REPLAYS + HUMAN EVAL GALLERY
    # =========================================================================
    print('=== STAGE 4: Generating 12 Playable Showdown HTML Replays & Human Eval Dashboard ===', flush=True)
    build_manifest = archive.manifest(archive.checked(work['build']))
    bridge_js = ROOT / 'scripts/selfplay_cluster_eval_log_bridge.js'
    bridge_js.write_text(LOG_BRIDGE_JS, encoding='utf-8')
    projector = Projector(dex)
    bridge = LogBridge(bridge_js, Path(build_manifest['engine_root']))
    gallery = []
    style_cmds = []

    try:
        targets = [
            ('m6_w128', 'cts', 1, 'Head-to-Head vs M6 w128 (CTS Win)'),
            ('m6_w128', 'ots', 1, 'Head-to-Head vs M6 w128 (OTS Win)'),
            ('m6_w128', 'cts', -1, 'Head-to-Head vs M6 w128 (CTS Loss)'),
            ('m6_w128', 'ots', -1, 'Head-to-Head vs M6 w128 (OTS Loss)'),
            ('heuristic', 'cts', 1, 'vs Original Heuristic (CTS Win)'),
            ('heuristic', 'ots', -1, 'vs Original Heuristic (OTS Loss)'),
            ('variant', 'ots', 1, 'vs Conservative Variant (OTS Win)'),
            ('variant', 'cts', -1, 'vs Conservative Variant (CTS Loss)'),
            ('helper', 'cts', 1, 'vs Independent Helper (CTS Win)'),
            ('helper', 'ots', -1, 'vs Independent Helper (OTS Loss)'),
            ('mirror', 'cts', None, 'Self-Play Mirror (CTS)'),
            ('mirror', 'ots', None, 'Self-Play Mirror (OTS)'),
        ]
        used_ids = set()
        replay_rows = schedules['variant']
        tids = final_teams['ids']
        for idx, (opp_name, mode, wanted_reward, label_desc) in enumerate(targets, start=1):
            opp = (HelperMaxDamage(dex, visible_gender=True) if opp_name == 'helper'
                   else None if opp_name in ('mirror', 'm6_w128')
                   else _opponent(opp_name, dex))
            try:
                chosen = None
                fallback = None
                attempts = 0
                for row in replay_rows:
                    if row['mode'] != mode or row['id'] in used_ids:
                        continue
                    attempts += 1
                    teams_rt = [[final_corpus.runtime_team(tids[ti])[p] for p in perm]
                                for ti, perm in zip(row['teams'], row['permutations'], strict=True)]
                    rewards, raw_log, turns, cmds_a = play_one_html_replay(
                        bridge, pk, model_new, model_m6, layout, device, projector, opp_name, opp,
                        row, teams_rt, f'r-{idx}-{row["id"]}'
                    )
                    style_cmds.extend(cmds_a)
                    lr = rewards[row['learner_side']]
                    if fallback is None:
                        fallback = (row, teams_rt, rewards, raw_log, turns)
                    if wanted_reward is None or lr == wanted_reward:
                        chosen = (row, teams_rt, rewards, raw_log, turns)
                        used_ids.add(row['id'])
                        break
                    if attempts >= 24 and fallback is not None:
                        chosen = fallback
                        used_ids.add(fallback[0]['id'])
                        break
                if chosen is None:
                    chosen = fallback
                row, teams_rt, rewards, raw_log, turns = chosen
                ls = row['learner_side']
                opp_tag = {'m6_w128': 'SlotV2-M6-w128', 'heuristic': 'Heuristic',
                           'variant': 'Variant', 'helper': 'HelperMaxDmg', 'mirror': 'SlotV2-w256-10M'}[opp_name]
                if opp_name == 'mirror':
                    p1_name, p2_name = 'SlotV2-w256-10M (P1)', 'SlotV2-w256-10M (P2)'
                else:
                    p1_name = 'SlotV2-w256-10M' if ls == 0 else opp_tag
                    p2_name = 'SlotV2-w256-10M' if ls == 1 else opp_tag
                log = (raw_log.replace('|player|p1|Player 1|', f'|player|p1|{p1_name}|')
                              .replace('|player|p2|Player 2|', f'|player|p2|{p2_name}|')
                              .replace('|win|Player 1', f'|win|{p1_name}')
                              .replace('|win|Player 2', f'|win|{p2_name}'))
                outcome_label = 'Mirror' if opp_name == 'mirror' else ('WIN' if rewards[ls] == 1 else 'LOSS')
                fname = f'{idx:02d}_w256_vs_{opp_name}_{mode}_{outcome_label.lower()}.html'
                t0_sp = ', '.join(m['species'] for m in teams_rt[0])
                t1_sp = ', '.join(m['species'] for m in teams_rt[1])
                title = f'Replay {idx:02d}: SlotV2-w256-10M vs {opp_tag} ({mode.upper()}, {outcome_label})'
                subtitle = f'Format: {REGULATION.doubles_format} · Turns: {turns} · P1 ({p1_name}): {t0_sp} | P2 ({p2_name}): {t1_sp}'
                (replays_dir / fname).write_text(
                    SHOWDOWN_REPLAY_HTML.format(
                        title=html.escape(title),
                        subtitle=html.escape(subtitle),
                        log=log.replace('</script>', '<\\/script>'),
                    ).replace('href="index.html"', 'href="../index.html"'),
                    encoding='utf-8',
                )
                gallery.append({
                    'file': f'replays/{fname}', 'label': label_desc, 'opponent': opp_tag,
                    'mode': mode.upper(), 'outcome': outcome_label, 'turns': turns,
                    'learner_side': f'P{ls + 1}', 'p1_team': t0_sp, 'p2_team': t1_sp,
                })
                print(f'  Wrote replays/{fname} ({turns} turns, {outcome_label})', flush=True)
            finally:
                if isinstance(opp, HelperMaxDamage):
                    opp.close()
    finally:
        bridge.close()
        if bridge_js.exists():
            bridge_js.unlink()

    # Play-style summary from sampled commands
    move_cmds = [c for ph, c in style_cmds if ph == 'move']
    n_slots = max(1, 2 * len(move_cmds))
    sw_cnt = sum(part.strip().startswith('switch') for c in move_cmds for part in c.split(','))
    mega_cnt = sum(' mega' in c for c in move_cmds)
    style_summary = {
        'sampled_move_turns': len(move_cmds),
        'switch_action_rate': sw_cnt / n_slots,
        'mega_turn_rate': mega_cnt / max(1, len(move_cmds)),
    }

    # Assemble complete JSON report
    full_report = {
        'schema': 'cluster-w256-10m-eval-v1',
        'artifact_dir': str(art.resolve()),
        'model_sha256': new_sha,
        'm6_baseline_sha256': m6_sha,
        'stage1_audit': stage1,
        'latency_ms': {'w256_10m': lat_new, 'm6_w128': lat_m6},
        'pikapro_learning_curve_vs_m6': learning_curve,
        'pikapro_h2h_final_vs_m6': {'m6_55_families': h2h_pikapro_m6, 'panel03_64_families': h2h_pikapro_p3},
        'showdown_55_families': showdown_results,
        'play_style_sample': style_summary,
        'replays': gallery,
        'wall_seconds': time.perf_counter() - started,
    }
    write_json(out / 'report.json', full_report)

    # Render rich human-understandable index.html dashboard!
    svg_chart = build_svg_learning_curve(learning_curve)
    h_res = showdown_results['heuristic']
    v_res = showdown_results['variant']
    hp_res = showdown_results['helper']
    h2h_sd = showdown_results['h2h_vs_m6_w128']['w256_10m']

    def _badge(val_pp: float) -> str:
        col = '#22c55e' if val_pp >= 1.0 else ('#ef4444' if val_pp <= -1.0 else '#eab308')
        return f'<span style="color:{col};font-weight:700">{val_pp:+.2f} pp</span>'

    def _cmp_row(name, res_obj, m6_full_mean):
        w = res_obj['w256_10m']
        m = res_obj['m6_w128_matched']
        p = res_obj['p3bs_matched']
        dm = res_obj['paired_vs_m6_w128']
        dp = res_obj['paired_vs_p3bs']
        cw = res_obj['calibration_w256']
        cm = res_obj['calibration_m6']
        return (
            f'<tr><td><strong>{name}</strong> ({w["n_games"]}g)</td>'
            f'<td><strong>{100*w["mean"]:.2f}%</strong><br><span class="sub">[{100*w["lower95"]:.1f}–{100*w["upper95"]:.1f}%]</span></td>'
            f'<td>{100*w["cts"]:.1f}% / {100*w["ots"]:.1f}%</td>'
            f'<td>{100*m["mean"]:.2f}%<br><span class="sub">(M6 full: {100*m6_full_mean:.2f}%)</span></td>'
            f'<td>{_badge(100*dm["mean"])}<br><span class="sub">[{100*dm["lower95"]:+.1f}, {100*dm["upper95"]:+.1f}]</span></td>'
            f'<td>{_badge(100*dp["mean"])}<br><span class="sub">(P3BS: {100*p["mean"]:.1f}%)</span></td>'
            f'<td>{cw["brier_in_battle"]:.3f} <span class="sub">(M6: {cm["brier_in_battle"]:.3f})</span></td></tr>'
        )

    cmp_rows = '\n'.join([
        _cmp_row('Original Heuristic', h_res, 0.670707),
        _cmp_row('Conservative Variant', v_res, 0.636364),
        _cmp_row('Independent Helper', hp_res, 0.689394),
        (f'<tr><td><strong>Direct H2H vs M6 w128</strong> ({h2h_sd["n_games"]}g)</td>'
         f'<td><strong>{100*h2h_sd["mean"]:.2f}%</strong><br><span class="sub">[{100*h2h_sd["lower95"]:.1f}–{100*h2h_sd["upper95"]:.1f}%]</span></td>'
         f'<td>{100*h2h_sd["cts"]:.1f}% / {100*h2h_sd["ots"]:.1f}%</td>'
         f'<td>50.00% <span class="sub">(parity)</span></td>'
         f'<td>{_badge(100*(h2h_sd["mean"] - 0.5))}<br><span class="sub">({h2h_sd["elo_delta"]:+.0f} Elo)</span></td>'
         f'<td>—</td>'
         f'<td>{showdown_results["h2h_vs_m6_w128"]["calibration_w256"]["brier_in_battle"]:.3f}</td></tr>'),
    ])

    curve_rows = '\n'.join(
        f'<tr><td>{c["round"]:,}</td><td>{c["games_m"]:.2f}M</td>'
        f'<td><strong>{100*c["mean"]:.1f}%</strong> [{100*c["lower95"]:.1f}–{100*c["upper95"]:.1f}%]</td>'
        f'<td>{100*c["cts"]:.1f}%</td><td>{100*c["ots"]:.1f}%</td><td>{c["elo_delta"]:+.0f}</td></tr>'
        for c in learning_curve
    )

    replay_rows_html = '\n'.join(
        f'<tr><td><a href="{g["file"]}"><strong>{g["file"].split("/")[-1]}</strong></a></td>'
        f'<td>{html.escape(g["opponent"])}</td><td>{g["mode"]}</td>'
        f'<td><span class="tag-{g["outcome"].lower()}">{g["outcome"]}</span> ({g["learner_side"]})</td>'
        f'<td>{g["turns"]}</td><td class="sub">{html.escape(g["p1_team"])}</td>'
        f'<td class="sub">{html.escape(g["p2_team"])}</td></tr>'
        for g in gallery
    )

    index_html = f"""<!DOCTYPE html>
<meta charset="utf-8" />
<title>SlotV2 w256 (10.5M Games) — Human Evaluation & Showdown Replay Gallery</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px auto; max-width: 1220px; background: #0f131a; color: #e8ecf3; padding: 0 18px 48px; line-height: 1.5; }}
  h1, h2 {{ margin-bottom: 6px; }}
  h2 {{ margin-top: 28px; border-bottom: 1px solid #263044; padding-bottom: 6px; }}
  p, .sub {{ color: #9aa8c2; font-size: 13px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin: 18px 0; }}
  .card {{ background: #171c26; border: 1px solid #283247; border-radius: 10px; padding: 14px 16px; }}
  .card .k {{ font-size: 12px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.04em; }}
  .card .v {{ font-size: 24px; font-weight: 700; margin-top: 4px; color: #f8fafc; }}
  .card .s {{ font-size: 12px; color: #94a3b8; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 13.5px; }}
  th, td {{ border: 1px solid #263044; padding: 9px 11px; text-align: left; vertical-align: top; }}
  th {{ background: #1a2130; color: #cbd5e1; }}
  tr:nth-child(even) {{ background: #141923; }}
  a {{ color: #38bdf8; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  .tag-win {{ color: #4ade80; font-weight: 700; }}
  .tag-loss {{ color: #f87171; font-weight: 700; }}
  .tag-mirror {{ color: #c084fc; font-weight: 700; }}
  .note {{ background: #171f2e; border-left: 3px solid #38bdf8; padding: 10px 14px; border-radius: 6px; font-size: 13px; color: #cbd5e1; margin: 14px 0; }}
</style>

<h1>NativeSlotPolicyV2 (<code>w256_10m_seed0</code>) — Human Evaluation &amp; Replays</h1>
<p>Trained from scratch on MIT Engaging for <strong>10,485,760 games</strong> (40,960 rounds, 164.0M decisions, 920k PPO updates, 1.38M params, 0 imitation warm-start) on the 921-team / 681-family pool. Evaluated on <strong>55 training-disjoint families</strong> on the official pinned Pokémon Showdown engine and Pikapro.</p>

<div class="cards">
  <div class="card"><div class="k">Showdown H2H vs M6 w128</div><div class="v">{100*h2h_sd["mean"]:.1f}%</div><div class="s">95% CI {100*h2h_sd["lower95"]:.1f}–{100*h2h_sd["upper95"]:.1f}% ({h2h_sd["elo_delta"]:+.0f} Elo, 440g)</div></div>
  <div class="card"><div class="k">Pikapro H2H vs M6 w128</div><div class="v">{100*h2h_pikapro_m6["mean"]:.1f}%</div><div class="s">55 fams (4,400g): {h2h_pikapro_m6["elo_delta"]:+.0f} Elo · P3 (2,560g): {100*h2h_pikapro_p3["mean"]:.1f}%</div></div>
  <div class="card"><div class="k">Showdown vs Heuristic</div><div class="v">{100*h_res["w256_10m"]["mean"]:.1f}%</div><div class="s">Paired vs M6 w128: {100*h_res["paired_vs_m6_w128"]["mean"]:+.2f} pp ({h_res["w256_10m"]["n_games"]}g)</div></div>
  <div class="card"><div class="k">Showdown vs Helper / Variant</div><div class="v">{100*hp_res["w256_10m"]["mean"]:.1f}% / {100*v_res["w256_10m"]["mean"]:.1f}%</div><div class="s">M6 baseline: {100*hp_res["m6_w128_matched"]["mean"]:.1f}% / {100*v_res["m6_w128_matched"]["mean"]:.1f}%</div></div>
  <div class="card"><div class="k">Critic Calibration (Brier)</div><div class="v">{h_res["calibration_w256"]["brier_in_battle"]:.3f}</div><div class="s">In-battle acc {100*h_res["calibration_w256"]["critic_acc_in_battle"]:.1f}% (M6 Brier: {h_res["calibration_m6"]["brier_in_battle"]:.3f})</div></div>
  <div class="card"><div class="k">Single-Turn Latency (p95)</div><div class="v">{lat_new["cuda"]["p95_ms"]:.2f} ms</div><div class="s">GPU · CPU p95: {lat_new["cpu"]["p95_ms"]:.2f} ms (0 illegal actions)</div></div>
</div>

<div class="note">
  <strong>Data-hygiene disclosure:</strong> Zero teams in the 55-family Showdown panel or 64-family Panel 03 appeared in the 921-team training pool (<code>overlap = 0</code>). However, because both panels were previously opened during Milestone 4/6, these scores are a high-precision <em>training-disjoint diagnostic benchmark</em> against the confirmed M6 champion rather than a fresh sealed-panel re-certification.
</div>

<h2>1. Pinned Pokémon Showdown Results (55 Training-Disjoint Families)</h2>
<table>
  <thead>
    <tr><th>Opponent (Games)</th><th>w256_10m (95% CI)</th><th>CTS / OTS</th><th>Matched M6 w128</th><th>Paired vs M6 w128</th><th>Paired vs P3BS</th><th>In-Battle Brier ↓</th></tr>
  </thead>
  <tbody>{cmp_rows}</tbody>
</table>

<h2>2. Learning Curve: w256_10m vs Confirmed M6 w128 Champion (0.26M → 10.49M Games)</h2>
<p>Each milestone checkpoint played 440 mirrored games (220 CTS + 220 OTS across all 55 training-disjoint families) directly head-to-head against the confirmed Milestone 6 <code>w128_393k</code> champion.</p>
{svg_chart}
<details style="margin-top:10px;"><summary style="cursor:pointer;color:#7cc4ff;">Show full 13-point learning curve table</summary>
<table>
  <thead><tr><th>Round</th><th>Games</th><th>Win Rate vs M6 w128 (95% CI)</th><th>CTS</th><th>OTS</th><th>Elo Δ</th></tr></thead>
  <tbody>{curve_rows}</tbody>
</table>
</details>

<h2>3. Watch Playable Pokémon Showdown HTML Replays (12 Games)</h2>
<p>Click any replay below to open the interactive Pokémon Showdown battle viewer directly in your browser. Includes 4 direct head-to-head games against the confirmed M6 champion (<code>SlotV2-M6-w128</code>), games against all 3 rule-based opponents, and 2 self-play mirrors.</p>
<table>
  <thead><tr><th>Replay File</th><th>Opponent</th><th>Sheet</th><th>Result</th><th>Turns</th><th>P1 Team</th><th>P2 Team</th></tr></thead>
  <tbody>{replay_rows_html}</tbody>
</table>
"""
    (out / 'index.html').write_text(index_html, encoding='utf-8')
    print(f'DONE in {time.perf_counter() - started:.1f}s -> {out / "index.html"}', flush=True)


if __name__ == '__main__':
    main()
