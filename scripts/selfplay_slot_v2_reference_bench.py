"""Measure pinned-reference evaluation for frozen NativeSlotPolicyV2 on spent teams."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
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
from scripts import selfplay_m3_pools as pools  # noqa: E402
from scripts.selfplay_m4_long_ppo import reserved as reserved_p1  # noqa: E402
from scripts.selfplay_native_evaluate import SELECTION_LAW, _opponent  # noqa: E402
from scripts.selfplay_native_teacher import _index, settings  # noqa: E402
from scripts.selfplay_occupied_reference_bench import OPPONENTS, ROWS_PER_SHEET, play as play_p3bs  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, fast_path, tactical_learning as learning  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.competence_assets import stage_models  # noqa: E402
from src.doubles.selfplay.corpus import verify_engine_manifest  # noqa: E402
from src.doubles.selfplay.helper_opponent import HelperMaxDamage  # noqa: E402
from src.doubles.selfplay.native_slot_policy import SlotObservation  # noqa: E402
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2  # noqa: E402
from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.reference_env import ReferencePool  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.restricted_collector import PolicyDecision  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash  # noqa: E402


CHANNEL_BRIDGE = ROOT / 'scripts/selfplay_reference_channel_bridge.js'
EXTRA_PANELS = (
    ROOT / 'config/selfplay/m4_development_panel_02.json',
    ROOT / 'config/selfplay/m4_development_panel_03.json',
)
DEFAULT_CANDIDATE = ROOT / 'tmp/m4-goal-slot-v2-broad-01/report.json'
DEFAULT_SPENT_PLAN = ROOT / 'tmp/m4-goal-occupied-mirrored-screen-02/plan.json'


def _reserved_all() -> tuple[set[str], set[str]]:
    aliases, teams = reserved_p1()
    for p in EXTRA_PANELS:
        if p.exists():
            d = json.loads(p.read_text(encoding='utf-8'))
            aliases |= {a for r in d['panel'] for a in r['family_aliases']}
            teams |= {t for r in d['panel'] for t in r['all_team_ids']}
    return aliases, teams


class ReferenceChannelPool(ReferencePool):
    """ReferencePool backed by selfplay_reference_channel_bridge.js (adds player_channel op)."""

    def __init__(self, engine_root: Path, verified_engine: dict, *, timeout: float = 60):
        self.engine = verified_engine
        node = shutil.which('node')
        if not node:
            raise RuntimeError('Node runtime unavailable')
        self.process = subprocess.Popen(
            [node, str(CHANNEL_BRIDGE), str(engine_root.resolve())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding='utf-8', bufsize=1,
        )
        self.timeout = timeout
        self._lines: queue.Queue = queue.Queue()
        self._stderr: list[str] = []
        self._lock = threading.Lock()
        self.bytes_sent = 0
        self.bytes_received = 0
        self.batch_calls = 0

        def read_output():
            for line in self.process.stdout:
                self._lines.put(line)
            self._lines.put(None)

        def read_errors():
            for line in self.process.stderr:
                self._stderr.append(line)
                self._stderr[:] = self._stderr[-32:]

        threading.Thread(target=read_output, daemon=True).start()
        threading.Thread(target=read_errors, daemon=True).start()


def make_reference_channel_pool(work, pin, corpora, *, purpose='train'):
    from src.doubles.selfplay.tactical_protocol import TacticalPool

    pool = TacticalPool(work, pin, corpora, purpose=purpose)
    build = archive.manifest(archive.checked(work['build']))
    verified = pool.adapter.pool.engine
    pool.adapter.pool.close()
    pool.adapter.pool = ReferenceChannelPool(Path(build['engine_root']), verified)
    return pool


def load_frozen_slot_v2(candidate_report_path: Path, device: str):
    pk = load_pikapro()
    from pikapro.rl import VecEnv, action_table

    cand_report = archive.strict_json(candidate_report_path)
    ckpt_path = archive.checked(cand_report['ppo']['checkpoint'])
    design_cfg = cand_report['design']

    # Build SlotObservation layout from Pikapro's schema.
    corpus = json.loads((ROOT / 'tmp/selfplay-p1b-build-05/corpus-train.json').read_text(encoding='utf-8'))['teams']
    probe = VecEnv(FORMAT, n=1, teams=((corpus[0]['packed_team'], corpus[1]['packed_team']),),
                   threads=1, masks='joint', opponent='external')
    layout = SlotObservation.from_columns(probe.observation['columns'])
    slot_size = pk.ActionSpace(FORMAT).slot_size
    del probe

    model = NativeSlotPolicyV2(
        layout, action_table(FORMAT), slot_size,
        width=design_cfg['width'], cond_dim=design_cfg['cond_dim'],
    ).to(device).eval()
    loaded = torch.load(ckpt_path, weights_only=True, map_location='cpu')
    model.load_state_dict(loaded['model'], strict=True)
    return pk, model, layout, cand_report, ckpt_path


def behavior_version(model: NativeSlotPolicyV2) -> str:
    return f'{SELECTION_LAW}:{parameter_hash(model)}'


class ReferenceSlotV2Population:
    """Batch frozen NativeSlotPolicyV2 on pinned Showdown using exact Panel 03 seeded sampling."""

    def __init__(self, collector, pk, model, layout, rows, opponent):
        self.collector = collector
        self.pk = pk
        self.model = model
        self.layout = layout
        self.opponent = opponent
        self.learner_version = behavior_version(model)
        self.rows = {r['id']: r for r in rows}
        self.device = next(model.parameters()).device
        self.channels = {}
        self.cursors = {}
        self.decision_seconds = []
        self.rng = {
            r['id']: torch.Generator(device=self.device).manual_seed(r['policy_seeds'][r['learner_side']])
            for r in rows
        }

    def versions(self, row):
        result = [self.opponent.version, self.opponent.version]
        result[row['learner_side']] = self.learner_version
        return result

    def guard(self):
        require(behavior_version(self.model) == self.learner_version, 'Evaluation policy changed')

    def select_many(self, requests):
        from pikapro.rl import ChannelSession

        adapter = self.collector.pool.adapter
        env_ids = {s.spec['id']: adapter.ids[s.index] for s in self.collector.sessions.values()}
        result = {}
        own_reqs = []
        ops = []
        for (game_id, side), actor in requests:
            if side != self.rows[game_id]['learner_side']:
                result[game_id, side] = self.opponent.decision(actor)
                continue
            cursor = self.cursors.get(game_id, 0)
            own_reqs.append((game_id, side))
            ops.append({'op': 'player_channel', 'id': env_ids[game_id], 'side': side, 'cursor': cursor})

        if not own_reqs:
            return result

        # Fetch all player-only Showdown protocol deltas in a single batched IPC call.
        raw_results = self.collector.pool.adapter.pool.batch(ops)
        observations, masks, meta = [], [], []
        t0 = time.perf_counter()
        for (game_id, side), item in zip(own_reqs, raw_results, strict=True):
            require(item['ok'], 'Reference player_channel failed: ' + str(item.get('error')))
            pkt = item['result']
            if game_id not in self.channels:
                require(pkt['own_team'], 'Missing own packed team at cursor 0')
                self.channels[game_id] = ChannelSession(
                    REGULATION.doubles_format, masks='joint', username=f'p{side + 1}', team=pkt['own_team']
                )
            channel = self.channels[game_id]
            channel.feed_many(pkt['lines'])
            self.cursors[game_id] = pkt['next_cursor']
            require(pkt['request'] is not None, 'Reference player request missing')
            channel.feed('|request|' + json.dumps(pkt['request'], separators=(',', ':')))
            require(channel.needs_action and not channel.error and not channel.unknown_names,
                    'Reference player channel failed to parse Showdown request')

            view = channel.view
            obs = self.layout.encode(channel.obs, view)
            mask = channel.mask
            commands = pkt['commands']
            indexed = {_index(text, view, self.pk): text for text in commands}
            require(len(indexed) == len(commands), 'Reference command indices collided')
            common = np.zeros_like(mask)
            known = list(indexed)
            common[known] = mask[known]
            require(common.any(), 'Reference and native legal choices are disjoint')

            observations.append(obs)
            masks.append(common)
            meta.append((game_id, side, channel, commands, indexed))

        with torch.no_grad():
            logs, values = self.model(
                torch.as_tensor(np.stack(observations), device=self.device),
                torch.as_tensor(np.stack(masks), device=self.device),
            )
            for i, (game_id, side, channel, commands, indexed) in enumerate(meta):
                action = int(torch.multinomial(logs[i].exp(), 1, generator=self.rng[game_id]))
                command_text = channel.choice(action)
                require(command_text == indexed[action] and command_text in commands,
                        'Reference choice failed round-trip: ' + command_text)
                result[game_id, side] = PolicyDecision(
                    commands.index(command_text), float(logs[i, action]), float(values[i]), self.learner_version
                )
        per_req = (time.perf_counter() - t0) / len(meta)
        self.decision_seconds.extend([per_req] * len(meta))
        return result


class ReferenceSlotV2Collector(learning.TacticalCollector):
    def __init__(self, pool, pk, model, layout, rows, opponent):
        self.pool, self.team_ids, self.rows = pool, list(pool.ids), rows
        self.maximum_boundaries = pool.m['design']['maximum_boundaries']
        self.training = False
        self.cursor, self.ticks, self.sessions, self.completed = 0, 0, {}, {}
        self.policy = ReferenceSlotV2Population(self, pk, model, layout, rows, opponent)
        self._fill()


def play_slot_v2(out: Path, rows, work, pin, corpora, dex, name, deadline, *, pk, model, layout, purpose='train'):
    started = time.perf_counter()
    out.mkdir()
    helper = HelperMaxDamage(dex, visible_gender=True) if name == 'helper' else None
    opponent = helper or _opponent(name, dex)
    version = behavior_version(model)
    writer = learning.GameWriter(out / 'games', rows, version)
    scores, timing, corrections = [], [], Counter()
    try:
        with make_reference_channel_pool(work, pin, corpora, purpose=purpose) as pool:
            for i in range(0, len(rows), 64):
                scheduled = rows[i:i + 64]
                batch = ReferenceSlotV2Collector(pool, pk, model, layout, scheduled, opponent)
                completed = batch.finish(deadline, failure_path=out / f'failure-{i:06}')
                writer.append(scheduled, completed)
                replay = learning.read_batch(out / 'games', scheduled, writer.records[-len(scheduled):])
                corrections.update(learning.audit_corrections(work, purpose, scheduled, replay))
                for row, game in zip(scheduled, replay, strict=True):
                    require(all(step['policy_version'] == (version if side == row['learner_side'] else opponent.version)
                                for side, stream in enumerate(game['trajectories']) for step in stream),
                            'Reference policy version changed')
                    scores.append((game['rewards'][row['learner_side']] + 1) / 2)
                timing.extend(batch.policy.decision_seconds)
        writer.finish()
        learning.checked_index(out / 'games', rows)
        return {
            'scores': scores,
            'index': binding(out / 'games/games.json'),
            'policy_version': version,
            'opponent_version': opponent.version,
            'corrections': corrections,
            'seconds': time.perf_counter() - started,
            'helper_calls': helper.calls if helper else 0,
            'helper_failures': helper.failures if helper else 0,
            'decision_p95_ms': 1000.0 * float(np.quantile(timing, 0.95)) if timing else None,
            'decision_p99_ms': 1000.0 * float(np.quantile(timing, 0.99)) if timing else None,
        }
    finally:
        if helper is not None:
            helper.close()


def run(out: Path, spent_plan: Path, candidate_report: Path) -> Path:
    started = time.perf_counter()
    deadline = started + 1800
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    fast_path.enable()
    source = archive.strict_json(spent_plan)
    teams = source['teams']
    aliases, denied = _reserved_all()
    require(not aliases.intersection(teams['families'].values()) and not denied.intersection(teams['ids']),
            'Reference timing pilot only admits spent families')
    parent, dex, corpora, work, pin = settings()
    _, accepted, _, _ = assets()
    device = parent['design']['device']
    pk, model, layout, cand_report, ckpt_path = load_frozen_slot_v2(candidate_report, device)
    version = behavior_version(model)

    work = pools.pool_with(work, 'train', teams['ids'], teams['families'])
    rows = {seed: [r for mode in ('cts', 'ots') for r in [q for q in sched if q['mode'] == mode][:ROWS_PER_SHEET]]
            for seed, sched in source['rows'].items()}
    require(all(len(group) == 2 * ROWS_PER_SHEET for group in rows.values()),
            'Incomplete matched sheet timing schedule')

    out = fresh_output(out)
    out.mkdir(parents=True)
    plan_path = out / 'plan.json'
    paths = (
        'scripts/selfplay_slot_v2_reference_bench.py',
        'scripts/selfplay_reference_channel_bridge.js',
        'src/doubles/selfplay/native_slot_policy_v2.py',
        'src/doubles/selfplay/helper_opponent.py',
        'scripts/selfplay_reference_env.js',
    )
    write_json(plan_path, {
        'spent_scope': binding(spent_plan),
        'candidate_report': binding(candidate_report),
        'candidate_checkpoint': binding(ckpt_path),
        'rows': rows,
        'engine': work['build'],
        'device': device,
        'sources': {name: file_hash(ROOT / name) for name in paths},
        'final_family_games': 0,
        'learner': version,
        'incumbent': source['incumbent'],
        'opponents': list(OPPONENTS),
        'goal': 'pinned-reference runtime, legality, and seeded-sampling pilot for NativeSlotPolicyV2',
    })

    results = {}
    for name in OPPONENTS:
        folder = out / name
        folder.mkdir()
        results[name] = {}
        for seed, schedule in rows.items():
            scope = folder / seed
            scope.mkdir()
            selected = [dict(row, opponent='heuristic' if name == 'helper' else name) for row in schedule]
            control, _, _ = stage_models(parent, accepted, int(seed), 'final')
            pools.typeless(control)
            cand = play_slot_v2(scope / 'slot_v2', selected, work, pin, corpora, dex, name, deadline,
                                pk=pk, model=model, layout=layout)
            p3bs = play_p3bs(scope / 'p3bs', selected, work, pin, corpora, dex, name, deadline,
                             model=control['learner'])
            results[name][seed] = {'slot_v2': cand, 'p3bs': p3bs}
        cand_wr = np.mean([s for row in results[name].values() for s in row['slot_v2']['scores']])
        p3bs_wr = np.mean([s for row in results[name].values() for s in row['p3bs']['scores']])
        cand_s = sum(row['slot_v2']['seconds'] for row in results[name].values())
        p3bs_s = sum(row['p3bs']['seconds'] for row in results[name].values())
        print(f'{name}: 96 reference pairs — slot_v2 {100*cand_wr:.1f}% ({cand_s:.1f}s), '
              f'P3BS {100*p3bs_wr:.1f}% ({p3bs_s:.1f}s)', flush=True)

    path = out / 'report.json'
    write_json(path, {
        'plan': binding(plan_path),
        'opponents': results,
        'final_family_games': 0,
        'wall_seconds': time.perf_counter() - started,
    })
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--spent-plan', type=Path, default=DEFAULT_SPENT_PLAN)
    parser.add_argument('--candidate-report', type=Path, default=DEFAULT_CANDIDATE)
    args = parser.parse_args()
    print(run(args.out, args.spent_plan, args.candidate_report), flush=True)
