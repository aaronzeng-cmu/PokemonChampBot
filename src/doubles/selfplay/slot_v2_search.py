"""Milestone 5 simultaneous Bayesian matrix-game search on top of frozen NativeSlotPolicyV2.

Implements:
- Zero-leakage OTS actor-visible world sampling (opponent EVs from training PointPrior,
  unrevealed opponent back line from unrevealed OTS sheet members, independent PRNG chance draws).
- Opponent top-K_c legal reply proposals evaluated by the SAME neural policy on each world's
  opponent view (no oracle opponent assumptions).
- Single-IPC batched pinned-Showdown matrix evaluation + single batched GPU critic forward pass.
- Exact Bayesian regret-matching solver (ONE searcher strategy across W indistinguishable worlds).
- Hard wall-time deadline budget with immediate graceful fallback to the base policy.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import queue
import random
import shutil
import subprocess
import threading
import time

import numpy as np
import torch

from collections import defaultdict

from config.regulation import REGULATION
from src.doubles.planning.matrix_game import solve_bayesian_matrix_game
from src.doubles.selfplay.common import ROOT, require
from src.doubles.selfplay.native_slot_policy import SlotObservation
from src.doubles.selfplay.pikapro_env import FORMAT


logger = logging.getLogger(__name__)
SEARCH_BRIDGE_JS = ROOT / 'scripts/selfplay_m5_search_bridge.js'
STATS = ('hp', 'atk', 'def', 'spa', 'spd', 'spe')
NATURES = {'adamant': 'atk', 'bold': 'def', 'brave': 'atk', 'calm': 'spd', 'careful': 'spd', 'gentle': 'spd',
           'hasty': 'spe', 'impish': 'def', 'jolly': 'spe', 'lax': 'def', 'lonely': 'atk', 'mild': 'spa',
           'modest': 'spa', 'naive': 'spe', 'naughty': 'atk', 'quiet': 'spa', 'rash': 'spa', 'relaxed': 'def',
           'sassy': 'spd', 'timid': 'spe'}


def boost(nature):
    return NATURES.get(str(nature).lower().replace(' ', ''))


class PointPrior:
    """Stat-point allocations seen in training teams, by species, nature boost and overall."""

    @staticmethod
    def _norm(species: str) -> str:
        return ''.join(ch for ch in str(species).lower() if ch.isalnum())

    def __init__(self, sets):
        self.by_species, self.by_species_norm, self.by_boost, self.all = (
            defaultdict(list), defaultdict(list), defaultdict(list), [],
        )
        for s in sets:
            points = {k: int(s['points'][k]) for k in STATS}
            require(sum(points.values()) <= 66 and max(points.values()) <= 32, 'Unexpected Champions stat points')
            self.all.append(points)
            self.by_species[s['species']].append(points)
            self.by_species_norm[self._norm(s['species'])].append(points)
            self.by_boost[boost(s['nature'])].append(points)
        require(self.all, 'Empty stat-point prior')

    def sample(self, species, nature, rng):
        for pool in (
            self.by_species.get(species),
            self.by_species_norm.get(self._norm(species)),
            self.by_boost.get(boost(nature)),
            self.all,
        ):
            if pool:
                return dict(rng.choice(pool))


class Species:
    """Map a displayed or sheet species to its base species. Species clause makes it unique per team."""

    def __init__(self, dex):
        self.base = {r['id']: r['base_species'] for r in dex['species']}

    def __call__(self, name):
        key = ''.join(ch for ch in str(name).lower() if ch.isalnum())
        return self.base.get(key, key)


def _index(command, view, pk):
    """Encode a visible Showdown choice in native stable roster-row coordinates."""
    space = view.space
    if command.startswith('team '):
        return space.encode(pk.Choice.team([int(position)-1 for position in command.removeprefix('team ')]))
    rows = {member._m['team_pos']: member.row for member in view.team.values()}
    actions = []
    for command_part in command.split(', '):
        kind, *words = command_part.split()
        if kind == 'pass':
            actions.append(pk.SlotAction('pass'))
        elif kind == 'switch':
            actions.append(pk.SlotAction('switch', rows[int(words[0])-1]))
        else:
            require(kind == 'move', 'Unknown typed command: ' + command_part)
            move, *flags = words
            target = int(flags.pop(0)) if flags and flags[0].lstrip('-').isdigit() else None
            gimmick = flags[0] if flags else None
            actions.append(pk.SlotAction('move', int(move)-1, target=target, gimmick=gimmick))
    return space.encode(pk.Choice.from_actions(actions))


@dataclass(frozen=True)
class SearchConfig:
    top_k_row: int = 6
    top_k_col: int = 6
    n_worlds: int = 2
    chance_draws: int = 2
    worst_case_weight: float = 0.3   # alpha in [0, 1]; 0=prior-expected, 1=Bayesian minimax
    select_mode: str = 'argmax'      # 'argmax' or 'sample' over solved row_strategy
    min_uncertainty: float = 0.0     # skip search if policy top-1 prob >= (1 - min_uncertainty)
    min_row_prob: float = 0.0        # prune low-prob off-policy row candidates (< floor); skip if <2 survive
    min_value_gain: float = 0.0      # require solved objective >= top1 objective + gain before overriding top1
    deadline_ms: float = 4000.0      # hard per-decision deadline before falling back to policy
    fallback_mode: str = 'greedy'    # 'greedy' or 'sample' when skipping or timing out
    max_rm_iterations: int = 2048
    rm_tolerance: float = 1e-3
    test_cell_delay_ms: float = 0.0  # test-only hook to simulate slow bridge cells


class SearchBridge:
    """Persistent Node JSONL bridge hosting pinned Showdown battles + actor-visible search worlds."""

    def __init__(self, engine_root: Path, *, timeout: float = 120.0):
        node = shutil.which('node')
        require(node is not None, 'Node runtime unavailable')
        self.proc = subprocess.Popen(
            [node, str(SEARCH_BRIDGE_JS), str(Path(engine_root).resolve())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding='utf-8', bufsize=1,
        )
        self.timeout = timeout
        self._q: queue.Queue = queue.Queue()
        self._err: list[str] = []
        self._lock = threading.Lock()
        self._rid = 0
        threading.Thread(target=self._read_out, daemon=True).start()
        threading.Thread(target=self._read_err, daemon=True).start()

    def _read_out(self):
        for line in self.proc.stdout:
            self._q.put(line)
        self._q.put(None)

    def _read_err(self):
        for line in self.proc.stderr:
            self._err.append(line)
            del self._err[:-32]

    def call(self, op: dict, *, timeout: float | None = None):
        wait = self.timeout if timeout is None else max(0.01, float(timeout))
        with self._lock:
            self._rid += 1
            rid = self._rid
            self.proc.stdin.write(json.dumps({'rid': rid, 'operations': [op]}, separators=(',', ':')) + '\n')
            self.proc.stdin.flush()
            deadline = time.monotonic() + wait
            while (remaining := deadline - time.monotonic()) > 0:
                try:
                    line = self._q.get(timeout=remaining)
                except queue.Empty:
                    break
                require(line is not None, 'SearchBridge exited: ' + ''.join(self._err[-16:]))
                payload = json.loads(line)
                if payload.get('rid') != rid:
                    logger.warning('Discarding SearchBridge reply with rid %r while waiting for rid %d (%s)',
                                   payload.get('rid'), rid, op.get('op'))
                    continue
                require('error' not in payload, 'SearchBridge error: ' + str(payload.get('error')))
                res = payload['results'][0]
                require(res['ok'], 'SearchBridge op failed: ' + str(res.get('error')))
                return res['result']
            raise TimeoutError(f'SearchBridge op {op.get("op")} exceeded {wait:.3f}s deadline')

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def build_roster_point_prior(roster_path: Path, dex_path: Path | None = None) -> PointPrior:
    """Build a Champions stat-point prior strictly from a training roster's packed teams (zero eval leakage).

    Works across any regulation roster JSON containing ``packed_teams`` (e.g.
    ``data/reg_md/md_train_roster_v2.json``). Resolves packed species tokens through
    ``dex_path`` when supplied so forms like ``TatsugiriDroopy`` map to canonical
    Showdown display names (``Tatsugiri-Droopy``).
    """
    raw_roster = json.loads(roster_path.read_text(encoding='utf-8'))
    packed_teams = raw_roster.get('packed_teams') or []
    require(len(packed_teams) >= 100, f'Expected >=100 training teams in {roster_path}, got {len(packed_teams)}')

    dex_names: dict[str, str] = {}
    if dex_path is not None and Path(dex_path).is_file():
        dex_raw = json.loads(Path(dex_path).read_text(encoding='utf-8'))
        sp_map = dex_raw.get('species', {})
        if isinstance(sp_map, dict):
            for sid, info in sp_map.items():
                if isinstance(info, dict) and info.get('name'):
                    dex_names[str(sid).lower()] = str(info['name'])

    stat_keys = ('hp', 'atk', 'def', 'spa', 'spd', 'spe')
    sets: list[dict] = []
    for packed in packed_teams:
        for mon_raw in str(packed).split(']'):
            mon_raw = mon_raw.strip()
            if not mon_raw:
                continue
            parts = mon_raw.split('|')
            while len(parts) < 12:
                parts.append('')
            raw_species = (parts[1] or parts[0]).strip()
            if not raw_species:
                continue
            sp_id = ''.join(ch for ch in raw_species.lower() if ch.isalnum())
            species_name = dex_names.get(sp_id, raw_species)
            nature = (parts[5] or 'Serious').strip()
            evs_raw = parts[6].split(',') if parts[6] else []
            vals = [int(evs_raw[i]) if i < len(evs_raw) and evs_raw[i].isdigit() else 0 for i in range(6)]
            if max(vals) > 32 or sum(vals) > 66:
                vals = [0 if v <= 0 else min(32, (v + 4) // 8) for v in vals]
            points = dict(zip(stat_keys, vals, strict=True))
            sets.append({'species': species_name, 'nature': nature, 'points': points})

    require(len(sets) >= 600, f'Expected >=600 training sets from {roster_path}, got {len(sets)}')
    return PointPrior(sets)


def default_training_point_prior() -> PointPrior:
    """Load the active regulation's leak-free training PointPrior via config.regulation.REGULATION."""
    reg_dir = ROOT / 'data' / REGULATION.slug
    dex_candidates = sorted(reg_dir.glob('showdown_dex_*.json')) if reg_dir.is_dir() else []
    dex_path = dex_candidates[-1] if dex_candidates else None
    for name in (f'{REGULATION.compact}_train_roster_v2.json', f'{REGULATION.compact}_train_roster_v1.json'):
        cand = reg_dir / name
        if cand.is_file():
            return build_roster_point_prior(cand, dex_path=dex_path)
    raise FileNotFoundError(
        f'No {REGULATION.compact}_train_roster_v2/v1.json under {reg_dir}; '
        'build one with scripts/build_md_v2_datasets.py before enabling search.')


def sample_actor_visible_worlds(public_info: dict, searcher: int, prior: PointPrior,
                                species_map: Species, n_worlds: int, rng: random.Random) -> list[dict]:
    """Sample W actor-visible OTS worlds strictly from public_info (invariant to hidden foe state)."""
    # Sort foe_sheet canonically by base species so sampling never depends on opponent's hidden slot order!
    foe_sheet = sorted(public_info['foe_sheet'], key=lambda r: species_map(r['species']))
    by_species = {species_map(r['species']): r['id'] for r in foe_sheet}
    require(len(by_species) == len(foe_sheet), 'Open team sheet repeats a species')

    revealed_set = set()
    fractions = {}
    for c in sorted(public_info['revealed_creatures'], key=lambda x: species_map(x['species'])):
        rid = by_species.get(species_map(c['species']))
        require(rid is not None, f'Revealed foe {c["species"]!r} not in OTS sheet')
        revealed_set.add(rid)
        fractions[rid] = float(c['fraction'])

    revealed = [r['id'] for r in foe_sheet if r['id'] in revealed_set]
    hidden = [r['id'] for r in foe_sheet if r['id'] not in revealed_set]
    need_hidden = int(public_info['brought_count']) - len(revealed)
    require(0 <= need_hidden <= len(hidden), f'Invalid hidden count {need_hidden} vs {len(hidden)}')

    worlds = []
    for _ in range(n_worlds):
        picked_hidden = rng.sample(hidden, need_hidden) if need_hidden > 0 else []
        points = {r['id']: prior.sample(r['species'], r['nature'], rng) for r in foe_sheet}
        prng = ','.join(str(rng.randrange(65536)) for _ in range(4))
        hidden_prng = ','.join(str(rng.randrange(65536)) for _ in range(4))
        worlds.append({
            'searcher': searcher,
            'revealed': revealed,
            'back': revealed + picked_hidden,
            'points': points,
            'fractions': fractions,
            'prng': prng,
            'hidden_prng': hidden_prng,
        })
    return worlds


class SlotV2MatrixSearcher:
    """Wraps frozen NativeSlotPolicyV2 with Bayesian simultaneous matrix-game search on OTS move turns."""

    def __init__(self, model, layout: SlotObservation, pk, prior: PointPrior, species_map: Species,
                 config: SearchConfig, *, device: str):
        self.model = model
        self.layout = layout
        self.pk = pk
        self.prior = prior
        self.species_map = species_map
        self.cfg = config
        self.device = device

    def _encode_cmd(self, channel, text: str) -> int:
        if hasattr(channel, 'encode_command'):
            return int(channel.encode_command(text))
        return int(_index(text, channel.view, self.pk))

    def _policy_forward(self, channel, commands: list[str]):
        obs = self.layout.encode_channel(channel)
        mask = channel.mask
        indexed = {self._encode_cmd(channel, t): t for t in commands}
        common = np.zeros_like(mask)
        common[list(indexed)] = mask[list(indexed)]
        mask_mismatch = not common.any()
        if mask_mismatch:
            # Showdown decides legality: if the channel mask disagrees with every command, rank Showdown's
            # commands instead of failing the turn (same fallback as qualify_md_search._policy_only_choose).
            common[list(indexed)] = True
        with torch.inference_mode():
            logs, val = self.model(
                torch.as_tensor(obs[None, :], device=self.device),
                torch.as_tensor(common[None, :], device=self.device),
            )
            probs = logs[0].exp().cpu().numpy()
            v0 = float(val[0])
        return probs, v0, indexed, mask_mismatch

    def choose(self, bridge: SearchBridge, gid: str, side: int, channel, base_lines: list[str],
               own_team: str, commands: list[str], phase: str, *, mode: str, seed: int,
               torch_gen: torch.Generator) -> dict:
        """Select a legal command index in `commands`, using Bayesian matrix search on OTS move turns."""
        t0 = time.perf_counter()
        deadline = t0 + self.cfg.deadline_ms / 1000.0
        probs, v0, indexed, mask_mismatch = self._policy_forward(channel, commands)
        legal_ids = np.flatnonzero(probs > 0)
        order = legal_ids[np.argsort(-probs[legal_ids])]
        top1_id = int(order[0])
        top1_prob = float(probs[top1_id])

        def _fallback(reason: str):
            if self.cfg.fallback_mode == 'sample':
                act = int(torch.multinomial(torch.as_tensor(probs, device=self.device), 1, generator=torch_gen))
            else:
                act = top1_id
            # channel.choice() only accepts actions inside the channel's own mask.
            cmd = indexed[act] if mask_mismatch else channel.choice(act)
            require(cmd == indexed[act] and cmd in commands, 'Fallback round-trip failed')
            return {
                'candidate': commands.index(cmd),
                'command': cmd,
                'searched': False,
                'reason': reason,
                'policy_top1_cmd': indexed[top1_id],
                'policy_top1_prob': top1_prob,
                'policy_value': v0,
                'search_value': v0,
                'overrode_top1': False,
                'timed_out': reason == 'deadline',
                'ms': (time.perf_counter() - t0) * 1000.0,
            }

        if mask_mismatch:
            return _fallback('mask_mismatch')
        # Only search simultaneous OTS move turns with >= 2 legal options and sufficient uncertainty.
        if mode != 'ots' or phase != 'move' or len(order) < 2:
            return _fallback('non_move_or_single')
        if self.cfg.min_uncertainty > 0.0 and top1_prob >= (1.0 - self.cfg.min_uncertainty):
            return _fallback('confident_policy')

        pub = bridge.call({'op': 'world_public_info', 'id': gid, 'searcher': side})
        if not pub['simultaneous_move']:
            return _fallback('non_simultaneous')
        if time.perf_counter() >= deadline:
            return _fallback('deadline')

        py_rng = random.Random(seed)
        row_ids = [int(a) for a in order[:self.cfg.top_k_row]]
        if self.cfg.min_row_prob > 0.0:
            kept = [a for a in row_ids if float(probs[a]) >= self.cfg.min_row_prob]
            if len(kept) < 2:
                return _fallback('confident_policy')
            row_ids = kept
        row_cmds = [indexed[a] for a in row_ids]
        row_priors = np.array([probs[a] for a in row_ids], dtype=np.float64)
        row_priors /= row_priors.sum()

        try:
            worlds = sample_actor_visible_worlds(pub, side, self.prior, self.species_map, self.cfg.n_worlds, py_rng)
            opened = bridge.call({'op': 'open_worlds', 'id': gid, 'searcher': side, 'worlds': worlds})
        except ValueError:
            return _fallback('world_open_failed')
        if time.perf_counter() >= deadline:
            bridge.call({'op': 'drop_worlds', 'id': gid})
            return _fallback('deadline')

        # Compute opponent's top-K_c replies per world using the SAME frozen model on each world's foe view!
        from src.doubles.selfplay.md_channel_session import open_channel_session

        foe = 1 - side
        foe_obs_list, foe_mask_list, foe_meta = [], [], []
        for w_idx, fpkt in enumerate(opened['foe_packets']):
            if not fpkt['requires_action'] or not fpkt['commands']:
                continue
            fch = open_channel_session(REGULATION.doubles_format, masks='joint',
                                       username=f'p{foe + 1}', team=fpkt['own_team'])
            fch.feed_many(fpkt['lines'])
            fch.feed('|request|' + json.dumps(fpkt['request'], separators=(',', ':')))
            if not fch.needs_action or fch.error:
                continue
            f_obs = self.layout.encode_channel(fch)
            f_mask = fch.mask
            f_idx = {self._encode_cmd(fch, t): t for t in fpkt['commands']}
            f_common = np.zeros_like(f_mask)
            f_common[list(f_idx)] = f_mask[list(f_idx)]
            if not f_common.any():
                continue
            foe_obs_list.append(f_obs)
            foe_mask_list.append(f_common)
            foe_meta.append((w_idx, f_idx))

        if not foe_meta:
            bridge.call({'op': 'drop_worlds', 'id': gid})
            return _fallback('no_foe_world_proposals')

        with torch.inference_mode():
            f_logs, _ = self.model(
                torch.as_tensor(np.stack(foe_obs_list), device=self.device),
                torch.as_tensor(np.stack(foe_mask_list), device=self.device),
            )
            f_probs_all = f_logs.exp().cpu().numpy()

        col_cmds_per_world = [[] for _ in range(len(worlds))]
        col_priors_per_world = [None for _ in range(len(worlds))]
        valid_worlds = []
        for i, (w_idx, f_idx) in enumerate(foe_meta):
            fp = f_probs_all[i]
            f_leg = np.flatnonzero(fp > 0)
            f_ord = f_leg[np.argsort(-fp[f_leg])][:self.cfg.top_k_col]
            col_cmds_per_world[w_idx] = [f_idx[int(a)] for a in f_ord]
            cp = np.array([fp[int(a)] for a in f_ord], dtype=np.float64)
            cp /= cp.sum()
            col_priors_per_world[w_idx] = cp
            valid_worlds.append(w_idx)

        if time.perf_counter() >= deadline:
            bridge.call({'op': 'drop_worlds', 'id': gid})
            return _fallback('deadline')

        # Generate independent chance seeds [W][C][4] (averaged separately from worlds!).
        chance_seeds = [
            [[py_rng.randrange(65536) for _ in range(4)] for _ in range(self.cfg.chance_draws)]
            for _ in range(len(worlds))
        ]
        # Pass remaining wall-clock budget into Node eval_matrix so slow calls abort inside the deadline!
        rem_ms = (deadline - time.perf_counter()) * 1000.0
        if rem_ms <= 2.0:
            bridge.call({'op': 'drop_worlds', 'id': gid})
            return _fallback('deadline')

        try:
            eval_res = bridge.call({
                'op': 'eval_matrix', 'id': gid, 'searcher': side,
                'row_cmds': row_cmds,
                'col_cmds_per_world': col_cmds_per_world,
                'chance_seeds': chance_seeds,
                'deadline_ms': max(1.0, rem_ms - 15.0),
                'test_cell_delay_ms': self.cfg.test_cell_delay_ms,
            }, timeout=max(0.05, rem_ms / 1000.0 + 0.15))
        except TimeoutError:
            return _fallback('deadline')
        bridge.call({'op': 'drop_worlds', 'id': gid})
        if eval_res.get('timed_out'):
            return _fallback('deadline')
        cells = eval_res['cells']

        if time.perf_counter() >= deadline:
            return _fallback('deadline')

        # Encode all non-terminal successor states and run ONE batched GPU critic evaluation!
        cell_vals = np.full(len(cells), np.nan, dtype=np.float64)
        succ_obs, succ_mask, succ_indices = [], [], []
        fmt = REGULATION.doubles_format
        uname = f'p{side + 1}'
        for i, cell in enumerate(cells):
            if not cell.get('ok'):
                continue
            if cell['ended']:
                cell_vals[i] = float(cell['reward'])
            else:
                sch = open_channel_session(fmt, masks='joint', username=uname, team=own_team)
                sch.feed_many(base_lines)
                if cell['delta_lines']:
                    sch.feed_many(cell['delta_lines'])
                if cell['request'] is not None:
                    sch.feed('|request|' + json.dumps(cell['request'], separators=(',', ':')))
                if sch.error:
                    continue
                so = self.layout.encode_channel(sch)
                sm = sch.mask.copy()
                if not sm.any():
                    sm[0] = True
                succ_obs.append(so)
                succ_mask.append(sm)
                succ_indices.append(i)

        if succ_indices:
            with torch.inference_mode():
                _, s_vals = self.model(
                    torch.as_tensor(np.stack(succ_obs), device=self.device),
                    torch.as_tensor(np.stack(succ_mask), device=self.device),
                )
                s_np = s_vals.cpu().numpy()
            for idx_cell, val_num in zip(succ_indices, s_np, strict=True):
                cell_vals[idx_cell] = float(val_num)

        # Average over C chance draws separately within each world w to form W payoff matrices A^(w).
        K_r = len(row_cmds)
        C = self.cfg.chance_draws
        matrices = []
        priors = []
        ptr = 0
        for w_idx in range(len(worlds)):
            K_c = len(col_cmds_per_world[w_idx])
            if K_c == 0:
                continue
            mat = np.zeros((K_r, K_c), dtype=np.float64)
            for r in range(K_r):
                for c in range(K_c):
                    chunk = cell_vals[ptr:ptr + C]
                    ptr += C
                    finite = chunk[np.isfinite(chunk)]
                    mat[r, c] = float(finite.mean()) if len(finite) else v0
            matrices.append(mat)
            priors.append(col_priors_per_world[w_idx])

        if not matrices:
            return _fallback('no_valid_matrices')

        sol = solve_bayesian_matrix_game(
            matrices,
            opponent_priors=priors,
            worst_case_weight=self.cfg.worst_case_weight,
            max_iterations=self.cfg.max_rm_iterations,
            tolerance=self.cfg.rm_tolerance,
        )
        strat = np.asarray(sol.row_strategy, dtype=np.float64)
        alpha = float(self.cfg.worst_case_weight)
        top1_obj = float(np.mean([
            (1.0 - alpha) * float(mat[0] @ pr) + alpha * float(mat[0].min())
            for mat, pr in zip(matrices, priors, strict=True)
        ]))
        if self.cfg.min_value_gain > 0.0 and (float(sol.value) - top1_obj) < self.cfg.min_value_gain:
            pick_r = 0
        elif self.cfg.select_mode == 'sample':
            pick_r = int(np.random.default_rng(seed + 17).choice(K_r, p=strat / strat.sum()))
        else:
            pick_r = int(np.argmax(strat))

        chosen_act = row_ids[pick_r]
        chosen_cmd = channel.choice(chosen_act)
        require(chosen_cmd == row_cmds[pick_r] and chosen_cmd in commands, 'Search choice round-trip failed')

        return {
            'candidate': commands.index(chosen_cmd),
            'command': chosen_cmd,
            'searched': True,
            'reason': 'ok',
            'policy_top1_cmd': row_cmds[0],
            'policy_top1_prob': top1_prob,
            'policy_value': v0,
            'search_value': float(sol.value),
            'row_strategy': [float(x) for x in strat],
            'row_cmds': row_cmds,
            'duality_gap': float(sol.duality_gap),
            'objective_gap': float(sol.objective_gap),
            'n_worlds': len(matrices),
            'n_cells': len(cells),
            'overrode_top1': chosen_cmd != row_cmds[0],
            'timed_out': False,
            'ms': (time.perf_counter() - t0) * 1000.0,
        }
