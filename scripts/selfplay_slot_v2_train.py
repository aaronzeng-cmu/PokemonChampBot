"""Resumable, OS-neutral, cluster-ready broad-pool league PPO trainer for NativeSlotPolicyV2.

Supports:
- Configurable model width/cond_dim, game budget, snapshot league, and entropy annealing
- Atomic periodic checkpointing (model, optimizer, scheduler, torch+numpy RNG, snapshot pool, cursor)
- Exact cold restart via `--resume-from <resume.json>` (for Slurm time limits & preemptible requeue)
- Graceful wall-limit exit (`max_wall_seconds`) with atomic checkpoint before stopping
- Package-relative roster/checkpoint paths for Linux/MIT Engaging deployment
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from src.doubles.selfplay.native_slot_policy import SlotObservation  # noqa: E402
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2  # noqa: E402
from src.doubles.selfplay.status_training import (  # noqa: E402
    EncoreCurriculum, RecordedHistory, assign_specialists, specialist_mask, specialist_pool,
)
from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro  # noqa: E402
from src.doubles.selfplay.common import (  # noqa: E402
    gae,
    parameter_hash,
    parameter_hash_from_state,
    require,
    restore_rng,
    rng_state,
    seed_runtime,
)
from src.doubles.selfplay.provenance import digest, file_hash, write_json  # noqa: E402


DEFAULT_CONFIG = {
    'schema': 'slot-v2-long-train-v1',
    'seed': 2026112910,
    'width': 128,
    'cond_dim': 32,
    'threads': 8,
    'device': 'cuda',
    'critic_warmup_rounds': 16,
    'ppo_rounds': 1536,
    'games_per_round': 256,
    'ppo_epochs': 3,
    'ppo_minibatch': 512,
    'ppo_lr': 3e-4,
    'ppo_lr_min': 3e-5,
    'clip_ratio': 0.2,
    'value_coef': 0.5,
    'entropy_coef_start': 0.01,
    'entropy_coef_end': 0.001,
    'target_kl': 0.03,
    'max_grad_norm': 0.5,
    'gamma': 0.99,
    'gae_lambda': 0.95,
    'snapshot_every': 32,
    'max_snapshots': 24,
    'checkpoint_every': 64,
    'eval_checkpoint_every': 1024,
    'max_wall_seconds': 82800,
    'wall_safety_margin_seconds': 180,
    'roster_path': None,
    'imitation_checkpoint': None,
    'regulation': REGULATION.code,
    'md_team_sample_prob': 0.0,
    'md_published_sample_prob': 0.0,
    'md_exact_boost': 1.0,
    'pinned_anchor_checkpoints': [],
}


def _frozen_policy(layout, slot_size, state_dict, device):
    """A frozen NativeSlotPolicyV2 sized from its own weights (league anchors may be narrower than the learner)."""
    from pikapro.rl import action_table

    width = int(state_dict['move_encoder.0.weight'].shape[0])
    cond_dim = int(state_dict['condition_first.weight'].shape[0])
    m = NativeSlotPolicyV2(layout, action_table(FORMAT), slot_size, width=width, cond_dim=cond_dim).to(device).eval()
    m.initialize_from(state_dict)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


class _VectorStep:
    def __init__(self, raw, obs):
        self.raw, self.obs = raw, obs

    def __getattr__(self, item):
        return getattr(self.raw, item)


class _SlotVector:
    def __init__(self, env, layout: SlotObservation, specialists=None):
        self.env, self.layout = env, layout
        self.specialists = specialists or {}
        self.histories = {}
        if self.specialists:
            from pikapro.rl import action_table
            self.table = action_table(FORMAT)

    def reset(self, seed: int):
        step = self.env.reset(seed=seed)
        self.first_episode = step.episode.copy()
        lanes = range(len(step.episode)) if self.layout.status_version else self.specialists
        self.histories = {i: RecordedHistory(self.env.record(i), FORMAT) for i in lanes}
        return self._encode(step)

    def step(self, actions):
        step = self.env.step(actions)
        for lane, history in self.histories.items():
            if step.episode[lane] == self.first_episode[lane]:
                history.advance(self.env.record(lane))
        return self._encode(step)

    def take_errors(self):
        return self.env.take_errors()

    def _encode(self, step):
        features = np.zeros((*step.obs.shape[:2], self.layout.size), dtype=np.float32)
        new = step.needs_action & (step.episode == self.first_episode)[:, None]
        for lane, side in zip(*np.nonzero(new), strict=True):
            view = self.env.view(int(lane), int(side))
            status = None
            if self.layout.status_version:
                status = self.histories[lane].features(view, int(side), step.masks[lane, side])
            features[lane, side] = self.layout.encode(step.obs[lane, side], view, status)
        return _VectorStep(step, features)


def _sample_matchups(
    rng: np.random.Generator,
    roster: list[list[str]],
    n_games: int,
    *,
    md_indices: np.ndarray | None = None,
    carryover_indices: np.ndarray | None = None,
    md_prob: float = 0.0,
    md_published_indices: np.ndarray | None = None,
    md_published_weights: np.ndarray | None = None,
    md_inferred_indices: np.ndarray | None = None,
    md_published_prob: float = 0.0,
):
    n_teams = len(roster)
    half = n_games // 2
    use_spread_stratified = (
        md_published_prob > 0.0
        and md_published_indices is not None
        and len(md_published_indices) >= 2
    )
    use_stratified = (
        not use_spread_stratified
        and md_prob > 0.0
        and md_indices is not None
        and carryover_indices is not None
        and len(md_indices) >= 2
        and len(carryover_indices) >= 2
    )

    def _pick_from_spread_tiers(exclude: int | None = None) -> int:
        # Bucket probabilities:
        #   [0, pub_p): published-spread real M-D teams (exact 6/6 boosted if md_published_weights set)
        #   [pub_p, md_p): remaining real M-D teams (inferred OTS / partial)
        #   [md_p, 1.0): carryover teams
        pub_p = min(max(md_published_prob, 0.0), 1.0)
        md_p = min(max(md_prob, pub_p), 1.0)
        has_inferred = md_inferred_indices is not None and len(md_inferred_indices) >= 1
        has_carry = carryover_indices is not None and len(carryover_indices) >= 1
        for _attempt in range(16):
            u = float(rng.random())
            if u < pub_p or (not has_inferred and not has_carry):
                if md_published_weights is not None:
                    pick = int(rng.choice(md_published_indices, p=md_published_weights))
                else:
                    pick = int(md_published_indices[int(rng.integers(len(md_published_indices)))])
            elif u < md_p and has_inferred:
                pick = int(md_inferred_indices[int(rng.integers(len(md_inferred_indices)))])
            elif has_carry:
                pick = int(carryover_indices[int(rng.integers(len(carryover_indices)))])
            elif has_inferred:
                pick = int(md_inferred_indices[int(rng.integers(len(md_inferred_indices)))])
            else:
                pick = int(md_published_indices[int(rng.integers(len(md_published_indices)))])
            if exclude is None or pick != exclude:
                return pick
        return int(md_published_indices[0]) if exclude != int(md_published_indices[0]) else int(md_published_indices[1])

    groups = []
    for mode in ('cts', 'ots'):
        pairs = []
        for _ in range(half):
            if use_spread_stratified:
                t0 = _pick_from_spread_tiers()
                t1 = _pick_from_spread_tiers(exclude=t0)
            elif use_stratified:
                pool0 = md_indices if rng.random() < md_prob else carryover_indices
                pool1 = md_indices if rng.random() < md_prob else carryover_indices
                t0 = int(pool0[int(rng.integers(len(pool0)))])
                t1 = int(pool1[int(rng.integers(len(pool1)))])
                while t1 == t0:
                    t1 = int(pool1[int(rng.integers(len(pool1)))])
            else:
                t0, t1 = rng.choice(n_teams, size=2, replace=False)
            p0, p1 = rng.permutation(6), rng.permutation(6)
            pairs.append((']'.join(roster[t0][i] for i in p0), ']'.join(roster[t1][i] for i in p1)))
        groups.append((mode, pairs))
    return groups


def _gather(env, learner, opp, n_games: int, learner_sides: np.ndarray | None, seed: int, device: str,
            specialist_anchor=None):
    last = env.reset(seed=seed)
    episodes = last.episode.copy()
    active = np.ones(n_games, dtype=bool)
    both = opp is None
    streams = [[[], []] for _ in range(n_games)]
    rewards = np.zeros((n_games, 2), dtype=np.int8)
    steps = 0
    while active.any():
        require(steps < 512 and (last.episode[active] == episodes[active]).all(), 'Active episode changed')
        lanes, sides = np.nonzero(last.needs_action & active[:, None])
        obs, mask = last.obs[lanes, sides], last.masks[lanes, sides]
        wire = np.full((n_games, 2), -1, dtype=np.int64)
        if both:
            with torch.inference_mode():
                lp, v = learner(torch.as_tensor(obs, device=device), torch.as_tensor(mask, device=device))
                chosen = torch.multinomial(lp.exp(), 1)
                acts = chosen.flatten().cpu().numpy()
                ologs = lp.gather(1, chosen).flatten().cpu().numpy()
                ovals = v.cpu().numpy()
            wire[lanes, sides] = acts
            for i, (lane, side) in enumerate(zip(lanes, sides, strict=True)):
                streams[lane][side].append((obs[i], mask[i], acts[i], ologs[i], ovals[i]))
        else:
            is_l = (sides == learner_sides[lanes])
            scripted = np.zeros_like(is_l)
            if env.specialists:
                scripted = ~is_l & np.isin(lanes, list(env.specialists))
            for flag, mdl, selected in ((True, learner, is_l), (False, opp, ~is_l & ~scripted),
                                        (False, specialist_anchor, scripted)):
                sel = np.flatnonzero(selected)
                if len(sel) == 0:
                    continue
                if selected is scripted:
                    for idx in sel:
                        lane = int(lanes[idx])
                        side, tactic = env.specialists[lane]
                        require(side == sides[idx], 'Specialist assigned to learner')
                        mask[idx] = specialist_mask(env.env.view(lane, side), env.histories[lane].public,
                                                    side, tactic, mask[idx], env.table)
                with torch.inference_mode():
                    lp, v = mdl(torch.as_tensor(obs[sel], device=device), torch.as_tensor(mask[sel], device=device))
                    chosen = torch.multinomial(lp.exp(), 1)
                    acts = chosen.flatten().cpu().numpy()
                    if flag:
                        ologs = lp.gather(1, chosen).flatten().cpu().numpy()
                        ovals = v.cpu().numpy()
                wire[lanes[sel], sides[sel]] = acts
                if flag:
                    for k, idx in enumerate(sel):
                        streams[lanes[idx]][sides[idx]].append((obs[idx], mask[idx], acts[k], ologs[k], ovals[k]))
        last = env.step(wire)
        require(not last.truncated[active].any() and not env.take_errors(), 'Native game truncated or failed')
        ended = np.flatnonzero(active & last.terminated)
        if len(ended):
            rewards[ended] = last.reward[ended]
            active[ended] = False
        steps += 1
    flat_s, flat_r = [], []
    for g in range(n_games):
        for s in ((0, 1) if both else (int(learner_sides[g]),)):
            if streams[g][s]:
                flat_s.append(streams[g][s])
                flat_r.append(int(rewards[g, s]))
    return flat_s, flat_r


def _build_batch(streams, rewards, cfg):
    advs, tgts = [], []
    for game, outcome in zip(streams, rewards, strict=True):
        n = len(game)
        a, t = gae([0] * (n - 1) + [outcome], [float(st[4]) for st in game],
                   [False] * (n - 1) + [True], cfg['gamma'], cfg['gae_lambda'])
        advs.extend(a)
        tgts.extend(t)
    obs, mask, actions, logs, values = zip(*(st for game in streams for st in game), strict=True)
    adv = np.asarray(advs, dtype=np.float32)
    adv = (adv - adv.mean()) / max(float(adv.std()), 1e-8)
    return {
        'obs': np.stack(obs), 'mask': np.stack(mask), 'actions': np.asarray(actions, dtype=np.int64),
        'logs': np.asarray(logs, dtype=np.float32), 'values': np.asarray(values, dtype=np.float32),
        'targets': np.asarray(tgts, dtype=np.float32), 'advantages': adv,
    }


def _ppo_update(model, optimizer, batch, cfg, device: str, ent_coef: float, *, critic_only: bool = False):
    data = {k: torch.as_tensor(v, device=device) for k, v in batch.items()}
    n = len(data['actions'])
    mb = cfg['ppo_minibatch']
    epochs = 2 if critic_only else cfg['ppo_epochs']
    kls, vlosses, ents = [], [], []
    steps = 0
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        ekls = []
        for ids in perm.split(mb):
            if len(ids) < 32:
                continue
            mask = data['mask'][ids]
            lp, v = model(data['obs'][ids], mask)
            vloss = (v - data['targets'][ids]).square().mean()
            if critic_only:
                loss, kl_val, ent_val = vloss, 0.0, 0.0
            else:
                lg = lp.gather(1, data['actions'][ids, None]).flatten()
                ratio = (lg - data['logs'][ids]).exp()
                adv = data['advantages'][ids]
                clip = cfg['clip_ratio']
                ploss = -torch.minimum(ratio * adv, ratio.clamp(1.0 - clip, 1.0 + clip) * adv).mean()
                ent = -(lp.exp() * lp.masked_fill(~mask, 0)).sum(dim=1).mean()
                loss = ploss + cfg['value_coef'] * vloss - ent_coef * ent
                with torch.no_grad():
                    delta = lg - data['logs'][ids]
                    kl_val = float((delta.exp() - 1.0 - delta).mean())
                ent_val = float(ent.detach())
            require(bool(torch.isfinite(loss)), 'Nonfinite PPO loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['max_grad_norm'], error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            ekls.append(kl_val)
            vlosses.append(float(vloss.detach()))
            ents.append(ent_val)
        mkl = float(np.mean(ekls)) if ekls else 0.0
        kls.append(mkl)
        if not critic_only and mkl > cfg['target_kl']:
            break
    model.eval()
    return {
        'steps': steps, 'samples': n, 'kl': float(np.mean(kls)) if kls else 0.0,
        'vloss': float(np.mean(vlosses)) if vlosses else 0.0,
        'entropy': float(np.mean(ents)) if ents else 0.0,
    }


def _atomic_save_checkpoint(out: Path, round_idx: int, model, optimizer, scheduler,
                            snapshots, np_rng: np.random.Generator, cursor: dict,
                            cfg: dict, round_log: list, *, pinned_count: int = 1) -> Path:
    latest_dir = out / 'latest'
    latest_dir.mkdir(parents=True, exist_ok=True)
    state_tmp = latest_dir / 'state.pt.tmp'
    state_final = latest_dir / 'state.pt'
    state_prev = latest_dir / 'state.prev.pt'
    payload = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'torch_rng': rng_state(),
        'np_rng_state': np_rng.bit_generator.state,
        'snapshots': [s.state_dict() for s in snapshots],
        'pinned_count': int(pinned_count),
        'cursor': cursor,
        'config': cfg,
    }
    torch.save(payload, state_tmp)
    if state_final.exists():
        os.replace(state_final, state_prev)
    os.replace(state_tmp, state_final)

    resume_meta = {
        'schema': 'slot-v2-resume-v2',
        'round': round_idx,
        'state_relpath': 'state.pt',
        'state_path': str(state_final.resolve()),
        'state_sha256': file_hash(state_final),
        'model_sha256': parameter_hash(model),
        'cursor': cursor,
        'config_sha256': digest(cfg),
        'recent_rounds': round_log[-16:],
    }
    latest_tmp = latest_dir / 'resume.json.tmp'
    resume_final = latest_dir / 'resume.json'
    write_json(latest_tmp, resume_meta)
    os.replace(latest_tmp, resume_final)
    return resume_final


def _save_eval_weights(out: Path, round_idx: int, model, cursor: dict, cfg: dict) -> Path:
    ckpts_dir = out / 'checkpoints'
    ckpts_dir.mkdir(parents=True, exist_ok=True)
    tmp = ckpts_dir / f'round-{round_idx:06d}.pt.tmp'
    dst = ckpts_dir / f'round-{round_idx:06d}.pt'
    torch.save({'model': model.state_dict(), 'cursor': cursor, 'config': cfg}, tmp)
    os.replace(tmp, dst)
    return dst


def _resolve_path(raw: str, base_dir: Path) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    for root in (base_dir, ROOT, Path.cwd()):
        cand = (root / p).resolve()
        if cand.exists():
            return cand
    return (base_dir / p).resolve()


def train(out: Path, cfg: dict, *, base_dir: Path = ROOT, pause_after_rounds: int | None = None,
          resume_from: Path | None = None, transfer_from: Path | None = None,
          reuse_parent_optimizer: bool = False) -> Path:
    started = time.perf_counter()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    require(not (resume_from is not None and transfer_from is not None),
            'Pass either --resume-from (exact same-run restart) or --transfer-from (cross-regulation fork), not both')
    pk = load_pikapro()
    from pikapro.rl import VecEnv, action_table

    if resume_from is not None:
        meta = json.loads(resume_from.read_text(encoding='utf-8'))
        rel = meta.get('state_relpath')
        cand = (resume_from.resolve().parent / rel) if rel else None
        state_path = cand if (cand is not None and cand.exists()) else Path(meta['state_path'])
        require(file_hash(state_path) == meta['state_sha256'], 'Resume checkpoint hash mismatch')
        saved = torch.load(state_path, weights_only=False, map_location='cpu')
        cfg = saved['config']
    else:
        saved = None

    roster_path = _resolve_path(cfg['roster_path'], base_dir)
    roster_raw = json.loads(roster_path.read_text(encoding='utf-8'))
    packed_teams = roster_raw['packed_teams'] if isinstance(roster_raw, dict) else roster_raw
    roster = [t.split(']') for t in packed_teams]
    require(len(roster) >= 4 and all(len(r) == 6 for r in roster), 'Invalid packed 6-mon training roster')
    md_indices = (
        np.asarray(roster_raw['md_indices'], dtype=np.int64)
        if isinstance(roster_raw, dict) and roster_raw.get('md_indices')
        else None
    )
    carryover_indices = (
        np.asarray(roster_raw['carryover_indices'], dtype=np.int64)
        if isinstance(roster_raw, dict) and roster_raw.get('carryover_indices')
        else None
    )
    md_published_indices = (
        np.asarray(roster_raw['md_published_indices'], dtype=np.int64)
        if isinstance(roster_raw, dict) and roster_raw.get('md_published_indices')
        else None
    )
    md_inferred_indices = (
        np.asarray(roster_raw['md_inferred_indices'], dtype=np.int64)
        if isinstance(roster_raw, dict) and roster_raw.get('md_inferred_indices')
        else None
    )
    md_exact_set = (
        set(int(x) for x in roster_raw['md_exact_indices'])
        if isinstance(roster_raw, dict) and roster_raw.get('md_exact_indices')
        else set()
    )
    md_prob = float(cfg.get('md_team_sample_prob', 0.0) or 0.0)
    md_published_prob = float(cfg.get('md_published_sample_prob', 0.0) or 0.0)
    md_exact_boost = float(cfg.get('md_exact_boost', 1.0) or 1.0)
    md_published_weights = None
    if md_published_indices is not None and len(md_published_indices) > 0 and md_exact_boost > 1.0 and md_exact_set:
        w = np.asarray(
            [md_exact_boost if int(idx) in md_exact_set else 1.0 for idx in md_published_indices],
            dtype=np.float64,
        )
        md_published_weights = w / w.sum()

    options = {'threads': cfg['threads'], 'masks': 'joint', 'opponent': 'external',
               'reward': 'terminal', 'hp': 'percent', 'max_turns': 200, 'spin_us': 0}
    probe = VecEnv(FORMAT, n=1, teams=((']'.join(roster[0]), ']'.join(roster[1])),), **options)
    layout = SlotObservation.from_columns(probe.observation['columns']).configured(cfg)
    fraction = float(cfg.get('specialist_fraction', 0))
    require(0 <= fraction <= 0.5, 'Specialists occupy at most the league half of games')
    curriculum = None
    if cfg.get("encore_curriculum"):
        require(fraction > 0, "Encore curriculum needs specialist games")
        curriculum = EncoreCurriculum(roster, roster_raw["team_metadata"])
        pools = None
    else:
        pools = specialist_pool([roster[i] for i in md_indices] if md_indices is not None else roster) if fraction else None
    options['record'] = bool(layout.status_version or fraction)
    slot_size = pk.ActionSpace(FORMAT).slot_size
    del probe

    device = cfg['device']
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'
    seed_runtime(cfg['seed'])
    model = NativeSlotPolicyV2(layout, action_table(FORMAT), slot_size,
                               width=cfg['width'], cond_dim=cfg['cond_dim']).to(device).eval()
    ppo_opt = torch.optim.AdamW(model.parameters(), lr=cfg['ppo_lr'])
    ppo_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        ppo_opt, T_max=cfg['ppo_rounds'], eta_min=cfg['ppo_lr_min']
    )
    np_rng = np.random.default_rng(cfg['seed'] + 1)

    out.mkdir(parents=True, exist_ok=True)
    round_log = []

    if saved is not None:
        model.load_state_dict(saved['model'], strict=True)
        ppo_opt.load_state_dict(saved['optimizer'])
        ppo_sched.load_state_dict(saved['scheduler'])
        # Build snapshot models BEFORE restoring RNG state so NativeSlotPolicyV2.__init__
        # does not advance the restored CPU torch generator on CPU resumes.
        snapshots = []
        for sd in saved['snapshots']:
            snapshots.append(_frozen_policy(layout, slot_size, sd, device))
        pinned_count = int(saved.get('pinned_count', 1))
        t_rng = dict(saved['torch_rng'])
        if torch.cuda.is_available() and t_rng.get('cuda'):
            if len(t_rng['cuda']) != torch.cuda.device_count():
                torch.cuda.set_rng_state(t_rng['cuda'][0])
                t_rng['cuda'] = []
        restore_rng(t_rng)
        np_rng.bit_generator.state = saved['np_rng_state']
        cursor = dict(saved['cursor'])
        start_round = cursor['rounds']
        print(f'Resumed at round {start_round}/{cfg["ppo_rounds"]} (model_sha256={parameter_hash(model)[:12]})', flush=True)
    else:
        inherited_games = 0
        if transfer_from is not None:
            tp = _resolve_path(str(transfer_from), base_dir)
            if tp.suffix == '.json':
                tmeta = json.loads(tp.read_text(encoding='utf-8'))
                rel = tmeta.get('state_relpath')
                cand = (tp.resolve().parent / rel) if rel else None
                parent_pt = cand if (cand is not None and cand.exists()) else Path(tmeta['state_path'])
                require(file_hash(parent_pt) == tmeta['state_sha256'], 'Transfer parent state SHA-256 mismatch')
                parent_payload = torch.load(parent_pt, weights_only=False, map_location='cpu')
            else:
                parent_pt = tp
                parent_payload = torch.load(parent_pt, weights_only=True, map_location='cpu')
            parent_sd = parent_payload['model'] if isinstance(parent_payload, dict) and 'model' in parent_payload else parent_payload
            require(not reuse_parent_optimizer or set(parent_sd) == set(model.state_dict()),
                    'Reset optimizer when adding status inputs')
            model.initialize_from(parent_sd)
            parent_cursor = parent_payload.get('cursor', {}) if isinstance(parent_payload, dict) else {}
            parent_cfg = parent_payload.get('config', {}) if isinstance(parent_payload, dict) else {}
            inherited_games = int(parent_cursor.get('games', 0)) + int(parent_cursor.get('inherited_games', 0))
            opt_reused = False
            if reuse_parent_optimizer and isinstance(parent_payload, dict) and 'optimizer' in parent_payload:
                ppo_opt.load_state_dict(parent_payload['optimizer'])
                for pg in ppo_opt.param_groups:
                    pg['lr'] = cfg['ppo_lr']
                opt_reused = True
            cfg = dict(cfg)
            cfg['transfer_parent'] = {
                'checkpoint_path': str(parent_pt.resolve()),
                'checkpoint_sha256': file_hash(parent_pt),
                'parent_model_sha256': parameter_hash_from_state(parent_sd),
                'inherited_games': inherited_games,
                'inherited_rounds': int(parent_cursor.get('rounds', 0)),
                'parent_regulation': parent_cfg.get('regulation', 'MC'),
                'target_regulation': cfg.get('regulation', REGULATION.code),
                'optimizer_reused': opt_reused,
                'snapshots_reused': 1,
                'simulator_version': getattr(pk, '__version__', 'unknown'),
            }
            print(f'Transfer fork from {parent_pt.name} (parent_sha={cfg["transfer_parent"]["parent_model_sha256"][:12]}, '
                  f'inherited_games={inherited_games:,}, opt_reused={opt_reused})', flush=True)
        elif cfg.get('imitation_checkpoint'):
            ip = _resolve_path(cfg['imitation_checkpoint'], base_dir)
            loaded_init = torch.load(ip, weights_only=True, map_location='cpu')
            sd = loaded_init['model'] if isinstance(loaded_init, dict) and 'model' in loaded_init else loaded_init
            model.initialize_from(sd)
        snapshots = [copy.deepcopy(model).eval()]
        for p in snapshots[0].parameters():
            p.requires_grad_(False)
        anchor_paths = list(cfg.get('pinned_anchor_checkpoints') or [])
        anchor_records = []
        for raw_anchor in anchor_paths:
            ap_path = _resolve_path(str(raw_anchor), base_dir)
            require(ap_path.is_file(), f'Pinned anchor checkpoint not found: {raw_anchor} -> {ap_path}')
            a_payload = torch.load(ap_path, weights_only=True, map_location='cpu')
            a_sd = a_payload['model'] if isinstance(a_payload, dict) and 'model' in a_payload else a_payload
            a_mdl = _frozen_policy(layout, slot_size, a_sd, device)
            snapshots.append(a_mdl)
            anchor_records.append({
                'path': str(raw_anchor),
                'sha256': file_hash(ap_path),
                'model_sha256': parameter_hash(a_mdl),
            })
        pinned_count = len(snapshots)
        if anchor_records:
            cfg = dict(cfg)
            cfg['pinned_anchors_resolved'] = anchor_records
            print(f'Pinned {pinned_count} immutable league anchors (parent + {len(anchor_records)} historical)', flush=True)
        require(cfg['max_snapshots'] > pinned_count,
                f'max_snapshots ({cfg["max_snapshots"]}) must exceed pinned_count ({pinned_count})')

        # Critic warmup (skipped on transfer unless explicitly requested with critic_warmup_rounds > 0).
        if cfg['critic_warmup_rounds'] > 0:
            copt = torch.optim.AdamW(model.value.parameters(), lr=1e-3)
            for wr in range(cfg['critic_warmup_rounds']):
                groups = _sample_matchups(
                    np_rng, roster, cfg['games_per_round'],
                    md_indices=md_indices, carryover_indices=carryover_indices, md_prob=md_prob,
                    md_published_indices=md_published_indices, md_published_weights=md_published_weights,
                    md_inferred_indices=md_inferred_indices, md_published_prob=md_published_prob,
                )
                streams, rewards = [], []
                for j, (mode, pairs) in enumerate(groups):
                    env = _SlotVector(VecEnv(FORMAT, n=len(pairs), teams=pairs, ots=(mode == 'ots'), **options), layout)
                    s, rw = _gather(env, model, None, len(pairs), None, cfg['seed'] + 100 + 2 * wr + j, device)
                    streams.extend(s)
                    rewards.extend(rw)
                    del env
                batch = _build_batch(streams, rewards, cfg)
                _ppo_update(model, copt, batch, cfg, device, 0.0, critic_only=True)
        cursor = {'rounds': 0, 'games': 0, 'samples': 0, 'steps': 0, 'inherited_games': inherited_games}
        start_round = 0

    n_rounds = cfg['ppo_rounds']
    deadline = started + cfg['max_wall_seconds'] - cfg['wall_safety_margin_seconds']
    ppo_t0 = time.perf_counter()
    rounds_this_session = 0
    paused = False
    wall_stopped = False
    signal_stopped = False

    def _on_term(_signum, _frame):
        nonlocal signal_stopped
        signal_stopped = True

    prev_sigterm = None
    if hasattr(signal, 'SIGTERM'):
        prev_sigterm = signal.signal(signal.SIGTERM, _on_term)

    try:
        for r in range(start_round, n_rounds):
            if pause_after_rounds is not None and rounds_this_session >= pause_after_rounds:
                paused = True
                break
            if signal_stopped:
                break
            if time.perf_counter() >= deadline:
                wall_stopped = True
                break
            t0 = time.perf_counter()
            frac = r / max(n_rounds - 1, 1)
            ent_coef = cfg['entropy_coef_start'] + frac * (cfg['entropy_coef_end'] - cfg['entropy_coef_start'])
            use_league = (r % 2 == 1)
            opp_model = snapshots[int(np_rng.integers(len(snapshots)))] if use_league else None
            groups = _sample_matchups(
                np_rng, roster, cfg['games_per_round'],
                md_indices=md_indices, carryover_indices=carryover_indices, md_prob=md_prob,
                md_published_indices=md_published_indices, md_published_weights=md_published_weights,
                md_inferred_indices=md_inferred_indices, md_published_prob=md_published_prob,
            )
            streams, rewards = [], []
            exposures = Counter()
            for j, (mode, pairs) in enumerate(groups):
                sides = np_rng.integers(0, 2, size=len(pairs)) if use_league else None
                specialists = {}
                if use_league and curriculum:
                    specialists = curriculum.assign(pairs, sides, fraction, cfg['seed'] + 20000 + 2*r + j)
                elif use_league and pools:
                    specialists = assign_specialists(pairs, sides, pools, fraction, cfg['seed'] + 20000 + 2*r + j)
                env = _SlotVector(VecEnv(FORMAT, n=len(pairs), teams=pairs, ots=(mode == 'ots'), **options),
                                  layout, specialists)
                s, rw = _gather(env, model, opp_model, len(pairs), sides, cfg['seed'] + 10000 + 2 * r + j,
                                device, specialist_anchor=snapshots[0])
                for lane, (side, move) in specialists.items():
                    exposures[move + '_games'] += 1
                    effect = 'perish3' if move == 'perishsong' else move
                    hits = env.histories[lane].exposure[(f'p{2-side}', effect)]
                    exposures[move + '_games_with_effect'] += int(hits > 0)
                    if curriculum:
                        lead = pairs[lane][side].split("|", 2)
                        species = (lead[1] or lead[0]).lower()
                        kind = species if species in ("sableye", "whimsicott") else "other"
                        exposures[f"{mode}_{kind}_games"] += 1
                        first = env.histories[lane].first_encore.get(f"p{2-side}")
                        if first:
                            turn, locked = first
                            exposures[f"{mode}_{kind}_locks"] += 1
                            if turn == 2 and locked in ("protect", "fakeout"):
                                exposures[f"{mode}_{kind}_turn2_{locked}"] += 1
                streams.extend(s)
                rewards.extend(rw)
                del env
            batch = _build_batch(streams, rewards, cfg)
            info = _ppo_update(model, ppo_opt, batch, cfg, device, ent_coef, critic_only=False)
            ppo_sched.step()

            cursor['rounds'] = r + 1
            cursor['games'] += cfg['games_per_round']
            cursor['samples'] += info['samples']
            cursor['steps'] += info['steps']
            rounds_this_session += 1
            rec = {
                'round': r + 1, 'league': use_league, 'samples': info['samples'], 'steps': info['steps'],
                'kl': info['kl'], 'vloss': info['vloss'], 'entropy': info['entropy'],
                'winrate': float((np.asarray(rewards) + 1).mean() / 2), 'seconds': time.perf_counter() - t0,
            }
            if pools or curriculum:
                rec['specialists'] = dict(exposures)
            round_log.append(rec)
            with (out / 'metrics.jsonl').open('a', encoding='utf-8') as mf:
                mf.write(json.dumps(rec, separators=(',', ':')) + '\n')
            if (r + 1) % cfg['snapshot_every'] == 0:
                snap = copy.deepcopy(model).eval()
                for p in snap.parameters():
                    p.requires_grad_(False)
                if len(snapshots) < cfg['max_snapshots']:
                    snapshots.append(snap)
                else:
                    rolling_cap = max(cfg['max_snapshots'] - pinned_count, 1)
                    idx = pinned_count + (((r + 1) // cfg['snapshot_every'] - 1) % rolling_cap)
                    snapshots[idx] = snap
            if (r + 1) % cfg['checkpoint_every'] == 0:
                _atomic_save_checkpoint(
                    out, r + 1, model, ppo_opt, ppo_sched, snapshots, np_rng, cursor, cfg, round_log,
                    pinned_count=pinned_count,
                )
            eval_every = int(cfg.get('eval_checkpoint_every', 1024))
            if eval_every > 0 and (r + 1) % eval_every == 0:
                _save_eval_weights(out, r + 1, model, cursor, cfg)
            if (r + 1) % 32 == 0 or (r + 1) == n_rounds:
                elapsed = time.perf_counter() - ppo_t0
                gph = 3600.0 * rounds_this_session * cfg['games_per_round'] / max(elapsed, 1e-6)
                print(f'round {r+1:5d}/{n_rounds}: kl={info["kl"]:.4f} vloss={info["vloss"]:.4f} '
                      f'ent={info["entropy"]:.3f} gph={gph:,.0f} ({elapsed:.1f}s)', flush=True)
    finally:
        if prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)

    resume_path = _atomic_save_checkpoint(
        out, cursor['rounds'], model, ppo_opt, ppo_sched, snapshots, np_rng, cursor, cfg, round_log,
        pinned_count=pinned_count,
    )
    # Also write final.pt when completed.
    if cursor['rounds'] == n_rounds:
        final_pt = out / 'final.pt'
        torch.save({'model': model.state_dict(), 'cursor': cursor, 'config': cfg}, final_pt)
    session_seconds = time.perf_counter() - ppo_t0
    peak_gpu_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if device == 'cuda' else 0.0
    status = ('complete' if cursor['rounds'] == n_rounds else
              ('paused' if paused else ('signal_stopped' if signal_stopped else 'wall_stopped')))
    summary = {
        'status': status,
        'cursor': cursor,
        'model_sha256': parameter_hash(model),
        'parameters': sum(p.numel() for p in model.parameters()),
        'resume': str(resume_path),
        'games_per_hour': 3600.0 * rounds_this_session * cfg['games_per_round'] / max(session_seconds, 1e-6),
        'peak_gpu_mb': peak_gpu_mb,
        'session_seconds': session_seconds,
        'wall_seconds': time.perf_counter() - started,
        'config': cfg,
    }
    write_json(out / 'summary.json', summary)
    return out / 'summary.json'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--pause-after-rounds', type=int, default=None)
    p.add_argument('--resume-from', type=Path, default=None)
    p.add_argument('--transfer-from', type=Path, default=None,
                   help='Cross-regulation continuation fork from immutable parent final.pt or resume.json')
    p.add_argument('--reuse-parent-optimizer', action='store_true',
                   help='With --transfer-from resume.json, also import AdamW moments while resetting LR schedule')
    p.add_argument('--seed-offset', type=int, default=0, help='Added to config seed on fresh runs (for Slurm arrays)')
    p.add_argument('--threads', type=int, default=None, help='Override Pikapro simulation worker threads on fresh runs')
    args = p.parse_args()

    cfg = dict(DEFAULT_CONFIG)
    base_dir = ROOT
    if args.config is not None:
        cfg.update(json.loads(args.config.read_text(encoding='utf-8')))
        base_dir = args.config.resolve().parent
    if args.resume_from is None:
        if args.seed_offset:
            cfg['seed'] = int(cfg['seed']) + int(args.seed_offset)
        if args.threads is not None:
            cfg['threads'] = int(args.threads)
    print(train(args.out, cfg, base_dir=base_dir, pause_after_rounds=args.pause_after_rounds,
                resume_from=args.resume_from, transfer_from=args.transfer_from,
                reuse_parent_optimizer=args.reuse_parent_optimizer), flush=True)


if __name__ == '__main__':
    main()
