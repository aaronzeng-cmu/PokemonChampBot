"""Train NativeSlotPolicyV2 on the broad (~680-family) non-reserved training pool with entropy-annealed league PPO.

Strictly excludes m4_development_panel_01, m4_development_panel_02, m4_development_panel_03,
the spent evaluation families, and all 55 sealed final families.
Evaluates on the exact 384 side-swapped spent rows of tmp/m4-goal-occupied-mirrored-01/plan.json.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import selfplay_m3_pools as pools  # noqa: E402
from scripts import selfplay_native_evaluate as evaluate, selfplay_native_profile as native  # noqa: E402
from scripts.selfplay_m4_long_ppo import reserved as reserved_p1  # noqa: E402
from scripts.selfplay_native_slot_ppo import SlotVector  # noqa: E402
from scripts.selfplay_native_slot_v2 import (  # noqa: E402
    _build_batch,
    _eval_imitation,
    _gather_dual,
    _load_imitation_split,
    _sample_round_matchups,
)
from scripts.selfplay_native_study import _interval  # noqa: E402
from scripts.selfplay_native_teacher import settings  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, fast_path  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.native_slot_policy import SlotObservation  # noqa: E402
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash, seed_runtime  # noqa: E402
from src.doubles.selfplay.smoke_ppo import rng_state, state_hash  # noqa: E402


EXTRA_PANELS = (
    ROOT / 'config/selfplay/m4_development_panel_02.json',
    ROOT / 'config/selfplay/m4_development_panel_03.json',
)

DESIGN = {
    'schema': 'm4-native-slot-v2-broad-league-ppo-v1',
    'seed': 2026112903,
    'width': 128,
    'cond_dim': 32,
    'imitation_steps': 1200,
    'imitation_eval_every': 200,
    'imitation_batch': 256,
    'imitation_lr': 1e-3,
    'imitation_weight_decay': 1e-4,
    'imitation_label_smoothing': 0.05,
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
    'selfplay_fraction': 0.5,
    'snapshot_every': 32,
    'max_snapshots': 24,
    'max_wall_seconds': 6600,
}


def _reserved_all() -> tuple[set[str], set[str]]:
    aliases, teams = reserved_p1()
    for p in EXTRA_PANELS:
        require(p.exists(), f'Expected reservation {p} to exist before broad training')
        d = json.loads(p.read_text(encoding='utf-8'))
        aliases |= {a for r in d['panel'] for a in r['family_aliases']}
        teams |= {t for r in d['panel'] for t in r['all_team_ids']}
    return aliases, teams


def _fit_imitation_smooth(out: Path, model: NativeSlotPolicyV2, train: dict, val: dict, device: str, deadline: float):
    optimizer = torch.optim.AdamW(model.parameters(), lr=DESIGN['imitation_lr'],
                                  weight_decay=DESIGN['imitation_weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=DESIGN['imitation_steps'], eta_min=1e-4)
    rng = np.random.default_rng(DESIGN['seed'])
    eps = DESIGN['imitation_label_smoothing']
    best_ce = float('inf')
    best_step = 0
    best_state = None
    history = {}
    n = len(train['label'])
    for step in range(DESIGN['imitation_steps'] + 1):
        if step % DESIGN['imitation_eval_every'] == 0:
            v = _eval_imitation(model, val, device)
            history[str(step)] = v
            print(f'imitation step {step:4d}: val_acc={v["all"]["agreement"]:.4f} '
                  f'val_ce={v["all"]["cross_entropy"]:.4f} move_acc={v["move"]["agreement"]:.4f} '
                  f'preview_acc={v["preview"]["agreement"]:.4f}', flush=True)
            if v['all']['cross_entropy'] < best_ce:
                best_ce = v['all']['cross_entropy']
                best_step = step
                best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        if step == DESIGN['imitation_steps']:
            break
        require(time.perf_counter() < deadline, 'Imitation budget exhausted')
        model.train()
        idx = rng.choice(n, size=DESIGN['imitation_batch'], replace=False)
        obs = torch.as_tensor(train['obs'][idx], device=device)
        mask = torch.as_tensor(train['mask'][idx], device=device)
        labels = torch.as_tensor(train['label'][idx], device=device)
        optimizer.zero_grad(set_to_none=True)
        logp, _ = model(obs, mask)
        nll = -logp.gather(1, labels[:, None]).flatten()
        # Masked uniform label smoothing over legal actions prevents preview logit blow-up.
        legal_count = mask.sum(dim=1).clamp(min=1).to(logp.dtype)
        smooth_nll = -(logp.masked_fill(~mask, 0.0).sum(dim=1) / legal_count)
        loss = ((1.0 - eps) * nll + eps * smooth_nll).mean()
        require(bool(torch.isfinite(loss)), 'Nonfinite imitation loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), DESIGN['max_grad_norm'], error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()

    model.load_state_dict(best_state)
    model.eval()
    ckpt = out / 'imitation-best.pt'
    torch.save(model.state_dict(), ckpt)
    return {
        'best_step': best_step,
        'best_val_ce': best_ce,
        'best_metrics': history[str(best_step)],
        'history': history,
        'checkpoint': binding(ckpt),
        'model_sha256': parameter_hash(model),
        'parameters': sum(p.numel() for p in model.parameters()),
    }


def _ppo_update(model, optimizer, batch: dict[str, np.ndarray], device: str, entropy_coef: float,
                *, critic_only: bool = False):
    data = {k: torch.as_tensor(v, device=device) for k, v in batch.items()}
    n = len(data['actions'])
    mb = DESIGN['ppo_minibatch']
    epochs = 2 if critic_only else DESIGN['ppo_epochs']
    kls, vlosses, entropies = [], [], []
    steps_taken = 0
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        epoch_kls = []
        for ids in perm.split(mb):
            if len(ids) < 32:
                continue
            mask = data['mask'][ids]
            lp, v = model(data['obs'][ids], mask)
            vloss = (v - data['targets'][ids]).square().mean()
            if critic_only:
                loss = vloss
                kl_val = 0.0
                ent_val = 0.0
            else:
                lg = lp.gather(1, data['actions'][ids, None]).flatten()
                ratio = (lg - data['logs'][ids]).exp()
                adv = data['advantages'][ids]
                clip = DESIGN['clip_ratio']
                ploss = -torch.minimum(ratio * adv, ratio.clamp(1.0 - clip, 1.0 + clip) * adv).mean()
                ent = -(lp.exp() * lp.masked_fill(~mask, 0)).sum(dim=1).mean()
                loss = ploss + DESIGN['value_coef'] * vloss - entropy_coef * ent
                with torch.no_grad():
                    delta = lg - data['logs'][ids]
                    kl_val = float((delta.exp() - 1.0 - delta).mean())
                ent_val = float(ent.detach())
            require(bool(torch.isfinite(loss)), 'Nonfinite PPO loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), DESIGN['max_grad_norm'], error_if_nonfinite=True)
            optimizer.step()
            steps_taken += 1
            epoch_kls.append(kl_val)
            vlosses.append(float(vloss.detach()))
            entropies.append(ent_val)
        mean_kl = float(np.mean(epoch_kls)) if epoch_kls else 0.0
        kls.append(mean_kl)
        if not critic_only and mean_kl > DESIGN['target_kl']:
            break
    model.eval()
    return {
        'steps': steps_taken,
        'samples': n,
        'mean_kl': float(np.mean(kls)) if kls else 0.0,
        'value_loss': float(np.mean(vlosses)) if vlosses else 0.0,
        'entropy': float(np.mean(entropies)) if entropies else 0.0,
    }


def run(out: Path, imitation_report_path: Path, v1_report_path: Path, v2_report_path: Path, evaluation_plan_path: Path):
    started = time.perf_counter()
    deadline = started + DESIGN['max_wall_seconds']
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    pk = native.load_pikapro()
    from pikapro.rl import VecEnv, action_table

    fast_path.enable()
    seed_runtime(DESIGN['seed'])

    imitation_report = archive.strict_json(imitation_report_path)
    v1_ppo_report = archive.strict_json(v1_report_path)
    v2_ppo_report = archive.strict_json(v2_report_path)

    ev = archive.strict_json(evaluation_plan_path)
    eval_rows = ev['rows']
    eval_teams = archive.strict_json(archive.checked(ev['teams']))['teams']
    require(len(eval_rows) == 384 and all('mirror_id' in r for r in eval_rows),
            'Expected 384 side-swapped spent evaluation rows')

    aliases, forbidden = _reserved_all()
    parent, dex, corpora, work, pin = settings()
    corpus = corpora['train']
    eval_fams = set(eval_teams['families'].values())
    eval_ids = set(eval_teams['ids'])

    # Build the broad non-reserved training pool from corpus['train'] (strictly excluding panels 01/02/03 & eval).
    training_ids = []
    training_fams = set()
    for tid in corpus.team_ids:
        row = corpus.team(tid)
        fid = row['family_id']
        row_aliases = set(row.get('family_aliases', [])) | {fid}
        if tid in forbidden or tid in eval_ids or fid in eval_fams or (row_aliases & aliases):
            continue
        training_ids.append(tid)
        training_fams.add(fid)
    require(len(training_ids) >= 500 and len(training_fams) >= 400,
            f'Unexpectedly small broad training pool: {len(training_ids)} teams / {len(training_fams)} families')
    print(f'Broad training pool: {len(training_ids)} teams across {len(training_fams)} distinct families '
          f'(0 overlap with panels 01/02/03, eval, or sealed final)', flush=True)

    roster = [corpus.team(t)['packed_team'].split(']') for t in training_ids]
    options = {'threads': 8, 'masks': 'joint', 'opponent': 'external',
               'reward': 'terminal', 'hp': 'percent', 'max_turns': 200, 'spin_us': 0}
    schema = VecEnv(native.FORMAT, n=1, teams=((']'.join(roster[0]), ']'.join(roster[1])),), **options)
    layout = SlotObservation.from_columns(schema.observation['columns'])
    slot_size = pk.ActionSpace(native.FORMAT).slot_size
    del schema

    out = fresh_output(out)
    out.mkdir(parents=True)
    device = parent['design']['device']
    model = NativeSlotPolicyV2(layout, action_table(native.FORMAT), slot_size,
                               width=DESIGN['width'], cond_dim=DESIGN['cond_dim']).to(device)

    # Stage 1: Label-smoothed imitation warm-start.
    train_data = _load_imitation_split(imitation_report, 'train')
    val_data = _load_imitation_split(imitation_report, 'validation')
    imit = _fit_imitation_smooth(out, model, train_data, val_data, device, deadline)
    del train_data, val_data

    family_index = {f: i for i, f in enumerate(sorted(eval_fams))}
    ownership = np.array([[family_index[eval_teams['families'][eval_teams['ids'][i]]] for i in r['teams']]
                          for r in eval_rows])
    eval_work = pools.pool_with(work, 'train', eval_teams['ids'], eval_teams['families'])

    before_heuristic = evaluate.play(out / 'before-heuristic', model, eval_rows, eval_work, pin, corpora, dex,
                                     'heuristic', deadline=deadline, encode=layout.encode)
    before_stats = before_heuristic | {'interval': _interval((np.asarray(before_heuristic['outcomes']) + 1) / 2, ownership)}
    print(f'imitation-best vs heuristic: {100*before_heuristic["score"]:.1f}% '
          f'(95% {100*before_stats["interval"]["lower95"]:.1f}-{100*before_stats["interval"]["upper95"]:.1f}%)', flush=True)

    snapshots = [copy.deepcopy(model).eval()]
    for p in snapshots[0].parameters():
        p.requires_grad_(False)

    # Stage 2: Critic-only warmup.
    critic_opt = torch.optim.AdamW(model.value.parameters(), lr=1e-3)
    rng = np.random.default_rng(DESIGN['seed'] + 1)
    for r in range(DESIGN['critic_warmup_rounds']):
        groups = _sample_round_matchups(rng, roster, DESIGN['games_per_round'])
        streams, rewards = [], []
        for j, (mode, pairs) in enumerate(groups):
            env = SlotVector(VecEnv(native.FORMAT, n=len(pairs), teams=pairs, ots=(mode == 'ots'), **options), layout)
            s, rw = _gather_dual(env, model, None, len(pairs), None, DESIGN['seed'] + 100 + 2 * r + j, device)
            streams.extend(s)
            rewards.extend(rw)
            del env
        batch = _build_batch(streams, rewards)
        cinfo = _ppo_update(model, critic_opt, batch, device, 0.0, critic_only=True)
        if (r + 1) in (1, 8, DESIGN['critic_warmup_rounds']):
            print(f'critic warmup {r+1:2d}/{DESIGN["critic_warmup_rounds"]}: vloss={cinfo["value_loss"]:.4f}', flush=True)

    # Stage 3: Broad-pool Minibatch PPO + 50% Historical Snapshot League + Entropy Annealing.
    ppo_opt = torch.optim.AdamW(model.parameters(), lr=DESIGN['ppo_lr'])
    ppo_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        ppo_opt, T_max=DESIGN['ppo_rounds'], eta_min=DESIGN['ppo_lr_min']
    )
    ppo_started = time.perf_counter()
    total_samples = 0
    total_steps = 0
    round_log = []
    n_rounds = DESIGN['ppo_rounds']
    for r in range(n_rounds):
        require(time.perf_counter() < deadline - 720, 'Approaching wall budget; stopping PPO early')
        t0 = time.perf_counter()
        frac = r / max(n_rounds - 1, 1)
        ent_coef = DESIGN['entropy_coef_start'] + frac * (DESIGN['entropy_coef_end'] - DESIGN['entropy_coef_start'])
        use_league = (r % 2 == 1)
        opp_model = snapshots[int(rng.integers(len(snapshots)))] if use_league else None
        groups = _sample_round_matchups(rng, roster, DESIGN['games_per_round'])
        streams, rewards = [], []
        for j, (mode, pairs) in enumerate(groups):
            sides = rng.integers(0, 2, size=len(pairs)) if use_league else None
            env = SlotVector(VecEnv(native.FORMAT, n=len(pairs), teams=pairs, ots=(mode == 'ots'), **options), layout)
            s, rw = _gather_dual(env, model, opp_model, len(pairs), sides,
                                 DESIGN['seed'] + 10000 + 2 * r + j, device)
            streams.extend(s)
            rewards.extend(rw)
            del env
        batch = _build_batch(streams, rewards)
        info = _ppo_update(model, ppo_opt, batch, device, ent_coef, critic_only=False)
        ppo_sched.step()
        total_samples += info['samples']
        total_steps += info['steps']
        round_log.append({
            'round': r + 1,
            'league': use_league,
            'samples': info['samples'],
            'steps': info['steps'],
            'kl': info['mean_kl'],
            'vloss': info['value_loss'],
            'entropy': info['entropy'],
            'winrate': float((np.asarray(rewards) + 1).mean() / 2),
            'seconds': time.perf_counter() - t0,
        })
        if (r + 1) % DESIGN['snapshot_every'] == 0:
            snap = copy.deepcopy(model).eval()
            for p in snap.parameters():
                p.requires_grad_(False)
            if len(snapshots) < DESIGN['max_snapshots']:
                snapshots.append(snap)
            else:
                idx = 1 + (((r + 1) // DESIGN['snapshot_every'] - 1) % (DESIGN['max_snapshots'] - 1))
                snapshots[idx] = snap
        if (r + 1) % 64 == 0:
            recent = round_log[-64:]
            lg_wr = np.mean([x['winrate'] for x in recent if x['league']])
            elapsed_ppo = time.perf_counter() - ppo_started
            gph = 3600.0 * (r + 1) * DESIGN['games_per_round'] / elapsed_ppo
            print(f'round {r+1:4d}/{n_rounds}: league_wr={100*lg_wr:.1f}% '
                  f'kl={np.mean([x["kl"] for x in recent]):.4f} '
                  f'vloss={np.mean([x["vloss"] for x in recent]):.4f} '
                  f'ent={np.mean([x["entropy"] for x in recent]):.3f} '
                  f'gph={gph:,.0f} ({elapsed_ppo:.0f}s)', flush=True)

    ppo_seconds = time.perf_counter() - ppo_started
    final_games = n_rounds * DESIGN['games_per_round']
    state = {
        'model': model.state_dict(),
        'optimizer': ppo_opt.state_dict(),
        'rng': rng_state(),
        'cursor': {'rounds': n_rounds, 'games': final_games, 'samples': total_samples, 'steps': total_steps},
    }
    ckpt = out / 'final.pt'
    torch.save(state, ckpt)
    restored = torch.load(ckpt, weights_only=True, map_location='cpu')
    require(state_hash(state) == state_hash(restored), 'Final checkpoint reload hash mismatch')

    after_scores = {}
    for opp in evaluate.OPPONENTS:
        res = evaluate.play(out / f'after-{opp}', model, eval_rows, eval_work, pin, corpora, dex, opp,
                            deadline=deadline, encode=layout.encode, visible_gender_helper=True)
        after_scores[opp] = res | {'interval': _interval((np.asarray(res['outcomes']) + 1) / 2, ownership)}
        print(f'v2-broad vs {opp}: {100*res["score"]:.1f}% '
              f'(95% {100*after_scores[opp]["interval"]["lower95"]:.1f}-{100*after_scores[opp]["interval"]["upper95"]:.1f}%)',
              flush=True)

    v1_scores = archive.strict_json(archive.checked(v1_ppo_report['scores']['slot-aware']))
    paired_vs_v1 = {
        opp: _interval((np.asarray(after_scores[opp]['outcomes']) - np.asarray(v1_scores['after'][opp]['outcomes'])) / 2,
                       ownership)
        for opp in evaluate.OPPONENTS
    }
    paired_vs_v2_32 = {
        opp: _interval(
            (np.asarray(after_scores[opp]['outcomes']) - np.asarray(v2_ppo_report['scores']['after'][opp]['outcomes'])) / 2,
            ownership,
        )
        for opp in evaluate.OPPONENTS
    }
    paired_vs_imit = _interval(
        (np.asarray(after_scores['heuristic']['outcomes']) - np.asarray(before_heuristic['outcomes'])) / 2,
        ownership,
    )

    report = out / 'report.json'
    write_json(report, {
        'design': DESIGN,
        'training_pool': {'teams': len(training_ids), 'families': len(training_fams)},
        'sources': {
            'src/doubles/selfplay/native_slot_policy_v2.py': file_hash(ROOT / 'src/doubles/selfplay/native_slot_policy_v2.py'),
            'scripts/selfplay_native_slot_v2_broad.py': file_hash(Path(__file__)),
        },
        'imitation': imit,
        'ppo': {
            'checkpoint': binding(ckpt),
            'cursor': state['cursor'],
            'wall_seconds': ppo_seconds,
            'games_per_hour': 3600.0 * final_games / ppo_seconds,
            'final_64_summary': {
                'league_winrate': float(np.mean([x['winrate'] for x in round_log[-64:] if x['league']])),
                'mean_kl': float(np.mean([x['kl'] for x in round_log[-64:]])),
                'mean_vloss': float(np.mean([x['vloss'] for x in round_log[-64:]])),
                'mean_entropy': float(np.mean([x['entropy'] for x in round_log[-64:]])),
            },
        },
        'scores': {
            'before': {'heuristic': before_stats},
            'after': after_scores,
        },
        'paired_vs_slot_v1': paired_vs_v1,
        'paired_vs_slot_v2_32team': paired_vs_v2_32,
        'paired_ppo_minus_imitation': paired_vs_imit,
        'screens': {
            'beats_45_floor': after_scores['heuristic']['score'] >= 0.45,
            'lower95_above_50': after_scores['heuristic']['interval']['lower95'] > 0.50,
            'beats_slot_v1_paired': paired_vs_v1['heuristic']['lower95'] > 0.0,
            'ppo_improves_over_imitation': paired_vs_imit['score'] > 0.0,
        },
        'final_family_games': 0,
        'reserved_panel_games': 0,
        'wall_seconds': time.perf_counter() - started,
    })
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--imitation', type=Path, default=ROOT / 'tmp/m4-goal-slot-aware-imitation-01/report.json')
    parser.add_argument('--v1-control', type=Path, default=ROOT / 'tmp/m4-goal-slot-aware-ppo-01/report.json')
    parser.add_argument('--v2-control', type=Path, default=ROOT / 'tmp/m4-goal-slot-v2-ppo-01/report.json')
    parser.add_argument('--evaluation-plan', type=Path,
                        default=ROOT / 'tmp/m4-goal-occupied-mirrored-01/plan.json')
    args = parser.parse_args()
    print(run(args.out, args.imitation, args.v1_control, args.v2_control, args.evaluation_plan), flush=True)
