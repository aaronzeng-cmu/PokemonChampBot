"""Milestone 5 Entry Gate: Family-disjoint critic calibration and sibling-action ranking audit for w256_10m_seed0.

Evaluates on training-disjoint Panel 03 OTS positions whether 1-step lookahead using w256_10m_seed0's
critic reliably ranks top-K sibling joint actions against M=32 independent full-battle rollouts,
comparing:
  1. Policy sampled (baseline)
  2. Policy greedy (argmax pi)
  3. 1-step critic argmax vs opponent policy expectation (next decision vs resolved-to-move-turn)
  4. 1-step simultaneous matrix-game regret matching (minimax alpha=1.0 and prior-blended alpha=0.5)
  5. Oracle top-K ceiling
"""
from __future__ import annotations

import argparse
import json
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.selfplay_cluster_eval import load_cluster_model  # noqa: E402
from scripts.selfplay_native_teacher import settings  # noqa: E402
from src.doubles.planning.matrix_game import solve_matrix_game  # noqa: E402
from src.doubles.selfplay import archival_contract as archive  # noqa: E402
from src.doubles.selfplay.campaign_preparation import fresh_output  # noqa: E402
from src.doubles.selfplay.native_slot_policy import SlotObservation  # noqa: E402
from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro  # noqa: E402
from src.doubles.selfplay.provenance import write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402


PANEL03_PLAN = ROOT / 'tmp/m4-goal-slot-v2-panel03-01/plan.json'
CORPUS_TRAIN = ROOT / 'tmp/selfplay-p1b-build-05/corpus-train.json'


def encode_battle(battle, side: int, team_packed: str, layout: SlotObservation, pk):
    """Build exact player-only SlotObservation + legal mask from a log=True pikapro.Battle."""
    from pikapro.rl import ChannelSession

    ch = ChannelSession(FORMAT, masks='joint', username=f'p{side + 1}', team=team_packed)
    ch.feed_many(battle.log(side))
    rj = battle.request_json(side)
    if rj:
        ch.feed('|request|' + rj)
    obs = layout.encode(ch.obs, ch.view)
    mask = ch.mask.copy()
    return obs, mask, ch


def eval_battles_batch(battles, sides, teams_packed, model, layout, pk, device):
    """Evaluate a batch of non-terminal (or terminal) battles with w256_10m_seed0 critic."""
    n = len(battles)
    values = np.zeros(n, dtype=np.float64)
    obs_list, mask_list, pending_idx = [], [], []
    for i, (b, side, tp) in enumerate(zip(battles, sides, teams_packed, strict=True)):
        if b.over:
            w = b.winner
            if w is None:
                values[i] = 0.0
            else:
                values[i] = 1.0 if (w == side or (w == 'p1' and side == 0) or (w == 'p2' and side == 1)) else -1.0
        else:
            obs, mask, _ = encode_battle(b, side, tp, layout, pk)
            # Even if side is currently waiting (e.g., opponent has forced switch), mask may be all-False;
            # value(board) only depends on obs, so pass a dummy legal mask bit 0 to keep forward finite.
            if not mask.any():
                mask[0] = True
            obs_list.append(obs)
            mask_list.append(mask)
            pending_idx.append(i)
    if pending_idx:
        with torch.inference_mode():
            _, vals = model(
                torch.as_tensor(np.stack(obs_list), device=device),
                torch.as_tensor(np.stack(mask_list), device=device),
            )
            vals_np = vals.cpu().numpy()
        for idx, v in zip(pending_idx, vals_np, strict=True):
            values[idx] = float(v)
    return values


def decode_choice(battle, side: int, team_packed: str, action_idx: int) -> str:
    """Translate a roster-indexed ChannelSession action index to a Showdown choice string."""
    from pikapro.rl import ChannelSession

    ch = ChannelSession(FORMAT, masks='joint', username=f'p{side + 1}', team=team_packed)
    ch.feed_many(battle.log(side))
    rj = battle.request_json(side)
    if rj:
        ch.feed('|request|' + rj)
    return ch.choice(int(action_idx))


def submit_channel_action(battle, side: int, ch, action_idx: int):
    """Submit a ChannelSession action index via its Showdown choice string, with hidden-trap fallback."""
    cmd = ch.choice(int(action_idx))
    try:
        battle.submit(side, cmd)
    except ValueError:
        battle.submit(side, battle.legal_choices(side)[0])


def submit_choice_safe(battle, side: int, cmd: str):
    try:
        battle.submit(side, cmd)
    except ValueError:
        battle.submit(side, battle.legal_choices(side)[0])


def step_battle_to_next_turn(b, teams_pair, model, layout, pk, device, rng_gen, *, max_substeps: int = 4):
    """Advance any immediate forced-switch / pivot sub-requests using policy so both sides reach next move turn."""
    for _ in range(max_substeps):
        if b.over:
            return
        k0, k1 = b.request_kind(0), b.request_kind(1)
        if k0 == 'move' and k1 == 'move':
            return
        need_sides = [s for s, k in ((0, k0), (1, k1)) if k not in ('wait', 'none', '')]
        if not need_sides:
            return
        obs_l, mask_l, ch_l = [], [], []
        for s in need_sides:
            o, m, ch = encode_battle(b, s, teams_pair[s], layout, pk)
            obs_l.append(o)
            mask_l.append(m)
            ch_l.append(ch)
        with torch.inference_mode():
            lp, _ = model(torch.as_tensor(np.stack(obs_l), device=device),
                          torch.as_tensor(np.stack(mask_l), device=device))
            acts = torch.multinomial(lp.exp(), 1, generator=rng_gen).flatten().cpu().tolist()
        for s, ch, a in zip(need_sides, ch_l, acts, strict=True):
            submit_channel_action(b, s, ch, a)


def finish_rollouts_batch(forks, teams_pair, root_side: int, model, layout, pk, device, seed: int):
    """Finish a batch of forked pikapro.Battles to terminal outcomes with persistent incremental ChannelSessions."""
    from pikapro.rl import ChannelSession

    n = len(forks)
    gen = torch.Generator(device=device).manual_seed(seed)
    active = [i for i in range(n) if not forks[i].over]
    channels: dict[tuple[int, int], ChannelSession] = {}
    cursors: dict[tuple[int, int], int] = {}

    for _ in range(160):
        if not active:
            break
        obs_l, mask_l, meta = [], [], []
        for idx in active:
            b = forks[idx]
            for s in (0, 1):
                rk = b.request_kind(s)
                if rk not in ('wait', 'none', ''):
                    key = (idx, s)
                    lines = b.log(s)
                    if key not in channels:
                        ch = ChannelSession(FORMAT, masks='joint', username=f'p{s + 1}', team=teams_pair[s])
                        ch.feed_many(lines)
                        channels[key] = ch
                        cursors[key] = len(lines)
                    else:
                        ch = channels[key]
                        cur = cursors[key]
                        if len(lines) > cur:
                            ch.feed_many(lines[cur:])
                            cursors[key] = len(lines)
                    rj = b.request_json(s)
                    if rj:
                        ch.feed('|request|' + rj)
                    obs_l.append(layout.encode(ch.obs, ch.view))
                    mask_l.append(ch.mask.copy())
                    meta.append((idx, s, ch))
        if not meta:
            break
        with torch.inference_mode():
            lp, _ = model(torch.as_tensor(np.stack(obs_l), device=device),
                          torch.as_tensor(np.stack(mask_l), device=device))
            acts = torch.multinomial(lp.exp(), 1, generator=gen).flatten().cpu().tolist()
        for (idx, s, ch), a in zip(meta, acts, strict=True):
            submit_channel_action(forks[idx], s, ch, a)
        active = [idx for idx in active if not forks[idx].over]
    out = np.zeros(n, dtype=np.float64)
    for i, b in enumerate(forks):
        if not b.over or b.winner is None:
            out[i] = 0.0
        else:
            w = b.winner
            out[i] = 1.0 if (w == root_side or (w == 'p1' and root_side == 0) or (w == 'p2' and root_side == 1)) else -1.0
    return out


def collect_disjoint_positions(packed_teams: list[str], fam_ids: list[str], model, layout, pk, device,
                               *, target_positions: int, seed: int):
    """Play Panel 03 OTS games with w256_10m_seed0 and snapshot diverse in-battle simultaneous-move states."""
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed + 1)
    n_teams = len(packed_teams)
    positions = []
    phase_brier = {k: [] for k in ('preview', 'early_1_2', 'mid_3_5', 'late_6p')}
    game_idx = 0

    while len(positions) < target_positions and game_idx < target_positions * 4:
        t0, t1 = rng.choice(n_teams, size=2, replace=False)
        p0, p1 = rng.permutation(6), rng.permutation(6)
        s0 = ']'.join(packed_teams[t0].split(']')[i] for i in p0)
        s1 = ']'.join(packed_teams[t1].split(']')[i] for i in p1)
        b = pk.Battle(FORMAT, (s0, s1), seed=seed + 1000 + game_idx, log=True)
        b.open_team_sheets()

        game_preds = []  # (phase_bucket, root_side_value_prob)
        picked_this_game = False
        target_turn = int(rng.integers(1, 6))  # sample turns 1..5 evenly

        for _ in range(120):
            if b.over:
                break
            k0, k1 = b.request_kind(0), b.request_kind(1)
            need = [s for s, k in ((0, k0), (1, k1)) if k not in ('wait', 'none', '')]
            obs_l, mask_l, ch_l = [], [], []
            for s in need:
                o, m, ch = encode_battle(b, s, (s0, s1)[s], layout, pk)
                obs_l.append(o)
                mask_l.append(m)
                ch_l.append(ch)
            with torch.inference_mode():
                lp, vals = model(torch.as_tensor(np.stack(obs_l), device=device),
                                 torch.as_tensor(np.stack(mask_l), device=device))
                probs = lp.exp()
                acts = torch.multinomial(probs, 1, generator=gen).flatten().cpu().tolist()
                vals_np = vals.cpu().numpy()

            # Record critic prediction for side 0 by phase
            if 0 in need:
                i0 = need.index(0)
                prob0 = (float(vals_np[i0]) + 1.0) / 2.0
                if k0 == 'team_preview':
                    pb = 'preview'
                elif b.turn <= 2:
                    pb = 'early_1_2'
                elif b.turn <= 5:
                    pb = 'mid_3_5'
                else:
                    pb = 'late_6p'
                game_preds.append((pb, prob0))

            # Snapshot simultaneous move turn if non-trivial (>= 2 legal actions for side 0)
            if (not picked_this_game) and k0 == 'move' and k1 == 'move' and b.turn >= target_turn:
                i0, i1 = need.index(0), need.index(1)
                p0_vec = probs[i0].cpu().numpy()
                p1_vec = probs[i1].cpu().numpy()
                n_legal0 = int(mask_l[i0].sum())
                if n_legal0 >= 2:
                    positions.append({
                        'battle': b.fork(),
                        'teams': (s0, s1),
                        'fam0': fam_ids[t0],
                        'fam1': fam_ids[t1],
                        'turn': int(b.turn),
                        'p0': p0_vec,
                        'p1': p1_vec,
                        'v0': float(vals_np[i0]),
                        'n_legal0': n_legal0,
                        'n_legal1': int(mask_l[i1].sum()),
                    })
                    picked_this_game = True

            for s, ch, a in zip(need, ch_l, acts, strict=True):
                submit_channel_action(b, s, ch, a)

        if b.over:
            y0 = 0.5 if b.winner is None else (1.0 if (b.winner == 0 or b.winner == 'p1') else 0.0)
            for pb, p0_v in game_preds:
                phase_brier[pb].append((p0_v - y0) ** 2)
        game_idx += 1

    brier_summary = {k: {'brier': float(np.mean(v)) if v else None, 'n': len(v)} for k, v in phase_brier.items()}
    return positions, brier_summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt', type=Path, default=ROOT / 'cluster_artifacts/w256_10m_seed0/final.pt')
    p.add_argument('--out', type=Path, default=ROOT / 'tmp/m5-w256-critic-gate-01')
    p.add_argument('--positions', type=int, default=100)
    p.add_argument('--top-k', type=int, default=6)
    p.add_argument('--rollouts', type=int, default=32)
    p.add_argument('--chance-draws', type=int, default=4)
    args = p.parse_args()

    started = time.perf_counter()
    out = fresh_output(args.out)
    out.mkdir(parents=True)

    pk = load_pikapro()
    from pikapro.rl import VecEnv

    p3 = archive.strict_json(PANEL03_PLAN)
    _, _, corpora, _, _ = settings()
    packed_teams = [corpora['train'].team(tid)['packed_team'] for tid in p3['teams']['ids']]
    fam_ids = [p3['teams']['families'][tid] for tid in p3['teams']['ids']]

    probe = VecEnv(FORMAT, n=1, teams=((packed_teams[0], packed_teams[1]),), threads=1, masks='joint', opponent='external')
    layout = SlotObservation.from_columns(probe.observation['columns'])
    slot_size = pk.ActionSpace(FORMAT).slot_size
    del probe

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, cfg, _ = load_cluster_model(args.ckpt, pk, layout, slot_size, device)

    print(f'Collecting {args.positions} training-disjoint Panel 03 OTS positions...', flush=True)
    positions, phase_brier = collect_disjoint_positions(
        packed_teams, fam_ids, model, layout, pk, device, target_positions=args.positions, seed=2026120110
    )
    print('Phase Brier (vs 0.250 random):', {k: round(v['brier'], 4) for k, v in phase_brier.items() if v['brier']}, flush=True)

    # Evaluate sibling action ranking at each collected position.
    pair_ok_1step = {0.15: [], 0.25: [], 0.40: []}
    pair_ok_resolved = {0.15: [], 0.25: [], 0.40: []}
    pair_ok_policy = {0.15: [], 0.25: [], 0.40: []}
    ev_policy_sampled, ev_policy_greedy = [], []
    ev_1step_exp, ev_resolved_exp = [], []
    ev_rm_minimax, ev_rm_blend50, ev_rm_blend30, ev_oracle = [], [], [], []
    nontrivial_mask = []
    pos_details = []

    for idx, pos in enumerate(positions):
        b0 = pos['battle']
        teams_pair = pos['teams']
        p0, p1 = pos['p0'], pos['p1']

        # Select top-K actions for row (side 0) and col (side 1)
        row_acts = np.argsort(-p0)[:min(args.top_k, pos['n_legal0'])].tolist()
        col_acts = np.argsort(-p1)[:min(args.top_k, pos['n_legal1'])].tolist()
        # Keep only positive-probability legal actions
        row_acts = [a for a in row_acts if p0[a] > 0]
        col_acts = [a for a in col_acts if p1[a] > 0]
        if len(row_acts) < 2:
            continue
        p0_sub = np.array([p0[a] for a in row_acts], dtype=np.float64)
        p0_sub /= p0_sub.sum()
        p1_sub = np.array([p1[a] for a in col_acts], dtype=np.float64)
        p1_sub /= p1_sub.sum()
        nontrivial = bool(p0_sub[0] < 0.85)
        nontrivial_mask.append(nontrivial)

        K_r, K_c, C = len(row_acts), len(col_acts), args.chance_draws

        # Pre-decode Showdown choice strings for all needed row & col actions
        row_cmds = [decode_choice(b0, 0, teams_pair[0], a) for a in row_acts]
        col_cmd_cache = {a: decode_choice(b0, 1, teams_pair[1], a) for a in col_acts}

        # 1. Ground-truth Q*(s, a_i) via M independent terminal rollouts against opponent's policy reply
        rng_np = np.random.default_rng(2026120200 + idx)
        gt_forks = []
        gt_meta = []
        opp_legal = np.flatnonzero(p1 > 0)
        opp_probs = p1[opp_legal]
        opp_probs = opp_probs / opp_probs.sum()
        for r_i, cmd_r in enumerate(row_cmds):
            opp_draws = rng_np.choice(opp_legal, size=args.rollouts, p=opp_probs)
            for m_i, a_c in enumerate(opp_draws):
                a_c_int = int(a_c)
                if a_c_int not in col_cmd_cache:
                    col_cmd_cache[a_c_int] = decode_choice(b0, 1, teams_pair[1], a_c_int)
                f = b0.fork(seed=idx * 100000 + r_i * 1000 + m_i)
                submit_choice_safe(f, 0, cmd_r)
                submit_choice_safe(f, 1, col_cmd_cache[a_c_int])
                gt_forks.append(f)
                gt_meta.append(r_i)
        gt_outcomes = finish_rollouts_batch(gt_forks, teams_pair, 0, model, layout, pk, device, seed=idx * 7 + 99)
        q_star = np.zeros(K_r, dtype=np.float64)
        for r_i in range(K_r):
            q_star[r_i] = float(gt_outcomes[r_i * args.rollouts:(r_i + 1) * args.rollouts].mean())

        # 2. Build 1-step K_r x K_c payoff matrices (both immediate-next-state AND resolved-to-move-turn)
        mat_1step = np.zeros((K_r, K_c), dtype=np.float64)
        mat_resolved = np.zeros((K_r, K_c), dtype=np.float64)
        imm_forks, res_forks = [], []
        gen_sub = torch.Generator(device=device).manual_seed(idx * 13 + 7)
        for r_i, cmd_r in enumerate(row_cmds):
            for c_i, a_c in enumerate(col_acts):
                cmd_c = col_cmd_cache[a_c]
                for c_d in range(C):
                    f1 = b0.fork(seed=idx * 50000 + r_i * 500 + c_i * 20 + c_d)
                    submit_choice_safe(f1, 0, cmd_r)
                    submit_choice_safe(f1, 1, cmd_c)
                    imm_forks.append(f1)
                    f2 = f1.fork()
                    step_battle_to_next_turn(f2, teams_pair, model, layout, pk, device, gen_sub)
                    res_forks.append(f2)

        imm_vals = eval_battles_batch(imm_forks, [0] * len(imm_forks), [teams_pair[0]] * len(imm_forks), model, layout, pk, device)
        res_vals = eval_battles_batch(res_forks, [0] * len(res_forks), [teams_pair[0]] * len(res_forks), model, layout, pk, device)
        k_ptr = 0
        for r_i in range(K_r):
            for c_i in range(K_c):
                mat_1step[r_i, c_i] = float(imm_vals[k_ptr:k_ptr + C].mean())
                mat_resolved[r_i, c_i] = float(res_vals[k_ptr:k_ptr + C].mean())
                k_ptr += C

        q_1step = mat_1step @ p1_sub
        q_resolved = mat_resolved @ p1_sub

        # Solve matrix games on mat_resolved (and mat_1step)
        sol_minimax = solve_matrix_game(mat_resolved, worst_case_weight=1.0, opponent_prior=p1_sub)
        sol_blend50 = solve_matrix_game(mat_resolved, worst_case_weight=0.5, opponent_prior=p1_sub)
        sol_blend30 = solve_matrix_game(mat_resolved, worst_case_weight=0.3, opponent_prior=p1_sub)

        # Record pairwise sibling concordance
        for i in range(K_r):
            for j in range(i + 1, K_r):
                diff = q_star[i] - q_star[j]
                for thr in (0.15, 0.25, 0.40):
                    if abs(diff) >= thr:
                        pair_ok_1step[thr].append(float((q_1step[i] - q_1step[j]) * diff > 0))
                        pair_ok_resolved[thr].append(float((q_resolved[i] - q_resolved[j]) * diff > 0))
                        pair_ok_policy[thr].append(float((p0_sub[i] - p0_sub[j]) * diff > 0))

        ev_policy_sampled.append(float(p0_sub @ q_star))
        ev_policy_greedy.append(float(q_star[0]))
        ev_1step_exp.append(float(q_star[int(np.argmax(q_1step))]))
        ev_resolved_exp.append(float(q_star[int(np.argmax(q_resolved))]))
        ev_rm_minimax.append(float(np.asarray(sol_minimax.row_strategy) @ q_star))
        ev_rm_blend50.append(float(np.asarray(sol_blend50.row_strategy) @ q_star))
        ev_rm_blend30.append(float(np.asarray(sol_blend30.row_strategy) @ q_star))
        ev_oracle.append(float(q_star.max()))

        pos_details.append({
            'turn': pos['turn'], 'nontrivial': nontrivial, 'k_r': K_r, 'k_c': K_c,
            'p_top1': float(p0_sub[0]),
            'ev_sampled': ev_policy_sampled[-1], 'ev_greedy': ev_policy_greedy[-1],
            'ev_resolved_exp': ev_resolved_exp[-1], 'ev_rm_blend30': ev_rm_blend30[-1],
            'ev_oracle': ev_oracle[-1],
        })
        if (idx + 1) % 20 == 0 or (idx + 1) == len(positions):
            print(f'  [{idx + 1:3d}/{len(positions)}] conc@0.25: policy={100*np.mean(pair_ok_policy[0.25]):.1f}% '
                  f'1step={100*np.mean(pair_ok_1step[0.25]):.1f}% resolved={100*np.mean(pair_ok_resolved[0.25]):.1f}% | '
                  f'EV (win%): sampled={50*(1+np.mean(ev_policy_sampled)):.2f}% greedy={50*(1+np.mean(ev_policy_greedy)):.2f}% '
                  f'resolved_exp={50*(1+np.mean(ev_resolved_exp)):.2f}% rm30={50*(1+np.mean(ev_rm_blend30)):.2f}% '
                  f'rm100={50*(1+np.mean(ev_rm_minimax)):.2f}% oracle={50*(1+np.mean(ev_oracle)):.2f}%', flush=True)

    nt = np.array(nontrivial_mask, dtype=bool)
    def _wr(arr, mask=None):
        a = np.asarray(arr) if mask is None else np.asarray(arr)[mask]
        return float(50.0 * (1.0 + a.mean()))

    summary = {
        'schema': 'm5-critic-sibling-gate-v1',
        'checkpoint': str(args.ckpt),
        'positions_evaluated': len(ev_policy_sampled),
        'nontrivial_positions': int(nt.sum()),
        'phase_brier': phase_brier,
        'pairwise_concordance': {
            str(thr): {
                'n_pairs': len(pair_ok_policy[thr]),
                'policy_prior': float(np.mean(pair_ok_policy[thr])) if pair_ok_policy[thr] else None,
                'critic_1step_immediate': float(np.mean(pair_ok_1step[thr])) if pair_ok_1step[thr] else None,
                'critic_1step_resolved': float(np.mean(pair_ok_resolved[thr])) if pair_ok_resolved[thr] else None,
            }
            for thr in (0.15, 0.25, 0.40)
        },
        'expected_winrate_all_pct': {
            'policy_sampled': _wr(ev_policy_sampled),
            'policy_greedy': _wr(ev_policy_greedy),
            'critic_1step_immediate_argmax': _wr(ev_1step_exp),
            'critic_1step_resolved_argmax': _wr(ev_resolved_exp),
            'matrix_rm_blend30': _wr(ev_rm_blend30),
            'matrix_rm_blend50': _wr(ev_rm_blend50),
            'matrix_rm_minimax100': _wr(ev_rm_minimax),
            'oracle_topK_ceiling': _wr(ev_oracle),
        },
        'expected_winrate_nontrivial_pct': {
            'policy_sampled': _wr(ev_policy_sampled, nt),
            'policy_greedy': _wr(ev_policy_greedy, nt),
            'critic_1step_immediate_argmax': _wr(ev_1step_exp, nt),
            'critic_1step_resolved_argmax': _wr(ev_resolved_exp, nt),
            'matrix_rm_blend30': _wr(ev_rm_blend30, nt),
            'matrix_rm_blend50': _wr(ev_rm_blend50, nt),
            'matrix_rm_minimax100': _wr(ev_rm_minimax, nt),
            'oracle_topK_ceiling': _wr(ev_oracle, nt),
        },
        'wall_seconds': time.perf_counter() - started,
    }
    write_json(out / 'report.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
