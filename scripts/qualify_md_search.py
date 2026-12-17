"""Qualification harness for OTS simultaneous Bayesian matrix-game search on NativeSlotPolicyV2.

Produced the Dec 5 2026 M-D qualification (960 OTS games, alpha=0.40, W=2, K=6, C=2,
min_row_prob=0.02, min_value_gain=0.01) used by the exhibition's ``*_search`` model.

  python scripts/qualify_md_search.py --mode final_confirm --pairs 120 --alpha 0.40 --min-row-prob 0.02 \
      --min-value-gain 0.01 --final-panel config/selfplay/md_final_panel_v2.json --out tmp/md-search-qualify-01
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION
from scripts.selfplay_md_zero_shot_eval import MDJointHeuristic
from src.doubles.selfplay.md_channel_session import (
    SLOT_SIZE,
    champions_vgc_action_table,
    champions_vgc_columns,
    open_channel_session,
)
from src.doubles.selfplay.native_slot_policy import SlotObservation
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2
from src.doubles.selfplay.common import require, showdown_engine_root
from src.doubles.selfplay.slot_v2_search import (
    SearchBridge,
    SearchConfig,
    SlotV2MatrixSearcher,
    Species,
    default_training_point_prior,
)


MD_DEFAULT_CKPT = ROOT / 'cluster_artifacts/md_tranche_v3_5m_spread_prio_seed0/final.pt'  # promoted Dec 8
MD_DEX = ROOT / 'data/reg_md/showdown_dex_fa76963.json'
MD_DEV_POOL = ROOT / 'data/reg_md/md_dev_pool_v1.json'
MD_FINAL_PANEL = ROOT / 'config/selfplay/md_final_panel_v1.json'  # spent; pass --final-panel for new runs


class LockedModel:
    def __init__(self, model: torch.nn.Module):
        self._model = model
        self._lock = threading.Lock()

    def __call__(self, obs: torch.Tensor, mask: torch.Tensor):
        with self._lock:
            return self._model(obs, mask)


def elo_delta(p: float) -> float:
    p = min(max(p, 1e-4), 1.0 - 1e-4)
    return 400.0 * math.log10(p / (1.0 - p))


def two_way_family_bootstrap_ci(
    scores: list[float],
    fams_a: list[str],
    fams_b: list[str],
    *,
    n_boot: int = 4000,
    seed: int = 2026120501,
) -> dict[str, Any]:
    arr = np.asarray(scores, dtype=np.float64)
    uniq = sorted(set(fams_a) | set(fams_b))
    idx_map = {f: i for i, f in enumerate(uniq)}
    ia = np.asarray([idx_map[f] for f in fams_a], dtype=np.int64)
    ib = np.asarray([idx_map[f] for f in fams_b], dtype=np.int64)
    m = len(uniq)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(m, np.full(m, 1.0 / m), size=n_boot).astype(np.float64)
    w = counts[:, ia] * counts[:, ib]
    denom = np.maximum(w.sum(axis=1), 1e-12)
    means = (w * arr[None, :]).sum(axis=1) / denom
    return {
        'mean': float(arr.mean()),
        'lower95': float(np.quantile(means, 0.025)),
        'upper95': float(np.quantile(means, 0.975)),
        'n': int(len(arr)),
        'n_families': int(m),
    }


def _policy_only_choose(
    model: LockedModel,
    layout: SlotObservation,
    device: str,
    channel,
    commands: list[str],
    mode_select: str,
    torch_gen: torch.Generator,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    obs = layout.encode_channel(channel)
    mask = channel.mask
    indexed = {int(channel.encode_command(t)): t for t in commands}
    common = np.zeros_like(mask)
    common[list(indexed)] = mask[list(indexed)]
    if not common.any():
        common[list(indexed)] = True
    with torch.inference_mode():
        logs, _ = model(
            torch.as_tensor(obs[None, :], device=device),
            torch.as_tensor(common[None, :], device=device),
        )
        probs = logs[0].exp()
        if mode_select == 'greedy':
            act = int(torch.argmax(probs))
        else:
            act = int(torch.multinomial(probs, 1, generator=torch_gen))
    cmd = indexed[act]
    return {
        'candidate': commands.index(cmd),
        'command': cmd,
        'searched': False,
        'timed_out': False,
        'overrode_top1': False,
        'ms': (time.perf_counter() - t0) * 1000.0,
    }


def play_one_game(
    bridge: SearchBridge,
    model: LockedModel,
    layout: SlotObservation,
    device: str,
    searcher: SlotV2MatrixSearcher | None,
    a_mode: str,
    b_mode: str,
    dex_raw: dict[str, Any],
    spec: dict[str, Any],
) -> dict[str, Any]:
    fmt = REGULATION.doubles_format
    gid = spec['gid']
    views = bridge.call({
        'op': 'reset',
        'id': gid,
        'config': {
            'format_id': fmt,
            'teams': spec['teams_rt'],
            'seed': spec['seed'],
            'information_mode': 'ots',
        },
    })['views']

    channels = [None, None]
    cursors = [0, 0]
    line_history: list[list[str]] = [[], []]
    own_teams: list[str | None] = [None, None]
    gens = [torch.Generator(device=device).manual_seed(spec['policy_seeds'][s]) for s in (0, 1)]
    side_a = spec['learner_side']
    heur = MDJointHeuristic(dex_raw) if (a_mode == 'heuristic' or b_mode == 'heuristic') else None

    rewards = [0.0, 0.0]
    search_times: list[float] = []
    all_times: list[float] = []
    searched_turns = move_turns = overrides = timeouts = fallbacks = rejections = 0
    fallback_reasons: Counter[str] = Counter()
    turn_idx = 0

    for _ in range(256):
        if all(v['request']['phase'] == 'terminal' for v in views):
            break
        choices: list[dict[str, Any] | None] = [None, None]
        for s in (0, 1):
            req = views[s]['request']
            if not req['requires_action']:
                continue
            actor_mode = a_mode if s == side_a else b_mode
            pkt = bridge.call({'op': 'player_channel', 'id': gid, 'side': s, 'cursor': cursors[s]})
            if channels[s] is None:
                own_teams[s] = pkt['own_team']
                channels[s] = open_channel_session(fmt, masks='joint', username=f'p{s + 1}', team=own_teams[s])
            if pkt['lines']:
                channels[s].feed_many(pkt['lines'])
                line_history[s].extend(pkt['lines'])
            cursors[s] = pkt['next_cursor']
            channels[s].feed('|request|' + json.dumps(pkt['request'], separators=(',', ':')))

            if actor_mode == 'heuristic':
                cmd = heur.choose_command(channels[s], pkt['request'], pkt['commands'])
                k = pkt['commands'].index(cmd)
            elif actor_mode == 'search':
                if req['phase'] == 'move':
                    move_turns += 1
                res = searcher.choose(
                    bridge, gid, s, channels[s], line_history[s], own_teams[s],
                    pkt['commands'], req['phase'], mode='ots',
                    seed=spec['search_seed'] + turn_idx * 31 + s, torch_gen=gens[s],
                )
                all_times.append(res['ms'])
                if res['searched']:
                    searched_turns += 1
                    search_times.append(res['ms'])
                    if res['overrode_top1']:
                        overrides += 1
                else:
                    if res['timed_out']:
                        timeouts += 1
                    if req['phase'] == 'move' and res['reason'] not in (
                        'non_move_or_single', 'non_simultaneous', 'confident_policy'
                    ):
                        fallbacks += 1
                        fallback_reasons[str(res['reason'])] += 1
                k = res['candidate']
            else:
                res = _policy_only_choose(model, layout, device, channels[s], pkt['commands'], actor_mode, gens[s])
                if s == side_a:
                    all_times.append(res['ms'])
                k = res['candidate']

            choices[s] = (
                {'decision_id': req['decision_id'], 'order': req['preview_orders'][k]}
                if req['phase'] == 'preview'
                else {'decision_id': req['decision_id'], 'codes': req['legal_pairs'][k]}
            )
        step = bridge.call({'op': 'step', 'id': gid, 'choices': choices})
        if not step['accepted']:
            rejections += 1
            require(rejections <= 16, f'Too many step rejections in {gid}: {step.get("rejection")}')
            views = step['views']
            turn_idx += 1
            continue
        views = step['views']
        rewards = step['rewards']
        turn_idx += 1

    is_terminal = all(v['request']['phase'] == 'terminal' for v in views)
    require(is_terminal, f'Game {gid} did not terminate')
    battle_turns = int(views[0].get('turn', turn_idx))
    bridge.call({'op': 'close', 'id': gid})

    ra, rb = float(rewards[side_a]), float(rewards[1 - side_a])
    score = 1.0 if ra > rb else (0.0 if ra < rb else 0.5)
    return {
        'gid': gid,
        'pair_id': spec['pair_id'],
        'fam_a': spec['fam_a'],
        'fam_b': spec['fam_b'],
        'score': score,
        'turns': battle_turns,
        'move_turns': move_turns,
        'searched_turns': searched_turns,
        'overrides': overrides,
        'timeouts': timeouts,
        'fallbacks': fallbacks,
        'fallback_reasons': dict(fallback_reasons),
        'rejections': rejections,
        'search_times': search_times,
        'all_times': all_times,
    }


def build_mirrored_specs(teams: list[dict[str, Any]], n_pairs: int, *, seed: int, tag: str) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    n = len(teams)
    pairs: list[tuple[int, int]] = []
    # Guarantee every team appears evenly across distinct matchups
    indices = list(range(n))
    while len(pairs) < n_pairs:
        rng.shuffle(indices)
        for i in range(0, n - 1, 2):
            if len(pairs) >= n_pairs:
                break
            pairs.append((indices[i], indices[i + 1]))
    specs: list[dict[str, Any]] = []
    for p_idx, (i, j) in enumerate(pairs):
        ta, tb = teams[i], teams[j]
        fa = str(ta.get('family_id') or ta.get('team_id'))
        fb = str(tb.get('family_id') or tb.get('team_id'))
        base_seed = [rng.randrange(1, 65535) for _ in range(4)]
        pol0 = rng.randrange(1, 1 << 30)
        pol1 = rng.randrange(1, 1 << 30)
        s_seed = rng.randrange(1, 1 << 30)
        # Game A: learner plays ta on side 0 vs tb on side 1
        specs.append({
            'gid': f'{tag}_p{p_idx}_s0',
            'pair_id': p_idx,
            'learner_side': 0,
            'fam_a': fa,
            'fam_b': fb,
            'teams_rt': [ta['runtime_team'], tb['runtime_team']],
            'seed': list(base_seed),
            'policy_seeds': [pol0, pol1],
            'search_seed': s_seed,
        })
        # Mirrored Game B: learner plays tb on side 1 vs ta on side 0 (swapped teams AND sides!)
        specs.append({
            'gid': f'{tag}_p{p_idx}_s1',
            'pair_id': p_idx,
            'learner_side': 1,
            'fam_a': fb,
            'fam_b': fa,
            'teams_rt': [ta['runtime_team'], tb['runtime_team']],
            'seed': list(base_seed),
            'policy_seeds': [pol1, pol0],
            'search_seed': s_seed + 1009,
        })
    return specs


def run_matchup(
    label: str,
    specs: list[dict[str, Any]],
    engine_root: Path,
    model: LockedModel,
    layout: SlotObservation,
    device: str,
    prior,
    sp_map: Species,
    dex_raw: dict[str, Any],
    a_mode: str,
    b_mode: str,
    search_cfg: SearchConfig | None,
    workers: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    chunks = [specs[i::workers] for i in range(workers)]
    results: list[dict[str, Any]] = []

    def _worker(chunk: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not chunk:
            return []
        searcher = (
            SlotV2MatrixSearcher(model, layout, None, prior, sp_map, search_cfg, device=device)
            if search_cfg is not None
            else None
        )
        out = []
        with SearchBridge(engine_root) as bridge:
            for sp in chunk:
                out.append(play_one_game(bridge, model, layout, device, searcher, a_mode, b_mode, dex_raw, sp))
        return out

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker, ch) for ch in chunks]
        for f in as_completed(futs):
            results.extend(f.result())

    elapsed = time.perf_counter() - t0
    scores = [r['score'] for r in results]
    fams_a = [r['fam_a'] for r in results]
    fams_b = [r['fam_b'] for r in results]
    ci = two_way_family_bootstrap_ci(scores, fams_a, fams_b)
    wins = sum(1 for s in scores if s == 1.0)
    losses = sum(1 for s in scores if s == 0.0)
    draws = sum(1 for s in scores if s == 0.5)
    search_ms = [x for r in results for x in r['search_times']]
    all_ms = [x for r in results for x in r['all_times']]
    tot_searched = sum(r['searched_turns'] for r in results)
    tot_move = sum(r['move_turns'] for r in results)
    tot_overrides = sum(r['overrides'] for r in results)
    tot_timeouts = sum(r['timeouts'] for r in results)
    tot_fallbacks = sum(r['fallbacks'] for r in results)
    tot_rej = sum(r['rejections'] for r in results)
    fb_counter: Counter[str] = Counter()
    for r in results:
        fb_counter.update(r['fallback_reasons'])

    summary = {
        'label': label,
        'a_mode': a_mode,
        'b_mode': b_mode,
        'search_cfg': asdict(search_cfg) if search_cfg is not None else None,
        'games': len(results),
        'wins': wins,
        'losses': losses,
        'draws': draws,
        'win_rate': ci['mean'],
        'ci95': [ci['lower95'], ci['upper95']],
        'elo_delta': elo_delta(ci['mean']),
        'n_families': ci['n_families'],
        'avg_turns': float(np.mean([r['turns'] for r in results])),
        'move_turns': tot_move,
        'searched_turns': tot_searched,
        'override_rate': (tot_overrides / tot_searched) if tot_searched else 0.0,
        'timeout_rate': (tot_timeouts / tot_move) if tot_move else 0.0,
        'fallbacks': tot_fallbacks,
        'fallback_reasons': dict(fb_counter),
        'rejections': tot_rej,
        'search_p50_ms': float(np.percentile(search_ms, 50)) if search_ms else 0.0,
        'search_p95_ms': float(np.percentile(search_ms, 95)) if search_ms else 0.0,
        'all_p50_ms': float(np.percentile(all_ms, 50)) if all_ms else 0.0,
        'all_p95_ms': float(np.percentile(all_ms, 95)) if all_ms else 0.0,
        'wall_s': round(elapsed, 2),
    }
    print(
        f"[{label}] {wins}-{losses}-{draws} ({summary['win_rate']*100:.2f}%, "
        f"95% CI [{ci['lower95']*100:.2f}%, {ci['upper95']*100:.2f}%], Elo {summary['elo_delta']:+.1f}) | "
        f"override={summary['override_rate']*100:.1f}% timeout={summary['timeout_rate']*100:.2f}% "
        f"p50={summary['search_p50_ms']:.0f}ms p95={summary['search_p95_ms']:.0f}ms rej={tot_rej} ({elapsed:.1f}s)",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', type=Path, default=MD_DEFAULT_CKPT)
    ap.add_argument('--dev-pool', type=Path, default=MD_DEV_POOL)
    ap.add_argument('--final-panel', type=Path, default=MD_FINAL_PANEL)
    ap.add_argument('--mode', choices=('dev_ablation', 'dev_ablation_v2', 'final_confirm', 'latency_bench'), required=True)
    ap.add_argument('--pairs', type=int, default=60, help='Number of mirrored team pairs (games = 2 * pairs).')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--alpha', type=float, default=0.30, help='worst_case_weight for final_confirm.')
    ap.add_argument('--n-worlds', type=int, default=2)
    ap.add_argument('--chance-draws', type=int, default=2)
    ap.add_argument('--top-k', type=int, default=6)
    ap.add_argument('--top-k-col', type=int, default=6)
    ap.add_argument('--min-row-prob', type=float, default=0.0)
    ap.add_argument('--min-value-gain', type=float, default=0.0)
    ap.add_argument('--deadline-ms', type=float, default=4000.0)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()

    ckpt, dev_pool, final_panel = args.checkpoint, args.dev_pool, args.final_panel
    engine_root = showdown_engine_root()
    dex_raw = json.loads(MD_DEX.read_text(encoding='utf-8'))
    dex_for_species = {
        'species': [
            {
                'id': sid,
                'base_species': ''.join(
                    ch for ch in str(info.get('baseSpecies', info.get('name', sid))).lower() if ch.isalnum()
                ),
            }
            for sid, info in dex_raw['species'].items()
        ]
    }
    sp_map = Species(dex_for_species)
    prior = default_training_point_prior()

    layout = SlotObservation.from_columns(champions_vgc_columns())
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    loaded = torch.load(ckpt, weights_only=True, map_location='cpu')
    mcfg = loaded['config']
    layout = layout.configured(mcfg)
    model = NativeSlotPolicyV2(
        layout, champions_vgc_action_table(), SLOT_SIZE,
        width=int(mcfg['width']), cond_dim=int(mcfg['cond_dim']),
    ).to(device).eval()
    model.load_state_dict(loaded['model'], strict=True)
    locked = LockedModel(model)

    print(f"Loaded {ckpt.name} on {device} | prior sets={len(prior.all)} | format={REGULATION.doubles_format}", flush=True)

    report: dict[str, Any] = {
        'mode': args.mode,
        'checkpoint': str(ckpt),
        'format_id': REGULATION.doubles_format,
        'prior_sets': len(prior.all),
        'results': [],
    }

    if args.mode == 'dev_ablation':
        teams = json.loads(dev_pool.read_text(encoding='utf-8'))['teams']
        h2h_specs = build_mirrored_specs(teams, args.pairs, seed=202612051, tag='dev_h2h')
        heur_specs = build_mirrored_specs(teams, args.pairs, seed=202612052, tag='dev_heur')

        # Baseline greedy vs heuristic
        report['results'].append(
            run_matchup('dev_greedy_vs_heur', heur_specs, engine_root, locked, layout, device, prior, sp_map, dex_raw,
                        'greedy', 'heuristic', None, args.workers)
        )
        for alpha, nw in ((0.15, 2), (0.30, 2), (0.15, 4)):
            scfg = SearchConfig(
                top_k_row=args.top_k, top_k_col=args.top_k, n_worlds=nw, chance_draws=args.chance_draws,
                worst_case_weight=alpha, deadline_ms=args.deadline_ms,
            )
            tag = f'a{int(alpha*100)}_w{nw}'
            report['results'].append(
                run_matchup(f'dev_search_{tag}_vs_greedy', h2h_specs, engine_root, locked, layout, device, prior, sp_map, dex_raw,
                            'search', 'greedy', scfg, args.workers)
            )
            report['results'].append(
                run_matchup(f'dev_search_{tag}_vs_heur', heur_specs, engine_root, locked, layout, device, prior, sp_map, dex_raw,
                            'search', 'heuristic', scfg, args.workers)
            )
    elif args.mode == 'dev_ablation_v2':
        teams = json.loads(dev_pool.read_text(encoding='utf-8'))['teams']
        h2h_specs = build_mirrored_specs(teams, args.pairs, seed=202612051, tag='dev2_h2h')
        heur_specs = build_mirrored_specs(teams, args.pairs, seed=202612052, tag='dev2_heur')

        configs = [
            ('a50_w2_raw', SearchConfig(top_k_row=6, top_k_col=6, n_worlds=2, chance_draws=2, worst_case_weight=0.50, deadline_ms=args.deadline_ms)),
            ('a50_w2_p03_g03', SearchConfig(top_k_row=6, top_k_col=6, n_worlds=2, chance_draws=2, worst_case_weight=0.50, min_row_prob=0.03, min_value_gain=0.03, deadline_ms=args.deadline_ms)),
            ('a70_w2_kc8_p03_g03', SearchConfig(top_k_row=6, top_k_col=8, n_worlds=2, chance_draws=2, worst_case_weight=0.70, min_row_prob=0.03, min_value_gain=0.03, deadline_ms=args.deadline_ms)),
            ('a50_w2_kc8_p05_g04', SearchConfig(top_k_row=6, top_k_col=8, n_worlds=2, chance_draws=2, worst_case_weight=0.50, min_row_prob=0.05, min_value_gain=0.04, deadline_ms=args.deadline_ms)),
        ]
        for tag, scfg in configs:
            report['results'].append(
                run_matchup(f'dev_{tag}_vs_greedy', h2h_specs, engine_root, locked, layout, device, prior, sp_map, dex_raw,
                            'search', 'greedy', scfg, args.workers)
            )
            report['results'].append(
                run_matchup(f'dev_{tag}_vs_heur', heur_specs, engine_root, locked, layout, device, prior, sp_map, dex_raw,
                            'search', 'heuristic', scfg, args.workers)
            )
    elif args.mode == 'latency_bench':
        teams = json.loads(final_panel.read_text(encoding='utf-8'))['teams']
        scfg = SearchConfig(
            top_k_row=args.top_k, top_k_col=args.top_k_col, n_worlds=args.n_worlds, chance_draws=args.chance_draws,
            worst_case_weight=args.alpha, min_row_prob=args.min_row_prob, min_value_gain=args.min_value_gain,
            deadline_ms=args.deadline_ms,
        )
        specs = build_mirrored_specs(teams, args.pairs, seed=202612099, tag='lat')
        report['results'].append(
            run_matchup('single_worker_latency', specs, engine_root, locked, layout, device, prior, sp_map, dex_raw,
                        'search', 'greedy', scfg, 1)
        )
    else:
        teams = json.loads(final_panel.read_text(encoding='utf-8'))['teams']
        scfg = SearchConfig(
            top_k_row=args.top_k, top_k_col=args.top_k_col, n_worlds=args.n_worlds, chance_draws=args.chance_draws,
            worst_case_weight=args.alpha, min_row_prob=args.min_row_prob, min_value_gain=args.min_value_gain,
            deadline_ms=args.deadline_ms,
        )
        h2h_specs = build_mirrored_specs(teams, args.pairs, seed=202612059, tag='f60_h2h')
        samp_specs = build_mirrored_specs(teams, args.pairs, seed=202612060, tag='f60_samp')
        heur_specs = build_mirrored_specs(teams, args.pairs, seed=202612061, tag='f60_heur')

        report['results'].append(
            run_matchup('f60_search_vs_greedy', h2h_specs, engine_root, locked, layout, device, prior, sp_map, dex_raw,
                        'search', 'greedy', scfg, args.workers)
        )
        report['results'].append(
            run_matchup('f60_search_vs_sample', samp_specs, engine_root, locked, layout, device, prior, sp_map, dex_raw,
                        'search', 'sample', scfg, args.workers)
        )
        report['results'].append(
            run_matchup('f60_greedy_vs_heur', heur_specs, engine_root, locked, layout, device, prior, sp_map, dex_raw,
                        'greedy', 'heuristic', None, args.workers)
        )
        report['results'].append(
            run_matchup('f60_search_vs_heur', heur_specs, engine_root, locked, layout, device, prior, sp_map, dex_raw,
                        'search', 'heuristic', scfg, args.workers)
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f"Wrote {args.out}", flush=True)


if __name__ == '__main__':
    main()
