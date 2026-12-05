"""Milestone 5 search ablation sweep (on spent training families), predeclared training-disjoint
Pinned Showdown evaluation, and annotated human HTML replay gallery for w256_10m_seed0 + Search."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import html
import json
import math
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import sys
import threading
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from scripts.selfplay_cluster_eval import elo_delta, family_bootstrap_ci, load_cluster_model  # noqa: E402
from scripts.selfplay_m6_export_html_replays import SHOWDOWN_REPLAY_HTML  # noqa: E402
from scripts.selfplay_native_evaluate import _opponent  # noqa: E402
from scripts.selfplay_native_teacher import _index, settings  # noqa: E402
from scripts.selfplay_slot_v2_confirmation import final_panel  # noqa: E402
from src.doubles.selfplay import archival_contract as archive  # noqa: E402
from src.doubles.selfplay.actor_search import Species  # noqa: E402
from src.doubles.selfplay.campaign_preparation import fresh_output  # noqa: E402
from src.doubles.selfplay.diverse_projector import Projector  # noqa: E402
from src.doubles.selfplay.native_slot_policy import SlotObservation  # noqa: E402
from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.slot_v2_search import (  # noqa: E402
    SearchBridge,
    SearchConfig,
    SlotV2MatrixSearcher,
    build_training_point_prior,
)


W256_CKPT = ROOT / 'cluster_artifacts/w256_10m_seed0/final.pt'
ROSTER_921 = ROOT / 'tmp/m4-goal-slot-v2-engaging-bundle-04/stage/data/roster_921.json'
CORPUS_TRAIN = ROOT / 'tmp/selfplay-p1b-build-05/corpus-train.json'
M6_PLAN = ROOT / 'tmp/m6-goal-slot-v2-plan-01/plan.json'
PANEL03_PLAN = ROOT / 'tmp/m4-goal-slot-v2-panel03-01/plan.json'
CRITIC_GATE_REPORT = ROOT / 'tmp/m5-w256-critic-gate-05/report.json'


class LockedModel:
    """Thread-safe wrapper around a shared GPU NativeSlotPolicyV2 for parallel SearchBridge workers."""

    def __init__(self, model):
        self._model = model
        self._lock = threading.Lock()

    def __call__(self, obs, mask):
        with self._lock:
            return self._model(obs, mask)


def _policy_only_choose(model, layout, pk, device, channel, commands, mode_select: str, torch_gen):
    t0 = time.perf_counter()
    obs = layout.encode(channel.obs, channel.view)
    mask = channel.mask
    indexed = {_index(t, channel.view, pk): t for t in commands}
    common = np.zeros_like(mask)
    common[list(indexed)] = mask[list(indexed)]
    require(common.any(), 'Disjoint legal commands in policy-only player')
    with torch.inference_mode():
        logs, val = model(torch.as_tensor(obs[None, :], device=device),
                          torch.as_tensor(common[None, :], device=device))
        probs = logs[0].exp()
        if mode_select == 'greedy':
            act = int(torch.argmax(probs))
        else:
            act = int(torch.multinomial(probs, 1, generator=torch_gen))
    cmd = channel.choice(act)
    require(cmd == indexed[act] and cmd in commands, 'Policy-only choice round-trip failed')
    return {
        'candidate': commands.index(cmd),
        'command': cmd,
        'searched': False,
        'timed_out': False,
        'overrode_top1': False,
        'ms': (time.perf_counter() - t0) * 1000.0,
    }


def two_way_family_bootstrap_ci(scores: list[float], fams_a: list[str], fams_b: list[str],
                                *, n_boot: int = 4000, seed: int = 2026120150) -> dict:
    """Two-way family cluster bootstrap accounting for both sides' team families."""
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


def play_one_game(bridge: SearchBridge, pk, model, layout, device, searcher: SlotV2MatrixSearcher | None,
                  a_mode: str, b_mode: str, dex, spec: dict, *, capture_log: bool = False):
    """Play one OTS Showdown game on `bridge`.

    `a_mode` (applied to `spec['learner_side']`): 'search', 'greedy', or 'sample'.
    `b_mode` (applied to opponent side): 'greedy', 'sample', or 'heuristic'.
    """
    from pikapro.rl import ChannelSession

    fmt = REGULATION.doubles_format
    gid = spec['gid']
    views = bridge.call({
        'op': 'reset', 'id': gid,
        'config': {'format_id': fmt, 'teams': spec['teams_rt'], 'seed': spec['seed'], 'information_mode': 'ots'},
    })['views']
    channels = [None, None]
    cursors = [0, 0]
    line_history = [[], []]
    own_teams = [None, None]
    gens = [torch.Generator(device=device).manual_seed(spec['policy_seeds'][s]) for s in (0, 1)]
    side_a = spec['learner_side']
    projector = Projector(dex) if b_mode == 'heuristic' else None
    heur = _opponent('heuristic', dex) if b_mode == 'heuristic' else None

    rewards = [0, 0]
    search_times, all_times = [], []
    searched_turns, move_turns, overrides, timeouts, fallbacks, rejections = 0, 0, 0, 0, 0, 0
    fallback_reasons: Counter[str] = Counter()
    decisions = []
    annotations = []
    turn_idx = 0

    for _ in range(256):
        if all(v['request']['phase'] == 'terminal' for v in views):
            break
        choices = [None, None]
        for s in (0, 1):
            req = views[s]['request']
            if not req['requires_action']:
                continue
            actor_mode = a_mode if s == side_a else b_mode
            if actor_mode == 'heuristic':
                k = int(heur.decision(projector(views[s])).candidate)
                decisions.append([turn_idx, s, req['phase'], f'cand:{k}', False, False, False, 'heuristic', 0.0])
            else:
                pkt = bridge.call({'op': 'player_channel', 'id': gid, 'side': s, 'cursor': cursors[s]})
                if channels[s] is None:
                    own_teams[s] = pkt['own_team']
                    channels[s] = ChannelSession(fmt, masks='joint', username=f'p{s + 1}', team=own_teams[s])
                if pkt['lines']:
                    channels[s].feed_many(pkt['lines'])
                    line_history[s].extend(pkt['lines'])
                cursors[s] = pkt['next_cursor']
                channels[s].feed('|request|' + json.dumps(pkt['request'], separators=(',', ':')))

                if actor_mode == 'search':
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
                        if capture_log:
                            annotations.append({
                                'turn': turn_idx, 'phase': req['phase'],
                                'policy_top1': res['policy_top1_cmd'], 'policy_prob': res['policy_top1_prob'],
                                'chosen': res['command'], 'overrode': res['overrode_top1'],
                                'policy_val': res['policy_value'], 'search_val': res['search_value'],
                                'ms': res['ms'], 'n_cells': res['n_cells'],
                            })
                    else:
                        if res['timed_out']:
                            timeouts += 1
                        if req['phase'] == 'move' and res['reason'] not in ('non_move_or_single', 'non_simultaneous', 'confident_policy'):
                            fallbacks += 1
                            fallback_reasons[str(res['reason'])] += 1
                    decisions.append([
                        turn_idx, s, req['phase'], res['command'], bool(res['searched']),
                        bool(res['overrode_top1']), bool(res['timed_out']), str(res.get('reason', 'ok')),
                        round(float(res['ms']), 2),
                    ])
                    k = res['candidate']
                else:
                    res = _policy_only_choose(model, layout, pk, device, channels[s], pkt['commands'], actor_mode, gens[s])
                    if s == side_a:
                        all_times.append(res['ms'])
                    decisions.append([
                        turn_idx, s, req['phase'], res['command'], False, False, False, actor_mode,
                        round(float(res['ms']), 2),
                    ])
                    k = res['candidate']

            choices[s] = ({'decision_id': req['decision_id'], 'order': req['preview_orders'][k]}
                          if req['phase'] == 'preview'
                          else {'decision_id': req['decision_id'], 'codes': req['legal_pairs'][k]})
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
    require(is_terminal, f'Game {gid} exited loop without reaching terminal phase (steps={turn_idx})')
    battle_turns = int(views[0].get('turn', turn_idx))
    log_data = bridge.call({'op': 'full_log', 'id': gid}) if capture_log else None
    bridge.call({'op': 'close', 'id': gid})
    return {
        'gid': gid,
        'pair_id': spec['pair_id'],
        'm6_row_id': spec.get('m6_row_id'),
        'family': spec['family'],
        'opp_family': spec['opp_family'],
        'team_ids': spec.get('team_ids'),
        'permutations': spec.get('permutations'),
        'seed': spec['seed'],
        'policy_seeds': spec['policy_seeds'],
        'search_seed': spec['search_seed'],
        'learner_side': side_a,
        'a_mode': a_mode,
        'b_mode': b_mode,
        'terminal': is_terminal,
        'turns': battle_turns,
        'steps': turn_idx,
        'rewards': [float(rewards[0]), float(rewards[1])],
        'score': (rewards[side_a] + 1.0) / 2.0,
        'rejections': rejections,
        'move_turns': move_turns,
        'searched_turns': searched_turns,
        'overrides': overrides,
        'timeouts': timeouts,
        'fallbacks': fallbacks,
        'fallback_reasons': dict(fallback_reasons),
        'decisions': decisions,
        'search_times': search_times,
        'all_times': all_times,
        'log_data': log_data,
        'annotations': annotations,
    }


def run_parallel_match(specs: list[dict], engine_root: Path, pk, model, layout, device, prior, sp_map,
                       cfg: SearchConfig | None, a_mode: str, b_mode: str, dex, *, workers: int = 4,
                       receipts_path: Path | None = None, model_sha256: str = '', config_sha256: str = ''):
    """Run a list of game specs across `workers` persistent SearchBridge threads with full receipts."""
    t0 = time.perf_counter()
    locked = LockedModel(model)
    shards = [specs[i::workers] for i in range(workers)]

    def _worker(shard: list[dict]):
        if not shard:
            return []
        searcher = SlotV2MatrixSearcher(locked, layout, pk, prior, sp_map, cfg, device=device) if cfg is not None else None
        out_rows = []
        with SearchBridge(engine_root) as bridge:
            for sp in shard:
                out_rows.append(play_one_game(bridge, pk, locked, layout, device, searcher, a_mode, b_mode, dex, sp))
        return out_rows

    results = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker, sh) for sh in shards]
        for f in as_completed(futs):
            results.extend(f.result())

    by_gid = {r['gid']: r for r in results}
    ordered = [by_gid[sp['gid']] for sp in specs]
    require(len(ordered) == len(specs) and all(r['terminal'] for r in ordered), 'Missing or non-terminal game receipts')

    receipts_sha256 = None
    if receipts_path is not None:
        receipts_path.parent.mkdir(parents=True, exist_ok=True)
        with receipts_path.open('w', encoding='utf-8') as fh:
            for r in ordered:
                rec = {
                    'gid': r['gid'], 'pair_id': r['pair_id'], 'm6_row_id': r['m6_row_id'],
                    'format_id': REGULATION.doubles_format,
                    'family': r['family'], 'opp_family': r['opp_family'],
                    'team_ids': r['team_ids'], 'permutations': r['permutations'],
                    'seed': r['seed'], 'policy_seeds': r['policy_seeds'], 'search_seed': r['search_seed'],
                    'learner_side': r['learner_side'], 'a_mode': r['a_mode'], 'b_mode': r['b_mode'],
                    'model_sha256': model_sha256, 'config_sha256': config_sha256,
                    'terminal': r['terminal'], 'turns': r['turns'], 'steps': r['steps'],
                    'rewards': r['rewards'], 'score': r['score'], 'rejections': r['rejections'],
                    'move_turns': r['move_turns'], 'searched_turns': r['searched_turns'],
                    'overrides': r['overrides'], 'timeouts': r['timeouts'],
                    'fallbacks': r['fallbacks'], 'fallback_reasons': r['fallback_reasons'],
                    'decisions': r['decisions'],
                }
                fh.write(json.dumps(rec, separators=(',', ':')) + '\n')
        receipts_sha256 = file_hash(receipts_path)

    scores = [r['score'] for r in ordered]
    fams = [r['family'] for r in ordered]
    opp_fams = [r['opp_family'] for r in ordered]
    ci_two_way = two_way_family_bootstrap_ci(scores, fams, opp_fams, seed=2026120150 + len(scores))
    ci_learner = family_bootstrap_ci(scores, fams, seed=2026120150 + len(scores))
    s_times = [t for r in ordered for t in r['search_times']]
    a_times = [t for r in ordered for t in r['all_times']]
    tot_searched = sum(r['searched_turns'] for r in ordered)
    tot_moves = sum(r['move_turns'] for r in ordered)
    tot_overrides = sum(r['overrides'] for r in ordered)
    tot_timeouts = sum(r['timeouts'] for r in ordered)
    tot_fallbacks = sum(r['fallbacks'] for r in ordered)
    tot_rejections = sum(r['rejections'] for r in ordered)
    fb_counter: Counter[str] = Counter()
    for r in ordered:
        fb_counter.update(r['fallback_reasons'])

    return {
        **ci_two_way,
        'ci_method': 'two_way_family_cluster_bootstrap',
        'learner_family_ci': ci_learner,
        'elo_delta': elo_delta(ci_two_way['mean']),
        'scores': scores,
        'total_games': len(ordered),
        'terminal_games': sum(1 for r in ordered if r['terminal']),
        'wins': sum(1 for s in scores if s == 1.0),
        'draws': sum(1 for s in scores if s == 0.5),
        'losses': sum(1 for s in scores if s == 0.0),
        'rejections': tot_rejections,
        'searched_turns': tot_searched,
        'move_turns': tot_moves,
        'overrides': tot_overrides,
        'timeouts': tot_timeouts,
        'fallbacks': tot_fallbacks,
        'fallback_reasons': dict(fb_counter),
        'override_rate': tot_overrides / max(1, tot_searched),
        'timeout_rate': tot_timeouts / max(1, tot_moves),
        'fallback_rate': tot_fallbacks / max(1, tot_moves),
        'search_p50_ms': float(np.quantile(s_times, 0.50)) if s_times else 0.0,
        'search_p95_ms': float(np.quantile(s_times, 0.95)) if s_times else 0.0,
        'search_p99_ms': float(np.quantile(s_times, 0.99)) if s_times else 0.0,
        'all_p95_ms': float(np.quantile(a_times, 0.95)) if a_times else 0.0,
        'receipts_file': str(receipts_path) if receipts_path else None,
        'receipts_sha256': receipts_sha256,
        'wall_seconds': time.perf_counter() - t0,
    }


def make_training_sweep_specs(corpora, n_pairs: int = 40, seed: int = 2026120160) -> list[dict]:
    """Build mirrored OTS game specs strictly from the 921 training teams (0 eval family exposure)."""
    roster_packed = set(json.loads(ROSTER_921.read_text(encoding='utf-8'))['packed_teams'])
    corpus = corpora['train']
    train_ids = [tid for tid in corpus.team_ids if corpus.team(tid)['packed_team'] in roster_packed]
    rng = np.random.default_rng(seed)
    specs = []
    for p_idx in range(n_pairs):
        i, j = rng.choice(len(train_ids), size=2, replace=False)
        t0, t1 = train_ids[int(i)], train_ids[int(j)]
        p0, p1 = [int(x) for x in rng.permutation(6)], [int(x) for x in rng.permutation(6)]
        rt0 = [corpus.runtime_team(t0)[k] for k in p0]
        rt1 = [corpus.runtime_team(t1)[k] for k in p1]
        g_seed = [int(x) for x in rng.integers(1, 65535, size=4)]
        ps = [int(rng.integers(1, 1 << 30)), int(rng.integers(1, 1 << 30))]
        f0 = corpus.team(t0)['family_id']
        f1 = corpus.team(t1)['family_id']
        # Mirrored pair: learner plays team t0 on P1, then team t0 on P2!
        specs.append({
            'gid': f'tr-{p_idx}-0', 'pair_id': p_idx, 'family': f0, 'opp_family': f1, 'learner_side': 0,
            'team_ids': [t0, t1], 'permutations': [p0, p1],
            'teams_rt': [rt0, rt1], 'seed': g_seed, 'policy_seeds': ps, 'search_seed': 100000 + p_idx * 2,
        })
        specs.append({
            'gid': f'tr-{p_idx}-1', 'pair_id': p_idx, 'family': f0, 'opp_family': f1, 'learner_side': 1,
            'team_ids': [t1, t0], 'permutations': [p1, p0],
            'teams_rt': [rt1, rt0], 'seed': g_seed, 'policy_seeds': [ps[1], ps[0]], 'search_seed': 100000 + p_idx * 2 + 1,
        })
    return specs


def make_disjoint_55_specs(final_corpus, final_teams, m6_plan, *, rotations: int = 2) -> list[dict]:
    """Build mirrored OTS specs on the 55 training-disjoint M6 families using exact M6 OTS rows."""
    tids = final_teams['ids']
    # Extract OTS rows from M6 heuristic schedule (seed 2026103001 has 660 OTS rows = 3 rotations of 220!)
    ots_rows = [r for r in m6_plan['rows']['heuristic']['2026103001'] if r['mode'] == 'ots'][:rotations * 220]
    specs = []
    for idx, r in enumerate(ots_rows):
        teams_rt = [[final_corpus.runtime_team(tids[ti])[p] for p in perm]
                    for ti, perm in zip(r['teams'], r['permutations'], strict=True)]
        ls = r['learner_side']
        fam = final_teams['families'][tids[r['teams'][ls]]]
        opp_fam = final_teams['families'][tids[r['teams'][1 - ls]]]
        specs.append({
            'gid': f'm6ots-{idx}', 'pair_id': idx // 2, 'family': fam, 'opp_family': opp_fam, 'learner_side': ls,
            'team_ids': [tids[r['teams'][0]], tids[r['teams'][1]]],
            'permutations': r['permutations'],
            'teams_rt': teams_rt, 'seed': r['seed'], 'policy_seeds': r['policy_seeds'],
            'search_seed': 500000 + idx * 17, 'm6_row_id': r['id'],
        })
    return specs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('sweep', 'eval'), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--sweep-pairs', type=int, default=40)
    p.add_argument('--eval-rotations', type=int, default=2, help='220 OTS games per rotation (2 -> 440 games)')
    # Frozen config flags for --mode eval
    p.add_argument('--k', type=int, default=6)
    p.add_argument('--worlds', type=int, default=2)
    p.add_argument('--chance', type=int, default=2)
    p.add_argument('--alpha', type=float, default=0.3)
    p.add_argument('--select-mode', choices=('argmax', 'sample'), default='argmax')
    p.add_argument('--min-uncertainty', type=float, default=0.0)
    p.add_argument('--deadline-ms', type=float, default=4000.0)
    p.add_argument('--sweep-report', type=Path, default=None)
    args = p.parse_args()

    started = time.perf_counter()
    out = fresh_output(args.out)
    out.mkdir(parents=True)

    parent, dex, corpora, work, _ = settings()
    build = archive.manifest(archive.checked(work['build']))
    engine_root = Path(build['engine_root'])
    pk = load_pikapro()
    from pikapro.rl import VecEnv

    m6_plan = archive.strict_json(M6_PLAN)
    p3_plan = archive.strict_json(PANEL03_PLAN)
    final_corpus, final_teams = final_panel(archive.checked(m6_plan['inputs']['exposure']), work, p3_plan)

    probe_pair = (final_corpus.team(final_teams['ids'][0])['packed_team'],
                  final_corpus.team(final_teams['ids'][1])['packed_team'])
    probe = VecEnv(FORMAT, n=1, teams=(probe_pair,), threads=1, masks='joint', opponent='external')
    layout = SlotObservation.from_columns(probe.observation['columns'])
    slot_size = pk.ActionSpace(FORMAT).slot_size
    del probe

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, ckpt_meta, _ = load_cluster_model(W256_CKPT, pk, layout, slot_size, device)
    model_h = hashlib.sha256()
    for k in sorted(model.state_dict()):
        t = model.state_dict()[k].detach().cpu().contiguous()
        model_h.update(k.encode('utf-8'))
        model_h.update(t.numpy().tobytes())
    model_sha256 = model_h.hexdigest()
    ckpt_file_sha256 = file_hash(W256_CKPT)
    prior = build_training_point_prior(ROSTER_921, CORPUS_TRAIN)
    sp_map = Species(dex)

    if args.mode == 'sweep':
        specs = make_training_sweep_specs(corpora, n_pairs=args.sweep_pairs)
        print(f'=== M5 TRAINING-FAMILY SWEEP ({len(specs)} mirrored OTS games/arm, {args.workers} workers) ===', flush=True)
        arms = []

        # 0. Control: Policy-Greedy vs Policy-Sampled (separates greedy decoding from search!)
        res_gs = run_parallel_match(specs, engine_root, pk, model, layout, device, prior, sp_map,
                                    None, 'greedy', 'sample', dex, workers=args.workers)
        arms.append({'name': 'control_greedy_vs_sampled', 'opp': 'sample', 'config': None, **{k: v for k, v in res_gs.items() if k != 'scores'}})
        print(f'  control greedy vs sampled  : {100*res_gs["mean"]:5.1f}% [{100*res_gs["lower95"]:4.1f}-{100*res_gs["upper95"]:4.1f}%] '
              f'(Elo {res_gs["elo_delta"]:+4.0f}, {res_gs["wall_seconds"]:.1f}s)', flush=True)

        # 1. Sweep solver blend alpha + select_mode vs Policy-Greedy (strictest policy-only control!)
        sweep_configs = [
            ('alpha0.0_K6_W2_C2', SearchConfig(top_k_row=6, top_k_col=6, n_worlds=2, chance_draws=2, worst_case_weight=0.0, select_mode='argmax', deadline_ms=5000.0)),
            ('alpha0.3_K6_W2_C2', SearchConfig(top_k_row=6, top_k_col=6, n_worlds=2, chance_draws=2, worst_case_weight=0.3, select_mode='argmax', deadline_ms=5000.0)),
            ('alpha0.3_sample_K6_W2_C2', SearchConfig(top_k_row=6, top_k_col=6, n_worlds=2, chance_draws=2, worst_case_weight=0.3, select_mode='sample', deadline_ms=5000.0)),
            ('alpha0.7_K6_W2_C2', SearchConfig(top_k_row=6, top_k_col=6, n_worlds=2, chance_draws=2, worst_case_weight=0.7, select_mode='argmax', deadline_ms=5000.0)),
            ('alpha1.0_K6_W2_C2', SearchConfig(top_k_row=6, top_k_col=6, n_worlds=2, chance_draws=2, worst_case_weight=1.0, select_mode='argmax', deadline_ms=5000.0)),
            # 2. Vary action-menu coverage K independently
            ('alpha0.3_K4_W2_C2', SearchConfig(top_k_row=4, top_k_col=4, n_worlds=2, chance_draws=2, worst_case_weight=0.3, select_mode='argmax', deadline_ms=5000.0)),
            ('alpha0.3_K8_W2_C2', SearchConfig(top_k_row=8, top_k_col=8, n_worlds=2, chance_draws=2, worst_case_weight=0.3, select_mode='argmax', deadline_ms=5000.0)),
            # 3. Vary worlds W and chance draws C independently
            ('alpha0.3_K6_W1_C1', SearchConfig(top_k_row=6, top_k_col=6, n_worlds=1, chance_draws=1, worst_case_weight=0.3, select_mode='argmax', deadline_ms=5000.0)),
            ('alpha0.3_K6_W2_C1', SearchConfig(top_k_row=6, top_k_col=6, n_worlds=2, chance_draws=1, worst_case_weight=0.3, select_mode='argmax', deadline_ms=5000.0)),
            ('alpha0.3_K6_W4_C2', SearchConfig(top_k_row=6, top_k_col=6, n_worlds=4, chance_draws=2, worst_case_weight=0.3, select_mode='argmax', deadline_ms=8000.0)),
            # 4. Uncertainty-gated fast budget (skip move turns where top1 >= 0.90)
            ('alpha0.3_K6_W2_C2_gate10', SearchConfig(top_k_row=6, top_k_col=6, n_worlds=2, chance_draws=2, worst_case_weight=0.3, select_mode='argmax', min_uncertainty=0.10, deadline_ms=5000.0)),
        ]
        for name, scfg in sweep_configs:
            res = run_parallel_match(specs, engine_root, pk, model, layout, device, prior, sp_map,
                                     scfg, 'search', 'greedy', dex, workers=args.workers)
            arms.append({'name': name, 'opp': 'greedy', 'config': asdict(scfg), **{k: v for k, v in res.items() if k != 'scores'}})
            print(f'  {name:26s} vs greedy : {100*res["mean"]:5.1f}% [{100*res["lower95"]:4.1f}-{100*res["upper95"]:4.1f}%] '
                  f'Elo {res["elo_delta"]:+4.0f} | p50={res["search_p50_ms"]:4.0f}ms p95={res["search_p95_ms"]:4.0f}ms '
                  f'ovr={100*res["override_rate"]:4.1f}% to={100*res["timeout_rate"]:3.1f}% ({res["wall_seconds"]:.1f}s)', flush=True)

        report = {
            'schema': 'm5-search-training-sweep-v1',
            'n_games_per_arm': len(specs),
            'arms': arms,
            'wall_seconds': time.perf_counter() - started,
        }
        write_json(out / 'sweep-report.json', report)
        print(f'SWEEP COMPLETE in {report["wall_seconds"]:.1f}s -> {out / "sweep-report.json"}', flush=True)
        return

    # =========================================================================
    # MODE = EVAL: PREDECLARED TRAINING-DISJOINT DEVELOPMENT EVALUATION + REPLAYS
    # =========================================================================
    scfg = SearchConfig(
        top_k_row=args.k, top_k_col=args.k, n_worlds=args.worlds, chance_draws=args.chance,
        worst_case_weight=args.alpha, select_mode=args.select_mode,
        min_uncertainty=args.min_uncertainty, deadline_ms=args.deadline_ms,
    )
    config_sha256 = hashlib.sha256(json.dumps(asdict(scfg), sort_keys=True).encode('utf-8')).hexdigest()
    receipts_dir = out / 'receipts'
    specs_h2h = make_disjoint_55_specs(final_corpus, final_teams, m6_plan, rotations=args.eval_rotations)
    specs_heur = make_disjoint_55_specs(final_corpus, final_teams, m6_plan, rotations=1)  # 220 mirrored OTS games

    print(f'=== M5 DEVELOPMENT EVAL (55 training-disjoint families, OTS) ===', flush=True)
    print(f'Frozen SearchConfig ({config_sha256[:12]}): {asdict(scfg)}', flush=True)
    print(f'Model SHA-256: {model_sha256}', flush=True)

    # 1. Control on same 55-family schedule: Policy-Greedy vs Policy-Sampled
    r_ctrl = run_parallel_match(
        specs_h2h, engine_root, pk, model, layout, device, prior, sp_map,
        None, 'greedy', 'sample', dex, workers=args.workers,
        receipts_path=receipts_dir / 'control_greedy_vs_sampled.jsonl',
        model_sha256=model_sha256, config_sha256='policy_only',
    )
    print(f'  Control Policy-Greedy vs Policy-Sampled ({len(specs_h2h)}g): {100*r_ctrl["mean"]:.2f}% '
          f'[{100*r_ctrl["lower95"]:.2f}-{100*r_ctrl["upper95"]:.2f}%] (Elo {r_ctrl["elo_delta"]:+.1f}) '
          f'rej={r_ctrl["rejections"]}', flush=True)

    # 2. Primary Gate A: Search vs EXACT SAME CHECKPOINT Policy-Sampled
    r_vs_sample = run_parallel_match(
        specs_h2h, engine_root, pk, model, layout, device, prior, sp_map,
        scfg, 'search', 'sample', dex, workers=args.workers,
        receipts_path=receipts_dir / 'search_vs_policy_sampled.jsonl',
        model_sha256=model_sha256, config_sha256=config_sha256,
    )
    print(f'  Search vs Policy-Sampled ({len(specs_h2h)}g): {100*r_vs_sample["mean"]:.2f}% '
          f'[{100*r_vs_sample["lower95"]:.2f}-{100*r_vs_sample["upper95"]:.2f}%] (Elo {r_vs_sample["elo_delta"]:+.1f}) '
          f'p95={r_vs_sample["search_p95_ms"]:.0f}ms p99={r_vs_sample["search_p99_ms"]:.0f}ms '
          f'ovr={100*r_vs_sample["override_rate"]:.1f}% to={100*r_vs_sample["timeout_rate"]:.2f}% '
          f'fb={100*r_vs_sample["fallback_rate"]:.2f}% rej={r_vs_sample["rejections"]}', flush=True)

    # 3. Primary Gate B: Search vs EXACT SAME CHECKPOINT Policy-Greedy
    r_vs_greedy = run_parallel_match(
        specs_h2h, engine_root, pk, model, layout, device, prior, sp_map,
        scfg, 'search', 'greedy', dex, workers=args.workers,
        receipts_path=receipts_dir / 'search_vs_policy_greedy.jsonl',
        model_sha256=model_sha256, config_sha256=config_sha256,
    )
    print(f'  Search vs Policy-Greedy  ({len(specs_h2h)}g): {100*r_vs_greedy["mean"]:.2f}% '
          f'[{100*r_vs_greedy["lower95"]:.2f}-{100*r_vs_greedy["upper95"]:.2f}%] (Elo {r_vs_greedy["elo_delta"]:+.1f}) '
          f'p95={r_vs_greedy["search_p95_ms"]:.0f}ms p99={r_vs_greedy["search_p99_ms"]:.0f}ms '
          f'ovr={100*r_vs_greedy["override_rate"]:.1f}% to={100*r_vs_greedy["timeout_rate"]:.2f}% '
          f'fb={100*r_vs_greedy["fallback_rate"]:.2f}% rej={r_vs_greedy["rejections"]}', flush=True)

    # 4. Matched External Check: Search vs Original Heuristic (220 OTS games) + Policy-Greedy vs Heuristic on same 220 games!
    r_heur_search = run_parallel_match(
        specs_heur, engine_root, pk, model, layout, device, prior, sp_map,
        scfg, 'search', 'heuristic', dex, workers=args.workers,
        receipts_path=receipts_dir / 'search_vs_heuristic_ots.jsonl',
        model_sha256=model_sha256, config_sha256=config_sha256,
    )
    r_heur_greedy = run_parallel_match(
        specs_heur, engine_root, pk, model, layout, device, prior, sp_map,
        None, 'greedy', 'heuristic', dex, workers=args.workers,
        receipts_path=receipts_dir / 'greedy_vs_heuristic_ots.jsonl',
        model_sha256=model_sha256, config_sha256='policy_only',
    )
    diff_heur = [a - b for a, b in zip(r_heur_search['scores'], r_heur_greedy['scores'], strict=True)]
    ci_heur_diff = two_way_family_bootstrap_ci(
        diff_heur, [sp['family'] for sp in specs_heur], [sp['opp_family'] for sp in specs_heur], seed=2026120199,
    )
    ci_heur_diff['learner_family_ci'] = family_bootstrap_ci(diff_heur, [sp['family'] for sp in specs_heur], seed=2026120199)
    print(f'  vs Heuristic (220g OTS): Search={100*r_heur_search["mean"]:.2f}% [{100*r_heur_search["lower95"]:.1f}-{100*r_heur_search["upper95"]:.1f}%] '
          f'| Policy-Greedy={100*r_heur_greedy["mean"]:.2f}% | paired={100*ci_heur_diff["mean"]:+.2f}pp '
          f'[{100*ci_heur_diff["lower95"]:+.2f}, {100*ci_heur_diff["upper95"]:+.2f}] '
          f'rej={r_heur_search["rejections"]}/{r_heur_greedy["rejections"]}', flush=True)

    # 5. Export 8 Annotated Playable Pokémon Showdown HTML Replays!
    print('=== Generating 8 Annotated Showdown HTML Replays ===', flush=True)
    replays_dir = out / 'replays'
    replays_dir.mkdir()
    locked = LockedModel(model)
    searcher = SlotV2MatrixSearcher(locked, layout, pk, prior, sp_map, scfg, device=device)
    gallery = []
    replay_targets = [
        ('greedy', 1.0, 'Search vs Policy-Greedy (OTS Win)'),
        ('greedy', 1.0, 'Search vs Policy-Greedy (OTS Win #2)'),
        ('greedy', 0.0, 'Search vs Policy-Greedy (OTS Loss)'),
        ('sample', 1.0, 'Search vs Policy-Sampled (OTS Win)'),
        ('sample', 1.0, 'Search vs Policy-Sampled (OTS Win #2)'),
        ('sample', 0.0, 'Search vs Policy-Sampled (OTS Loss)'),
        ('heuristic', 1.0, 'Search vs Original Heuristic (OTS Win)'),
        ('heuristic', 0.0, 'Search vs Original Heuristic (OTS Loss)'),
    ]
    used_gids = set()
    live_uncontended_ms = []
    with SearchBridge(engine_root) as bridge:
        for r_idx, (opp_mode, want_sc, desc) in enumerate(replay_targets, start=1):
            chosen = None
            fallback = None
            attempts = 0
            for sp in specs_h2h:
                if sp['gid'] in used_gids:
                    continue
                attempts += 1
                sp_copy = dict(sp, gid=f'rep-{r_idx}-{sp["gid"]}')
                res = play_one_game(bridge, pk, locked, layout, device, searcher, 'search', opp_mode, dex, sp_copy, capture_log=True)
                live_uncontended_ms.extend(res['search_times'])
                if fallback is None:
                    fallback = (sp, res)
                # Prefer games where search actually overrode at least 1 turn!
                if res['score'] == want_sc and (res['overrides'] >= 1 or attempts >= 10):
                    chosen = (sp, res)
                    used_gids.add(sp['gid'])
                    break
                if attempts >= 24:
                    chosen = fallback
                    used_gids.add(fallback[0]['gid'])
                    break
            sp, res = chosen
            ls = sp['learner_side']
            opp_label = {'greedy': 'w256-PolicyGreedy', 'sample': 'w256-PolicySampled', 'heuristic': 'Heuristic'}[opp_mode]
            p1_name = 'w256-MatrixSearch' if ls == 0 else opp_label
            p2_name = 'w256-MatrixSearch' if ls == 1 else opp_label
            raw_log = res['log_data']['log']
            turns = res['log_data']['turn']
            log = (raw_log.replace('|player|p1|Player 1|', f'|player|p1|{p1_name}|')
                          .replace('|player|p2|Player 2|', f'|player|p2|{p2_name}|')
                          .replace('|win|Player 1', f'|win|{p1_name}')
                          .replace('|win|Player 2', f'|win|{p2_name}'))
            outcome = 'WIN' if res['score'] == 1.0 else ('DRAW' if res['score'] == 0.5 else 'LOSS')
            fname = f'{r_idx:02d}_search_vs_{opp_mode}_ots_{outcome.lower()}.html'
            t0_sp = ', '.join(m['species'] for m in sp['teams_rt'][0])
            t1_sp = ', '.join(m['species'] for m in sp['teams_rt'][1])
            title = f'Replay {r_idx:02d}: w256 Matrix Search vs {opp_label} (OTS, {outcome})'
            subtitle = f'Turns: {turns} · Searched: {res["searched_turns"]} turns · Policy Overrides: {res["overrides"]} · P1 ({p1_name}): {t0_sp} | P2 ({p2_name}): {t1_sp}'

            ann_rows = '\n'.join(
                f'<tr style="{"background:#1f2b22;" if a["overrode"] else ""}">'
                f'<td>Step {a["turn"]}</td><td><code>{html.escape(a["policy_top1"])}</code> ({100*a["policy_prob"]:.0f}%)</td>'
                f'<td><code>{html.escape(a["chosen"])}</code> {"<strong>[OVERRIDE]</strong>" if a["overrode"] else ""}</td>'
                f'<td>{a["policy_val"]:+.3f} → <strong>{a["search_val"]:+.3f}</strong></td>'
                f'<td>{a["ms"]:.0f} ms ({a["n_cells"]} cells)</td></tr>'
                for a in res['annotations']
            )
            ann_block = (
                '<div class="wrapper" style="margin-top:20px;">'
                '<h3 style="margin-bottom:8px;">Turn-by-Turn Bayesian Matrix Search Decisions</h3>'
                '<table style="width:100%;border-collapse:collapse;font-size:13px;border:1px solid #2d3548;">'
                '<thead><tr style="background:#1e2330;"><th style="padding:8px;text-align:left;">Decision</th>'
                '<th style="padding:8px;text-align:left;">Policy Top-1 (Prior)</th>'
                '<th style="padding:8px;text-align:left;">Search Choice</th>'
                '<th style="padding:8px;text-align:left;">Critic → Search Value</th>'
                '<th style="padding:8px;text-align:left;">Latency</th></tr></thead>'
                f'<tbody>{ann_rows}</tbody></table></div>'
            )
            page = SHOWDOWN_REPLAY_HTML.format(
                title=html.escape(title),
                subtitle=html.escape(subtitle),
                log=log.replace('</script>', '<\\/script>'),
            ).replace('href="index.html"', 'href="../index.html"') + ann_block
            (replays_dir / fname).write_text(page, encoding='utf-8')
            gallery.append({
                'file': f'replays/{fname}', 'label': desc, 'opponent': opp_label,
                'outcome': outcome, 'turns': turns, 'learner_side': f'P{ls + 1}',
                'searched_turns': res['searched_turns'], 'overrides': res['overrides'],
                'p1_team': t0_sp, 'p2_team': t1_sp,
            })
            print(f'  Wrote replays/{fname} ({turns}t, {outcome}, {res["overrides"]} overrides)', flush=True)

    # Decision verdict under Milestone 5 rules (using two-way family cluster bounds + secondary non-regression)
    passed_vs_sample = r_vs_sample['lower95'] > 0.50
    passed_vs_greedy = r_vs_greedy['lower95'] > 0.50
    heur_non_regression = ci_heur_diff['lower95'] > -0.05
    latency_ok = r_vs_greedy['search_p95_ms'] <= args.deadline_ms and r_vs_greedy['timeout_rate'] < 0.01
    all_terminal = all(
        r['terminal_games'] == r['total_games']
        for r in (r_ctrl, r_vs_sample, r_vs_greedy, r_heur_search, r_heur_greedy)
    )
    verdict = 'PASS' if (passed_vs_sample and passed_vs_greedy and heur_non_regression and latency_ok and all_terminal) else 'MIXED_OR_FAIL'

    sweep_data = json.loads(args.sweep_report.read_text(encoding='utf-8')) if (args.sweep_report and args.sweep_report.exists()) else None
    critic_data = json.loads(CRITIC_GATE_REPORT.read_text(encoding='utf-8')) if CRITIC_GATE_REPORT.exists() else None

    full_report = {
        'schema': 'm5-w256-search-eval-v2-audited',
        'verdict': verdict,
        'format_id': REGULATION.doubles_format,
        'engine_root': str(engine_root),
        'checkpoint': str(W256_CKPT),
        'checkpoint_file_sha256': ckpt_file_sha256,
        'model_sha256': model_sha256,
        'config_sha256': config_sha256,
        'gates': {
            'vs_sample_lb_gt_50': passed_vs_sample,
            'vs_greedy_lb_gt_50': passed_vs_greedy,
            'heuristic_non_regression_gt_neg5pp': heur_non_regression,
            'latency_and_timeout_ok': latency_ok,
            'all_games_terminal': all_terminal,
        },
        'frozen_config': asdict(scfg),
        'control_greedy_vs_sampled': {k: v for k, v in r_ctrl.items() if k != 'scores'},
        'search_vs_policy_sampled': {k: v for k, v in r_vs_sample.items() if k != 'scores'},
        'search_vs_policy_greedy': {k: v for k, v in r_vs_greedy.items() if k != 'scores'},
        'search_vs_heuristic_ots': {k: v for k, v in r_heur_search.items() if k != 'scores'},
        'greedy_vs_heuristic_ots': {k: v for k, v in r_heur_greedy.items() if k != 'scores'},
        'paired_heuristic_search_minus_greedy': ci_heur_diff,
        'total_games': sum(r['total_games'] for r in (r_ctrl, r_vs_sample, r_vs_greedy, r_heur_search, r_heur_greedy)),
        'total_terminal_games': sum(r['terminal_games'] for r in (r_ctrl, r_vs_sample, r_vs_greedy, r_heur_search, r_heur_greedy)),
        'total_rejections': sum(r['rejections'] for r in (r_ctrl, r_vs_sample, r_vs_greedy, r_heur_search, r_heur_greedy)),
        'live_uncontended_latency_ms': {
            'n_turns': len(live_uncontended_ms),
            'p50_ms': float(np.quantile(live_uncontended_ms, 0.50)) if live_uncontended_ms else 0.0,
            'p95_ms': float(np.quantile(live_uncontended_ms, 0.95)) if live_uncontended_ms else 0.0,
            'p99_ms': float(np.quantile(live_uncontended_ms, 0.99)) if live_uncontended_ms else 0.0,
        },
        'replays': gallery,
        'wall_seconds': time.perf_counter() - started,
    }
    write_json(out / 'report.json', full_report)

    # Render interactive HTML dashboard (`index.html`)
    sweep_rows_html = ''
    if sweep_data:
        sweep_rows_html = '\n'.join(
            f'<tr><td><code>{a["name"]}</code></td><td>vs {a["opp"]}</td>'
            f'<td><strong>{100*a["mean"]:.1f}%</strong> [{100*a["lower95"]:.1f}–{100*a["upper95"]:.1f}%]</td>'
            f'<td>{a["elo_delta"]:+.0f}</td><td>{a["search_p50_ms"]:.0f} / {a["search_p95_ms"]:.0f} ms</td>'
            f'<td>{100*a["override_rate"]:.1f}%</td><td>{100*a["timeout_rate"]:.1f}%</td></tr>'
            for a in sweep_data['arms']
        )

    rep_rows_html = '\n'.join(
        f'<tr><td><a href="{g["file"]}"><strong>{g["file"].split("/")[-1]}</strong></a></td>'
        f'<td>{html.escape(g["opponent"])}</td>'
        f'<td><strong style="color:{"#4ade80" if g["outcome"]=="WIN" else "#f87171"}">{g["outcome"]}</strong> ({g["learner_side"]})</td>'
        f'<td>{g["turns"]}</td><td>{g["overrides"]}/{g["searched_turns"]}</td>'
        f'<td class="sub">{html.escape(g["p1_team"])}</td><td class="sub">{html.escape(g["p2_team"])}</td></tr>'
        for g in gallery
    )

    index_html = f"""<!DOCTYPE html>
<meta charset="utf-8" />
<title>Milestone 5: Bayesian Matrix Search on w256_10m_seed0 — Human Eval &amp; Replays</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px auto; max-width: 1220px; background: #0f131a; color: #e8ecf3; padding: 0 18px 48px; line-height: 1.5; }}
  h1, h2 {{ margin-bottom: 6px; }}
  h2 {{ margin-top: 28px; border-bottom: 1px solid #263044; padding-bottom: 6px; }}
  p, .sub {{ color: #9aa8c2; font-size: 13px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(215px, 1fr)); gap: 12px; margin: 18px 0; }}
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
</style>

<h1>Milestone 5: Bayesian Simultaneous Matrix Search (<code>w256_10m_seed0</code>) — {verdict}</h1>
<p>Zero-leakage actor-visible OTS world sampling (<code>W={scfg.n_worlds}</code> worlds × <code>C={scfg.chance_draws}</code> chance draws × <code>K={scfg.top_k_row}×{scfg.top_k_col}</code> joint menus, Bayesian regret-matching <code>α={scfg.worst_case_weight}</code>) compared directly against the <strong>exact same frozen <code>w256_10m_seed0</code> checkpoint without search</strong> on 55 training-disjoint families on pinned Showdown.</p>

<div class="cards">
  <div class="card"><div class="k">Search vs Policy-Sampled</div><div class="v">{100*r_vs_sample["mean"]:.1f}%</div><div class="s">95% CI {100*r_vs_sample["lower95"]:.1f}–{100*r_vs_sample["upper95"]:.1f}% ({r_vs_sample["elo_delta"]:+.0f} Elo, {len(specs_h2h)}g)</div></div>
  <div class="card"><div class="k">Search vs Policy-Greedy</div><div class="v">{100*r_vs_greedy["mean"]:.1f}%</div><div class="s">95% CI {100*r_vs_greedy["lower95"]:.1f}–{100*r_vs_greedy["upper95"]:.1f}% ({r_vs_greedy["elo_delta"]:+.0f} Elo, {len(specs_h2h)}g)</div></div>
  <div class="card"><div class="k">Control: Greedy vs Sampled</div><div class="v">{100*r_ctrl["mean"]:.1f}%</div><div class="s">95% CI {100*r_ctrl["lower95"]:.1f}–{100*r_ctrl["upper95"]:.1f}% ({r_ctrl["elo_delta"]:+.0f} Elo)</div></div>
  <div class="card"><div class="k">Search vs Heuristic (OTS)</div><div class="v">{100*r_heur_search["mean"]:.1f}%</div><div class="s">Policy-Greedy: {100*r_heur_greedy["mean"]:.1f}% (paired {100*ci_heur_diff["mean"]:+.2f} pp)</div></div>
  <div class="card"><div class="k">Searched Turn Latency</div><div class="v">{r_vs_greedy["search_p95_ms"]:.0f} ms</div><div class="s">p95 · p50={r_vs_greedy["search_p50_ms"]:.0f}ms · p99={r_vs_greedy["search_p99_ms"]:.0f}ms · timeouts={100*r_vs_greedy["timeout_rate"]:.2f}%</div></div>
  <div class="card"><div class="k">Policy Override Rate</div><div class="v">{100*r_vs_greedy["override_rate"]:.1f}%</div><div class="s">Of searched move turns where search changed top-1 choice</div></div>
</div>

<h2>1. Predeclared Development Evaluation (55 Training-Disjoint Families, Pinned Showdown OTS)</h2>
<table>
  <thead><tr><th>Matchup (Games)</th><th>Win Rate (95% CI)</th><th>Elo Δ</th><th>p50 / p95 / p99 Search Latency</th><th>Overrides</th><th>Timeouts / Fallbacks</th></tr></thead>
  <tbody>
    <tr><td><strong>Search vs Policy-Sampled</strong> ({len(specs_h2h)}g)</td><td><strong>{100*r_vs_sample["mean"]:.2f}%</strong> [{100*r_vs_sample["lower95"]:.1f}–{100*r_vs_sample["upper95"]:.1f}%]</td><td>{r_vs_sample["elo_delta"]:+.1f}</td><td>{r_vs_sample["search_p50_ms"]:.0f} / {r_vs_sample["search_p95_ms"]:.0f} / {r_vs_sample["search_p99_ms"]:.0f} ms</td><td>{100*r_vs_sample["override_rate"]:.1f}%</td><td>{100*r_vs_sample["timeout_rate"]:.2f}% / {100*r_vs_sample["fallback_rate"]:.2f}%</td></tr>
    <tr><td><strong>Search vs Policy-Greedy</strong> ({len(specs_h2h)}g)</td><td><strong>{100*r_vs_greedy["mean"]:.2f}%</strong> [{100*r_vs_greedy["lower95"]:.1f}–{100*r_vs_greedy["upper95"]:.1f}%]</td><td>{r_vs_greedy["elo_delta"]:+.1f}</td><td>{r_vs_greedy["search_p50_ms"]:.0f} / {r_vs_greedy["search_p95_ms"]:.0f} / {r_vs_greedy["search_p99_ms"]:.0f} ms</td><td>{100*r_vs_greedy["override_rate"]:.1f}%</td><td>{100*r_vs_greedy["timeout_rate"]:.2f}% / {100*r_vs_greedy["fallback_rate"]:.2f}%</td></tr>
    <tr><td><strong>Control: Policy-Greedy vs Sampled</strong> ({len(specs_h2h)}g)</td><td><strong>{100*r_ctrl["mean"]:.2f}%</strong> [{100*r_ctrl["lower95"]:.1f}–{100*r_ctrl["upper95"]:.1f}%]</td><td>{r_ctrl["elo_delta"]:+.1f}</td><td>— (policy only, p95={r_ctrl["all_p95_ms"]:.1f} ms)</td><td>—</td><td>0.00% / 0.00%</td></tr>
    <tr><td><strong>Search vs Original Heuristic</strong> ({len(specs_heur)}g)</td><td><strong>{100*r_heur_search["mean"]:.2f}%</strong> [{100*r_heur_search["lower95"]:.1f}–{100*r_heur_search["upper95"]:.1f}%]</td><td>—</td><td>{r_heur_search["search_p50_ms"]:.0f} / {r_heur_search["search_p95_ms"]:.0f} / {r_heur_search["search_p99_ms"]:.0f} ms</td><td>{100*r_heur_search["override_rate"]:.1f}%</td><td>{100*r_heur_search["timeout_rate"]:.2f}% / {100*r_heur_search["fallback_rate"]:.2f}%</td></tr>
    <tr><td><strong>Policy-Greedy vs Original Heuristic</strong> ({len(specs_heur)}g)</td><td><strong>{100*r_heur_greedy["mean"]:.2f}%</strong> [{100*r_heur_greedy["lower95"]:.1f}–{100*r_heur_greedy["upper95"]:.1f}%]</td><td>—</td><td>— (paired Search − Greedy: {100*ci_heur_diff["mean"]:+.2f} pp)</td><td>—</td><td>0.00% / 0.00%</td></tr>
  </tbody>
</table>

{'<h2>2. Training-Family Ablation Sweep (Spent Training Teams Only)</h2><table><thead><tr><th>Config</th><th>Control</th><th>Win Rate (95% CI)</th><th>Elo Δ</th><th>p50 / p95 Latency</th><th>Overrides</th><th>Timeouts</th></tr></thead><tbody>' + sweep_rows_html + '</tbody></table>' if sweep_rows_html else ''}

<h2>3. Watch Annotated Pokémon Showdown HTML Replays (8 Games)</h2>
<p>Each replay includes an embedded Pokémon Showdown viewer PLUS a turn-by-turn table highlighting where Bayesian matrix search overrode the base policy's top-1 move and the resulting value jump.</p>
<table>
  <thead><tr><th>Replay File</th><th>Opponent</th><th>Result</th><th>Turns</th><th>Overrides/Searched</th><th>P1 Team</th><th>P2 Team</th></tr></thead>
  <tbody>{rep_rows_html}</tbody>
</table>
"""
    (out / 'index.html').write_text(index_html, encoding='utf-8')
    print(f'EVAL COMPLETE ({verdict}) in {full_report["wall_seconds"]:.1f}s -> {out / "index.html"}', flush=True)


if __name__ == '__main__':
    main()
