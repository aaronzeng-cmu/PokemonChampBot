"""Unit, post-preview zero-leakage, and real deadline tests for Milestone 5 Bayesian matrix search."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import time

import numpy as np
import pytest
import torch

from config.regulation import REGULATION
from src.doubles.planning.matrix_game import solve_bayesian_matrix_game, solve_matrix_game
from src.doubles.selfplay.md_channel_session import (
    SLOT_SIZE,
    champions_vgc_action_table,
    champions_vgc_columns,
    open_channel_session,
)
from src.doubles.selfplay.native_slot_policy import SlotObservation
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2
from src.doubles.selfplay.common import ROOT, showdown_engine_root
from src.doubles.selfplay.slot_v2_search import (
    SearchBridge,
    SearchConfig,
    SlotV2MatrixSearcher,
    build_roster_point_prior,
    default_training_point_prior,
    Species,
)


W256_CKPT = ROOT / 'cluster_artifacts/md_tranche_v2_5m_85md_seed0/final.pt'
if not W256_CKPT.exists():
    W256_CKPT = ROOT / 'cluster_artifacts/w256_10m_seed0/final.pt'
MD_ROSTER_V2 = ROOT / 'data/reg_md/md_train_roster_v2.json'
MD_MANIFEST = ROOT / 'data/reg_md/showdown_fa76963_manifest.json'
MD_DEX = ROOT / 'data/reg_md/showdown_dex_fa76963.json'
MD_DEV_POOL = ROOT / 'data/reg_md/md_dev_pool_v1.json'


class _MiniPoolCorpus:
    def __init__(self, teams: list[dict]):
        self._by_id = {t['team_id']: t for t in teams}
        self.team_ids = [t['team_id'] for t in teams]

    def runtime_team(self, tid: str):
        return self._by_id[tid]['runtime_team']


def _load_search_fixture():
    manifest = json.loads(MD_MANIFEST.read_text(encoding='utf-8'))
    er = Path(manifest['engine_root'])
    engine_root = er if er.is_absolute() else (ROOT / er).resolve()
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
    pool_data = json.loads(MD_DEV_POOL.read_text(encoding='utf-8'))
    corpus = _MiniPoolCorpus(pool_data['teams'])
    # Pick one carryover and one M-D newcomer team (e.g. Heatran / DozoGiri) for search invariance testing
    t0_id, t1_id = corpus.team_ids[0], corpus.team_ids[12]

    layout = SlotObservation.from_columns(champions_vgc_columns())
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    loaded = torch.load(W256_CKPT, weights_only=True, map_location='cpu')
    mcfg = loaded['config']
    model = NativeSlotPolicyV2(
        layout, champions_vgc_action_table(), SLOT_SIZE,
        width=int(mcfg['width']), cond_dim=int(mcfg['cond_dim']),
    ).to(device).eval()
    model.load_state_dict(loaded['model'], strict=True)
    prior = default_training_point_prior()
    sp_map = Species(dex_for_species)
    return engine_root, None, model, layout, prior, sp_map, corpus, t0_id, t1_id, device


def _setup_turn1(bridge: SearchBridge, tag: str, t0_rt, t1_rt, *, alt_reserves: bool = False, swap_reserves: bool = False):
    fmt = REGULATION.doubles_format
    views = bridge.call({
        'op': 'reset', 'id': tag,
        'config': {'format_id': fmt, 'teams': [t0_rt, t1_rt], 'seed': [11, 22, 33, 44], 'information_mode': 'ots'},
    })['views']
    p0_order = views[0]['request']['preview_orders'][0]
    p1_orders = views[1]['request']['preview_orders']
    base_p1 = p1_orders[0]
    if alt_reserves:
        p1_order = next(o for o in p1_orders if o[:2] == base_p1[:2] and set(o[2:]).isdisjoint(base_p1[2:]))
    elif swap_reserves:
        p1_order = [base_p1[0], base_p1[1], base_p1[3], base_p1[2]]
    else:
        p1_order = base_p1
    step = bridge.call({'op': 'step', 'id': tag, 'choices': [
        {'decision_id': views[0]['request']['decision_id'], 'order': p0_order},
        {'decision_id': views[1]['request']['decision_id'], 'order': p1_order},
    ]})
    assert step['accepted']
    return step


def _run_choose(bridge: SearchBridge, tag: str, searcher: SlotV2MatrixSearcher, device: str, *, seed: int = 777):
    fmt = REGULATION.doubles_format
    pkt = bridge.call({'op': 'player_channel', 'id': tag, 'side': 0, 'cursor': 0})
    ch = open_channel_session(fmt, masks='joint', username='p1', team=pkt['own_team'])
    ch.feed_many(pkt['lines'])
    ch.feed('|request|' + json.dumps(pkt['request'], separators=(',', ':')))
    gen = torch.Generator(device=device).manual_seed(1234)
    res = searcher.choose(bridge, tag, 0, ch, list(pkt['lines']), pkt['own_team'],
                          pkt['commands'], pkt['phase'], mode='ots', seed=seed, torch_gen=gen)
    return pkt, res


def test_search_bridge_discards_reply_that_arrives_after_timeout(caplog):
    pool_path = ROOT / 'data' / REGULATION.slug / f'{REGULATION.compact}_dev_pool_v1.json'
    teams = json.loads(pool_path.read_text(encoding='utf-8'))['teams']
    with SearchBridge(showdown_engine_root()) as bridge:
        # Warm up the process so the short timeout measures the stall, not Node startup.
        assert bridge.call({'op': 'test_stall'}) == {'stalled': True}
        with pytest.raises(TimeoutError, match='test_stall exceeded'):
            bridge.call({'op': 'test_stall', 'delay_ms': 200}, timeout=0.02)

        reset = bridge.call({
            'op': 'reset', 'id': 'after-timeout',
            'config': {
                'format_id': REGULATION.doubles_format,
                'teams': [team['runtime_team'] for team in teams[:2]],
                'seed': [11, 22, 33, 44],
                'information_mode': 'ots',
            },
        }, timeout=5)
        assert [view['request']['phase'] for view in reset['views']] == ['preview', 'preview']
        assert bridge.call({'op': 'close', 'id': 'after-timeout'}) == {'closed': True}
    assert 'Discarding SearchBridge reply' in caplog.text


def test_bayesian_matrix_game_matches_single_world_and_converges():
    rng = np.random.default_rng(42)
    A = rng.uniform(-0.8, 0.8, size=(5, 4))
    prior = np.array([0.4, 0.3, 0.2, 0.1])
    for alpha in (1.0, 0.5, 0.25):
        s1 = solve_matrix_game(A, worst_case_weight=alpha, opponent_prior=prior, tolerance=1e-2)
        s2 = solve_bayesian_matrix_game([A], opponent_priors=[prior], worst_case_weight=alpha, tolerance=1e-2)
        assert s2.converged
        assert np.allclose(s1.row_strategy, s2.row_strategy, atol=1e-6)
        assert np.allclose(s1.column_strategy, s2.world_column_strategies[0], atol=1e-6)
        assert abs(s1.value - s2.value) < 1e-6
        assert abs(s1.duality_gap - s2.duality_gap) < 1e-6

    W_mats = [
        np.array([[0.8, -0.6, 0.1], [-0.4, 0.7, 0.0], [0.2, 0.2, 0.2]]),
        np.array([[-0.5, 0.9], [0.6, -0.7], [0.1, 0.1]]),
        np.array([[0.3, -0.2, 0.5, -0.4], [-0.1, 0.4, -0.3, 0.6], [0.15, 0.15, 0.15, 0.15]]),
    ]
    sol = solve_bayesian_matrix_game(W_mats, worst_case_weight=1.0, tolerance=5e-3, max_iterations=20000)
    assert sol.converged
    assert sol.duality_gap <= 5e-3
    assert sol.lower_bound - 1e-6 <= sol.value <= sol.upper_bound + 1e-6
    assert abs(sum(sol.row_strategy) - 1.0) < 1e-9

    priors = [np.array([0.5, 0.3, 0.2]), np.array([0.7, 0.3]), np.array([0.25, 0.25, 0.25, 0.25])]
    sol0 = solve_bayesian_matrix_game(W_mats, opponent_priors=priors, worst_case_weight=0.0)
    exp_vals = sum((W_mats[w] @ priors[w]) / 3.0 for w in range(3))
    assert int(np.argmax(sol0.row_strategy)) == int(np.argmax(exp_vals))
    assert abs(sol0.value - float(exp_vals.max())) < 1e-9


@pytest.mark.skipif(not MD_ROSTER_V2.exists(), reason='Requires M-D training roster v2')
def test_default_training_point_prior_covers_md_newcomers():
    prior = build_roster_point_prior(MD_ROSTER_V2, dex_path=MD_DEX)
    assert len(prior.all) >= 8000
    for sp in ('Heatran', 'Regice', 'Latios', 'Tatsugiri-Droopy', 'Indeedee-F'):
        assert prior.by_species.get(sp) or prior.by_species_norm.get(prior._norm(sp)), f'Missing {sp}'
    # Verify exact zero overlap with dev pool packed teams
    roster_packed = set(json.loads(MD_ROSTER_V2.read_text(encoding='utf-8'))['packed_teams'])
    dev_teams = json.loads(MD_DEV_POOL.read_text(encoding='utf-8'))['teams']
    dev_packed = {t['packed_team'] for t in dev_teams if 'packed_team' in t}
    assert roster_packed.isdisjoint(dev_packed)


@pytest.mark.skipif(not (W256_CKPT.exists() and MD_ROSTER_V2.exists()), reason='Requires checkpoint and roster')
def test_post_preview_hidden_state_invariance_suite():
    """Verify identical search distributions under identical visible inputs across ALL 5 hidden-state classes:
    1. Hidden EVs + disjoint unrevealed back-line
    2. Hidden unrevealed reserve slot order ([r2, r3] vs [r3, r2])
    3. Hidden sleep countdown timer (time=1 vs time=4 — exact Dec 1 audit counterexample!)
    4. Hidden confusion countdown timer (time=2 vs time=5)
    5. Hidden move restrictions/PP and HP rounding at identical public HP percentage
    """
    engine_root, pk, model, layout, prior, sp_map, corpus, t0_id, t1_id, device = _load_search_fixture()
    t0_rt = copy.deepcopy(corpus.runtime_team(t0_id))
    t1_a = copy.deepcopy(corpus.runtime_team(t1_id))
    t1_b = copy.deepcopy(corpus.runtime_team(t1_id))
    for s in t1_b:
        s['points'] = {'hp': 32, 'atk': 0, 'def': 32, 'spa': 0, 'spd': 2, 'spe': 0}

    cfg = SearchConfig(top_k_row=4, top_k_col=4, n_worlds=2, chance_draws=2, worst_case_weight=0.3, deadline_ms=10000.0)
    searcher = SlotV2MatrixSearcher(model, layout, pk, prior, sp_map, cfg, device=device)

    with SearchBridge(engine_root) as bridge:
        # 1 & 2. EVs + disjoint reserves + swapped reserve order
        _setup_turn1(bridge, 'evA', t0_rt, t1_a)
        _setup_turn1(bridge, 'evB', t0_rt, t1_b, alt_reserves=True)
        _setup_turn1(bridge, 'ordC', t0_rt, t1_a, swap_reserves=True)
        pkt_a, res_a = _run_choose(bridge, 'evA', searcher, device)
        pkt_b, res_b = _run_choose(bridge, 'evB', searcher, device)
        pkt_c, res_c = _run_choose(bridge, 'ordC', searcher, device)
        assert pkt_a['lines'] == pkt_b['lines'] == pkt_c['lines']
        for other in (res_b, res_c):
            assert res_a['command'] == other['command']
            assert np.allclose(res_a['row_strategy'], other['row_strategy'], atol=1e-6)
            assert abs(res_a['search_value'] - other['search_value']) < 1e-6

        # 3. Exact Dec 1 audit counterexample: private sleep countdown 1 vs 4
        _setup_turn1(bridge, 'slp1', t0_rt, t1_a)
        _setup_turn1(bridge, 'slp4', t0_rt, t1_a)
        bridge.call({'op': 'test_mutate_hidden', 'id': 'slp1', 'side': 1, 'slot': 0, 'sleep_time': 1})
        bridge.call({'op': 'test_mutate_hidden', 'id': 'slp4', 'side': 1, 'slot': 0, 'sleep_time': 4})
        p_s1, r_s1 = _run_choose(bridge, 'slp1', searcher, device)
        p_s4, r_s4 = _run_choose(bridge, 'slp4', searcher, device)
        assert p_s1 == p_s4
        assert r_s1['command'] == r_s4['command']
        assert np.allclose(r_s1['row_strategy'], r_s4['row_strategy'], atol=1e-6)
        assert abs(r_s1['search_value'] - r_s4['search_value']) < 1e-6

        # 4. Private confusion countdown 2 vs 5
        _setup_turn1(bridge, 'cnf2', t0_rt, t1_a)
        _setup_turn1(bridge, 'cnf5', t0_rt, t1_a)
        bridge.call({'op': 'test_mutate_hidden', 'id': 'cnf2', 'side': 1, 'slot': 0, 'confusion_time': 2})
        bridge.call({'op': 'test_mutate_hidden', 'id': 'cnf5', 'side': 1, 'slot': 0, 'confusion_time': 5})
        p_c2, r_c2 = _run_choose(bridge, 'cnf2', searcher, device)
        p_c5, r_c5 = _run_choose(bridge, 'cnf5', searcher, device)
        assert p_c2 == p_c5
        assert r_c2['command'] == r_c5['command']
        assert np.allclose(r_c2['row_strategy'], r_c5['row_strategy'], atol=1e-6)
        assert abs(r_c2['search_value'] - r_c5['search_value']) < 1e-6

        # 5. Hidden move restrictions/PP + HP rounding at identical public 50% fraction across different maxHP EVs
        _setup_turn1(bridge, 'hpA', t0_rt, t1_a)
        _setup_turn1(bridge, 'hpB', t0_rt, t1_b)
        bridge.call({'op': 'test_mutate_hidden', 'id': 'hpA', 'side': 1, 'slot': 0, 'exact_hp_fraction': 0.504, 'disable_slot0': True})
        bridge.call({'op': 'test_mutate_hidden', 'id': 'hpB', 'side': 1, 'slot': 0, 'exact_hp_fraction': 0.501})
        p_h1, r_h1 = _run_choose(bridge, 'hpA', searcher, device)
        p_h2, r_h2 = _run_choose(bridge, 'hpB', searcher, device)
        assert p_h1 == p_h2
        assert r_h1['command'] == r_h2['command']
        assert np.allclose(r_h1['row_strategy'], r_h2['row_strategy'], atol=1e-6)
        assert abs(r_h1['search_value'] - r_h2['search_value']) < 1e-6


@pytest.mark.skipif(not (W256_CKPT.exists() and MD_ROSTER_V2.exists()), reason='Requires checkpoint and roster')
def test_slow_bridge_enforces_real_decision_deadline_with_usable_fallback():
    """Intentionally slow bridge cells (30 ms/cell x 64 cells = 1.92 s) must abort inside 180 ms deadline
    and return a legal, usable base-policy fallback."""
    engine_root, pk, model, layout, prior, sp_map, corpus, t0_id, t1_id, device = _load_search_fixture()
    t0_rt = copy.deepcopy(corpus.runtime_team(t0_id))
    t1_rt = copy.deepcopy(corpus.runtime_team(t1_id))

    slow_cfg = SearchConfig(
        top_k_row=4, top_k_col=4, n_worlds=2, chance_draws=2, worst_case_weight=0.3,
        deadline_ms=180.0, test_cell_delay_ms=30.0, fallback_mode='greedy',
    )
    searcher = SlotV2MatrixSearcher(model, layout, pk, prior, sp_map, slow_cfg, device=device)
    with SearchBridge(engine_root) as bridge:
        _setup_turn1(bridge, 'slow', t0_rt, t1_rt)
        t0 = time.perf_counter()
        pkt, res = _run_choose(bridge, 'slow', searcher, device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert res['timed_out'] is True
        assert res['searched'] is False
        assert res['command'] == res['policy_top1_cmd']
        assert res['command'] in pkt['commands']
        # Unbounded call would take > 1,920 ms; cooperative deadline must keep total under 600 ms.
        assert elapsed_ms < 600.0, f'Slow bridge call outlasted deadline: {elapsed_ms:.1f} ms'
