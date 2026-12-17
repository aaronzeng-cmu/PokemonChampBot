"""Tests for Doubles v3 spread-prioritized datasets/sampling, best-team ranking math, and M-D Singles self-play."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def test_md_v3_disjointness_and_spread_priority():
    from scripts.build_md_v3_datasets import classify_spread_tier, spread_priority_rank

    assert spread_priority_rank("exact_pokepaste", 6) > spread_priority_rank("partial_sp_completed", 5)
    assert spread_priority_rank("partial_sp_completed", 5) > spread_priority_rank("partial_sp_completed", 4)
    assert spread_priority_rank("partial_sp_completed", 4) > spread_priority_rank("ots_nature_sp", 0)
    assert classify_spread_tier("exact_pokepaste", 6) == "exact_6of6"
    assert classify_spread_tier("partial_sp_completed", 5) == "published_majority"
    assert classify_spread_tier("ots_nature_sp", 0) == "inferred_ots"

    panel_v2_p = ROOT / "config/selfplay/md_final_panel_v2.json"
    roster_v3_p = ROOT / "data/reg_md/md_train_roster_v3.json"
    if not (panel_v2_p.is_file() and roster_v3_p.is_file()):
        pytest.skip("v3 datasets not generated")

    panel_v2 = json.loads(panel_v2_p.read_text(encoding="utf-8"))
    roster_v3 = json.loads(roster_v3_p.read_text(encoding="utf-8"))
    dev_pool = json.loads((ROOT / "data/reg_md/md_dev_pool_v1.json").read_text(encoding="utf-8"))
    panel_v1 = json.loads((ROOT / "config/selfplay/md_final_panel_v1.json").read_text(encoding="utf-8"))

    assert panel_v2["team_count"] == 60
    assert panel_v2["unique_families"] == 60
    # All 60 untouched panel v2 families must come from published spreads (exact_6of6 or published_majority)
    assert all(t["exact_ev_mons"] >= 5 for t in panel_v2["teams"])

    p2_fams = {t["family_id"] for t in panel_v2["teams"]}
    p1_fams = {t["family_id"] for t in panel_v1["teams"]}
    dev_fams = {t["family_id"] for t in dev_pool["teams"]}
    train_fams = {m["family_id"] for m in roster_v3["team_metadata"]}

    assert p2_fams.isdisjoint(p1_fams)
    assert p2_fams.isdisjoint(dev_fams)
    assert train_fams.isdisjoint(p2_fams)
    assert train_fams.isdisjoint(p1_fams)
    assert train_fams.isdisjoint(dev_fams)


def test_spread_prioritized_matchup_sampling():
    from scripts.selfplay_slot_v2_train import _sample_matchups

    # Synthetic 12-team roster: 0..3 carryover, 4..7 published (4,5 exact), 8..11 inferred
    roster = [[f"m{t}_{s}" for s in range(6)] for t in range(12)]
    carry = np.array([0, 1, 2, 3], dtype=np.int64)
    pub = np.array([4, 5, 6, 7], dtype=np.int64)
    inf = np.array([8, 9, 10, 11], dtype=np.int64)
    w = np.array([2.0, 2.0, 1.0, 1.0], dtype=np.float64)
    w /= w.sum()

    rng = np.random.default_rng(1234)
    groups = _sample_matchups(
        rng, roster, 2000,
        md_indices=np.concatenate([pub, inf]),
        carryover_indices=carry,
        md_prob=0.90,
        md_published_indices=pub,
        md_published_weights=w,
        md_inferred_indices=inf,
        md_published_prob=0.70,
    )
    picks = []
    for _, pairs in groups:
        for p0, p1 in pairs:
            for p in (p0, p1):
                tid = int(p.split("]")[0].split("_")[0][1:])
                picks.append(tid)
    pub_frac = sum(1 for x in picks if x in (4, 5, 6, 7)) / len(picks)
    exact_frac_of_pub = sum(1 for x in picks if x in (4, 5)) / max(sum(1 for x in picks if x in (4, 5, 6, 7)), 1)
    assert 0.65 <= pub_frac <= 0.75
    assert 0.62 <= exact_frac_of_pub <= 0.72


def test_bradley_terry_and_wilson_ci():
    from scripts.evaluate_md_team_pool import fit_bradley_terry_elo, wilson_ci95

    lo, hi = wilson_ci95(70, 100)
    assert 0.59 < lo < 0.70 < hi < 0.80
    # Team 0 beats 1 and 2; team 1 beats 2
    pw_wins = {(0, 1): 8.0, (1, 0): 2.0, (0, 2): 9.0, (2, 0): 1.0, (1, 2): 7.0, (2, 1): 3.0}
    pw_games = {(0, 1): 10, (1, 0): 10, (0, 2): 10, (2, 0): 10, (1, 2): 10, (2, 1): 10}
    elo = fit_bradley_terry_elo(3, pw_wins, pw_games)
    assert elo[0] > elo[1] > elo[2]
    assert abs(float(np.mean(elo)) - 1500.0) < 1e-4


def test_singles_split_manifest_and_policy_symmetry():
    from config.regulation import REGULATION
    from src.doubles.selfplay.pikapro_env import load_pikapro
    from src.singles.selfplay.native_singles_policy import (
        NativeSinglesPolicyV1,
        SinglesSlotObservation,
        semantic_legal_actions_from_showdown,
    )

    split_p = ROOT / "data/reg_md/md_singles_split_manifest_v1.json"
    if split_p.is_file():
        sm = json.loads(split_p.read_text(encoding="utf-8"))
        assert all(sm["disjointness_verified"].values())
        assert sm["legacy_checkpoint_exposure_audit"]["sealed_final_legacy_exposed_count"] == 0
        assert sm["legacy_checkpoint_exposure_audit"]["dev_legacy_exposed_count"] == 0

    # Verify Showdown maybeTrapped preserves switches while confirmed trapped blocks switches
    req_maybe = {
        "active": [{"moves": [{"id": "earthpower", "disabled": False}], "maybeTrapped": True, "canMegaEvo": False}],
        "side": {"pokemon": [
            {"details": "Heatran, L50", "active": True, "condition": "180/180"},
            {"details": "Primarina, L50", "active": False, "condition": "180/180"},
        ]},
    }
    sem_maybe = semantic_legal_actions_from_showdown(req_maybe)
    assert sem_maybe["switches"] == {"primarina"}

    req_trapped = {
        "active": [{"moves": [{"id": "earthpower", "disabled": False}], "trapped": True, "canMegaEvo": False}],
        "side": req_maybe["side"],
    }
    sem_trapped = semantic_legal_actions_from_showdown(req_trapped)
    assert sem_trapped["switches"] == set()

    # Verify NativeSinglesPolicyV1 forward & bring-3 reserve-order symmetry
    pk = load_pikapro()
    from pikapro.rl import VecEnv, action_table

    dev = json.loads((ROOT / "config/selfplay/md_singles_dev_pool_v1.json").read_text(encoding="utf-8"))
    t0, t1 = dev["teams"][0]["packed_team"], dev["teams"][1]["packed_team"]
    fmt = REGULATION.singles_format
    env = VecEnv(fmt, n=1, teams=((t0, t1),), ots=False, threads=1, masks="joint", opponent="external", reward="terminal", hp="percent")
    st = env.reset(seed=42)
    layout = SinglesSlotObservation.from_columns(env.observation["columns"])
    slot_size = pk.ActionSpace(fmt).slot_size
    tbl = action_table(fmt)
    enc = layout.encode(st.obs[0, 0], env.view(0, 0))
    mask = st.masks[0, 0]
    del env

    torch.manual_seed(7)
    mdl = NativeSinglesPolicyV1(layout, tbl, slot_size, width=64).eval()
    with torch.inference_mode():
        lp, val = mdl(torch.as_tensor(enc[None]), torch.as_tensor(mask[None]))
    assert lp.shape == (1, 135)
    assert val.shape == (1,)
    assert torch.isfinite(val).all()
    # Preview order [0, 1, 2] and [0, 2, 1] share lead 0 and reserves {1, 2} -> identical log-prob!
    orders = tbl["preview_orders"]
    i_012 = int(slot_size + np.where((orders == [0, 1, 2]).all(axis=1))[0][0])
    i_021 = int(slot_size + np.where((orders == [0, 2, 1]).all(axis=1))[0][0])
    assert abs(float(lp[0, i_012] - lp[0, i_021])) < 1e-6
