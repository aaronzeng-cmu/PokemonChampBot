"""Frozen M-D Singles pilot evaluation: schedule, intervals and the fixed_top3 preview collapse."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.singles.selfplay.native_singles_showdown import apply_preview_mask_mode
from src.singles.selfplay.pilot_eval import (
    dev_pair_schedule,
    family_bootstrap_ci95,
    fixed_team_schedule,
    paired_difference,
    shuffle_packed,
    summarize_scores,
)

ROOT = Path(__file__).resolve().parents[1]
DEV_POOL = ROOT / "config/selfplay/md_singles_dev_pool_v1.json"


def _packed_species(packed: str) -> list[str]:
    return [m.split("|")[1] or m.split("|")[0] for m in packed.split("]")]


def _norm(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def test_dev_schedule_matches_protocol_and_is_matched_across_runs():
    teams = json.loads(DEV_POOL.read_text(encoding="utf-8"))["teams"]
    a = dev_pair_schedule(teams, 20261207)
    b = dev_pair_schedule(teams, 20261207)
    assert len(a) == 552
    assert [g["a_packed"] for g in a] == [g["a_packed"] for g in b]
    assert [g["game_index"] for g in a] == list(range(552))
    for g0, g1 in zip(a[0::2], a[1::2], strict=True):
        assert (g0["pair_idx"], g0["leg"], g1["leg"]) == (g1["pair_idx"], 0, 1)
        assert (g0["a_team_id"], g0["b_team_id"]) == (g1["b_team_id"], g1["a_team_id"])
    for g in a[:40]:
        # The species list follows the shuffled packed order, so preview digits map to species.
        assert [_norm(s) for s in _packed_species(g["a_packed"])] == [_norm(s) for s in g["a_species"]]
        assert sorted(g["a_packed"].split("]")) == sorted(
            next(t for t in teams if t["team_id"] == g["a_team_id"])["packed_team"].split("]"))
    assert dev_pair_schedule(teams, 1)[0]["a_packed"] != a[0]["a_packed"] or \
        dev_pair_schedule(teams, 1)[1]["a_packed"] != a[1]["a_packed"]


def test_fixed_team_schedule_alternates_seats():
    teams = json.loads(DEV_POOL.read_text(encoding="utf-8"))["teams"]
    owner = teams[0]["packed_team"]
    games = fixed_team_schedule(owner, list(teams[0]["species"]), teams, 20261207, 4)
    assert len(games) == 96
    assert [g["a_challenges"] for g in games[:4]] == [True, False, True, False]
    assert {g["a_family"] for g in games} == {"owner_fixed_team"}


def test_shuffle_packed_rejects_bad_permutation():
    assert shuffle_packed("a]b]c", [2, 0, 1]) == "c]a]b"
    with pytest.raises(ValueError):
        shuffle_packed("a]b]c", [0, 0, 1])


def test_family_bootstrap_degenerate_and_fixed_family():
    fa, fb = ["f1", "f2", "f3", "f1"], ["f2", "f3", "f1", "f3"]
    assert family_bootstrap_ci95([1.0] * 4, fa, fb) == (1.0, 1.0)
    lo, hi = family_bootstrap_ci95([1.0, 0.0, 1.0, 0.0], fa, fb)
    assert 0.0 <= lo <= hi <= 1.0
    # A family present in every game (the owner's team) is held fixed rather than resampled.
    lo2, hi2 = family_bootstrap_ci95([1.0, 0.0, 1.0], ["own"] * 3, ["x", "y", "z"])
    assert 0.0 <= lo2 <= hi2 <= 1.0


def test_summary_and_paired_difference():
    rows = [
        {"game_index": i, "pair_idx": i // 2, "a_family": f"f{i % 3}", "b_family": f"f{(i + 1) % 3}",
         "pair_cohort": "mixed", "score_a": float(i % 2), "outcome_a": "win" if i % 2 else "loss",
         "technical_failure": False}
        for i in range(12)
    ]
    s = summarize_scores(rows)
    assert (s["games"], s["wins_a"], s["losses_a"], s["score_a"]) == (12, 6, 6, 0.5)
    d = paired_difference(rows, rows)
    assert d["matched_games"] == 12 and d["mean_difference"] == 0.0
    assert d["family_bootstrap_ci95"] == [0.0, 0.0]


def test_fixed_top3_collapses_only_preview_rows():
    slot = 4
    mask = np.zeros((2, slot + 5), dtype=bool)
    mask[0, slot + 1] = mask[0, slot + 3] = True  # preview row
    mask[1, 0] = mask[1, 2] = True  # battle row
    fixed = apply_preview_mask_mode(mask, slot, "fixed_top3")
    assert np.flatnonzero(fixed[0]).tolist() == [slot + 1]
    assert np.array_equal(fixed[1], mask[1])
    assert np.array_equal(apply_preview_mask_mode(mask, slot, "learned"), mask)


def test_pool_schedule_blocks_keep_indices_unique_and_block0_matches_dev_schedule():
    from scripts.eval_singles_native_pilot import pool_schedule

    teams = json.loads(DEV_POOL.read_text(encoding="utf-8"))["teams"][:5]
    games = pool_schedule(teams, 3)
    assert len(games) == 3 * 20
    assert [g["game_index"] for g in games] == list(range(60))
    block0 = dev_pair_schedule(teams, 20261207)
    assert [g["a_packed"] for g in games[:20]] == [g["a_packed"] for g in block0]
    assert [g["pair_idx"] for g in games[20:40]] == [g["pair_idx"] for g in block0]
    # Later blocks reshuffle team order with base seed + block.
    assert [g["a_packed"] for g in games[20:40]] != [g["a_packed"] for g in block0]


def test_human_panel_parser_maps_megas_width_and_gender():
    from scripts.fetch_md_competitive_teams import load_dex_lookup
    from scripts.fetch_md_singles_human_panel import _lookup_tables, parse_post, to_export

    def mon(name, item, nature, ability, evs, moves):
        links = "".join(f"<a href='#'>{m}</a>" for m in moves)
        return (f'<ul class="pokemon_list" id="pokemon-1"><li class="list_basic">'
                f'<span class="list_name"><strong><a>{name}</a></strong></span>'
                f'<span class="list_item">@<a>{item}</a></span><span class="list_nature">(<a>{nature}</a>)</span>'
                f'<span class="list_ability"><a>{ability}</a></span></li>'
                f'<li class="list_ev">{evs}<div class="ev252">(x)</div></li>'
                f'<li class="list_move">{links}</li></ul>')

    page = "<h1>t</h1><span>2026/12/07&nbsp;18:25</span>" + mon(
        "メガフラエッテ", "フラエッテナイト", "ひかえめ", "フェアリーオーラ", "HP:2 / 特攻:32 / 素早:32",
        ["ムーンフォース", "10まんボルト"]) + mon(
        "イエッサン♀", "オボンのみ", "ずぶとい", "サイコメイカー", "HP:32 / 防御:32", ["サイコフィールド"])
    post = parse_post(page, _lookup_tables(), load_dex_lookup())
    assert post["unmapped"] == [] and post["date"] == "2026-12-07"
    floette, indeedee = post["sets"]
    assert floette["species"] == "Floette-Eternal" and floette["item"] == "Floettite"
    assert floette["ability"] == "Flower Veil" and floette["mega_ability_listed"] == "Fairy Aura"
    assert floette["moves"] == ["Moonblast", "Thunderbolt"]
    assert floette["evs"] == {"HP": 2, "SpA": 32, "Spe": 32}
    assert indeedee["species"] == "Indeedee-F"
    assert "EVs: 2 HP / 32 SpA / 32 Spe" in to_export(post["sets"])
