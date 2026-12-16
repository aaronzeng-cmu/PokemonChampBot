"""Singles roster v2: gcxxblog build parsing, the Floette-Mega recovery, and the v2 roster's split invariants."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from config.regulation import REGULATION
from scripts.build_md_singles_roster_v2 import fix_floette, packed_species_ids
from scripts.fetch_md_singles_gcxx_teams import _lookup_tables, _mega_stone_table, parse_build
from scripts.fetch_md_competitive_teams import load_dex_lookup

ROOT = Path(__file__).resolve().parents[1]
ROSTER_V2 = ROOT / "data" / REGULATION.slug / "md_singles_train_roster_v2.json"


def _card(name: str, item: str, ability: str, nature: str, spread: str, moves: str) -> str:
    return (f'<section class="member-card"><header><h3><a href="#"> {name} </a></h3></header><dl>'
            f"<dt>持ち物</dt><dd>{item}</dd> <dt>特性</dt><dd>{ability}</dd> <dt>性格</dt><dd>{nature}</dd>"
            f"<dt>育成</dt><dd>{spread}</dd> <dt>技</dt><dd>{moves}</dd> <dt>役割</dt><dd>x</dd></dl></section>")


def test_gcxx_parser_maps_stat_arrow_natures_letter_spreads_regional_forms_and_new_mega_stones():
    page = (
        '<h1>【M-D・シングル】テスト構築</h1>'
        '<dl class="build-summary"><div><dt>対戦形式</dt><dd>シングル</dd></div>'
        '<div><dt>レギュレーション</dt><dd>M-D</dd></div><div><dt>チームID</dt><dd>ABC123</dd></div></dl>'
        '<script type="application/ld+json">{"datePublished":"2026-12-06T18:24:39+09:00","isBasedOn":"https://example.com/v"}</script>'
        + _card("カイリュー", "カイリューナイト", "せいしんりょく→マルチスケイル", "攻撃↑・特攻↓（性格名は未表示）",
                "H2・A32・S32", "しんそく / じしん / りゅうのまい / はねやすめ")
        + _card("アローラキュウコン", "ひかりのねんど", "ゆきふらし", "おくびょう", "0/0/2/32/0/32",
                "オーロラベール / ふぶき / ムーンフォース / まもる")
    )
    tables = _lookup_tables()
    build = parse_build(page, tables, load_dex_lookup(), _mega_stone_table(tables))
    assert build["unmapped"] == []
    assert (build["format"], build["regulation_tag"], build["team_code"]) == ("シングル", "M-D", "ABC123")
    assert build["date"] == "2026-12-06" and build["based_on"] == "https://example.com/v"
    dragonite, ninetales = build["sets"]
    assert dragonite["item"] == "Dragoninite" and dragonite["ability"] == "Inner Focus"
    assert dragonite["nature"] == "Adamant" and dragonite["evs"] == {"HP": 2, "Atk": 32, "Spe": 32}
    assert ninetales["species"] == "Ninetales-Alola" and ninetales["evs"] == {"Def": 2, "SpA": 32, "Spe": 32}


def test_gcxx_parser_leaves_unconfirmed_fields_unmapped():
    page = '<dl class="build-summary"><div><dt>対戦形式</dt><dd>シングル</dd></div></dl>' + _card(
        "ガブリアス", "きあいのタスキ", "さめはだ", "未確認", "ASベース（詳細は元動画）", "じしん / げきりん / がんせきふうじ / ステルスロック")
    tables = _lookup_tables()
    build = parse_build(page, tables, load_dex_lookup(), _mega_stone_table(tables))
    assert any(u.startswith("nature") for u in build["unmapped"])
    assert any(u.startswith("spread") for u in build["unmapped"])


def test_fix_floette_rewrites_mega_header_only():
    raw = "Floette-Mega (F) @ Floettite\nAbility: Fairy Aura\n\nBloom (Floette-Mega) @ Floettite\n"
    fixed = fix_floette(raw)
    assert fixed.startswith("Floette-Eternal (F) @ Floettite")
    assert "Bloom (Floette-Eternal) @ Floettite" in fixed


@pytest.mark.skipif(not ROSTER_V2.is_file(), reason="roster v2 not built")
def test_roster_v2_is_one_team_per_family_and_disjoint_from_dev_and_human_panel():
    roster = json.loads(ROSTER_V2.read_text(encoding="utf-8"))
    fams = [m["family_id"] for m in roster["team_metadata"]]
    assert len(fams) == len(set(fams)) == roster["teams"] == len(roster["packed_teams"])
    for pool in ("config/selfplay/md_singles_dev_pool_v1.json", "config/selfplay/md_singles_human_panel_v1.json"):
        held_out = {t["family_id"] for t in json.loads((ROOT / pool).read_text(encoding="utf-8"))["teams"]}
        assert held_out.isdisjoint(fams), pool
    player, synthetic = roster["carryover_exact_indices"], roster["cbd_m9_synthetic_indices"]
    assert sorted(player + synthetic) == list(range(roster["teams"]))
    assert all(roster["team_metadata"][i]["cohort"] == "cbd_m9_synthetic" for i in synthetic)
    assert all(len(packed_species_ids(p)) == 6 for p in roster["packed_teams"])


def _rows(scores: list[float], fams: list[str]) -> list[dict]:
    out = []
    for i, s in enumerate(scores):
        fa, fb = fams[i % len(fams)], fams[(i + 1) % len(fams)]
        out.append({"score_a": s, "outcome_a": "win" if s == 1 else "loss", "technical_failure": False,
                    "pair_idx": i // 2, "a_family": fa, "b_family": fb, "pair_cohort": "x", "game_index": i})
    return out


def test_roster_decision_pools_the_baseline_seeds_and_applies_h1_h2():
    from scripts.eval_singles_native_pilot import _roster_decision

    fams = [f"f{i}" for i in range(10)]
    protocol = {"primary_candidate": "v2", "roster_baselines": ["s0", "s1"],
                "roster_thresholds": {"H1_human_md_lb": 0.50, "H2_dev_lb": 0.45}}
    gates = {"v2": {k: {"pass": True} for k in ("G1_head_to_head", "G2_independent_non_inferiority", "G4_technical")}}
    # Blocks of ten rows cycle through all ten families, so every family gets the same win rate.
    strong = ([1.0] * 40 + [0.0] * 10) * 4
    even = ([1.0] * 10 + [0.0] * 10) * 10
    results = {"v2_vs_s0": {"rows": _rows(even, fams)}, "v2_vs_s1": {"rows": _rows(even, fams)},
               "v2_vs_s0__human_md": {"rows": _rows(strong, fams)}, "v2_vs_s1__human_md": {"rows": _rows(strong, fams)}}
    d = _roster_decision(protocol, results, {}, gates)
    assert d["H1_human_md_vs_old_roster"]["games"] == 400 and d["H1_human_md_vs_old_roster"]["pass"]
    assert d["H2_dev_vs_old_roster"]["score"] == 0.5 and d["verdict"] == "ADOPT"

    results["v2_vs_s0__human_md"] = results["v2_vs_s1__human_md"] = {"rows": _rows(even, fams)}
    assert _roster_decision(protocol, results, {}, gates)["verdict"] == "NON_INFERIOR"
    results["v2_vs_s0"] = results["v2_vs_s1"] = {"rows": _rows(([0.0] * 30 + [1.0] * 10) * 5, fams)}
    assert _roster_decision(protocol, results, {}, gates)["verdict"] == "REJECT"
