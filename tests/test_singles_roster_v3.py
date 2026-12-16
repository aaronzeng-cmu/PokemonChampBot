"""Singles roster v3: Pokebato & Limitless parsers, CBD spread lookup, and v3/human-panel-v2 invariants."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from config.regulation import REGULATION
from scripts.build_md_singles_roster_v2 import NEAR_DUPLICATE_SPECIES, packed_species_ids
from scripts.fetch_md_competitive_teams import load_dex_lookup
from scripts.fetch_md_singles_gcxx_teams import _mega_stone_table
from scripts.fetch_md_singles_human_panel import _lookup_tables
from scripts.fetch_md_singles_teams import lookup_cbd_singles_spread
from scripts.fetch_singles_limitless_teams import (
    is_champions_singles_tournament,
    is_doubles_style_decklist,
    limitless_decklist_to_singles_export,
)
from scripts.fetch_singles_pokesuku_teams import extract_rsc_teams, parse_pokesuku_team
from scripts.selfplay_singles_train import _sample_singles_matchups

ROOT = Path(__file__).resolve().parents[1]
COMPACT = REGULATION.compact
DATA = ROOT / "data" / REGULATION.slug
ROSTER_V2 = DATA / f"{COMPACT}_singles_train_roster_v2.json"
ROSTER_V3 = DATA / f"{COMPACT}_singles_train_roster_v3.json"
SPLIT_V3 = DATA / f"{COMPACT}_singles_split_manifest_v3.json"
HUMAN_V1 = ROOT / f"config/selfplay/{COMPACT}_singles_human_panel_v1.json"
HUMAN_V2 = ROOT / f"config/selfplay/{COMPACT}_singles_human_panel_v2.json"
DEV_V1 = ROOT / f"config/selfplay/{COMPACT}_singles_dev_pool_v1.json"


def test_pokesuku_rsc_extraction_and_parser_exact_and_ots_spreads():
    raw_team = {
        "id": "cmtest00000000000001",
        "format": "singles",
        "regulation": "regulation-m-b",
        "author": "@tester",
        "sourceUrl": "https://x.com/tester/status/1",
        "publishedAt": "$D2026-07-08T00:00:00.000Z",
        "achievement": {"type": "rank", "seasonId": "season-m-3", "rank": 5},
        "members": [
            {
                "name": "dragonite-mega",
                "nameJa": "メガカイリュー",
                "ability": {"nameJa": "マルチスケイル"},
                "heldItem": {"nameJa": "カイリュナイト"},
                "moves": [{"nameJa": "りゅうせいぐん"}, {"nameJa": "エアスラッシュ"}, {"nameJa": "かえんほうしゃ"}, {"nameJa": "はねやすめ"}],
                "points": {"hp": 15, "attack": 0, "defense": 2, "specialAttack": 30, "specialDefense": 1, "speed": 18},
                "natureName": "ひかえめ",
                "isPointsUnknown": False,
            },
            {
                "name": "floette",
                "nameJa": "フラエッテ",
                "ability": {"nameJa": "フラワーベール"},
                "heldItem": {"nameJa": "フラエッテナイト"},
                "moves": [{"nameJa": "ムーンフォース"}, {"nameJa": "ドレインキッス"}, {"nameJa": "めいそう"}, {"nameJa": "みがわり"}],
                "points": {"hp": 0, "attack": 32, "defense": 0, "specialAttack": 32, "specialDefense": 0, "speed": 0},
                "natureName": "$undefined",
                "isPointsUnknown": True,
            },
        ],
    }
    payload_str = json.dumps([raw_team], ensure_ascii=False)
    escaped = json.dumps(f"7:[{payload_str}]")
    html = f"<script>self.__next_f.push([1,{escaped}])</script>"
    extracted = extract_rsc_teams(html)
    assert len(extracted) == 1 and extracted[0]["id"] == "cmtest00000000000001"

    tables = _lookup_tables()
    dex = load_dex_lookup()
    stone_table = _mega_stone_table(tables)
    cbd_mock = {
        "floetteeternal": {
            "spreads": [{"nature": "Timid", "points": {"hp": 2, "spa": 32, "spe": 32}}],
            "natures": [{"name": "Timid"}],
        }
    }
    parsed = parse_pokesuku_team(extracted[0], tables, dex, stone_table, cbd_mock)
    assert parsed["unmapped"] == []
    assert parsed["exact_ev_mons"] == 1 and parsed["cbd_filled_mons"] == 1
    dnite, floette = parsed["sets"]
    assert dnite["species"] == "Dragonite" and dnite["item"] == "Dragoninite"
    assert dnite["nature"] == "Modest" and dnite["evs"] == {"HP": 15, "Def": 2, "SpA": 30, "SpD": 1, "Spe": 18}
    assert floette["species"] == "Floette-Eternal" and floette["item"] == "Floettite"
    assert floette["nature"] == "Timid" and floette["evs"] == {"HP": 2, "SpA": 32, "Spe": 32}


def test_limitless_singles_tournament_and_doubles_moveset_filters():
    assert is_champions_singles_tournament({"name": "ChampionMads SINGLES Battle Arena #8 - $50 USD", "format": "M-B"})
    assert is_champions_singles_tournament({"name": "Rising Stars - S2 (Single Battle)", "format": "M-B"})
    assert not is_champions_singles_tournament({"name": "Single Type Cup Championships #1", "format": "M-C"})
    assert not is_champions_singles_tournament({"name": "ApexVGC 3v3 (M-C)", "format": "M-C"})
    assert not is_champions_singles_tournament({"name": "Pokemon Scarlet Violet Singles Tournament", "format": "SVH"})

    singles_dl = [
        {"name": "Garchomp", "attacks": ["Earthquake", "Outrage", "Stealth Rock", "Scale Shot"]},
        {"name": "Blaziken", "attacks": ["Flare Blitz", "Close Combat", "Protect", "Swords Dance"]},
        {"name": "Umbreon", "attacks": ["Foul Play", "Wish", "Protect", "Yawn"]},
        {"name": "Corviknight", "attacks": ["Body Press", "Iron Defense", "Roost", "U-turn"]},
        {"name": "Primarina", "attacks": ["Sparkling Aria", "Moonblast", "Aqua Jet", "Flip Turn"]},
        {"name": "Meowscarada", "attacks": ["Flower Trick", "Knock Off", "Triple Axel", "U-turn"]},
    ]
    assert is_doubles_style_decklist(singles_dl) == (False, None)

    doubles_wideguard = [dict(m) for m in singles_dl]
    doubles_wideguard[0] = {"name": "Pelipper", "attacks": ["Weather Ball", "Hurricane", "Wide Guard", "Tailwind"]}
    assert is_doubles_style_decklist(doubles_wideguard)[0] is True

    doubles_protect3 = [
        {"name": f"Mon{i}", "attacks": ["Protect", "Tackle", "Scratch", "Growl"]} if i < 3
        else {"name": f"Mon{i}", "attacks": ["Earthquake", "Tackle", "Scratch", "Growl"]}
        for i in range(6)
    ]
    assert is_doubles_style_decklist(doubles_protect3) == (True, "too_many_protect_mons:3")


def test_limitless_export_fixes_italian_items_and_uses_cbd_spread():
    dex = load_dex_lookup()
    cbd = {"garchomp": {"spreads": [{"nature": "Jolly", "points": {"hp": 2, "atk": 32, "spe": 32}}]}}
    dl = [{
        "name": "Garchomp",
        "item": "Focalnastro",
        "ability": "Rough Skin",
        "nature": None,
        "attacks": ["Earthquake", "Scale Shot", "Stealth Rock", "Outrage"],
    }]
    exp, cbd_n, heur_n = limitless_decklist_to_singles_export(dl, dex, cbd)
    assert cbd_n == 1 and heur_n == 0
    assert "Garchomp @ Focus Sash" in exp
    assert "EVs: 2 HP / 32 Atk / 32 Spe" in exp
    assert "Jolly Nature" in exp
    assert lookup_cbd_singles_spread("Garchomp", "Adamant", cbd) == ({"hp": 2, "atk": 32, "spe": 32}, "Adamant")


@pytest.mark.skipif(not ROSTER_V3.is_file(), reason="roster v3 not built")
def test_roster_v3_invariants_disjointness_and_trainer_compatibility():
    from src.doubles.selfplay.pikapro_env import load_pikapro

    pk = load_pikapro()
    v2 = json.loads(ROSTER_V2.read_text(encoding="utf-8"))
    v3 = json.loads(ROSTER_V3.read_text(encoding="utf-8"))
    split = json.loads(SPLIT_V3.read_text(encoding="utf-8"))

    # Parent v2 hash and v1 human panel hash remain untouched
    assert hashlib.sha256(ROSTER_V2.read_bytes()).hexdigest() == v3["parent_roster"]["sha256"]
    assert hashlib.sha256(HUMAN_V1.read_bytes()).hexdigest() == v3["human_md_panel_v1_sha256"]
    assert hashlib.sha256(ROSTER_V3.read_bytes()).hexdigest() == split["splits"]["train"]["sha256"]

    fams = [m["family_id"] for m in v3["team_metadata"]]
    assert len(fams) == len(set(fams)) == v3["teams"] == len(v3["packed_teams"])
    assert v3["teams"] > v2["teams"]

    # Partition check for selfplay_singles_train.py
    player, synthetic = v3["carryover_exact_indices"], v3["cbd_m9_synthetic_indices"]
    assert sorted(player + synthetic) == list(range(v3["teams"]))
    assert all(v3["team_metadata"][i]["cohort"] in ("cbd_m9_synthetic", "cbd_m9_expanded_synthetic") for i in synthetic)
    assert all(v3["team_metadata"][i]["cohort"] not in ("cbd_m9_synthetic", "cbd_m9_expanded_synthetic") for i in player)

    # Disjointness and near-duplicate check for all newly added v3 teams vs dev + human_v1 + human_v2
    v2_fams = {m["family_id"] for m in v2["team_metadata"]}
    for panel_path in (DEV_V1, HUMAN_V1, HUMAN_V2):
        if not panel_path.is_file():
            continue
        panel = json.loads(panel_path.read_text(encoding="utf-8"))
        held_fams = {t["family_id"] for t in panel["teams"]}
        held_species = [set(packed_species_ids(t["packed_team"])) for t in panel["teams"]]
        assert held_fams.isdisjoint(fams), panel_path.name
        for meta, packed in zip(v3["team_metadata"], v3["packed_teams"], strict=True):
            if meta["family_id"] in v2_fams:
                continue
            sp = set(packed_species_ids(packed))
            assert all(len(sp & other) < NEAR_DUPLICATE_SPECIES for other in held_species), (
                f"added {meta['team_id']} shares 5+ species with {panel_path.name}"
            )

    # Full pikapro legality + trainer matchup sampler smoke test
    for tid, packed in zip(v3["team_ids"], v3["packed_teams"], strict=True):
        assert len(packed_species_ids(packed)) == 6
        assert pk.validate(packed, REGULATION.singles_format) == [], tid

    pairs = _sample_singles_matchups(
        np.random.default_rng(20261209),
        [p.split("]") for p in v3["packed_teams"]],
        32,
        carry_indices=np.asarray(player, dtype=np.int64),
        cbd_indices=np.asarray(synthetic, dtype=np.int64),
        carry_prob=0.50,
    )
    assert len(pairs) == 32 and all(len(a.split("]")) == 6 and len(b.split("]")) == 6 for a, b in pairs)

    # Full species coverage of held-out human_v1 panel (gliscor, sharpedo, regice now covered!)
    assert split["coverage"]["human_md_panel_v1_held_out"]["v3"]["missing_species"] == {}


@pytest.mark.skipif(not HUMAN_V2.is_file(), reason="human panel v2 not built")
def test_human_panel_v2_is_eval_only_and_expands_v1():
    v1 = json.loads(HUMAN_V1.read_text(encoding="utf-8"))
    v2 = json.loads(HUMAN_V2.read_text(encoding="utf-8"))
    assert "evaluation_only" in v2["usage_restriction"]
    assert v2["team_count"] == v2["unique_families"] >= v1["team_count"]
    v1_fams = {t["family_id"] for t in v1["teams"]}
    v2_fams = {t["family_id"] for t in v2["teams"]}
    assert v1_fams.issubset(v2_fams)
