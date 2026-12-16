"""Parity, M-D feature coverage, Commander, and CTS privacy tests for ShowdownChannelSession."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from src.doubles.selfplay.md_channel_session import (
    ShowdownChannelSession,
    champions_vgc_action_table,
    champions_vgc_columns,
    load_champions_dex,
    open_channel_session,
)
from src.doubles.selfplay.native_slot_policy import SlotObservation

ROOT = Path(__file__).resolve().parents[2]
PRE_130_ACC = {"rockslide": 90, "screech": 85, "steelwing": 90, "metalsound": 85, "frostbreath": 90}


def test_columns_and_action_table_match_pikapro():
    from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro

    load_pikapro()
    from pikapro.rl import ChannelSession, action_table

    pk_cs = ChannelSession("gen9championsvgc2026regmc", masks="joint", username="p1")
    assert champions_vgc_columns() == list(pk_cs.observation["columns"])
    assert len(champions_vgc_columns()) == 1688

    ours_tbl = champions_vgc_action_table()
    pk_tbl = action_table(FORMAT)
    assert set(ours_tbl) == set(pk_tbl)
    for key in pk_tbl:
        assert np.array_equal(ours_tbl[key], pk_tbl[key]), f"mismatch on {key}"


def test_mc_exact_differential_parity_against_pikapro_cts_and_ots():
    corpus_path = ROOT / "data/reg_mc/mc_train_roster_921.json"
    if not corpus_path.exists():
        pytest.skip("M-C training roster unavailable")
    from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro

    pk = load_pikapro()
    from pikapro.rl import ChannelSession

    layout = SlotObservation.from_columns(champions_vgc_columns())
    corpus = [{"packed_team": t} for t in json.loads(corpus_path.read_text(encoding="utf-8"))["packed_teams"]]
    total_decisions = 0

    for g in range(6):
        t1 = corpus[g * 2]["packed_team"]
        t2 = corpus[g * 2 + 1]["packed_team"]
        ots = (g % 2 == 1)
        battle = pk.Battle(FORMAT, (t1, t2), (500 + g, 600 + g, 700 + g, 800 + g), players=["p1", "p2"])
        pk_s = [
            ChannelSession("gen9championsvgc2026regmc", masks="joint", username=f"p{s + 1}", team=(t1 if s == 0 else t2))
            for s in (0, 1)
        ]
        md_s = []
        for s in (0, 1):
            sess = ShowdownChannelSession(
                "gen9championsvgc2026regmc", masks="joint", username=f"p{s + 1}", team=(t1 if s == 0 else t2)
            )
            if str(getattr(pk, "__version__", "0.2.0")).startswith("0.2."):
                sess.dex = copy.deepcopy(sess.dex)
                for mid, old_acc in PRE_130_ACC.items():
                    if mid in sess.dex["moves"]:
                        sess.dex["moves"][mid]["accuracy"] = old_acc
            md_s.append(sess)

        sent = 0
        if ots:
            sheets = battle.open_team_sheets()
            for s in (0, 1):
                pk_s[s].feed_many(sheets)
                md_s[s].feed_many(sheets)

        rng = np.random.default_rng(2000 + g)
        for _ in range(100):
            if battle.over:
                break
            tail = battle.raw_log(sent)
            sent = battle.event_count
            for s in (0, 1):
                pk_s[s].feed_many(tail)
                md_s[s].feed_many(tail)
                rj = battle.request_json(s)
                if rj:
                    pk_s[s].feed("|request|" + rj)
                    md_s[s].feed("|request|" + rj)
            for s in (0, 1):
                assert pk_s[s].needs_action == md_s[s].needs_action
                if not pk_s[s].needs_action:
                    continue
                total_decisions += 1
                assert np.allclose(pk_s[s].obs, md_s[s].obs, atol=1e-6)
                pe = layout.encode(pk_s[s].obs, pk_s[s].view)
                me = layout.encode(md_s[s].obs, md_s[s].view)
                assert np.allclose(pe, me, atol=1e-6)
                assert np.array_equal(pk_s[s].mask, md_s[s].mask)
                act = int(rng.choice(np.where(pk_s[s].mask)[0]))
                pc = pk_s[s].choice(act)
                mc = md_s[s].choice(act)
                assert pc == mc
                battle.submit(s, pc)

    assert total_decisions >= 120


def test_md_newcomer_dex_coverage_and_130_mechanics():
    dex = load_champions_dex()
    new_species = [
        "heatran", "heatranmega", "latias", "latiasmega", "latios", "latiosmega",
        "dondozo", "tatsugiri", "tatsugiridroopy", "tatsugiristretchy",
        "tatsugiricurlymega", "tatsugiridroopymega", "tatsugiristretchymega",
        "greninjabond", "regieleki", "regidrago", "regigigas", "cresselia",
        "porygon", "porygon2", "porygonz", "grafaiai", "shroodle",
    ]
    for sp in new_species:
        assert sp in dex["species"], f"Missing M-D species {sp}"
        assert dex["species"][sp]["types"]
        assert dex["species"][sp]["baseStats"]["hp"] > 0

    new_moves = [
        "orderup", "magmastorm", "mistball", "lusterpurge", "dragonenergy",
        "thundercage", "crushgrip", "doodle", "conversion", "conversion2",
    ]
    for mv in new_moves:
        assert mv in dex["moves"], f"Missing M-D move {mv}"

    new_items = [
        "adrenalineorb", "assaultvest", "choiceband", "choicespecs", "flameorb",
        "heatranite", "latiasite", "latiosite", "mirrorherb", "tatsugirinite",
        "toxicorb", "weaknesspolicy",
    ]
    for it in new_items:
        assert it in dex["items"], f"Missing M-D item {it}"

    # Switch 1.3.0 patched accuracies
    assert dex["moves"]["rockslide"]["accuracy"] == 95
    assert dex["moves"]["screech"]["accuracy"] == 100
    assert dex["moves"]["steelwing"]["accuracy"] == 100
    assert dex["moves"]["metalsound"]["accuracy"] == 100
    assert dex["moves"]["frostbreath"]["accuracy"] == 100


def test_commander_pass_only_and_cts_privacy_on_md():
    sess = open_channel_session("gen9championsvgc2026regmd", masks="joint", username="p1")
    sess.feed_many([
        "|player|p1|p1||",
        "|player|p2|p2||",
        "|teamsize|p1|6",
        "|teamsize|p2|6",
        "|poke|p1|Dondozo, L50, M|",
        "|poke|p1|Tatsugiri, L50, F|",
        "|poke|p1|Heatran, L50, M|",
        "|poke|p1|Latias, L50, F|",
        "|poke|p2|Latios, L50, M|",
        "|poke|p2|Regieleki, L50|",
        "|teampreview|4",
        "|start",
        "|switch|p1a: Dondozo|Dondozo, L50, M|225/225",
        "|switch|p1b: Tatsugiri|Tatsugiri, L50, F|143/143",
        "|switch|p2a: Latios|Latios, L50, M|100/100",
        "|switch|p2b: Regieleki|Regieleki, L50|100/100",
        "|-activate|p1b: Tatsugiri|ability: Commander|[of] p1a: Dondozo",
        "|-boost|p1a: Dondozo|atk|2",
        "|turn|1",
    ])
    req = {
        "active": [
            {
                "moves": [
                    {"move": "Order Up", "id": "orderup", "pp": 12, "maxpp": 12, "target": "normal", "disabled": False},
                    {"move": "Protect", "id": "protect", "pp": 12, "maxpp": 12, "target": "self", "disabled": False},
                ],
                "trapped": True,
            },
            None,
        ],
        "side": {
            "name": "p1",
            "id": "p1",
            "pokemon": [
                {
                    "ident": "p1: Dondozo", "details": "Dondozo, L50, M", "condition": "225/225",
                    "active": True, "stats": {"atk": 152, "def": 135, "spa": 76, "spd": 86, "spe": 55},
                    "moves": ["orderup", "protect"], "baseAbility": "unaware", "item": "leftovers",
                    "ability": "unaware", "commanding": False, "reviving": False,
                },
                {
                    "ident": "p1: Tatsugiri", "details": "Tatsugiri, L50, F", "condition": "143/143",
                    "active": True, "stats": {"atk": 63, "def": 80, "spa": 172, "spd": 115, "spe": 134},
                    "moves": ["dracometeor", "muddywater"], "baseAbility": "commander", "item": "tatsugirinite",
                    "ability": "commander", "commanding": True, "reviving": False,
                },
            ],
        },
    }
    sess.feed("|request|" + json.dumps(req))
    assert sess.error is None
    assert sess.unknown_names == 0
    assert sess.needs_action is True
    legal = np.where(sess.mask)[0]
    assert len(legal) > 0
    # Every legal joint choice must have slot 1 == pass (46) for commanding Tatsugiri.
    for idx in legal:
        a0, a1 = sess.space.split_joint(int(idx))
        assert a1 == sess.space.pass_index
    # CTS privacy: opponent Latios & Regieleki have 0 known moves before acting.
    cols = champions_vgc_columns()
    for foe_i in (0, 1):
        for mv_i in range(4):
            assert sess.obs[cols.index(f"foe{foe_i}.move{mv_i}_known")] == 0.0


def test_illusion_disguised_as_active_ally_keeps_the_real_one_targetable():
    """Dec 8 regression: Zoroark switched in disguised as its side's active Dragapult. The switch handler cleared the
    real Dragapult's slot (row None), so after |replace| the bot saw no foe there and single-target moves lost every
    target (pikapro mask = pass only while Showdown offered moves; the OTS searcher raised 'Disjoint legal commands')."""
    sess = open_channel_session("gen9championsvgc2026regmd", masks="joint", username="p2")
    sess.feed_many([
        "|player|p1|p1||",
        "|player|p2|p2||",
        "|teamsize|p1|4",
        "|teamsize|p2|4",
        "|poke|p1|Venusaur, L50, F|",
        "|poke|p1|Dragapult, L50, M|",
        "|poke|p1|Zoroark, L50, M|",
        "|poke|p1|Charizard, L50, F|",
        "|poke|p2|Primarina, L50, M|",
        "|poke|p2|Arcanine, L50, M|",
        "|teampreview|4",
        "|start",
        "|switch|p1a: Venusaur|Venusaur, L50, F|100/100",
        "|switch|p1b: Dragapult|Dragapult, L50, M|100/100",
        "|switch|p2a: Primarina|Primarina, L50, M|187/187",
        "|switch|p2b: Arcanine|Arcanine, L50, M|167/167",
        "|turn|1",
        "|move|p2a: Primarina|Moonblast|p1a: Venusaur",
        "|-damage|p1a: Venusaur|0 fnt",
        "|faint|p1a: Venusaur",
        "|upkeep",
        "|switch|p1a: Dragapult|Dragapult, L50, M|100/100",
        "|turn|2",
        "|move|p2b: Arcanine|Flare Blitz|p1a: Dragapult",
        "|-damage|p1a: Dragapult|40/100",
        "|replace|p1a: Zoroark|Zoroark, L50, M",
        "|-end|p1a: Zoroark|Illusion",
        "|upkeep",
        "|turn|3",
    ])

    def mon(ident, details, cond, moves):
        return {"ident": ident, "details": details, "condition": cond, "active": True,
                "stats": {"atk": 100, "def": 100, "spa": 100, "spd": 100, "spe": 100}, "moves": moves,
                "baseAbility": "intimidate", "item": "", "ability": "intimidate", "commanding": False, "reviving": False}

    move = {"move": "Flare Blitz", "id": "flareblitz", "pp": 15, "maxpp": 16, "target": "normal", "disabled": False}
    sess.feed("|request|" + json.dumps({
        "active": [{"moves": [dict(move, move="Moonblast", id="moonblast")]}, {"moves": [move]}],
        "side": {"name": "p2", "id": "p2", "pokemon": [
            mon("p2: Primarina", "Primarina, L50, M", "187/187", ["moonblast"]),
            mon("p2: Arcanine", "Arcanine, L50, M", "167/167", ["flareblitz"]),
        ]},
    }))
    assert sess.error is None
    foe = sess._active_slots["p1"]
    rows = {m.species_id: m.row for m in sess._public_mons["p1"]}
    assert foe[0].row == rows["zoroark"] and foe[0].hp == 40
    assert foe[1].row == rows["dragapult"] and foe[1].hp == 100
    # Both of our Pokemon can hit the real Dragapult in foe slot B (target 2).
    assert sess.mask[sess.encode_command("move 1 2, move 1 2")]
