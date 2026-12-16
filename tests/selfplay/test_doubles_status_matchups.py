"""Pinned Showdown decision fixtures for locks, Struggle, and Perish escape."""
from __future__ import annotations

import json

import pytest
import numpy as np

from scripts.compare_doubles_status_runs import paired
from scripts.selfplay_slot_v2_train import _SlotVector
from src.doubles.selfplay.md_channel_session import ChampionsActionSpace, champions_vgc_columns
from src.doubles.selfplay.native_slot_policy import SlotObservation
from src.doubles.selfplay.pikapro_env import FORMAT
from src.doubles.selfplay.public_status import MEMBER_FIELDS, MOVE_FIELDS, STATUS_WIDTH
from src.cv_bridge.switch_live_advisor import DEFAULT_TEAM_PATH, DEFAULT_DEX_PATH, DEFAULT_TEAM_POOL_DIR, load_switch_team_pool

from scripts.eval_doubles_status_matchups import (
    PANEL_PATH, SIGNATURE, StatusPilot, StatusTrace, active_members, load_panel, perish_count,
)
from config.regulation import REGULATION
from src.doubles.selfplay.common import showdown_engine_root, strict_json
from src.doubles.selfplay.md_channel_session import open_channel_session
from src.doubles.selfplay.slot_v2_search import SearchBridge


@pytest.mark.parametrize("group, move", SIGNATURE.items())
def test_avoidance_control_changes_only_signature_priority(group, move):
    regular = StatusPilot(None, group, ["Sableye", "Charizard"])
    control = StatusPilot(None, group, ["Sableye", "Charizard"], avoid_signature=True)
    context = ({}, {}, [], {}, False)
    assert control.tactic({"kind": "move", "move_id": move}, *context) == -1000
    for other in {"protect", "fakeout", *SIGNATURE.values()} - {move}:
        option = {"kind": "move", "move_id": other}
        assert control.tactic(option, *context) == regular.tactic(option, *context)


def test_status_comparison_resamples_whole_families_and_excludes_ordinary():
    reference = {(family, side): dict(opponent=family, group="encore", score=0)
                 for family in range(6) for side in (0, 1)}
    reference["ordinary"] = dict(opponent=6, group="ordinary", score=1)
    candidate = {key: dict(row, score=int(row["opponent"] == 0)) for key, row in reference.items()}
    result = paired(candidate, reference)
    assert result["specialist_gain_pp"] == 16.67
    assert result["family_bootstrap_95_pp"] == [0, 50]


@pytest.fixture
def battle():
    paths, opponents, _ = load_panel(strict_json(PANEL_PATH))
    team = paths["alternate_switch_team"].read_text(encoding="utf-8")
    opponent = next(row for row in opponents if row.get("leads") == ["Gengar", "Sableye"])
    trace = StatusTrace(0)
    game = "doubles-status-fixture"
    with SearchBridge(showdown_engine_root()) as bridge:
        views = bridge.call({
            "op": "reset", "id": game, "config": {
                "format_id": REGULATION.doubles_format, "teams": [team, opponent["runtime_team"]],
                "seed": [11, 22, 33, 44], "information_mode": "cts",
            },
        })["views"]

        def packet(side):
            return bridge.call({"op": "player_channel", "id": game, "side": side, "cursor": 0})

        def play(*commands):
            nonlocal views
            choices = []
            for side, command in enumerate(commands):
                req = views[side]["request"]
                if command is None:
                    assert not req["requires_action"]
                    choices.append(None)
                    continue
                index = packet(side)["commands"].index(command)
                field, options = ("order", "preview_orders") if req["phase"] == "preview" else ("codes", "legal_pairs")
                choices.append({"decision_id": req["decision_id"], field: req[options][index]})
            result = bridge.call({"op": "step", "id": game, "choices": choices})
            assert result["accepted"], result.get("rejection")
            trace(views, choices, result)
            views = result["views"]
            return views[0]["observation"]

        yield play, packet, trace.counts


def active_features(layout, vector):
    slots = vector[layout.width:layout.width + 4].astype(int)
    return vector[layout.base_size:].reshape(12, STATUS_WIDTH)[slots]


def test_status_training_and_showdown_agree_by_occupant(battle):
    """Reordered request rows and original roster rows must resolve to the same four actives."""
    from pikapro.rl import VecEnv

    play, packet, _ = battle
    pool = load_switch_team_pool(DEFAULT_TEAM_PATH, DEFAULT_TEAM_POOL_DIR, DEFAULT_DEX_PATH)
    own = pool.set_active("registeel_raichuy_floette_a1586526").packed_team
    _, opponents, _ = load_panel(strict_json(PANEL_PATH))
    enemy = next(row for row in opponents if row.get("leads") == ["Gengar", "Sableye"])["runtime_team"]
    layout = SlotObservation.from_columns(champions_vgc_columns()).configured({"status_version": 1})
    vector = _SlotVector(VecEnv(FORMAT, n=1, teams=[(own, enemy)], masks="joint",
                                opponent="external", record=True), layout)
    step = vector.reset(12)
    space = ChampionsActionSpace()
    commands = [
        ("team 1425", "team 1634"), ("move 1, move 3 2", "move 4 mega, move 1"),
        ("move 3 1, move 4", "move 2, move 2 1"), ("move 1, move 4", "move 3 1, move 1"),
    ]
    for turn, pair in enumerate(commands, 1):
        actions = [space.encode_command(cmd) for cmd in pair]
        assert all(step.masks[0, i, action] for i, action in enumerate(actions))
        step = vector.step(np.array([actions], dtype=np.int64))
        play(*pair)
        for side in (0, 1):
            name = f"p{side + 1}"
            actual = active_features(layout, step.obs[0, side])
            replay = vector.histories[0].battle
            channel = open_channel_session(REGULATION.doubles_format, username=name, team=(own, enemy)[side])
            channel.feed_many(replay.log(name))
            channel.feed("|request|" + replay.request_json(side))
            np.testing.assert_array_equal(actual, active_features(layout, layout.encode_channel(channel)))
            player = packet(side)
            pinned = open_channel_session(REGULATION.doubles_format, username=name, team=player["own_team"])
            pinned.feed_many(player["lines"])
            pinned.feed("|request|" + json.dumps(player["request"]))
            expected = active_features(layout, layout.encode_channel(pinned))
            np.testing.assert_array_equal(actual, expected)
            if turn > 1:
                assert np.all(actual[:, MEMBER_FIELDS.index(f"perish{5-turn}")] == 1)
            if turn == 4:
                registeel = actual[0 if side == 0 else 2]
                assert registeel[MEMBER_FIELDS.index("encore")] == registeel[MEMBER_FIELDS.index("disable")] == 1
                for name in ("last", "encored", "disabled"):
                    assert registeel[len(MEMBER_FIELDS) + MOVE_FIELDS.index(name)] == 1


def test_encored_protect_remains_selectable_after_a_failed_protect(battle):
    play, _, stats = battle
    play("team 1425", "team 1634")
    play("move 4, move 3 2", "move 4 mega, move 1")
    obs = play("move 1, move 1 2", "move 2, move 2 1")

    assert stats["encore_locks"] == stats["encored_failed_moves"] == 1
    assert [move["id"] for move in obs["own_menu"][0]["moves"] if not move["disabled"]] == ["protect"]


def test_encored_fake_out_can_fail_before_the_next_request_offers_struggle(battle):
    play, _, stats = battle
    play("team 1425", "team 1634")
    play("move 1, move 3 2", "move 4 mega, move 1")
    obs = play("move 1, move 1 2", "move 2, move 2 2")

    assert stats["encore_locks"] == stats["encored_failed_moves"] == 1
    assert [move["id"] for move in obs["own_menu"][1]["moves"]] == ["struggle"]


def test_encore_with_disable_forces_struggle_and_trap_blocks_switch(battle):
    play, packet, stats = battle
    play("team 1425", "team 1634")
    play("move 1, move 3 2", "move 4 mega, move 1")
    play("move 3 1, move 4", "move 2, move 2 1")
    obs = play("move 1, move 4", "move 3 1, move 1")

    assert [perish_count(mon) for mon in active_members(obs, "ally")] == [1, 1]
    menu = obs["own_menu"][0]
    assert menu["trapped"]
    assert menu["moves"] == [{"move": "Struggle", "id": "struggle", "target": "randomNormal", "disabled": False}]
    assert not menu.get("canMegaEvo")
    player = packet(0)
    assert all(cmd.startswith("move 1,") for cmd in player["commands"])
    channel = open_channel_session(REGULATION.doubles_format, username="p1", team=player["own_team"])
    channel.feed_many(player["lines"])
    channel.feed("|request|" + json.dumps(player["request"]))
    choice = channel.encode_command("move 1, move 4")
    assert channel.mask[choice]
    assert channel.choice(choice) == "move 1, move 4"

    play("move 1, move 4", "switch 3, switch 4")
    assert stats["disable_move_locks"] == stats["lock_cant_actions"] == stats["lock_struggle_actions"] == 1
    assert stats["perish_ko_no_switch_with_bench"] == stats["perish_ko_uncertain_switch"] == 1


@pytest.mark.parametrize("take_switch", [True, False])
def test_partner_removes_trapper_and_opens_a_switch_at_count_one(battle, take_switch):
    play, packet, stats = battle
    play("team 2514", "team 1634")
    play("move 3 2, move 2 2", "move 4 mega, move 1")
    obs = play("move 2 1, move 2 1", "move 2, move 1")
    assert obs["own_menu"][0]["trapped"]
    assert not any(cmd.startswith("switch ") for cmd in packet(0)["commands"])

    play("move 2 1, move 2 1", "move 1 1, switch 3")
    obs = play(None, packet(1)["commands"][0])
    assert [perish_count(mon) for mon in active_members(obs, "ally")] == [1, 1]
    assert "switch 3, switch 4" in packet(0)["commands"]
    own_command = "switch 3, switch 4" if take_switch else "move 2 1, move 2 1"
    obs = play(own_command, packet(1)["commands"][0])
    assert stats["perish_ko_legal_switch_at_one"] == (0 if take_switch else 2)
    if take_switch:
        assert [perish_count(mon) for mon in active_members(obs, "ally")] == [None, None]
