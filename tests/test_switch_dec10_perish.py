"""Dec 10 00:00 live session, battle 3 (Gengar Perish Song + Sableye Encore): perish counts reach the policy."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from config.regulation import REGULATION
from src.cv_bridge.switch_live_advisor import DEFAULT_CHECKPOINT, SwitchPolicyAdvisor
from src.doubles.selfplay.md_channel_session import open_channel_session
from src.doubles.selfplay.public_status import MEMBER_FIELDS, MOVE_FIELDS, STATUS_WIDTH

_spec = importlib.util.spec_from_file_location("_sm_tests_dec10_perish", Path(__file__).parent / "test_switch_state_machine.py")
_smt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_smt)
_obs, _own, _opp, _alt_team_sm, _spy_policy_lines = (
    _smt._obs, _smt._own, _smt._opp, _smt._alt_team_sm, _smt._spy_policy_lines,
)

ENEMY = ["incineroar", "primarina", "rillaboom", "sableye", "kingambit", "gengar"]
SEL = ["registeel", "raichu", "incineroar", "rillaboom"]
OWN = [("registeel", 187, 187), ("raichu", 167, 167)]

# Battle-log lines as read live (OCR noise kept: "count fellto 31 perish", "count fell to 2! perish").
T1 = ["YujiMyanmar withdrew Rillaboom!", "YujiMyanmar sent out Sableye!", "Raichu used Fake Out!",
      "It doesn't affect the opposing Sableye_", "The opposing Gengar used Perish Songl",
      "All Pokemon that heard the song will faint in three turns!", "Registeel used Iron Defensel",
      "Registeel's Defense rose sharplyl", "The opposing Gengar's perish count fell to 3!",
      "Raichu' s count fellto 31 perish", "Registeel's perish count fell to 3!",
      "The opposing Sableye's count fell to 31 perish"]
T2 = ["The opposing Gengar protected itselfl", "The opposing Sableye used Encorel", "Raichu must do an encorel",
      "Raichu used Fake Outl", "But it failedl", "Registeel used Heavy Slaml", "Raichu's perish count fell to 2!",
      "The opposing Gengar's perish count fell to 2!", "Registeel's perish count fell to 2!",
      "The opposing Sableye's count fell to 2! perish"]


def _menu(sm, t, opp):
    for dt in (0.0, 0.5):
        sm.ingest(_obs(t + dt, "TURN_DECISION", own_a=_own(0, *OWN[0]), own_b=_own(1, *OWN[1]),
                       opp_a=_opp(0, *opp[0]), opp_b=_opp(1, *opp[1])))


def _logs(sm, t, lines):
    for ln in lines:
        sm.ingest(_obs(t, "ANIMATION", log_text=ln))
        t += 6.0  # the tracker merges an identical boost line repeated within 5 s
    return t


def _battle():
    entry, sm, adv = _alt_team_sm()
    for t in (10.0, 11.0):
        sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=ENEMY, tp_own_sel=SEL))
    sm.ingest(_obs(20.0, "ANIMATION", log_text="YujiMyanmar sent out Rillaboom and Gengar!"))
    sm.ingest(_obs(21.0, "ANIMATION", log_text="Go! Registeel and Raichu!"))
    _menu(sm, 30.0, [("gengar", 100.0), ("rillaboom", 100.0)])
    return entry, sm, adv


def _counts(sm):
    pub = sm.to_public_dict()
    return ({o["species_id"]: o["perish_count"] for o in pub["own_actives"]},
            {o["species_id"]: o["perish_count"] for o in pub["opp_actives"]})


def _status_advisor(tmp_path, legacy, native):
    payload = torch.load(DEFAULT_CHECKPOINT, weights_only=True, map_location="cpu")
    payload["config"]["status_version"] = 1
    from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2
    from src.doubles.selfplay.md_channel_session import champions_vgc_action_table, SLOT_SIZE

    model = NativeSlotPolicyV2(legacy.layout.configured(payload["config"]), champions_vgc_action_table(),
                               SLOT_SIZE, width=legacy.model.width, cond_dim=legacy.model.cond_dim)
    model.initialize_from(payload["model"])
    payload["model"] = model.state_dict()
    checkpoint = tmp_path / "status.pt"
    torch.save(payload, checkpoint)
    advisor = SwitchPolicyAdvisor(checkpoint)
    advisor._use_native_pikapro = native
    return advisor


@pytest.mark.parametrize("native", [False, True])
def test_status_switch_matches_channel_and_preserves_v3_before_training(tmp_path, native):
    entry, sm, legacy = _battle()
    legacy._use_native_pikapro = native
    t = _logs(sm, 40.0, T1)
    _menu(sm, t + 5.0, [("gengar", 100.0), ("sableye", 100.0)])
    t = _logs(sm, t + 15.0, ["The opposing Gengar used Protect!", *T2])
    _menu(sm, t + 5.0, [("gengar", 100.0), ("sableye", 55.0)])
    advisor = _status_advisor(tmp_path, legacy, native)
    fed = _spy_policy_lines(advisor)
    inputs = []
    outputs = []

    def capture(module, args, result):
        inputs.append(args[0][0].cpu().numpy())
        outputs.append(tuple(t.cpu() for t in result))

    for policy in (legacy, advisor):
        policy.model.register_forward_hook(capture)
        rec = policy.recommend(sm, entry.packed_team, "TURN_DECISION", top_k=400)
        assert rec["ok"]
    for before, after in zip(*outputs, strict=True):
        torch.testing.assert_close(before, after, atol=0, rtol=0)
    np.testing.assert_array_equal(inputs[0], inputs[1][:legacy.layout.size])
    request = json.loads(next(line for line in fed if line.startswith("|request|")).split("|", 2)[2])
    # Replay actual move order, independent of the Switch adapter's synthetic reveal order.
    channel = open_channel_session(REGULATION.doubles_format, username="CalmMindVGC", team=entry.packed_team)
    channel.feed_many([line for line in fed[:fed.index("|turn|3")] if not line.startswith(("|move|", "|-start|"))])
    channel.feed_many([
        "|turn|1", "|move|p1b: Raichu|Fake Out|p2b: Sableye", "|move|p2a: Gengar|Perish Song",
        "|move|p1a: Registeel|Iron Defense", "|turn|2", "|move|p2a: Gengar|Protect",
        "|-singleturn|p2a: Gengar|Protect", "|move|p2b: Sableye|Encore|p1b: Raichu",
        "|-start|p1b: Raichu|Encore", "|move|p1b: Raichu|Fake Out", "|-fail|p1b: Raichu",
        "|move|p1a: Registeel|Heavy Slam|p2a: Gengar",
        "|-start|p1a: Registeel|perish2", "|-start|p1b: Raichu|perish2",
        "|-start|p2a: Gengar|perish2", "|-start|p2b: Sableye|perish2", "|turn|3",
        "|request|" + json.dumps(request),
    ])

    def active(vector):
        indices = vector[advisor.layout.width:advisor.layout.width + 4].astype(int)
        return vector[legacy.layout.size:].reshape(12, STATUS_WIDTH)[indices]

    observed = active(inputs[1])
    np.testing.assert_array_equal(observed, active(advisor.layout.encode_channel(channel)))
    assert observed[1, len(MEMBER_FIELDS) + 2 * len(MOVE_FIELDS) + MOVE_FIELDS.index("encored")] == 1
    for count in (3, 2, 1, None):
        sm.perish_count = lambda sp, is_opp: count
        advisor.recommend(sm, entry.packed_team, "TURN_DECISION")
        rows = active(inputs[-1])
        assert np.all(rows[:, :3].sum(axis=1) == int(count is not None))
        if count:
            assert np.all(rows[:, MEMBER_FIELDS.index(f"perish{count}")] == 1)


@pytest.mark.parametrize("native", [False, True])
def test_status_switch_matches_training_through_encore_disable_and_perish(tmp_path, native):
    """Reconstruct the same decisions as test_status_training_and_showdown_agree_by_occupant."""
    from pikapro.rl import VecEnv

    from scripts.eval_doubles_status_matchups import PANEL_PATH, load_panel
    from scripts.selfplay_slot_v2_train import _SlotVector
    from src.doubles.selfplay.common import strict_json
    from src.doubles.selfplay.md_channel_session import ChampionsActionSpace
    from src.doubles.selfplay.pikapro_env import FORMAT

    entry, sm, legacy = _battle()
    advisor = _status_advisor(tmp_path, legacy, native)
    layout = advisor.layout
    inputs = []
    advisor.model.register_forward_pre_hook(lambda _, args: inputs.append(args[0][0].cpu().numpy()))
    _, opponents, _ = load_panel(strict_json(PANEL_PATH))
    enemy = next(row for row in opponents if row.get("leads") == ["Gengar", "Sableye"])["runtime_team"]
    vector = _SlotVector(VecEnv(FORMAT, n=1, teams=[(entry.packed_team, enemy)], masks="joint",
                                opponent="external", record=True), layout)
    vector.reset(12)
    space = ChampionsActionSpace()
    t = 40.0
    for pair, lines in [
        (("team 1425", "team 1634"), ["YujiMyanmar withdrew Rillaboom!", "YujiMyanmar sent out Sableye!"]),
        (("move 1, move 3 2", "move 4 mega, move 1"), [
            "The opposing Gengar Mega Evolved into Mega Gengar!", "The opposing Sableye used Detect!",
            "Raichu used Fake Out!", "The opposing Gengar used Perish Song!",
            "All Pokemon that heard the song will faint in three turns!", "Registeel used Iron Defense!"]),
        (("move 3 1, move 4", "move 2, move 2 1"), [
            "The opposing Gengar used Protect!", "Raichu used Protect!", "The opposing Sableye used Encore!",
            "Registeel must do an encore!", "Registeel used Iron Defense!"]),
        (("move 1, move 4", "move 3 1, move 1"), [
            "The opposing Sableye used Detect!", "Raichu used Protect!", "The opposing Gengar used Disable!",
            "Registeel's Iron Defense was disabled!"]),
    ]:
        step = vector.step(np.array([[space.encode_command(cmd) for cmd in pair]], dtype=np.int64))
        t = _logs(sm, t, lines)
        _menu(sm, t + 5, [("gengar", 100.0), ("sableye", 100.0)])
        t += 15
        rec = advisor.recommend(sm, entry.packed_team, "TURN_DECISION", top_k=400)
        assert rec["ok"]

        def rows(obs):
            slots = obs[layout.width:layout.width + 4].astype(int)
            return obs[layout.base_size:].reshape(12, STATUS_WIDTH)[slots]

        np.testing.assert_array_equal(rows(inputs[-1]), rows(step.obs[0, 0]))
        if sm.opp_mega_species:
            assert all("switch" not in c["command"] for c in rec["candidates"])
    assert all(c["human"].startswith("Registeel: Struggle") for c in rec["candidates"])
    sm.opp_fainted.add("gengar")
    rec = advisor.recommend(sm, entry.packed_team, "TURN_DECISION", top_k=400)
    assert any("switch" in c["command"] for c in rec["candidates"])


def test_opponent_locks_follow_public_messages():
    _, sm, _ = _battle()
    t = _logs(sm, 40, ["The opposing Gengar used Protect!", "The opposing Gengar must do an encore!",
                       "The opposing Gengar's Protect was disabled!", "The opposing Gengar fell for the taunt!"])
    state = sm.public_status([], ["gengar"]).slots["p2a"]
    assert state.last == state.disabled == state.encored == "protect"
    assert set(state.effects) == {"taunt", "encore", "disable"}
    _logs(sm, t, ["The opposing Gengar ended its encore!", "The opposing Gengar's move is no longer disabled!",
                  "The opposing Gengar shook off the taunt!"])
    state = sm.public_status([], ["gengar"]).slots["p2a"]
    assert not state.effects and not state.encored and not state.disabled


def test_b3_perish_counts_read_from_the_log_reach_the_policy_request():
    entry, sm, adv = _battle()
    fed = _spy_policy_lines(adv)
    t = _logs(sm, 40.0, T1)
    _menu(sm, t + 5.0, [("gengar", 100.0), ("sableye", 100.0)])
    assert _counts(sm) == ({"registeel": 3, "raichu": 3}, {"gengar": 3, "sableye": 3})
    t = _logs(sm, t + 15.0, T2)
    _menu(sm, t + 5.0, [("gengar", 100.0), ("sableye", 55.0)])
    assert sm.turn == 3
    assert _counts(sm) == ({"registeel": 2, "raichu": 2}, {"gengar": 2, "sableye": 2})

    fed.clear()
    rec = adv.recommend(sm, entry.packed_team, "TURN_DECISION", top_k=3)
    assert rec["ok"]
    for line in ("|-start|p1a: Registeel|perish2", "|-start|p1b: Raichu|perish2",
                 "|-start|p2a: Gengar|perish2", "|-start|p2b: Sableye|perish2"):
        assert line in fed, line
    assert any(e["kind"] == "perish" for e in sm.recent_events)


def test_missed_turn_end_lines_carry_the_count_down_and_the_song_line_alone_starts_it():
    entry, sm, adv = _battle()
    # Only the song line is read; none of the "perish count fell to 3" lines.
    t = _logs(sm, 40.0, [ln for ln in T1 if "count" not in ln])
    _menu(sm, t + 5.0, [("gengar", 100.0), ("sableye", 100.0)])
    assert _counts(sm) == ({"registeel": 3, "raichu": 3}, {"gengar": 3, "sableye": 3})
    # Two more turns with no perish line read: 2, then 1, never below 1 while standing.
    for opp_hp in (55.0, 67.0, 70.0):
        t = _logs(sm, t + 15.0, ["Registeel used Iron Defense!"])
        _menu(sm, t + 5.0, [("gengar", 100.0), ("sableye", opp_hp)])
    assert sm.turn == 5
    assert _counts(sm) == ({"registeel": 1, "raichu": 1}, {"gengar": 1, "sableye": 1})


def test_switching_out_or_fainting_ends_the_count():
    entry, sm, adv = _battle()
    t = _logs(sm, 40.0, T1)
    _menu(sm, t + 5.0, [("gengar", 100.0), ("sableye", 100.0)])
    t = _logs(sm, t + 15.0, ["Raichu, come back!", "Go! Incineroar!", "YujiMyanmar withdrew Gengar!",
                             "YujiMyanmar sent out Incineroar!", "Registeel's perish count fell to 2!",
                             "The opposing Sableye's perish count fell to 2!"])
    for dt in (0.0, 0.5):
        sm.ingest(_obs(t + 5.0 + dt, "TURN_DECISION", own_a=_own(0, *OWN[0]), own_b=_own(1, "incineroar", 202, 202),
                       opp_a=_opp(0, "incineroar", 100.0), opp_b=_opp(1, "sableye", 60.0)))
    own, opp = _counts(sm)
    assert own == {"registeel": 2, "incineroar": None}
    assert opp == {"incineroar": None, "sableye": 2}
    assert "raichu" not in sm.own_perish and "gengar" not in sm.opp_perish

    _logs(sm, t + 20.0, ["Registeel's perish count fell to 0!", "Registeel fainted!",
                         "The opposing Sableye's perish count fell to 0!", "The opposing Sableye fainted!"])
    assert "registeel" not in sm.own_perish and "sableye" not in sm.opp_perish
