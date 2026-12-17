"""Recorded turn-four decision and matched, player-visible continuations."""
from itertools import product
import json
import subprocess

import numpy as np
import pytest
import torch

from scripts import eval_singles_replacements as study
from src.doubles.selfplay.common import showdown_engine_root
from src.singles.selfplay.native_singles_policy import SinglesSlotObservation


@pytest.mark.skipif(not study.MODELS[0].exists(), reason="Requires the live Singles checkpoint")
@pytest.mark.parametrize("battle", [1, 2])
def test_switch_public_history_matches_native_replacement_inputs(battle):
    from scripts.eval_singles_casebook import build_board, load_own_team_from_export, recorded_cases
    from src.cv_bridge.switch_singles_advisor import SwitchSinglesPolicyAdvisor

    advisor = SwitchSinglesPolicyAdvisor()
    specs, packed = load_own_team_from_export(study.TEAM)
    case = next(c for name, c in recorded_cases() if name == "dec13_singles" and c["battle"] == battle
                and c["phase"] == "FORCE_SWITCH")
    sm = build_board(case, specs, advisor.dex, corrected=True)
    pk = study.load_pikapro()
    if battle == 1:
        game = study.position(pk, "bulky", "reflect_8", "heatran", 77)
        moves = [(1, "Regieleki", "Reflect"), (3, "Primarina", "Energy Ball"), (4, "Primarina", "Energy Ball")]
    else:
        # Reproduce the observed damage and pivot. Unseen moves and spreads are placeholders.
        foe = "]".join([
            "Blastoise|||Torrent|Surf|Modest|,,,32,2,32||||50|",
            "Charizard|||Blaze|Flamethrower|Timid|,,,32,2,32||||50|",
            "Dragonite|||Multiscale|DragonClaw|Adamant|,32,2,,,32||||50|",
            "Bellibolt|||Electromorphosis|Thunderbolt|Modest|,,,32,2,32||||50|",
            "Gengar||FocusSash|CursedBody|FocusBlast|Timid|,,,32,2,32||||50|",
            "Meowscarada|||Protean|Uturn|Jolly|,32,,2,,32||||50|",
        ])
        game = pk.Battle(study.FORMAT, (study.OURS, foe), seed=189)
        for orders in [("team 615", "team 563"), ("move 4", "move 1"), ("move 2", "move 1"),
                       (None, "switch 2"), ("move 2", "move 1"), (None, "switch 3")]:
            study.advance(game, orders)
        assert "|-damage|p1a: Baxcalibur|17/191" in game.log("p1", 0)
        assert "|-damage|p2a: Meowscarada|12/100" in game.log("p1", 0)
        moves = [(1, "Gengar", "Focus Blast"), (3, "Meowscarada", "U-turn")]
    expected_moves = sm.opp_revealed_moves.copy()
    sm.opp_move_turns.clear()
    sm.opp_revealed_moves.clear()
    for turn, sp, move in moves:
        sm.turn = turn
        for frame in range(3):
            sm.update_log_and_popups(10 * turn + frame, f"The opposing {sp} used {move}!", [])
    assert sm.opp_revealed_moves == expected_moves
    if battle == 1:
        assert sm.opp_move_turns["primarina", "Energy Ball"] == {3, 4}
    inputs = []
    hook = advisor.model.register_forward_pre_hook(lambda model, args: inputs.append(args))
    try:
        assert advisor.recommend(sm, packed, "FORCE_SWITCH")["ok"]
    finally:
        hook.remove()
    _, obs, mask = study.observe(game, 0, advisor.layout)
    np.testing.assert_array_equal(inputs[0][0][0].cpu().numpy(), obs)
    np.testing.assert_array_equal(inputs[0][1][0].cpu().numpy(), mask)
    sm.reset_battle()
    assert not sm.opp_move_turns


def test_showdown_accepts_all_singles_replacement_teams():
    check = """
    const {Teams, TeamValidator} = require(process.argv[1] + '/dist/sim');
    const data = JSON.parse(require('fs').readFileSync(0, 'utf8'));
    const validator = TeamValidator.get(data.format);
    for (const team of [Teams.import(data.ours), ...data.others.map(t => Teams.unpack(t))]) {
        const errors = validator.validateTeam(team);
        if (errors) throw new Error(errors.join(' '));
    }
    """
    others = [study.opponent(build, screen, flamethrower=flame) for build, screen, flame in
              product(study.SETUP["primarina"], study.SETUP["screens"], (False, True))]
    subprocess.run(["node", "-e", check, str(showdown_engine_root())], check=True, text=True,
                   input=json.dumps(dict(ours=study.OURS, others=others, format=study.FORMAT)), timeout=30)


def test_private_reserve_spread_hp_and_light_clay_do_not_leak():
    from pikapro.rl import ChannelSession

    pk = study.load_pikapro()
    columns = ChannelSession(study.FORMAT, masks="joint").observation["columns"]
    layout = SinglesSlotObservation.from_columns(columns)
    seen = {}
    for build, screen, back, hp in product(study.SETUP["primarina"], study.SETUP["screens"],
                                           study.SETUP["backs"], (77, 78)):
        root = study.position(pk, build, screen, back, hp)
        for entry in (None, 2, 3):
            game = root.fork(42)
            if entry:
                game.submit(0, f"switch {entry}")
                assert game.view(0).active_pokemon.species == study.ENTRIES[entry - 2]
            _, obs, mask = study.observe(game, 0, layout)
            reflect = screen != "none"
            assert obs[columns.index("foe_side.reflect")] == int(reflect)
            ref_obs, ref_mask = seen.setdefault((reflect, entry), (obs, mask))
            np.testing.assert_array_equal(obs, ref_obs)
            np.testing.assert_array_equal(mask, ref_mask)
        assert root.request_kind(0) == "force_switch"
    actual = study.position(pk, "bulky", "reflect_8", "heatran", 77, flamethrower=True)
    assert "flamethrower" in json.loads(actual.request_json(1))["side"]["pokemon"][2]["moves"]
    _, obs, mask = study.observe(actual, 0, layout)
    np.testing.assert_array_equal(obs, seen[True, None][0])
    np.testing.assert_array_equal(mask, seen[True, None][1])


@pytest.mark.skipif(not all(p.exists() for p in study.MODELS), reason="Requires both tranche 4 seeds")
def test_matched_singles_rollouts_replay_to_the_recorded_winner():
    pk = study.load_pikapro()
    root = study.position(pk, "bulky", "reflect_8", "heatran", 77)
    loaded = [study.load_native_singles_checkpoint(p, study.FORMAT) for p in study.MODELS]
    models = [record[0] for record in loaded]
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        rows = study.rollout(root, models, loaded[0][1], (0, 1), [31, 42])
    finally:
        torch.set_num_threads(previous)
    assert [row["seed"] for row in rows] == [31, 42]
    for row in rows:
        for i, entry in enumerate(study.ENTRIES, start=2):
            game = root.fork(row["seed"])
            game.submit(0, f"switch {i}")
            for turn, *cmds in row[entry]["commands"]:
                assert game.turn == turn
                study.advance(game, cmds)
            assert game.over and game.turn == row[entry]["turn"]
            assert row[entry]["score"] == (0.5 if game.winner is None else float(game.winner == 0))
    assert not root.over and root.turn == 4


def test_summary_groups_shared_draws_and_counts_ties():
    def outcome(score):
        return dict(score=score, ko=False, lost_entry=False, commands=[[5, "move 4", "move 3"]])

    rows = [dict(seed=seed, gholdengo=outcome(g), salamence=outcome(s))
            for seed, g, s in [(7, 1, 0), (7, 1, 0), (8, 0, 1), (8, 0.5, 0.5)]]
    result = study.summarize(rows)
    assert result["pairs"] == 4 and result["draws"] == 2
    assert result["gholdengo_minus_salamence"] == 0.25
    assert result["draw_interval"] == [-0.5, 1.0]
    assert result["gholdengo"]["ties"] == 1
    with pytest.raises(ValueError, match="Unbalanced"):
        study.summarize(rows[:-1])
