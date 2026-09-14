from types import SimpleNamespace

import pytest

from src.doubles.rl.rewards import BattleSnapshot, RewardConfig, calc_step_reward
from src.doubles.rl.transition_dataset import discounted_return_to_go
from scripts.evaluate_league import _state_fingerprint


def _battle(*, our_hp=1.0, opp_hp=1.0, won=False, lost=False, status=None, boost=0):
    mon = SimpleNamespace(
        current_hp_fraction=our_hp,
        fainted=False,
        status=status,
        boosts={"atk": boost},
    )
    opp = SimpleNamespace(
        current_hp_fraction=opp_hp,
        fainted=False,
        status=None,
        boosts={"atk": 0},
    )
    return SimpleNamespace(
        team={"a": mon},
        opponent_team={"b": opp},
        active_pokemon=[mon, None],
        opponent_active_pokemon=[opp, None],
        side_conditions={},
        opponent_side_conditions={},
        won=won,
        lost=lost,
    )


def test_legacy_reward_contract_preserves_damage_and_terminal_bonus() -> None:
    first = BattleSnapshot.from_battle(_battle(our_hp=1.0, opp_hp=1.0))
    reward, _ = calc_step_reward(
        first,
        _battle(our_hp=0.8, opp_hp=0.4, won=True),
    )
    assert reward == pytest.approx(0.6 - 0.2 + 5.0)


def test_terminal_potential_uses_boosts_and_does_not_penalize_setup_by_name() -> None:
    config = RewardConfig(mode="terminal_potential", gamma=1.0)
    first = BattleSnapshot.from_battle(_battle(boost=0))
    reward, _ = calc_step_reward(first, _battle(boost=1), config)
    assert reward > 0.0


def test_cycle_and_timeout_penalties_are_explicit() -> None:
    config = RewardConfig(
        mode="terminal_potential",
        gamma=1.0,
        cycle_penalty=0.25,
        timeout_penalty=-1.0,
    )
    first = BattleSnapshot.from_battle(_battle())
    reward, _ = calc_step_reward(
        first,
        _battle(),
        config,
        cycle_seen=True,
        timeout=True,
    )
    assert reward == pytest.approx(-1.25)


def test_side_condition_activation_turns_are_not_magnitudes() -> None:
    base = _battle()
    base.side_conditions = {"reflect": 1}
    refreshed = _battle()
    refreshed.side_conditions = {"reflect": 5}
    assert BattleSnapshot.from_battle(base).field_score == pytest.approx(
        BattleSnapshot.from_battle(refreshed).field_score
    )

    hazard = _battle()
    hazard.side_conditions = {"spikes": 3}
    assert BattleSnapshot.from_battle(hazard).field_score < 0
    opponent_hazard = _battle()
    opponent_hazard.opponent_side_conditions = {"spikes": 3}
    assert BattleSnapshot.from_battle(opponent_hazard).field_score > 0

    expired = _battle()
    expired.side_conditions = {"reflect": 0}
    assert BattleSnapshot.from_battle(expired).field_score == pytest.approx(0.0)
    assert BattleSnapshot.from_battle(base).field_score > BattleSnapshot.from_battle(expired).field_score


def test_revealing_healthy_opponent_does_not_change_potential() -> None:
    first = _battle()
    revealed = _battle()
    hidden = SimpleNamespace(current_hp_fraction=1.0, fainted=False, status=None, boosts={"atk": 0})
    revealed.opponent_team = {"b": revealed.opponent_team["b"], "c": hidden}
    before = BattleSnapshot.from_battle(first)
    after = BattleSnapshot.from_battle(revealed)
    assert after.weighted_potential(RewardConfig(mode="terminal_potential", gamma=1.0)) == pytest.approx(
        before.weighted_potential(RewardConfig(mode="terminal_potential", gamma=1.0))
    )


def test_neutral_switch_is_potential_neutral() -> None:
    first = _battle()
    switched = _battle()
    roster = {
        "a": SimpleNamespace(current_hp_fraction=1.0, fainted=False, status=None, boosts={"atk": 0}),
        "c": SimpleNamespace(current_hp_fraction=1.0, fainted=False, status=None, boosts={"atk": 0}),
    }
    first.team = roster
    switched.team = roster
    first.active_pokemon = [roster["a"], None]
    switched.active_pokemon = [switched.team["c"], None]
    config = RewardConfig(mode="terminal_potential", gamma=1.0)
    reward, _ = calc_step_reward(BattleSnapshot.from_battle(first), switched, config)
    assert reward == pytest.approx(0.0)


def test_reward_fingerprint_includes_identity_and_force_switch_context() -> None:
    first = _battle()
    second = _battle()
    second.active_pokemon = [SimpleNamespace(species="different", fainted=False), None]
    second.force_switch = [True, False]
    assert BattleSnapshot.from_battle(first).fingerprint() != BattleSnapshot.from_battle(second).fingerprint()


def test_reward_fingerprint_matches_evaluator_observable_identity() -> None:
    battle = _battle()
    battle.active_pokemon[0].species = "alpha"
    battle.opponent_active_pokemon[0].species = "beta"
    battle.force_switch = [False, True]
    snapshot = BattleSnapshot.from_battle(battle)
    observation = __import__("numpy").zeros((39, 25), dtype="float32")
    row = {
        "obs": observation,
        "active_species": list(snapshot.active_species),
        "opponent_active_species": list(snapshot.opponent_active_species),
        "force_switch": list(snapshot.force_switch),
        "remaining_team_count": snapshot.remaining_team_count,
        "remaining_opponent_team_count": snapshot.remaining_opponent_team_count,
    }
    assert snapshot.fingerprint(observation) == _state_fingerprint(row)


def test_reward_contract_hash_changes_with_reward_configuration() -> None:
    dense = RewardConfig(mode="legacy_dense")
    potential = RewardConfig(mode="terminal_potential")
    assert dense.contract_payload()["schema_version"] == 1
    assert dense.contract_hash() != potential.contract_hash()


def test_discounted_return_to_go_uses_per_transition_discounts() -> None:
    returns = discounted_return_to_go(
        [1.0, 2.0, 3.0],
        [0.5, 0.25, 0.0],
        terminated=[False, False, True],
        truncated=[False, False, False],
    )
    assert returns == pytest.approx([2.375, 2.75, 3.0])


def test_discounted_return_to_go_rejects_terminal_bootstrap() -> None:
    with pytest.raises(ValueError, match="zero discount"):
        discounted_return_to_go([1.0], [0.99], terminated=[True])
