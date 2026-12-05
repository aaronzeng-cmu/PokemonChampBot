from __future__ import annotations

import copy
import shutil

import numpy as np
import pytest
from scipy.optimize import linprog

from config.regulation import REGULATION
from config.settings import SHOWDOWN_DIR
from src.doubles.planning.matrix_game import solve_matrix_game
from src.doubles.planning.simultaneous_search import SampledWorld, SearchConfig, search_one_turn
from src.doubles.planning.showdown_matrix_evaluator import ShowdownMatrixEvaluator
from src.doubles.rl.state_fork_collector import ShowdownBattleBridge


@pytest.mark.parametrize("matrix,expected", [
    ([[1, -1], [-1, 1]], [0.5, 0.5]),
    ([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], [1/3, 1/3, 1/3]),
    ([[0.4, 0.4], [-0.4, -0.4]], [1, 0]),
    ([[0.7]], [1]),
])
def test_known_games(matrix, expected):
    solved = solve_matrix_game(matrix)
    assert solved.row_strategy == pytest.approx(expected, abs=0.002)
    assert solved.converged
    assert solved.duality_gap <= 0.001
    assert solved.lower_bound <= solved.value + 1e-12 <= solved.upper_bound + 1e-12


def test_regret_matching_against_independent_linear_program():
    a = np.array([[0.9, -0.3], [-0.8, 0.5], [-0.9, -0.9]])
    # Maximize v subject to p A >= v, sum(p)=1, p>=0.
    lp = linprog([0, 0, 0, -1], A_ub=np.c_[-a.T, np.ones(2)], b_ub=[0, 0],
                 A_eq=[[1, 1, 1, 0]], b_eq=[1], bounds=[(0, 1)]*3 + [(None, None)])
    assert lp.success
    solved = solve_matrix_game(a, max_iterations=50_000, tolerance=0.005)
    assert solved.converged
    assert solved.value == pytest.approx(lp.x[-1], abs=0.005)
    assert solved.row_strategy == pytest.approx(lp.x[:3], abs=0.015)
    opposite = solve_matrix_game(-a.T, max_iterations=50_000, tolerance=0.005)
    assert opposite.value == pytest.approx(-solved.value, abs=1e-12)


def test_blend_is_explicit_and_not_reported_as_original_nash():
    a = [[1, -1], [-1, 1]]
    result = solve_matrix_game(a, worst_case_weight=0, opponent_prior=[1, 0])
    assert result.row_strategy[0] > 0.999
    assert result.objective_gap <= 0.001
    assert result.duality_gap > 0.9
    with pytest.raises(ValueError, match="explicit"):
        solve_matrix_game(a, worst_case_weight=0.5)


def test_iteration_limit_is_reported():
    result = solve_matrix_game([[0.7, 0.5], [0.1, 0.2]], max_iterations=1, tolerance=0)
    assert not result.converged
    assert result.iterations == 1


@pytest.mark.parametrize("bad", [[], [[]], [1, 2], [[np.nan]], [[np.inf]], [[1.1]]])
def test_invalid_matrix(bad):
    with pytest.raises(ValueError):
        solve_matrix_game(bad)


@pytest.mark.parametrize("kwargs", [dict(max_iterations=0), dict(max_iterations=True),
    dict(tolerance=np.nan), dict(worst_case_weight=-1), dict(opponent_prior=[0.2, 0.2]),
    dict(opponent_prior=[-1, 2])])
def test_invalid_solver_parameters(kwargs):
    with pytest.raises(ValueError):
        solve_matrix_game([[0, 1]], **kwargs)


def test_worlds_average_before_solving_with_common_rng_and_bounded_batches():
    seen = []
    worlds = [SampledWorld("one", [[1, -1], [0, 0]], 3),
              SampledWorld("two", [[-1, 1], [0.5, 0.5]], 1)]
    def evaluate(jobs):
        seen.append(jobs)
        return [job.world.state[job.row][job.column] for job in jobs]
    cfg = SearchConfig(seeds_per_world=3, batch_size=5)
    result = search_one_turn(["A", "B"], ["C", "D"], worlds, evaluate, seed=41, config=cfg)
    assert np.asarray(result.payoff) == pytest.approx(np.array([[0.5, -0.5], [0.125, 0.125]]))
    assert result.solution.row_strategy[1] > 0.995
    assert result.transitions == 24
    assert max(map(len, seen)) == 5
    assert np.asarray(result.rng_standard_error) == pytest.approx(np.zeros((2, 2)))
    for wi, world in enumerate(worlds):
        for si in range(3):
            seeds = {job.seed for batch in seen for job in batch if job.world == world and job.seed_index == si}
            assert seeds == {result.seeds[wi][si]}
    assert result.seeds[0] != result.seeds[1]
    again = search_one_turn(["A", "B"], ["C", "D"], worlds, evaluate, seed=41, config=cfg)
    assert result == again


def test_chance_standard_error_and_sampling():
    result = search_one_turn([0, 1], [0, 1], [SampledWorld("w", None)],
        lambda jobs: [(-1 if j.seed_index == 0 else 1) for j in jobs], seed=3,
        config=SearchConfig(seeds_per_world=2))
    assert np.asarray(result.rng_standard_error) == pytest.approx(np.ones((2, 2)))
    rng = np.random.default_rng(42)
    samples = [result.sample_row(rng) for _ in range(1000)]
    assert 400 < sum(samples) < 600
    single = search_one_turn([0], [0], [SampledWorld("w", None)], lambda jobs: [0]*len(jobs),
                             seed=1, config=SearchConfig(seeds_per_world=1))
    assert single.rng_standard_error is None


def test_budget_and_prior_reject_before_evaluation():
    def forbidden(_):
        pytest.fail("should reject before any simulation")
    with pytest.raises(ValueError, match="budget"):
        search_one_turn([0, 1], [0, 1], [SampledWorld("w", None)], forbidden, seed=1,
                        config=SearchConfig(max_transitions=1))
    with pytest.raises(ValueError, match="probability vector"):
        search_one_turn([0], [0], [SampledWorld("w", None)], forbidden, seed=1, opponent_prior=[0])


@pytest.mark.parametrize("values", [[np.nan], [2], [], [0, 0]])
def test_missing_or_bad_cell_aborts(values):
    with pytest.raises(ValueError, match="one finite root"):
        search_one_turn([0], [0], [SampledWorld("w", None)], lambda _: values, seed=1,
                        config=SearchConfig(seeds_per_world=1))


@pytest.mark.parametrize("worlds", [[], [SampledWorld("w", None, 0)],
    [SampledWorld("w", None, np.nan)], [SampledWorld("w", None), SampledWorld("w", None)]])
def test_invalid_worlds(worlds):
    with pytest.raises(ValueError):
        search_one_turn([0], [0], worlds, lambda _: [], seed=1)


class BoundaryBridge:
    """Only for exercising adapter control flow at hard-to-reach boundaries."""

    def __init__(self, outcome):
        self.initial = dict(turn=1, requestState="move", ended=False, winner=None,
            sides=[dict(id="p1", name="A"), dict(id="p2", name="B")])
        self.state = copy.deepcopy(self.initial)
        self.outcome = outcome

    def snapshot(self):
        return dict(state=copy.deepcopy(self.state), summary=copy.deepcopy(self.state))

    def restore(self, state):
        self.state = copy.deepcopy(state)

    def request(self):
        return dict(summary=copy.deepcopy(self.state), sides=[dict(requestState="move"), dict(requestState="move")])

    def reseed(self, seed):
        self.state["seed"] = seed

    def choose(self, side, choice):
        if side == "p2":
            self.state.update(self.outcome)
        return dict(accepted=True)


@pytest.mark.parametrize("side,winner,value", [("p1", "A", 1), ("p2", "A", -1),
    ("p2", "B", 1), ("p1", None, 0)])
def test_terminal_bypasses_projection_and_critic(side, winner, value):
    bridge = BoundaryBridge(dict(ended=True, winner=winner))
    def forbidden(*_):
        pytest.fail("terminal results must not query the value net")
    evaluate = ShowdownMatrixEvaluator(bridge, root_side=side,
        project_observation=forbidden, evaluate_observations=forbidden)
    result = search_one_turn([0], [0], [SampledWorld("root", bridge.initial)], evaluate,
        seed=1, config=SearchConfig(seeds_per_world=1))
    assert result.payoff == ((value,),)
    assert bridge.state == bridge.initial


@pytest.mark.parametrize("outcome", [dict(requestState="switch"),
    dict(turn=2, requestState="switch"), dict(turn=3)])
def test_pending_turn_or_replacement_aborts_and_restores(outcome):
    bridge = BoundaryBridge(outcome)
    evaluate = ShowdownMatrixEvaluator(bridge, root_side="p1",
        project_observation=lambda *_: None, evaluate_observations=lambda _: [0])
    with pytest.raises(ValueError, match="continuation policy"):
        search_one_turn([0], [0], [SampledWorld("root", bridge.initial)], evaluate,
            seed=1, config=SearchConfig(seeds_per_world=1))
    assert bridge.state == bridge.initial


@pytest.mark.parametrize("estimates", [[], [np.nan], [1.1]])
def test_critic_failure_restores_original_state(estimates):
    bridge = BoundaryBridge(dict(turn=2))
    evaluate = ShowdownMatrixEvaluator(bridge, root_side="p1",
        project_observation=lambda *_: "public only", evaluate_observations=lambda _: estimates)
    with pytest.raises(ValueError, match="critic"):
        search_one_turn([0], [0], [SampledWorld("root", bridge.initial)], evaluate,
            seed=1, config=SearchConfig(seeds_per_world=1))
    assert bridge.state == bridge.initial


# A fixed mechanics fixture, independent of the user's live team. It tests
# stepping/restoration, not current team legality or competitive strength.
TEAM = "\n\n".join(f"{species}\nAbility: {ability}\nLevel: 50\n- Protect\n- {move}"
    for species, ability, move in [("Blastoise", "Torrent", "Surf"),
        ("Raichu", "Static", "Thunderbolt"), ("Charizard", "Blaze", "Flamethrower"),
        ("Snorlax", "Thick Fat", "Body Slam")])


@pytest.mark.skipif(shutil.which("node") is None or not (SHOWDOWN_DIR / "dist/sim/index.js").is_file(),
                    reason="requires local compiled Showdown and Node")
def test_real_showdown_matrix_restores_state_and_respects_projection():
    with ShowdownBattleBridge(simulator_root=SHOWDOWN_DIR) as bridge:
        bridge.create(dict(formatid=REGULATION.doubles_format, seed=[1, 2, 3, 4],
            p1={"name": "A", "team": TEAM}, p2={"name": "B", "team": TEAM}))
        assert bridge.choose("p1", "team 1234")["accepted"]
        assert bridge.choose("p2", "team 1234")["accepted"]
        root = bridge.snapshot()
        observations = []
        def project(state, side):
            # Public turn number only. The synthetic critic is intentionally
            # constant: this proves plumbing, not a trained value estimate.
            return {"turn": state["turn"], "side": side}
        def critic(batch):
            observations.extend(batch)
            assert all(set(o) == {"turn", "side"} for o in batch)
            return [0.25] * len(batch)
        for side in ("p1", "p2"):
            evaluate = ShowdownMatrixEvaluator(bridge, root_side=side,
                project_observation=project, evaluate_observations=critic)
            result = search_one_turn(["move 1, move 1", "move 2, move 2 +1"],
                ["move 1, move 1"], [SampledWorld("root", root["state"])], evaluate,
                seed=7, config=SearchConfig(seeds_per_world=2))
            assert np.asarray(result.payoff) == pytest.approx(np.full((2, 1), 0.25))
            assert all(o["turn"] == root["summary"]["turn"] + 1 for o in observations)
            assert bridge.snapshot()["state_hash"] == root["state_hash"]
            with pytest.raises(ValueError, match="illegal matrix"):
                search_one_turn(["move 99, move 99"], ["move 1, move 1"],
                    [SampledWorld("root", root["state"])], evaluate,
                    seed=7, config=SearchConfig(seeds_per_world=1))
            assert bridge.snapshot()["state_hash"] == root["state_hash"]
