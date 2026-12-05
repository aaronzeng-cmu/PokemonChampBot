"""Offline, one-turn sampled-world matrix search with explicit work accounting.

The caller supplies legal, policy-ranked *joint* actions (targets included),
worlds consistent with public evidence, and a real transition/value evaluator.
No damage heuristic or hidden-state policy inference is silently substituted.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.doubles.planning.matrix_game import MatrixSolution, solve_matrix_game


@dataclass(frozen=True)
class SearchConfig:
    seeds_per_world: int = 16
    batch_size: int = 256
    max_transitions: int = 65_536
    solver_iterations: int = 10_000
    solver_tolerance: float = 1e-3
    worst_case_weight: float = 1.0

    def __post_init__(self) -> None:
        for name in ("seeds_per_world", "batch_size", "max_transitions", "solver_iterations"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not np.isfinite(self.solver_tolerance) or self.solver_tolerance < 0:
            raise ValueError("solver_tolerance must be finite and nonnegative")
        if not np.isfinite(self.worst_case_weight) or not 0 <= self.worst_case_weight <= 1:
            raise ValueError("worst_case_weight must be in [0, 1]")


@dataclass(frozen=True)
class SampledWorld:
    world_id: str
    state: Any
    weight: float = 1.0


@dataclass(frozen=True)
class EvaluationJob:
    world: SampledWorld
    row: int
    column: int
    our_action: Any
    opponent_action: Any
    seed_index: int
    seed: tuple[int, int, int, int]


@dataclass(frozen=True)
class SearchResult:
    payoff: tuple[tuple[float, ...], ...]
    solution: MatrixSolution
    world_ids: tuple[str, ...]
    world_weights: tuple[float, ...]
    seeds: tuple[tuple[tuple[int, ...], ...], ...]
    transitions: int
    # Conditional RNG standard errors, holding sampled worlds fixed. This is
    # NOT a confidence interval for the belief distribution or the value net.
    rng_standard_error: tuple[tuple[float, ...], ...] | None

    def sample_row(self, rng: np.random.Generator) -> int:
        """Sample the mixed strategy; argmax would destroy its protection."""
        return int(rng.choice(len(self.solution.row_strategy), p=self.solution.row_strategy))


BatchEvaluator = Callable[[Sequence[EvaluationJob]], Sequence[float]]


def search_one_turn(
    our_actions: Sequence[Any],
    opponent_actions: Sequence[Any],
    worlds: Sequence[SampledWorld],
    evaluate_batch: BatchEvaluator,
    *,
    seed: int,
    config: SearchConfig | None = None,
    opponent_prior: Sequence[float] | None = None,
) -> SearchResult:
    """Average each cell over chance and worlds, THEN solve one root game.

Rows/columns must have the same semantic identity and be legal in every world.
World-dependent action sets/legality require a later information-set solver;
do not pad absent actions with zero values or average independently solved
world policies. This prototype does not model an informed opponent conditioning
on its hidden set. Top-K selection and belief sampling belong to the caller.

Within each world, sibling cells reuse the same seed bank (common random
numbers), but worlds have separate banks. Each job must restore a fresh copy
of its world before stepping. The evaluator returns root-side values [-1,1],
with exact terminal outcomes overriding the value net. Exceptions or incomplete
batches abort the entire search. Never silently drop an illegal cell or timeout.
"""
    cfg = config or SearchConfig()
    n, m, w = len(our_actions), len(opponent_actions), len(worlds)
    if not n or not m or not w:
        raise ValueError("actions and worlds must be nonempty")
    ids = tuple(world.world_id for world in worlds)
    if any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != w:
        raise ValueError("world IDs must be nonempty and unique")
    weights = np.asarray([world.weight for world in worlds], dtype=np.float64)
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("world weights must be finite and positive")
    weights /= weights.max()
    weights /= weights.sum()
    count = w * n * m * cfg.seeds_per_world
    if count > cfg.max_transitions:
        raise ValueError(f"search needs {count} transitions; budget is {cfg.max_transitions}")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    # Validate solve parameters before doing any potentially expensive work.
    solve_matrix_game(
        np.zeros((n, m)), max_iterations=1,
        worst_case_weight=cfg.worst_case_weight, opponent_prior=opponent_prior,
    )
    bank = np.random.default_rng(seed).integers(0, 65536, (w, cfg.seeds_per_world, 4))
    means, m2 = np.zeros((w, n, m)), np.zeros((w, n, m))
    jobs: list[EvaluationJob] = []
    indices: list[int] = []

    def flush() -> None:
        values = np.asarray(evaluate_batch(tuple(jobs)), dtype=np.float64)
        if values.shape != (len(jobs),) or not np.isfinite(values).all() or np.any(np.abs(values) > 1):
            raise ValueError("evaluator must return one finite root value in [-1,1] per job")
        for job, wi, value in zip(jobs, indices, values, strict=True):
            key = (wi, job.row, job.column)
            delta = value - means[key]
            means[key] += delta / (job.seed_index + 1)
            m2[key] += delta * (value - means[key])
        jobs.clear()
        indices.clear()

    for wi, world in enumerate(worlds):
        for i, action in enumerate(our_actions):
            for j, reply in enumerate(opponent_actions):
                for si in range(cfg.seeds_per_world):
                    jobs.append(EvaluationJob(world, i, j, action, reply, si, tuple(int(x) for x in bank[wi, si])))
                    indices.append(wi)
                    if len(jobs) == cfg.batch_size:
                        flush()
    if jobs:
        flush()
    payoff = np.clip(np.einsum("w,wij->ij", weights, means), -1, 1)
    error = None
    if cfg.seeds_per_world > 1:
        variance = np.maximum(m2, 0) / (cfg.seeds_per_world - 1)
        error_array = np.sqrt(np.einsum("w,wij->ij", weights ** 2, variance) / cfg.seeds_per_world)
        error = tuple(tuple(float(x) for x in row) for row in error_array)
    solution = solve_matrix_game(
        payoff, max_iterations=cfg.solver_iterations, tolerance=cfg.solver_tolerance,
        worst_case_weight=cfg.worst_case_weight, opponent_prior=opponent_prior,
    )
    return SearchResult(
        tuple(tuple(float(x) for x in row) for row in payoff), solution, ids,
        tuple(float(x) for x in weights),
        tuple(tuple(tuple(int(x) for x in draw) for draw in world) for world in bank),
        count, error,
    )
