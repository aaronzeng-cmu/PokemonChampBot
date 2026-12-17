"""Small zero-sum simultaneous games, solved by average regret matching.

Payoffs are signed root-player values in [-1, 1]. This is an independent
implementation of the public design, not the unpublished mikumiku solver.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MatrixSolution:
    row_strategy: tuple[float, ...]
    column_strategy: tuple[float, ...]
    value: float
    lower_bound: float
    upper_bound: float
    duality_gap: float
    objective_gap: float
    iterations: int
    converged: bool
    worst_case_weight: float


def _strategy(regret: np.ndarray) -> np.ndarray:
    positive = np.maximum(regret, 0.0)
    total = positive.sum()
    return positive / total if total > 0 else np.full(len(regret), 1 / len(regret))


def solve_matrix_game(
    payoff: object,
    *,
    max_iterations: int = 10_000,
    tolerance: float = 1e-3,
    worst_case_weight: float = 1.0,
    opponent_prior: object | None = None,
) -> MatrixSolution:
    """Maximize a mixture of security value and value against a fixed prior.

For alpha = worst_case_weight, solve the matrix
``B[i,j] = alpha*A[i,j] + (1-alpha)*(A @ prior)[i]``. Thus the row
player maximizes ``alpha*min_q pAq + (1-alpha)*pA prior``. Alpha=1
is ordinary minimax. This blend is OUR explicit interpretation; the author
did not publish their blending formula or coefficient. Never label alpha<1
as a Nash solution of A. ``objective_gap`` certifies only B; ``duality_gap``
and both bounds always describe the original restricted game A.

Both regrets update from the same iteration's policies. Return their average,
not the final iterate (which can cycle). Bounds exclude omitted actions and
Monte Carlo/model error; tolerance is an absolute signed-value tolerance.
"""
    a = np.asarray(payoff, dtype=np.float64)
    if a.ndim != 2 or not all(a.shape):
        raise ValueError("payoff must be a nonempty two-dimensional matrix")
    if not np.isfinite(a).all() or np.any(np.abs(a) > 1):
        raise ValueError("payoffs must be finite signed values in [-1, 1]")
    if type(max_iterations) is not int or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    if not np.isfinite(worst_case_weight) or not 0 <= worst_case_weight <= 1:
        raise ValueError("worst_case_weight must be in [0, 1]")
    if opponent_prior is None:
        if worst_case_weight != 1:
            raise ValueError("a blended objective requires an explicit opponent_prior")
        prior = np.full(a.shape[1], 1 / a.shape[1])
    else:
        prior = np.asarray(opponent_prior, dtype=np.float64)
        if (
            prior.shape != (a.shape[1],)
            or not np.isfinite(prior).all()
            or np.any(prior < 0)
            or not np.isclose(prior.sum(), 1, rtol=0, atol=1e-8)
        ):
            raise ValueError("opponent_prior must be a probability vector over columns")
        prior = prior / prior.sum()
    b = worst_case_weight * a + (1 - worst_case_weight) * (a @ prior)[:, None]
    row_regret = np.zeros(a.shape[0])
    col_regret = np.zeros(a.shape[1])
    row_sum = np.zeros_like(row_regret)
    col_sum = np.zeros_like(col_regret)
    for iteration in range(1, max_iterations + 1):
        p, q = _strategy(row_regret), _strategy(col_regret)
        row_sum += p
        col_sum += q
        row_values, col_values = b @ q, p @ b
        value = float(p @ row_values)
        row_regret += row_values - value
        col_regret += value - col_values
        # Evaluating the certificate every 32 iterations avoids unnecessary work.
        if iteration % 32 == 0 or iteration == max_iterations:
            p_avg, q_avg = row_sum / iteration, col_sum / iteration
            objective_gap = max(0.0, float((b @ q_avg).max() - (p_avg @ b).min()))
            if objective_gap <= tolerance:
                break
    lower = float((p_avg @ a).min())
    upper = float((a @ q_avg).max())
    return MatrixSolution(
        tuple(p_avg), tuple(q_avg), float(p_avg @ a @ q_avg),
        lower, upper, max(0.0, upper - lower), objective_gap,
        iteration, objective_gap <= tolerance, float(worst_case_weight),
    )


@dataclass(frozen=True)
class BayesianMatrixSolution:
    row_strategy: tuple[float, ...]
    world_column_strategies: tuple[tuple[float, ...], ...]
    value: float
    lower_bound: float
    upper_bound: float
    duality_gap: float
    objective_gap: float
    iterations: int
    converged: bool
    worst_case_weight: float
    n_worlds: int


def solve_bayesian_matrix_game(
    payoffs: object,
    *,
    world_weights: object | None = None,
    opponent_priors: object | None = None,
    max_iterations: int = 10_000,
    tolerance: float = 1e-3,
    worst_case_weight: float = 1.0,
) -> BayesianMatrixSolution:
    """Solve a zero-sum simultaneous game across W indistinguishable worlds with one row strategy.

    The searching (row) player commits to ONE strategy ``p`` across all ``W`` worlds while the
    opponent (column) player knows the realized world ``w`` and chooses ``q^(w)``. Each world ``w``
    may have its own column count ``K_c^(w)`` and opponent prior ``prior^(w)``.

    For ``alpha = worst_case_weight``, world ``w`` uses blended payoff:
      ``B^(w)[i, j] = alpha * A^(w)[i, j] + (1 - alpha) * (A^(w) @ prior^(w))[i]``.
    - ``alpha = 1.0`` solves exact Bayesian minimax: ``max_p sum_w pi_w min_{q^(w)} p^T A^(w) q^(w)``.
    - ``alpha = 0.0`` solves prior-expected best response: ``max_p sum_w pi_w p^T (A^(w) prior^(w))``.
    - When ``W = 1``, this reduces algebraically to ``solve_matrix_game``.
    """
    if not isinstance(payoffs, (list, tuple)) or not payoffs:
        raise ValueError("payoffs must be a nonempty sequence of 2D matrices")
    mats = [np.asarray(m, dtype=np.float64) for m in payoffs]
    w_count = len(mats)
    n_rows = mats[0].shape[0] if mats[0].ndim == 2 else 0
    if n_rows < 1:
        raise ValueError("each payoff matrix must be nonempty 2D")
    for m in mats:
        if m.ndim != 2 or m.shape[0] != n_rows or m.shape[1] < 1:
            raise ValueError("all world matrices must share the same row count and have >= 1 column")
        if not np.isfinite(m).all() or np.any(np.abs(m) > 1.0 + 1e-9):
            raise ValueError("payoffs must be finite signed values in [-1, 1]")
    mats = [np.clip(m, -1.0, 1.0) for m in mats]

    if type(max_iterations) is not int or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    if not np.isfinite(worst_case_weight) or not 0.0 <= worst_case_weight <= 1.0:
        raise ValueError("worst_case_weight must be in [0, 1]")

    if world_weights is None:
        w_prob = np.full(w_count, 1.0 / w_count, dtype=np.float64)
    else:
        w_prob = np.asarray(world_weights, dtype=np.float64)
        if w_prob.shape != (w_count,) or not np.isfinite(w_prob).all() or np.any(w_prob < 0) or w_prob.sum() <= 0:
            raise ValueError("world_weights must be a valid probability vector")
        w_prob = w_prob / w_prob.sum()

    priors = []
    if opponent_priors is None:
        if worst_case_weight != 1.0:
            raise ValueError("a blended Bayesian objective requires explicit opponent_priors")
        for m in mats:
            priors.append(np.full(m.shape[1], 1.0 / m.shape[1], dtype=np.float64))
    else:
        if len(opponent_priors) != w_count:
            raise ValueError("opponent_priors length must match payoffs length")
        for m, pr in zip(mats, opponent_priors, strict=True):
            pv = np.asarray(pr, dtype=np.float64)
            if pv.shape != (m.shape[1],) or not np.isfinite(pv).all() or np.any(pv < 0) or pv.sum() <= 0:
                raise ValueError("each opponent_prior must be a valid probability vector")
            priors.append(pv / pv.sum())

    blended = [
        worst_case_weight * a + (1.0 - worst_case_weight) * (a @ pr)[:, None]
        for a, pr in zip(mats, priors, strict=True)
    ]

    # Fast exact path for alpha = 0 (pure expected-value best response against priors).
    if worst_case_weight == 0.0:
        exp_row = sum(w_prob[w] * (mats[w] @ priors[w]) for w in range(w_count))
        best = int(np.argmax(exp_row))
        p_avg = np.zeros(n_rows, dtype=np.float64)
        p_avg[best] = 1.0
        q_avgs = priors
        val = float(exp_row[best])
        lower = float(sum(w_prob[w] * (p_avg @ mats[w]).min() for w in range(w_count)))
        upper = float(np.max(sum(w_prob[w] * (mats[w] @ q_avgs[w]) for w in range(w_count))))
        return BayesianMatrixSolution(
            tuple(p_avg), tuple(tuple(q) for q in q_avgs), val,
            lower, upper, max(0.0, upper - lower), 0.0, 1, True, 0.0, w_count,
        )

    row_regret = np.zeros(n_rows, dtype=np.float64)
    col_regrets = [np.zeros(m.shape[1], dtype=np.float64) for m in mats]
    row_sum = np.zeros(n_rows, dtype=np.float64)
    col_sums = [np.zeros(m.shape[1], dtype=np.float64) for m in mats]

    p_avg = np.full(n_rows, 1.0 / n_rows, dtype=np.float64)
    q_avgs = [np.full(m.shape[1], 1.0 / m.shape[1], dtype=np.float64) for m in mats]
    objective_gap = float('inf')

    for iteration in range(1, max_iterations + 1):
        p = _strategy(row_regret)
        qs = [_strategy(r) for r in col_regrets]
        row_sum += p
        for w in range(w_count):
            col_sums[w] += qs[w]

        row_values = np.zeros(n_rows, dtype=np.float64)
        for w in range(w_count):
            bw = blended[w]
            col_vals_w = p @ bw
            val_w = float(col_vals_w @ qs[w])
            col_regrets[w] += val_w - col_vals_w
            row_values += w_prob[w] * (bw @ qs[w])

        total_val = float(p @ row_values)
        row_regret += row_values - total_val

        if iteration % 32 == 0 or iteration == max_iterations:
            p_avg = row_sum / iteration
            q_avgs = [cs / iteration for cs in col_sums]
            b_row = sum(w_prob[w] * (blended[w] @ q_avgs[w]) for w in range(w_count))
            b_min = sum(w_prob[w] * float((p_avg @ blended[w]).min()) for w in range(w_count))
            objective_gap = max(0.0, float(b_row.max() - b_min))
            if objective_gap <= tolerance:
                break

    val = float(sum(w_prob[w] * float(p_avg @ mats[w] @ q_avgs[w]) for w in range(w_count)))
    lower = float(sum(w_prob[w] * float((p_avg @ mats[w]).min()) for w in range(w_count)))
    upper = float(np.max(sum(w_prob[w] * (mats[w] @ q_avgs[w]) for w in range(w_count))))
    return BayesianMatrixSolution(
        tuple(p_avg), tuple(tuple(q) for q in q_avgs), val,
        lower, upper, max(0.0, upper - lower), objective_gap,
        iteration, objective_gap <= tolerance, float(worst_case_weight), w_count,
    )
