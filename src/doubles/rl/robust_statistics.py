"""Small, dependency-light robust statistics for policy comparisons.

The helpers in this module are deliberately explicit about the resampling unit.
League outcomes are correlated within opponents, team families, and evaluation
schedules; treating every battle as an independent Bernoulli trial produces
over-confident promotion decisions.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class PairedScore:
    """One schedule-matched candidate/reference observation."""

    candidate: float
    reference: float
    stratum: str

    @property
    def delta(self) -> float:
        return self.candidate - self.reference


def quantile(values: Sequence[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * max(0.0, min(1.0, float(probability)))
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def interquartile_mean(values: Sequence[float]) -> float | None:
    """Return the mean of the middle 50%, including fractional edge weights."""

    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    count = len(ordered)
    lower = count * 0.25
    upper = count * 0.75
    weighted_sum = 0.0
    total_weight = 0.0
    for index, value in enumerate(ordered):
        overlap = max(0.0, min(index + 1.0, upper) - max(float(index), lower))
        weighted_sum += overlap * value
        total_weight += overlap
    return weighted_sum / total_weight if total_weight else None


def _macro_by_stratum(rows: Sequence[PairedScore]) -> tuple[list[float], list[float]]:
    candidate: dict[str, list[float]] = defaultdict(list)
    reference: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        candidate[row.stratum].append(float(row.candidate))
        reference[row.stratum].append(float(row.reference))
    strata = sorted(set(candidate) & set(reference))
    return (
        [sum(candidate[key]) / len(candidate[key]) for key in strata],
        [sum(reference[key]) / len(reference[key]) for key in strata],
    )


def _stratified_resample(
    grouped: dict[str, list[PairedScore]], rng: random.Random
) -> list[PairedScore]:
    sample: list[PairedScore] = []
    for key in sorted(grouped):
        rows = grouped[key]
        sample.extend(rng.choice(rows) for _ in rows)
    return sample


def paired_bootstrap_summary(
    rows: Iterable[PairedScore],
    *,
    seed: int,
    replicates: int = 2000,
    profile_thresholds: Sequence[float] = (-0.25, -0.1, 0.0, 0.1, 0.25),
) -> dict[str, object]:
    """Summarize a paired comparison with a stratum-preserving bootstrap.

    The observed mean is an unweighted macro over strata.  Each bootstrap draw
    resamples observations *within* every stratum and then recomputes the macro,
    preserving opponent/schedule coverage instead of allowing large strata to
    dominate the result.
    """

    materialized = list(rows)
    if replicates <= 0:
        raise ValueError("bootstrap replicates must be positive")
    if not materialized:
        return {
            "pairs": 0,
            "strata": 0,
            "candidate_macro": None,
            "reference_macro": None,
            "delta_macro": None,
            "candidate_iqm": None,
            "reference_iqm": None,
            "delta_iqm": None,
            "probability_of_improvement": None,
            "bootstrap_probability_delta_gt_zero": None,
            "bootstrap_ci95": {"lower": None, "upper": None},
            "performance_profile": {},
            "bootstrap_replicates": int(replicates),
        }

    grouped: dict[str, list[PairedScore]] = defaultdict(list)
    for row in materialized:
        grouped[str(row.stratum)].append(row)
    candidate_macro_rows, reference_macro_rows = _macro_by_stratum(materialized)
    candidate_macro = sum(candidate_macro_rows) / len(candidate_macro_rows)
    reference_macro = sum(reference_macro_rows) / len(reference_macro_rows)
    candidate_iqm = interquartile_mean(candidate_macro_rows)
    reference_iqm = interquartile_mean(reference_macro_rows)
    deltas = [row.delta for row in materialized]
    point_probability = (
        sum(1.0 if delta > 0.0 else 0.5 if delta == 0.0 else 0.0 for delta in deltas)
        / len(deltas)
    )

    rng = random.Random(int(seed))
    bootstrap_deltas: list[float] = []
    for _ in range(int(replicates)):
        sample = _stratified_resample(grouped, rng)
        sample_candidate, sample_reference = _macro_by_stratum(sample)
        bootstrap_deltas.append(
            sum(sample_candidate) / len(sample_candidate)
            - sum(sample_reference) / len(sample_reference)
        )

    return {
        "pairs": len(materialized),
        "strata": len(grouped),
        "candidate_macro": candidate_macro,
        "reference_macro": reference_macro,
        "delta_macro": candidate_macro - reference_macro,
        "candidate_iqm": candidate_iqm,
        "reference_iqm": reference_iqm,
        "delta_iqm": (
            candidate_iqm - reference_iqm
            if candidate_iqm is not None and reference_iqm is not None
            else None
        ),
        "probability_of_improvement": point_probability,
        "bootstrap_probability_delta_gt_zero": (
            sum(delta > 0.0 for delta in bootstrap_deltas) / len(bootstrap_deltas)
        ),
        "bootstrap_ci95": {
            "lower": quantile(bootstrap_deltas, 0.025),
            "upper": quantile(bootstrap_deltas, 0.975),
        },
        "performance_profile": {
            f"delta_ge_{float(threshold):+.3f}": (
                sum(delta >= float(threshold) for delta in deltas) / len(deltas)
            )
            for threshold in profile_thresholds
        },
        "bootstrap_replicates": int(replicates),
        "bootstrap_unit": "within-stratum paired observation",
        "macro_unit": "stratum",
    }
