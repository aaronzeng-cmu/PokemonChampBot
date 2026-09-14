import pytest

from src.doubles.rl.robust_statistics import (
    PairedScore,
    interquartile_mean,
    paired_bootstrap_summary,
)


def test_interquartile_mean_uses_fractional_trim_boundaries() -> None:
    assert interquartile_mean([0.0, 1.0, 2.0, 100.0]) == pytest.approx(1.5)
    assert interquartile_mean([0.25]) == pytest.approx(0.25)
    assert interquartile_mean([]) is None


def test_paired_bootstrap_is_stratum_macro_and_deterministic() -> None:
    rows = [
        PairedScore(candidate=1.0, reference=0.0, stratum="small"),
        PairedScore(candidate=0.0, reference=1.0, stratum="large"),
        PairedScore(candidate=1.0, reference=0.0, stratum="large"),
        PairedScore(candidate=1.0, reference=0.0, stratum="large"),
    ]
    first = paired_bootstrap_summary(rows, seed=7, replicates=200)
    second = paired_bootstrap_summary(rows, seed=7, replicates=200)

    # small delta = +1, large delta = +1/3, so the unweighted stratum macro is 2/3.
    assert first["delta_macro"] == pytest.approx(2.0 / 3.0)
    assert first == second
    assert first["pairs"] == 4
    assert first["strata"] == 2
    assert first["bootstrap_probability_delta_gt_zero"] > 0.5


def test_empty_paired_bootstrap_has_explicit_null_metrics() -> None:
    result = paired_bootstrap_summary([], seed=1, replicates=10)
    assert result["pairs"] == 0
    assert result["delta_macro"] is None
    assert result["bootstrap_ci95"] == {"lower": None, "upper": None}
