from __future__ import annotations

import numpy as np
import pytest

from scripts.evaluate_critic_packets import _extract_packets, _metric_block


def test_metric_block_reports_positive_explained_variance_for_exact_values() -> None:
    report = _metric_block([0.0, 0.5, 1.0], [0.0, 0.5, 1.0])
    assert report["count"] == 3
    assert report["mse"] == pytest.approx(0.0)
    assert report["explained_variance"] == pytest.approx(1.0)
    assert report["pearson_return_correlation"] == pytest.approx(1.0)


def test_metric_block_returns_none_for_constant_labels() -> None:
    report = _metric_block([1.0, 1.0], [0.2, 0.8])
    assert report["explained_variance"] is None
    assert report["pearson_return_correlation"] is None


def test_extract_packets_rejects_non_validation_report() -> None:
    with pytest.raises(ValueError, match="sealed validation split"):
        _extract_packets({"status": "completed", "split": "train"}, source_candidate_id="v3a")


def test_extract_packets_skips_malformed_and_keeps_valid_packet() -> None:
    packet = {
        "observation": np.zeros((39, 25), dtype=np.float32).tolist(),
        "mask": [True] * 214,
        "action": [1, 2],
    }
    report = {
        "status": "completed",
        "split": "validation",
        "records": [
            {
                "candidate_id": "v3a",
                "points": 1.0,
                "schedule_index": 0,
                "learner_family_id": "family_a",
                "orientation": "candidate_challenges",
                "opponent_policy_id": "v3a",
                "learner_team_id": "team_a",
                "trace_actions": [
                    {"packet": {"observation": [[0.0]], "mask": [], "action": [0, 0]}},
                    {"packet": packet},
                ],
            }
        ],
    }
    packets, skipped = _extract_packets(report, source_candidate_id="v3a")
    assert len(packets) == 1
    assert len(skipped) == 1
    assert packets[0]["action"].tolist() == [1, 2]
