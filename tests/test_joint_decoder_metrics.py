from __future__ import annotations

from scripts.evaluate_joint_decoder import _metrics_template, _rates, _record


def test_joint_decoder_reports_switch_only_accuracy() -> None:
    counts = _metrics_template()
    _record(counts, (3, 0), 3, 0)
    _record(counts, (2, 4), 1, 4)

    rates = _rates(counts)
    assert counts["switch_slots"] == 3
    assert counts["switch_hits"] == 2
    assert counts["switch_joint_samples"] == 1
    assert counts["switch_joint_hits"] == 0
    assert rates["switch_slot_top1"] == 2 / 3


def test_joint_decoder_reports_both_slot_switch_accuracy() -> None:
    counts = _metrics_template()
    _record(counts, (2, 5), 2, 5)

    rates = _rates(counts)
    assert counts["switch_slots"] == 2
    assert counts["switch_joint_samples"] == 1
    assert counts["switch_joint_hits"] == 1
    assert rates["switch_joint_top1"] == 1.0
