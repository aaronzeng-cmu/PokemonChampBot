"""Live decision review-corpus builder."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.build_live_decision_review import (
    build_dagger_artifacts,
    collect_decisions,
    render_report,
)
from config.settings import AUTHORITATIVE_REGULATION


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_collects_context_annotations_and_repeated_setup(tmp_path: Path):
    battle = tmp_path / "session_20260101_120000" / "battles" / "battle_001"
    battle.mkdir(parents=True)
    (battle / "battle_meta.json").write_text(
        json.dumps({"ended_utc": "2026-01-01T12:01:00+00:00", "outcome": "loss"}),
        encoding="utf-8",
    )
    decisions = []
    contexts = []
    for index, hp, boost in ((1, "80/156", 2), (2, "40/156", 3), (3, "3/156", 4)):
        decisions.append(
            {
                "kind": "decision",
                "decision_index": index,
                "timestamp_utc": f"2026-01-01T12:00:0{index}+00:00",
                "board": "floetteeternal 1v1 greninja 29%",
                "ca0": 27,
                "ca1": 0,
                "readable": "[floetteeternal: calmmind -> default] | [pass]",
            }
        )
        contexts.append(
            {
                "report": {
                    "decision_index": index,
                    "human_state": {
                        "our_actives": [
                            {
                                "species": "floetteeternal",
                                "active": True,
                                "fainted": False,
                                "hp": hp,
                                "boosts": {"spa": boost, "spd": boost},
                            }
                        ],
                        "opp_actives": [
                            {
                                "species": "greninja",
                                "active": True,
                                "fainted": False,
                                "hp": "29/100",
                            }
                        ],
                    },
                    "model_input": {
                        "schema_version": 1,
                        "token_ids": [[1] * 25 for _ in range(39)],
                        "slot_a_mask": [1] * 107,
                        "slot_b_mask": [1] * 107,
                    },
                }
            }
        )
    decisions.extend(
        [
            {
                "kind": "force_switch",
                "decision_index": 3,
                "status": "confirmation_unverified",
                "attempt": 4,
            },
            {"kind": "battle_end", "input_timeouts": 1},
        ]
    )
    _write_jsonl(battle / "battle_log.jsonl", decisions)
    _write_jsonl(battle / "model_context.jsonl", contexts)

    annotation_path = tmp_path / "annotations.jsonl"
    _write_jsonl(
        annotation_path,
        [
            {
                "decision_id": "session_20260101_120000/battle_001/decision_003",
                "label": "bad",
                "corrected_actions": {"ca0": 40, "ca1": 0},
                "rationale": "Attack now.",
            }
        ],
    )

    rows, summary = collect_decisions(tmp_path, annotations_path=annotation_path)

    assert len(rows) == 3
    assert summary["completed_battles"] == 1
    assert summary["outcomes"] == {"loss": 1}
    assert summary["controls"]["input_timeouts"] == 1
    assert summary["controls"]["force_switch_timeouts"] == 1
    assert summary["train_ready_corrections"] == 1
    assert rows[2]["train_ready"] is True
    third_flags = {flag["code"] for flag in rows[2]["auto_flags"]}
    assert {"repeated_setup", "continued_setup_high_boost", "low_hp_non_damage"} <= third_flags
    report = render_report(rows, summary)
    assert "Recommended first model experiment" in report
    assert "decision_003" in report


def test_dagger_artifacts_prioritize_disagreement_and_hold_out_by_battle() -> None:
    model_input = {
        "token_ids": [[0] * 25 for _ in range(39)],
        "slot_a_mask": [1] * 107,
        "slot_b_mask": [1] * 107,
    }
    pending = {
        "decision_id": "session_a/battle_1/decision_001",
        "session": "session_a",
        "battle": "battle_1",
        "model_input": model_input,
        "lookahead": {"changed": True},
        "perception_belief": {"decision_confidence": 0.4},
        "policy_probability": {"slot_a": 0.1, "slot_b": 0.5},
        "auto_flags": [],
        "outcome": "loss",
    }
    reviewed = {
        "decision_id": "session_a/battle_1/decision_002",
        "session": "session_a",
        "battle": "battle_1",
        "model_input": model_input,
        "review": {
            "label": "bad",
            "corrected_actions": {"ca0": 4, "ca1": 5},
            "rationale": "Exact legal correction.",
        },
    }

    queue, corrections, manifest = build_dagger_artifacts(
        [pending, reviewed],
        validation_fraction=0.5,
        minimum_train_corrections=10,
        minimum_validation_corrections=10,
    )

    assert queue[0]["priority_score"] == 135
    assert {
        "policy_search_disagreement",
        "uncertain_perception",
        "low_policy_probability",
    } <= set(queue[0]["selection_reasons"])
    assert corrections[0]["split"] == queue[0]["split_reservation"]
    assert corrections[0]["provenance"]["regulation"] == AUTHORITATIVE_REGULATION
    assert manifest["mixture"]["replay_rehearsal_fraction"] == 0.9
    assert manifest["readiness"]["ready_for_dagger_finetune"] is False


def test_dagger_artifacts_reject_illegal_review() -> None:
    mask = [0] * 107
    row = {
        "decision_id": "session/battle/decision_001",
        "model_input": {
            "token_ids": [[0] * 25 for _ in range(39)],
            "slot_a_mask": mask,
            "slot_b_mask": mask,
        },
        "review": {
            "label": "bad",
            "corrected_actions": {"ca0": 1, "ca1": 2},
            "rationale": "But masks reject it.",
        },
    }

    _queue, corrections, manifest = build_dagger_artifacts([row])

    assert corrections == []
    assert manifest["rejected_reviews"] == {"corrected_action_illegal": 1}


def test_incomplete_battle_is_excluded_by_default(tmp_path: Path):
    battle = tmp_path / "session_20260101_120000" / "battles" / "battle_001"
    _write_jsonl(
        battle / "battle_log.jsonl",
        [
            {"kind": "decision", "decision_index": 1, "readable": "[pass] | [pass]"},
            {"kind": "session_interrupted"},
        ],
    )

    rows, summary = collect_decisions(tmp_path, annotations_path=None)

    assert rows == []
    assert summary["skipped_incomplete_battles"] == 1
    assert summary["controls"]["session_interruptions"] == 1


def test_logged_outcome_recovers_battle_without_results_metadata(tmp_path: Path):
    battle = tmp_path / "session_20260101_120000" / "battles" / "battle_001"
    _write_jsonl(
        battle / "battle_log.jsonl",
        [
            {"kind": "decision", "decision_index": 1, "readable": "[pass] | [pass]"},
            {
                "kind": "battle_outcome",
                "outcome": "loss",
                "message": "You lost to Test!",
                "opponent": "Test",
                "source": "battle_log",
            },
        ],
    )

    rows, summary = collect_decisions(tmp_path, annotations_path=None)

    assert len(rows) == 1
    assert rows[0]["completed_battle"] is True
    assert rows[0]["outcome"] == "loss"
    assert summary["completed_battles"] == 1
    assert summary["recovered_outcomes"] == 1


def test_explicitly_contaminated_battle_is_excluded(tmp_path: Path):
    battle = tmp_path / "session_20260101_120000" / "battles" / "battle_001"
    battle.mkdir(parents=True)
    (battle / "battle_meta.json").write_text(
        json.dumps({"ended_utc": "2026-01-01T12:01:00+00:00", "outcome": "win"}),
        encoding="utf-8",
    )
    _write_jsonl(
        battle / "battle_log.jsonl",
        [{"kind": "decision", "decision_index": 1, "readable": "[pass] | [pass]"}],
    )
    exclusions = tmp_path / "exclusions.jsonl"
    _write_jsonl(
        exclusions,
        [
            {
                "battle_id": "session_20260101_120000/battle_001",
                "reason": "simultaneous controllers",
            }
        ],
    )

    rows, summary = collect_decisions(
        tmp_path,
        annotations_path=None,
        exclusions_path=exclusions,
    )

    assert rows == []
    assert summary["excluded_battles"] == 1
    assert summary["completed_battles"] == 0
