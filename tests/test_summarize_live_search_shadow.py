from __future__ import annotations

import json

from scripts.summarize_live_search_shadow import EXPECTED_ESTIMATOR, summarize


def test_summarize_search_shadow_decisions(tmp_path) -> None:
    battle = tmp_path / "battles" / "battle_001"
    battle.mkdir(parents=True)
    rows = [
        {"kind": "session_start", "shadow_lookahead": True},
        {
            "kind": "decision",
            "decision_index": 1,
            "shadow_lookahead": {
                "activated": True,
                "changed": True,
                "reason": "uncertain_policy",
                "estimator": EXPECTED_ESTIMATOR,
                "baseline": [9, 10],
                "selected": [11, 10],
                "baseline_readable": "Protect | Protect",
                "selected_readable": "Tackle -> foe left | Protect",
                "elapsed_ms": 12.5,
                "no_progress_streak_after": 0,
                },
            },
            {
                "kind": "log",
                "applied": True,
                "event": {"type": "move", "is_opponent": True},
            },
            {
                "kind": "decision",
            "decision_index": 2,
            "shadow_lookahead": {
                "activated": False,
                "changed": False,
                "reason": "policy_confident",
                "estimator": EXPECTED_ESTIMATOR,
                "elapsed_ms": 7.5,
                "no_progress_streak_after": 1,
            },
        },
    ]
    (battle / "battle_log.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )

    report = summarize(tmp_path)

    assert report["decisions"] == 2
    assert report["activations"] == 1
    assert report["changes"] == 1
    assert report["elapsed_ms_mean"] == 10.0
    assert report["passed"] is True
    assert report["changed_decisions"][0]["selected_readable"].startswith("Tackle")


def test_summary_flags_adapter_error(tmp_path) -> None:
    log = tmp_path / "battle_log.jsonl"
    log.write_text(
        json.dumps(
            {
                "kind": "decision",
                "shadow_lookahead": {
                    "reason": "adapter_error",
                    "changed": False,
                    "estimator": "missing",
                },
            }
        ),
        encoding="utf-8",
    )

    report = summarize(log)

    assert report["adapter_errors"] == 1
    assert report["passed"] is False


def test_summary_flags_missed_manual_decision_windows(tmp_path) -> None:
    log = tmp_path / "battle_log.jsonl"
    rows = [
        {
            "kind": "decision",
            "shadow_lookahead": {
                "reason": "uncertain_policy",
                "changed": False,
                "estimator": EXPECTED_ESTIMATOR,
                "elapsed_ms": 10.0,
                "no_progress_streak_after": 0,
            },
        }
    ]
    rows.extend(
        {
            "kind": "log",
            "applied": True,
            "event": {"type": "move", "is_opponent": False},
        }
        for _ in range(4)
    )
    log.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )

    report = summarize(log)

    assert report["minimum_decisions_from_moves"] == 2
    assert report["gates"]["decision_coverage_from_moves"] is False
    assert report["passed"] is False


def test_summary_flags_redecision_without_resolution_event(tmp_path) -> None:
    log = tmp_path / "battle_log.jsonl"
    trace = {
        "reason": "not_triggered",
        "changed": False,
        "estimator": EXPECTED_ESTIMATOR,
        "elapsed_ms": 10.0,
        "no_progress_streak_after": 0,
    }
    rows = [
        {"kind": "decision", "decision_index": 1, "shadow_lookahead": trace},
        {"kind": "decision", "decision_index": 2, "shadow_lookahead": trace},
        {
            "kind": "log",
            "applied": True,
            "event": {"type": "move", "is_opponent": False},
        },
        {"kind": "decision", "decision_index": 3, "shadow_lookahead": trace},
    ]
    log.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )

    report = summarize(log)

    assert report["effective_decisions"] == 2
    assert report["duplicate_redecisions"][0]["decision_index"] == 2
    assert report["gates"]["no_unresolved_redecisions"] is False
    assert report["passed"] is False


def test_summary_suppresses_partial_move_ocr_but_flags_uncaptured_turn(tmp_path) -> None:
    log = tmp_path / "battle_log.jsonl"
    trace = {
        "reason": "not_triggered",
        "changed": False,
        "estimator": EXPECTED_ESTIMATOR,
        "elapsed_ms": 10.0,
        "no_progress_streak_after": 0,
    }
    rows = [{"kind": "decision", "decision_index": 1, "shadow_lookahead": trace}]
    for user, move in (
        ("sinistcha", "ragepowder"),
        ("sinistcha", "powder"),
        ("floette", "dazzlinggleam"),
        ("incineroar", "fakeout"),
    ):
        rows.append(
            {
                "kind": "log",
                "applied": True,
                "event": {
                    "type": "move",
                    "is_opponent": False,
                    "user": user,
                    "move": move,
                },
            }
        )
    log.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    report = summarize(log)

    assert report["raw_applied_our_move_events"] == 4
    assert report["applied_our_move_events"] == 3
    assert report["partial_move_duplicates"] == 1
    assert report["move_overflow_segments"][0]["decision_index"] == 1
    assert report["gates"]["no_more_than_two_allied_moves_per_decision"] is False
    assert report["passed"] is False
