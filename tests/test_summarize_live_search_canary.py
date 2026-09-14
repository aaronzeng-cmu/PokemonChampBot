from __future__ import annotations

import json

from scripts.summarize_live_search_canary import (
    EXPECTED_CHECKPOINT_SHA256,
    EXPECTED_DEX_FORMAT,
    EXPECTED_ESTIMATOR,
    EXPECTED_LIMITS,
    EXPECTED_MODE,
    EXPECTED_SESSION_BATTLES,
    audit_canary,
)


def test_live_canary_summary_passes_bounded_clean_override(tmp_path) -> None:
    session = tmp_path / "session_20260826_000000"
    battle = session / "battles" / "battle_001"
    battle.mkdir(parents=True)
    (session / "session.json").write_text(
        json.dumps(
            {
                "live_lookahead_canary": {
                    "mode": EXPECTED_MODE,
                    "estimator": EXPECTED_ESTIMATOR,
                    "dex_format": EXPECTED_DEX_FORMAT,
                    "session_battles": EXPECTED_SESSION_BATTLES,
                    "limits": EXPECTED_LIMITS,
                }
            }
        ),
        encoding="utf-8",
    )
    trace = {
        "activated": True,
        "changed": True,
        "reason": "uncertain_policy",
        "estimator": EXPECTED_ESTIMATOR,
        "baseline": [9, 10],
        "selected": [11, 10],
        "baseline_readable": "Protect | Protect",
        "selected_readable": "Tackle | Protect",
        "elapsed_ms": 12.0,
        "no_progress_streak_after": 0,
    }
    rows = [
        {
            "kind": "decision",
            "decision_index": 1,
            "ca0": 11,
            "ca1": 10,
            "live_lookahead_canary": trace,
        },
        {
            "kind": "log",
            "applied": True,
            "event": {"type": "move", "is_opponent": False},
        },
        {"kind": "battle_end", "outcome": "win", "input_timeouts": 0},
    ]
    (battle / "battle_log.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    context = {
        "report": {
            "brought": ["a", "b", "c", "d"],
            "policy_contract": {"checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256},
        }
    }
    (battle / "model_context.jsonl").write_text(
        json.dumps(context) + "\n", encoding="utf-8"
    )

    report = audit_canary(session)

    assert report["passed"] is True


def test_live_canary_summary_rejects_unexercised_search(tmp_path) -> None:
    session = tmp_path / "session_20260826_000001"
    battle = session / "battles" / "battle_001"
    battle.mkdir(parents=True)
    (session / "session.json").write_text("{}", encoding="utf-8")
    (battle / "battle_log.jsonl").write_text(
        json.dumps({"kind": "battle_end", "input_timeouts": 0}) + "\n",
        encoding="utf-8",
    )

    report = audit_canary(session)

    assert report["passed"] is False
    assert report["gates"]["at_least_one_search_override"] is False
