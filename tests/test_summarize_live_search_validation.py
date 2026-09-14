from __future__ import annotations

import json

from scripts.summarize_live_search_canary import (
    EXPECTED_CHECKPOINT_SHA256,
    EXPECTED_DEX_FORMAT,
    EXPECTED_ESTIMATOR,
    EXPECTED_LIMITS,
)
from scripts.summarize_live_search_validation import (
    EXPECTED_BATTLES,
    EXPECTED_MODE,
    audit_validation,
)


def _write_validation_session(tmp_path, *, timeout_battle: int | None = None):
    session = tmp_path / "session_20260827_010000"
    metadata = {
        "mode": EXPECTED_MODE,
        "estimator": EXPECTED_ESTIMATOR,
        "dex_format": EXPECTED_DEX_FORMAT,
        "session_battles": EXPECTED_BATTLES,
        "limits": EXPECTED_LIMITS,
    }
    session.mkdir()
    (session / "session.json").write_text(
        json.dumps(
            {
                "max_battles": EXPECTED_BATTLES,
                "live_lookahead_canary": metadata,
            }
        ),
        encoding="utf-8",
    )
    for index in range(1, EXPECTED_BATTLES + 1):
        battle = session / "battles" / f"battle_{index:03d}"
        battle.mkdir(parents=True)
        changed = index <= 2
        selected = [11, 10] if changed else [9, 10]
        summary = {
            **metadata,
            "enabled": True,
            "fallback_reason": None,
            "decisions": 1,
            "overrides": int(changed),
        }
        trace = {
            "activated": changed,
            "changed": changed,
            "reason": "uncertain_policy" if changed else "not_triggered",
            "estimator": EXPECTED_ESTIMATOR,
            "baseline": [9, 10],
            "selected": selected,
            "baseline_readable": "Protect | Protect",
            "selected_readable": "Tackle | Protect" if changed else "Protect | Protect",
            "elapsed_ms": 12.0,
            "no_progress_streak_after": 0,
            "canary": summary,
        }
        rows = [
            {
                "kind": "decision",
                "decision_index": 1,
                "ca0": selected[0],
                "ca1": selected[1],
                "live_lookahead_canary": trace,
            },
            {
                "kind": "log",
                "applied": True,
                "event": {
                    "type": "move",
                    "is_opponent": False,
                    "user": f"ally{index}",
                    "move": "Protect",
                },
            },
            {
                "kind": "battle_end",
                "outcome": "win" if index != 3 else "loss",
                "input_timeouts": int(timeout_battle == index),
                "live_lookahead_canary": summary,
            },
        ]
        (battle / "battle_log.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n",
            encoding="utf-8",
        )
        context = {
            "report": {
                "brought": [f"a{index}", f"b{index}", f"c{index}", f"d{index}"],
                "policy_contract": {
                    "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256
                },
            }
        }
        (battle / "model_context.jsonl").write_text(
            json.dumps(context) + "\n",
            encoding="utf-8",
        )
    return session


def test_three_battle_validation_passes_clean_exercised_session(tmp_path) -> None:
    report = audit_validation(_write_validation_session(tmp_path))

    assert report["passed"] is True
    assert report["changes"] == 2
    assert report["overridden_battles"] == 2
    assert report["outcomes"] == {"loss": 1, "win": 2}
    assert [battle["passed"] for battle in report["battles"]] == [True] * 3


def test_three_battle_validation_rejects_one_timeout(tmp_path) -> None:
    report = audit_validation(
        _write_validation_session(tmp_path, timeout_battle=2)
    )

    assert report["passed"] is False
    assert report["battles"][1]["gates"]["no_input_timeouts"] is False
    assert report["gates"]["all_battles_operationally_clean"] is False
