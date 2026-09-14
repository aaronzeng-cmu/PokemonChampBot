"""Deterministic league-evaluation behavior diagnostics."""

import json

import numpy as np

from scripts.evaluate_league import (
    _compact_protocol_evidence,
    _max_consecutive_non_progress,
    _max_consecutive_state_cycles,
    _stratum_results,
)
from src.doubles.rl.rl_eval_player import RLEvalPlayer


def test_no_progress_diagnostic_counts_status_loop_with_passed_fainted_slot():
    labels = [
        ("sinistcha: matchagotcha -> default", "ceruledge: protect -> default"),
        ("pass", "ceruledge: protect -> default"),
        ("pass", "ceruledge: protect -> default"),
        ("pass", "ceruledge: protect -> default"),
        ("pass", "ceruledge: bitterblade -> opp slot A"),
    ]

    assert _max_consecutive_non_progress(labels) == 3


def test_no_progress_diagnostic_breaks_when_either_slot_attacks():
    labels = [
        ("sinistcha: protect -> default", "ceruledge: bulkup -> default"),
        ("sinistcha: protect -> default", "ceruledge: bulkup -> default"),
        ("sinistcha: matchagotcha -> default", "ceruledge: bulkup -> default"),
        ("sinistcha: protect -> default", "ceruledge: bulkup -> default"),
    ]

    assert _max_consecutive_non_progress(labels) == 2


def test_state_cycle_diagnostic_uses_observable_state_not_action_names():
    rows = [
        {
            "obs": np.zeros((39, 25), dtype=float),
            "active_species": ["a", "b"],
            "opponent_active_species": ["c", "d"],
            "force_switch": [False, False],
            "remaining_team_count": 4,
            "remaining_opponent_team_count": 4,
        }
        for _ in range(3)
    ]
    assert _max_consecutive_state_cycles(rows) == 2


def test_protocol_evidence_counts_duplicate_requests_without_repeating_payload() -> None:
    request = {"rqid": 7, "active": [{"moves": [{"id": "blizzard"}]}]}
    line = "|request|" + json.dumps(request, separators=(",", ":"))

    evidence = _compact_protocol_evidence(
        {"protocol_log": ["|turn|4", line, line, "|error|invalid choice"]}
    )

    assert evidence is not None
    assert evidence["request_count"] == 2
    assert evidence["unique_request_count"] == 1
    assert evidence["top_request_fingerprints"][0]["count"] == 2
    assert evidence["last_request"] == request
    assert evidence["error_lines"] == ["|error|invalid choice"]
    assert all("active" not in line for line in evidence["protocol_tail"])


def test_stratum_results_keeps_forced_and_endgame_battles_separate() -> None:
    report = _stratum_results(
        {
            "parent": {
                "candidate_challenges": {
                    "outcomes": ["win", "loss", "win"],
                    "battle_diagnostics": [
                        {"has_forced_switch": True, "has_endgame": False},
                        {"has_forced_switch": False, "has_endgame": True},
                        {"has_forced_switch": True, "has_endgame": True},
                    ],
                }
            }
        }
    )

    assert report["parent"]["forced_switch"]["games"] == 2
    assert report["parent"]["forced_switch"]["score"] == 1.0
    assert report["parent"]["endgame"]["games"] == 2
    assert report["parent"]["endgame"]["score"] == 0.5


def test_remaining_mon_count_treats_unknown_hp_as_alive() -> None:
    class _Mon:
        def __init__(self, *, fainted: bool = False, hp=None) -> None:
            self.fainted = fainted
            self.hp = hp

    assert RLEvalPlayer._remaining_mon_count(
        {"a": _Mon(hp=None), "b": _Mon(hp=0), "c": _Mon(fainted=True, hp=100)}
    ) == 1
