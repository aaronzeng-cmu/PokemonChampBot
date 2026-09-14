from __future__ import annotations

import numpy as np
from pathlib import Path
import pytest
from types import SimpleNamespace

from scripts.evaluate_counterfactual_ranking import (
    _action_pair,
    _battle_macro_mean,
    _expected_random_metrics,
    _load_forks,
    _normalized_rank_mae,
    _surface_metrics,
    _spearman,
)
from scripts.run_counterfactual_pilot import (
    _action_fragments,
    _actor_target_offsets,
    _candidate_records,
    _legal_policy_choice,
)
from scripts.run_counterfactual_diversity_canary import _snapshot_strata
from src.core.data.move_utils import canonical_move_list
from src.doubles.battle.move_order import encode_move_action_index
from src.doubles.rl.state_fork_collector import CounterfactualCandidate, ForkSample, write_jsonl


def test_unseen_gate_ranks_only_the_shared_candidate_surface() -> None:
    from scripts.run_counterfactual_unseen_team_gate import _selected_pair

    class Adapter:
        def rank_joint_actions(self, tokens, mask0, mask1, *, top_k, force_switch):
            assert top_k >= 2
            return [
                SimpleNamespace(actions=(9, 9)),
                SimpleNamespace(actions=(3, 4)),
            ]

    source = {
        "request_type": "move",
        "force_switch": [False, False],
        "tokens": [[0]],
        "mask_slot0": [True, False, False, True] + [False] * 103,
        "mask_slot1": [True, False, False, False, True] + [False] * 102,
    }
    assert _selected_pair(source, Adapter(), {(3, 4)}) == (3, 4)


def test_spearman_and_rank_calibration_capture_order() -> None:
    assert _spearman(np.asarray([1.0, 2.0, 3.0]), np.asarray([10.0, 20.0, 30.0])) == 1.0
    assert _spearman(np.asarray([3.0, 2.0, 1.0]), np.asarray([10.0, 20.0, 30.0])) == -1.0
    assert _normalized_rank_mae(np.asarray([1.0, 2.0]), np.asarray([1.0, 2.0])) == 0.0


def test_counterfactual_action_pair_accepts_canonical_metadata() -> None:
    assert _action_pair({"slot0": 4, "slot1": 17}) == (4, 17)
    assert _action_pair({"action_slot0": 2, "action_slot1": 9}) == (2, 9)
    assert _action_pair([1, 3]) == (1, 3)


def test_fork_loader_aggregates_repeated_seeds_by_canonical_action(tmp_path: Path) -> None:
    rows = []
    for seed, value in (([1], 1.0), ([2], 1.0)):
        rows.append(ForkSample("state", {"slot0": 1, "slot1": 2, "choice": "a"}, value, seed, "opp", None, 1, True, "f", "sim", candidate=CounterfactualCandidate(1, 2, "a")))
    for seed, value in (([1], -1.0), ([2], -1.0)):
        rows.append(ForkSample("state", {"slot0": 2, "slot1": 3, "choice": "b"}, value, seed, "opp", None, 1, True, "f", "sim", candidate=CounterfactualCandidate(2, 3, "b")))
    path = tmp_path / "forks.jsonl"
    write_jsonl(path, rows)
    groups = _load_forks(path)
    assert len(groups["state"]) == 2
    assert sorted(row["return_mean"] for row in groups["state"]) == [-1.0, 1.0]
    assert all(row["terminal_count"] == 2 for row in groups["state"])


def test_random_baseline_uses_exact_expected_accuracy_and_regret() -> None:
    metrics = _expected_random_metrics(
        np.asarray([1.0, 0.0, 0.0]),
        [(10, 10), (11, 11), (12, 12)],
    )
    assert metrics["random_best_action_accuracy"] == 1 / 3
    assert metrics["random_best_action_regret"] == pytest.approx(2 / 3)


def test_battle_macro_mean_gives_each_battle_equal_weight() -> None:
    rows = [
        {"source_battle_id": "battle-a", "metric": 1.0},
        {"source_battle_id": "battle-a", "metric": 3.0},
        {"source_battle_id": "battle-b", "metric": 10.0},
    ]
    assert _battle_macro_mean(rows, "metric") == pytest.approx(6.0)


def test_switch_metrics_are_selection_and_switch_only_not_overall_aliases() -> None:
    pairs = [(1, 10), (11, 11), (2, 10)]
    observed = np.asarray([0.0, 0.4, 0.5])
    # Predicted overall best is the non-switch action; the best switch is the
    # third action.  These must not be reported as the same metric.
    scores = np.asarray([0.1, 1.0, 0.2])
    metrics = _surface_metrics(scores, observed, pairs, prefix="q")
    assert metrics["q_best_action_accuracy"] is False
    assert metrics["q_switch_selection_accuracy"] is False
    assert metrics["q_switch_only_best_action_accuracy"] is True
    assert metrics["q_switch_only_best_action_regret"] == 0.0


def test_pilot_keeps_variable_size_forced_switch_surface() -> None:
    mask0 = np.zeros(107, dtype=bool)
    mask1 = np.zeros(107, dtype=bool)
    mask0[1] = True
    mask1[2] = True
    candidates = _candidate_records(
        {},
        None,
        mask0,
        mask1,
        count=6,
        force_switch=True,
    )
    assert len(candidates) == 1
    assert candidates[0].choice == "switch 1, switch 2"


def test_pilot_keeps_all_legal_forced_switch_candidates() -> None:
    mask0 = np.zeros(107, dtype=bool)
    mask1 = np.zeros(107, dtype=bool)
    mask0[[1, 2]] = True
    mask1[[1, 2]] = True
    candidates = _candidate_records(
        {},
        None,
        mask0,
        mask1,
        count=1,
        force_switch=True,
    )
    assert {candidate.action_pair for candidate in candidates} == {
        (1, 2),
        (2, 1),
    }


def test_pilot_builds_candidates_for_p2_orientation() -> None:
    mask0 = np.zeros(107, dtype=bool)
    mask1 = np.zeros(107, dtype=bool)
    mask0[5] = True
    mask1[6] = True
    candidates = _candidate_records(
        {"sides": [{"id": "p2", "request": {"forceSwitch": [True, True]}}]},
        None,
        mask0,
        mask1,
        count=6,
        force_switch=True,
        side="p2",
    )
    assert len(candidates) == 1
    assert candidates[0].action_pair == (5, 6)
    assert candidates[0].choice == "switch 5, switch 6"


def test_pilot_maps_fainted_slot_to_forced_switch_fragments() -> None:
    request = {
        "summary": {
            "requestState": "switch",
            "sides": [
                {
                    "id": "p1",
                    "active": [{"fainted": True, "hp": 0}, {"fainted": False, "hp": 10}],
                }
            ],
        },
        "sides": [
            {
                "id": "p1",
                "request": {
                    "forceSwitch": [True, False],
                    "side": {
                        "pokemon": [
                            {"active": True, "condition": "0 fnt"},
                            {"active": True, "condition": "10/100"},
                            {"active": False, "condition": "100/100"},
                            {"active": False, "condition": "100/100"},
                        ]
                    },
                },
            }
        ],
    }
    mask0 = np.zeros(107, dtype=bool)
    mask1 = np.zeros(107, dtype=bool)
    mask0[[3, 4]] = True
    mask1[0] = True
    fragments0 = _action_fragments(
        request, None, side="p1", pos=0, mask=mask0, force_switch=True
    )
    fragments1 = _action_fragments(
        request, None, side="p1", pos=1, mask=mask1, force_switch=True
    )
    assert fragments0 == {3: "switch 3", 4: "switch 4"}
    assert fragments1 == {0: "pass"}


def test_pilot_fragments_keep_moves_when_pp_is_unreported() -> None:
    request = {
        "sides": [
            {
                "id": "p1",
                "request": {
                    "active": [{"moves": [{"id": "tackle", "pp": None}]}],
                },
            }
        ]
    }
    mask = np.zeros(107, dtype=bool)
    action = encode_move_action_index(canonical_move_list(["tackle"]), "tackle", 1)
    mask[action] = True
    fragments = _action_fragments(
        request,
        None,
        side="p1",
        pos=0,
        mask=mask,
        force_switch=False,
    )
    assert action in fragments


def test_pilot_excludes_self_from_ally_targeting_fragments() -> None:
    assert _actor_target_offsets([-1, -2], pos=0) == [-2]
    assert _actor_target_offsets([-1, -2], pos=1) == [-1]
    request = {
        "summary": {"requestState": "move", "sides": [{"id": "p1", "active": [{"hp": 100}, {"hp": 100}]}]},
        "sides": [{
            "id": "p1",
            "request": {
                "active": [{"moves": [{"id": "helpinghand", "target": "adjacentAlly"}]},
                            {"moves": [{"id": "helpinghand", "target": "adjacentAlly"}]}]
            },
        }],
    }
    move_ids = canonical_move_list(["helpinghand"])
    action_partner_a = encode_move_action_index(move_ids, "helpinghand", -2)
    action_partner_b = encode_move_action_index(move_ids, "helpinghand", -1)
    mask_a = np.zeros(107, dtype=bool)
    mask_b = np.zeros(107, dtype=bool)
    mask_a[action_partner_a] = True
    mask_b[action_partner_b] = True
    assert _action_fragments(request, None, side="p1", pos=0, mask=mask_a, force_switch=False) == {
        action_partner_a: "move 1 -2"
    }
    assert _action_fragments(request, None, side="p1", pos=1, mask=mask_b, force_switch=False) == {
        action_partner_b: "move 1 -1"
    }


def test_pivot_policy_preview_exposes_late_roster_slots() -> None:
    assert _legal_policy_choice(
        {"summary": {"requestState": "teampreview"}},
        "p2",
        style="pivot",
    ) == "team 1256"
    assert _legal_policy_choice(
        {"summary": {"requestState": "teampreview"}},
        "p2",
        style="first",
    ) == "team 1234"


def test_legal_diverse_policy_prefers_request_derived_protect() -> None:
    request = {
        "summary": {
            "requestState": "move",
            "turn": 3,
            "sides": [
                {"id": "p2", "active": [{"hp": 100}, {"hp": 100}]},
            ],
        },
        "sides": [
            {
                "id": "p2",
                "request": {
                    "active": [
                        {"moves": [{"id": "tackle"}, {"id": "protect"}]},
                        {"moves": [{"id": "protect"}, {"id": "tackle"}]},
                    ],
                    "side": {
                        "pokemon": [
                            {"active": True, "condition": "100/100"},
                            {"active": True, "condition": "100/100"},
                            {"active": False, "condition": "100/100"},
                        ]
                    },
                },
            }
        ],
    }
    assert _legal_policy_choice(request, "p2", style="diverse") == "move 2, move 1"


def test_canary_pivot_stratum_reads_resolved_event_log() -> None:
    source = {
        "request_type": "move",
        "force_switch": [False, False],
        "mask_slot0": [True, False],
        "mask_slot1": [True, False],
        "snapshot": {
            "inputLog": [">p1 team 1, 2, 3, 4"],
            "log": ["|move|p2a: Incineroar|Parting Shot|p1a: Garchomp"],
        },
    }
    assert "pivot_history" in _snapshot_strata(source)
