from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from scripts.audit_dense_mirror_end_to_end import (
    _active_speed_ties,
    _diagnosis,
    _event_difference,
    _recursive_swap,
    _semantic_mirror_check,
    _target_or_rng_difference,
    build_report,
)


def test_recursive_swap_maps_side_keys_and_embedded_entity_ids() -> None:
    original = {
        "p1": {"entity": "p1:position:0"},
        "active": ["p1a", "p2b"],
    }
    mirrored = _recursive_swap(original)
    assert mirrored == {
        "p2": {"entity": "p2:position:0"},
        "active": ["p2a", "p1b"],
    }


def test_semantic_mirror_check_covers_physical_target_identity() -> None:
    original = {
        "slot0": {
            "actor_entity_id": "p1:position:0",
            "target_entity_ids": ["p2:position:0"],
            "target_physical_slots": ["p2a"],
        },
        "agent_side": "p1",
    }
    mirrored = _recursive_swap(original)
    result = _semantic_mirror_check(original, mirrored)
    assert result["equal_after_explicit_map"] is True
    assert result["first_difference"] is None


def test_target_or_rng_difference_reports_rng_after_target_and_boundary() -> None:
    result = _target_or_rng_difference(
        target_difference=None,
        event_difference={"equal_after_explicit_map": True, "first_difference": None},
        boundary_equal=True,
        prng_values={
            "prng_seed_before_original": "same",
            "prng_seed_before_mirrored": "same",
            "prng_seed_after_original": "left",
            "prng_seed_after_mirrored": "right",
        },
    )
    assert result == {
        "kind": "prng",
        "phase": "after",
        "left": "left",
        "right": "right",
    }


def test_active_speed_ties_are_reported_from_realistic_snapshot() -> None:
    snapshot = {
        "sides": [
            {
                "id": "p1",
                "active": ["[Pokemon:p1a]"],
                "pokemon": [{"position": 0, "hp": 10, "speed": 100}],
            },
            {
                "id": "p2",
                "active": ["[Pokemon:p2a]"],
                "pokemon": [{"position": 0, "hp": 10, "speed": 100}],
            },
        ]
    }
    ties = _active_speed_ties(snapshot)
    assert len(ties) == 1
    assert ties[0]["effective_speed"] == 100


def test_event_difference_exposes_first_line_and_lengths() -> None:
    result = _event_difference(
        {"event_lines": ["|move|p1a: A|Tackle|p2a: B"]},
        {"event_lines": ["|move|p2a: A|Tackle|p1a: B", "|faint|p1a: B"]},
    )
    assert result["equal_after_explicit_map"] is False
    assert result["left_length"] == 1
    assert result["right_length"] == 2
    assert result["first_difference"]["path"] == "/1"


def test_event_difference_normalizes_viewer_split_markers() -> None:
    result = _event_difference(
        {"event_lines": ["|split|p2", "|turn|1"]},
        {"event_lines": ["|split|p2", "|turn|1"]},
    )
    assert result["equal_after_explicit_map"] is True
    assert result["normalizations"]["split_side_markers"] == 2


def test_diagnosis_distinguishes_expected_equal_speed_tie_path() -> None:
    source_results = [
        {
            "packet": {"mirror_packet_equal": True},
            "semantic_action": {"all_equal_after_explicit_map": True},
            "prediction": {"all_heads_equal": True},
            "target": {
                "all_equal_after_explicit_map": False,
                "candidates": [
                    {
                        "agent_choice": "move 1, move 2",
                        "equal_after_explicit_map": False,
                        "expected_simulator_tie_path": True,
                    }
                ],
            },
            "utility": {
                "all_equal_after_explicit_map": False,
                "candidates": [
                    {
                        "agent_choice": "move 1, move 2",
                        "equal_after_explicit_map": False,
                    }
                ],
            },
        }
    ]
    assert _diagnosis(source_results) == "simulator_equal_speed_tie_path"


def test_pinned_source_full_simulator_model_path_regression() -> None:
    """Exercise the complete pinned 09b source path when local artifacts exist.

    The generated fork/model artifacts are intentionally ignored by git.  A
    clean checkout therefore skips this integration assertion, while a
    workspace with the pinned validation artifacts runs the real simulator →
    mirror → dense-model path rather than only testing helper transforms.
    """

    root = Path(__file__).resolve().parents[1]
    forks = root / "models/experiments/counterfactual_general_team_q_medium_validation_v3_recollected/forks.jsonl"
    checkpoint = root / "models/experiments/dense_dynamics_medium_v6_common_seeds/v3a_frozen_seed0/dense_dynamics_frozen_seed0.pt"
    required = [
        forks,
        checkpoint,
        root / "config/datasets/reg_mb_typed_vocab_v2.json",
        root / "config/counterfactual/policy_registry_v2.json",
        root / "config/simulator/pokemon_showdown.json",
        root.parent / "pokemon-showdown/dist/sim/index.js",
    ]
    if not all(path.is_file() for path in required):
        pytest.skip("pinned dense mirror artifacts or Showdown build are unavailable")
    output = root / "models/experiments/counterfactual_dense_mirror_audit_v1/_pytest_pinned_source.json"
    args = argparse.Namespace(
        forks=forks,
        artifact=None,
        typed_vocab=root / "config/datasets/reg_mb_typed_vocab_v2.json",
        policy_registry=root / "config/counterfactual/policy_registry_v2.json",
        checkpoint=[checkpoint],
        simulator_root=root.parent / "pokemon-showdown",
        pin=root / "config/simulator/pokemon_showdown.json",
        source_prefix="09bdb1a",
        source_hash="09bdb1a198332f0b4447122ce288be9b90c351b49a791393f164b277a2c6bd1e",
        source_count=1,
        stratified=False,
        selection_seed=0,
        max_candidates=6,
        opponent_policy=None,
        device="cpu",
        policy_device="cpu",
        max_auto_steps=8,
        tolerance=1e-6,
        out=output,
    )
    report = build_report(args)
    assert report["simulator"]["commit"] == "5e8ead64b366aa55b83be979dd3d1050115e8bfe"
    assert report["summary"]["sources_audited"] == 1
    assert report["summary"]["packet_mirror_failures"] == 0
    assert report["summary"]["semantic_action_failures"] == 0
    assert report["summary"]["target_mirror_failures"] == 0
    assert report["summary"]["utility_mirror_failures"] == 0
    assert report["summary"]["prediction_failures"] == 0
    assert report["summary"]["ranking_selected_mismatches"] == 0
