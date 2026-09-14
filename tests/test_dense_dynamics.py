from __future__ import annotations

import torch
import numpy as np

from src.core.data.state_tokenizer import N_FIELDS
from src.doubles.data.semantic_action import SEMANTIC_FEATURE_DIM
from src.doubles.rl.dense_dynamics import DenseDynamicsModel
from scripts.collect_dense_decision_transitions import _source_phase, _source_strata
from scripts.train_dense_dynamics import (
    _build_legal_action_shuffle_map,
    _split_by_family,
    _transition_key,
    aggregate_hidden_opponent_predictions,
)
from src.doubles.rl.dense_transition import DenseDecisionTransition, derive_dense_target
from src.doubles.rl.state_fork_collector import CounterfactualCandidate, CounterfactualSource


def _model(mode: str) -> DenseDynamicsModel:
    return DenseDynamicsModel(
        vocab_size=32,
        state_dim=16,
        action_dim=8,
        action_hidden_dim=16,
        hidden_dim=32,
        species_vocab_size=32,
        move_vocab_size=32,
        encoder_mode=mode,
    )


def _inputs(batch: int = 2) -> tuple[torch.Tensor, ...]:
    tokens = torch.zeros(batch, 13, N_FIELDS, dtype=torch.long)
    features = torch.zeros(batch, SEMANTIC_FEATURE_DIM)
    features[:, 2] = 1.0  # move kind
    features_b = features.clone()
    features_b[:, 3] = 0.0
    features_b[:, 4] = 1.0  # slot-B actor marker
    species = torch.tensor([3, 4], dtype=torch.long)[:batch]
    moves = torch.tensor([5, 6], dtype=torch.long)[:batch]
    return tokens, features, features_b, species, moves


def test_slot_b_action_is_conditioned_separately() -> None:
    model = _model("frozen").eval()
    tokens, features, features_b, species, moves = _inputs()
    with torch.no_grad():
        base = model(
            tokens,
            features,
            features,
            action_features0b=features_b,
            action_features1b=features_b,
            species_ids0=species,
            move_ids0=moves,
            species_ids1=species,
            move_ids1=moves,
            species_ids0b=species,
            move_ids0b=moves,
            species_ids1b=species,
            move_ids1b=moves,
        )
        changed_b = model(
            tokens,
            features,
            features,
            action_features0b=torch.zeros_like(features_b),
            action_features1b=features_b,
            species_ids0=species,
            move_ids0=moves,
            species_ids1=species,
            move_ids1=moves,
            species_ids0b=torch.zeros_like(species),
            move_ids0b=torch.zeros_like(moves),
            species_ids1b=species,
            move_ids1b=moves,
        )
    assert base["next_hp"].shape == (2, 12)
    assert not torch.allclose(base["next_hp"], changed_b["next_hp"])


def test_encoder_modes_freeze_expected_state_parameters() -> None:
    frozen = _model("frozen")
    partial = _model("partial")
    joint = _model("joint")

    assert not any(parameter.requires_grad for parameter in frozen.field_embeddings.parameters())
    assert not any(parameter.requires_grad for parameter in frozen.state_projection.parameters())
    assert not any(parameter.requires_grad for parameter in frozen.state_block.parameters())
    assert all(parameter.requires_grad for parameter in frozen.action_encoder.parameters())

    assert not any(parameter.requires_grad for parameter in partial.field_embeddings.parameters())
    assert not any(parameter.requires_grad for parameter in partial.state_projection.parameters())
    assert all(parameter.requires_grad for parameter in partial.state_block.parameters())

    assert all(parameter.requires_grad for parameter in joint.field_embeddings.parameters())
    assert all(parameter.requires_grad for parameter in joint.state_projection.parameters())
    assert all(parameter.requires_grad for parameter in joint.state_block.parameters())


def test_v2_outputs_keep_separate_event_state_and_boost_dimensions() -> None:
    model = _model("frozen").eval()
    tokens, features, features_b, species, moves = _inputs()
    with torch.no_grad():
        output = model(
            tokens,
            features,
            features,
            action_features0b=features_b,
            action_features1b=features_b,
            species_ids0=species,
            move_ids0=moves,
            species_ids1=species,
            move_ids1=moves,
            species_ids0b=species,
            move_ids0b=moves,
            species_ids1b=species,
            move_ids1b=moves,
        )
    assert output["faint_event"].shape == (2, 12)
    assert output["faint_state"].shape == (2, 12)
    assert output["boost_delta"].shape == (2, 12, 7)
    assert output["presence"].shape == (2, 12)
    assert output["eligibility"].shape == (2, 12)


def test_legal_shuffle_changes_only_within_source_action_groups() -> None:
    snapshot = {"sides": []}
    source = CounterfactualSource(
        source_state_hash="source",
        battle_id="battle",
        tokens=np.zeros((13, N_FIELDS), dtype=np.int64).tolist(),
        snapshot=snapshot,
        team_provenance={"agent_family_id": "train-a", "opponent_family_id": "train-b"},
    )
    boundary = {"turn": 1, "request_type": "move", "force_switch": [], "terminal": False}
    target = derive_dense_target(snapshot, snapshot, before_boundary=boundary, after_boundary=boundary)
    rows = []
    for action in (1, 2):
        rows.append(DenseDecisionTransition(
            source_state_hash="source", source_state_id=None, agent_side="p1",
            agent_candidate=CounterfactualCandidate(action, 3, f"move {action}, move 1"),
            opponent_candidate=CounterfactualCandidate(4, 5, "move 1, move 1"),
            future_seed=[1, 2, 3, 4], agent_policy_id="target", opponent_policy_id="opp",
            before_boundary=boundary, after_boundary=boundary, target=target,
            before_state_hash=f"before{action}", after_state_hash=f"after{action}",
            simulator_commit="sim", team_provenance=source.team_provenance,
        ))
    mapping, stats = _build_legal_action_shuffle_map(rows, "shuffle_agent")
    assert stats["changed_rows"] == 2
    assert mapping[_transition_key(rows[0])].agent_candidate.slot0 == 2


def test_opponent_shuffle_uses_legal_variants_across_labeled_policies() -> None:
    snapshot = {"sides": []}
    source = CounterfactualSource(
        source_state_hash="policy-source",
        battle_id="policy-battle",
        tokens=np.zeros((13, N_FIELDS), dtype=np.int64).tolist(),
        snapshot=snapshot,
        team_provenance={"agent_family_id": "train-a", "opponent_family_id": "train-b"},
    )
    boundary = {"turn": 1, "request_type": "move", "force_switch": [], "terminal": False}
    target = derive_dense_target(snapshot, snapshot, before_boundary=boundary, after_boundary=boundary)
    rows = []
    for policy, offset in (("v3a", 0), ("max-damage", 10)):
        for action in (1, 2):
            rows.append(DenseDecisionTransition(
                source_state_hash=source.source_state_hash, source_state_id=None, agent_side="p1",
                agent_candidate=CounterfactualCandidate(1, 3, "move 1, move 1"),
                opponent_candidate=CounterfactualCandidate(4 + offset + action, 5 + offset + action, "move 1, move 1"),
                future_seed=[1, 2, 3, 4], agent_policy_id="target", opponent_policy_id=policy,
                before_boundary=boundary, after_boundary=boundary, target=target,
                before_state_hash=f"before-{policy}-{action}", after_state_hash=f"after-{policy}-{action}",
                simulator_commit="sim", team_provenance=source.team_provenance,
            ))
    # Rows whose fixed source/learner-action/seed group has only one legal
    # opponent choice are unavailable controls and must not dilute coverage.
    for action in (6, 7):
        rows.append(DenseDecisionTransition(
            source_state_hash=source.source_state_hash, source_state_id=None, agent_side="p1",
            agent_candidate=CounterfactualCandidate(action, 3, "move 1, move 1"),
            opponent_candidate=CounterfactualCandidate(20, 21, "move 1, move 1"),
            future_seed=[1, 2, 3, 4], agent_policy_id="target", opponent_policy_id="single",
            before_boundary=boundary, after_boundary=boundary, target=target,
            before_state_hash=f"before-single-{action}", after_state_hash=f"after-single-{action}",
            simulator_commit="sim", team_provenance=source.team_provenance,
        ))
    mapping, stats = _build_legal_action_shuffle_map(rows, "shuffle_opponent")
    assert stats["changed_rows"] == 4
    assert stats["coverage_denominator_rows"] == 4
    assert stats["coverage_denominator_definition"].startswith("ordinary rows")
    assert stats["coverage"] == 1.0
    for row in rows:
        if _transition_key(row) not in mapping:
            continue
        donor = mapping[_transition_key(row)]
        assert donor.opponent_policy_id in {"v3a", "max-damage"}
        assert donor.opponent_candidate.action_pair != row.opponent_candidate.action_pair


def test_collector_preserves_endgame_and_late_coverage_labels() -> None:
    source = CounterfactualSource(
        source_state_hash="coverage-source",
        agent_side="p1",
        snapshot={"turn": 1},
        coverage_strata=("endgame", "phase_late"),
    )
    assert _source_phase(source) == "late"
    assert {"endgame", "late"}.issubset(_source_strata(source))


def test_hidden_opponent_aggregation_holds_out_policy_stratum() -> None:
    snapshot = {"sides": []}
    source = CounterfactualSource(
        source_state_hash="hidden-source",
        battle_id="hidden-battle",
        tokens=np.zeros((13, N_FIELDS), dtype=np.int64).tolist(),
        snapshot=snapshot,
        team_provenance={"agent_family_id": "train-a", "opponent_family_id": "train-b"},
    )
    boundary = {"turn": 1, "request_type": "move", "force_switch": [], "terminal": False}
    target = derive_dense_target(snapshot, snapshot, before_boundary=boundary, after_boundary=boundary)
    records = []
    for policy, shift in (("v3a", 0.0), ("max", 0.2)):
        for action in (1, 2):
            transition = DenseDecisionTransition(
                source_state_hash=source.source_state_hash,
                source_state_id=None,
                agent_side="p1",
                agent_candidate=CounterfactualCandidate(action, 3, f"move {action}, move 1"),
                opponent_candidate=CounterfactualCandidate(4, 5, "move 1, move 1"),
                future_seed=[1, 2, 3, 4],
                agent_policy_id="target",
                opponent_policy_id=policy,
                before_boundary=boundary,
                after_boundary=boundary,
                target=target,
                before_state_hash=f"before-{policy}-{action}",
                after_state_hash=f"after-{policy}-{action}",
                simulator_commit="sim",
                team_provenance=source.team_provenance,
            )
            records.append({
                "transition": transition,
                "predicted_utility": float(action) + shift,
                "empirical_utility": float(2 if action == 1 else 0),
            })
    report = aggregate_hidden_opponent_predictions(records, {source.source_state_hash: source})
    assert report["groups_with_multiple_opponent_policies"] == 1
    assert report["modes"]["uniform"]["groups"] == 2
    for detail in report["modes"]["uniform"]["details"]:
        assert detail["heldout_opponent_policy_id"] in {"v3a", "max"}
        assert detail["context_opponent_policies"]


def test_two_sided_family_split_rejects_cross_split_sources() -> None:
    snapshot = {"sides": []}
    source = CounterfactualSource(
        source_state_hash="split-source",
        battle_id="split-battle",
        tokens=np.zeros((13, N_FIELDS), dtype=np.int64).tolist(),
        snapshot=snapshot,
        team_provenance={
            "agent_family_id": "train-family",
            "opponent_family_id": "validation-family",
        },
    )
    boundary = {"turn": 1, "request_type": "move", "force_switch": [], "terminal": False}
    target = derive_dense_target(snapshot, snapshot, before_boundary=boundary, after_boundary=boundary)
    row = DenseDecisionTransition(
        source_state_hash=source.source_state_hash, source_state_id=None, agent_side="p1",
        agent_candidate=CounterfactualCandidate(1, 2, "move 1, move 1"),
        opponent_candidate=CounterfactualCandidate(3, 4, "move 1, move 1"),
        future_seed=[1], agent_policy_id="target", opponent_policy_id="opp",
        before_boundary=boundary, after_boundary=boundary, target=target,
        before_state_hash="before", after_state_hash="after", simulator_commit="sim",
        team_provenance=source.team_provenance,
    )
    try:
        _split_by_family(
            [row], {source.source_state_hash: source}, validation_fraction=0.2, seed=0,
            manifest={"train_families": ["train-family"], "validation_families": ["validation-family"]},
        )
    except ValueError as exc:
        assert "different splits" in str(exc)
    else:
        raise AssertionError("cross-split source was accepted")


def test_train_only_family_split_can_skip_internal_validation() -> None:
    snapshot = {"sides": []}
    source = CounterfactualSource(
        source_state_hash="train-only-source",
        battle_id="train-only-battle",
        tokens=np.zeros((13, N_FIELDS), dtype=np.int64).tolist(),
        snapshot=snapshot,
        team_provenance={
            "agent_family_id": "train-family-a",
            "opponent_family_id": "train-family-b",
        },
    )
    boundary = {"turn": 1, "request_type": "move", "force_switch": [], "terminal": False}
    target = derive_dense_target(snapshot, snapshot, before_boundary=boundary, after_boundary=boundary)
    row = DenseDecisionTransition(
        source_state_hash=source.source_state_hash, source_state_id=None, agent_side="p1",
        agent_candidate=CounterfactualCandidate(1, 2, "move 1, move 1"),
        opponent_candidate=CounterfactualCandidate(3, 4, "move 1, move 1"),
        future_seed=[1], agent_policy_id="target", opponent_policy_id="opp",
        before_boundary=boundary, after_boundary=boundary, target=target,
        before_state_hash="before", after_state_hash="after", simulator_commit="sim",
        team_provenance=source.team_provenance,
    )
    train, validation, assignments = _split_by_family(
        [row], {source.source_state_hash: source}, validation_fraction=0.0, seed=0,
        manifest={"train_families": ["train-family-a", "train-family-b"], "validation_families": []},
    )
    assert len(train) == 1
    assert validation == []
    assert assignments == {"train-family-a": "train", "train-family-b": "train"}
