from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from src.doubles.rl.policy_registry import PolicyBinding, PolicyRegistry, build_policy_context
from src.doubles.rl.state_fork_collector import CounterfactualCandidate, ForkSample
from config.settings import AUTHORITATIVE_REGULATION


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_default_registry_fingerprints_frozen_target() -> None:
    registry = PolicyRegistry.default()
    target = registry.target
    assert registry.team_binding_mode == "scheduler_bound"
    assert target.policy_id == "bc_v3a_typed_recovered"
    assert target.kind == "bc"
    assert target.checkpoint_sha256 == _sha256(target.checkpoint)
    assert target.team_path is None
    assert target.team_sha256 is None
    assert "p1" in target.orientations and "p2" in target.orientations


def test_scheduler_bound_registry_rejects_fixed_team(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.bin"
    team = tmp_path / "team.txt"
    checkpoint.write_bytes(b"checkpoint")
    team.write_text("Pikachu\n", encoding="utf-8")
    binding = PolicyBinding(
        "target",
        "bc",
        "frozen_target",
        "normalized_autoregressive_joint_map",
        checkpoint=checkpoint,
        team_path=team,
    )
    with pytest.raises(ValueError, match="scheduler-bound"):
        PolicyRegistry(
            [binding],
            target_policy_id="target",
            team_binding_mode="scheduler_bound",
        )


def test_registry_resolves_relative_files_and_builds_context(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.bin"
    team = tmp_path / "team.txt"
    checkpoint.write_bytes(b"checkpoint")
    team.write_text("Pikachu\n", encoding="utf-8")
    payload = {
        "schema_version": 1,
        "authoritative_regulation": AUTHORITATIVE_REGULATION,
        "target_policy_id": "target",
        "policies": [
            {
                "policy_id": "target",
                "kind": "bc",
                "role": "frozen_target",
                "decoder_contract": "normalized_autoregressive_joint_map",
                "checkpoint": checkpoint.name,
                "team_path": team.name,
                "orientations": ["p1", "p2"],
            },
            {
                "policy_id": "heuristic",
                "kind": "heuristic",
                "role": "opponent",
                "decoder_contract": "builtin_legal_style_v1",
                "orientations": ["p1", "p2"],
            },
        ],
    }
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    registry = PolicyRegistry.from_file(path, root=tmp_path)
    context = build_policy_context(
        agent=registry.target,
        opponent=registry.resolve("heuristic"),
        agent_side="p2",
        agent_team=team,
        opponent_team=team,
    )
    assert context["agent_side"] == "p2"
    assert context["opponent_side"] == "p1"
    assert context["agent"]["checkpoint_sha256"] == _sha256(checkpoint)
    assert context["teams"]["agent"]["sha256"] == _sha256(team)


def test_registry_rejects_non_current_regulation_and_max_damage_mislabel() -> None:
    other = "MA" if AUTHORITATIVE_REGULATION != "MA" else "MB"
    with pytest.raises(ValueError, match=f"{AUTHORITATIVE_REGULATION}-authoritative"):
        PolicyBinding("x", "heuristic", "opponent", "builtin", regulation=other)
    with pytest.raises(ValueError, match="max_damage"):
        PolicyBinding("x", "max_damage", "opponent", "builtin_legal_style_v1")
    with pytest.raises(ValueError, match="max_damage"):
        PolicyBinding("x", "heuristic", "opponent", "showdown_max_damage_v1")


def test_fork_sample_policy_context_round_trip() -> None:
    candidate = CounterfactualCandidate(1, 2, "move 1 +1, move 1 +1")
    sample = ForkSample(
        "source",
        candidate.to_dict(),
        1.0,
        [3],
        "opponent",
        None,
        2,
        True,
        "final",
        "sim",
        candidate=candidate,
        policy_context={
            "agent_side": "p1",
            "opponent_side": "p2",
            "agent": {"policy_id": "target", "kind": "bc"},
            "opponent": {"policy_id": "opponent", "kind": "heuristic"},
        },
    )
    loaded = ForkSample.from_dict(sample.as_dict())
    assert loaded.policy_context == sample.policy_context
    assert loaded.candidate == candidate
