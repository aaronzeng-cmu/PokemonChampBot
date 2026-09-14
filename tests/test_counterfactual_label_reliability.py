from __future__ import annotations

from src.doubles.rl.state_fork_collector import CounterfactualCandidate, CounterfactualSource, ForkSample
from scripts.audit_counterfactual_label_reliability import _target_pattern, analyze_rows


def _sample(source_hash: str, policy: str, action: tuple[int, int], seed: int, value: float) -> ForkSample:
    source = CounterfactualSource(
        source_state_hash=source_hash,
        agent_side="p1",
        battle_id="battle-1",
        source_state_id=f"{source_hash}:state_0",
        request_type="move",
        force_switch=(False, False),
        team_provenance={"agent_family_id": "family-1"},
    )
    candidate = CounterfactualCandidate(action[0], action[1], f"move {action[0]}")
    return ForkSample(
        source_state_hash=source_hash,
        action=candidate.to_dict(),
        return_value=value,
        prng_seed=[seed, 2, 3, 4],
        opponent_policy_id=policy,
        opponent_checkpoint=None,
        horizon=1,
        terminal=True,
        state_hash=f"state-{seed}",
        simulator_commit="commit",
        source=source,
        candidate=candidate,
    )


def test_reliability_splits_common_seeds_and_reports_cross_half_regret() -> None:
    rows = []
    values = ((1.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.0, 0.0))
    for policy in ("bc_v3a_typed_recovered", "opponent:max-damage-v1"):
        for seed, (first, second) in enumerate(values, 1):
            rows.extend(
                [
                    _sample("source", policy, (7, 7), seed, first),
                    _sample("source", policy, (8, 8), seed, second),
                ]
            )
    analysis = analyze_rows(rows, min_seeds_per_half=2)
    summary = analysis["summary"]
    assert summary["rankable_groups"] == 2
    assert summary["best_action_agreement_rate"] == 0.0
    assert summary["mean_cross_half_regret"] == 0.75
    assert summary["v3a_max_damage_source_groups"] == 1


def test_reliability_exposes_target_and_orientation_buckets() -> None:
    rows = [
        _sample("source", "bc_v3a_typed_recovered", (7, 7), seed, 1.0 if seed < 3 else 0.0)
        for seed in range(1, 5)
    ] + [
        _sample("source", "bc_v3a_typed_recovered", (9, 9), seed, 0.0 if seed < 3 else 1.0)
        for seed in range(1, 5)
    ]
    analysis = analyze_rows(rows, min_seeds_per_half=2)
    assert _target_pattern((7, 7)) in analysis["by_target_pattern"]
    assert "p1" in analysis["by_orientation"]
