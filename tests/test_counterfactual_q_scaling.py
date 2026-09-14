from __future__ import annotations

from dataclasses import replace

from scripts.run_counterfactual_q_scaling import parse_scales, select_battles
from scripts.run_counterfactual_q_scaling_v2 import _modes, _namespace_for_regime, _regimes
from src.doubles.rl.state_fork_collector import CounterfactualCandidate, CounterfactualSource, ForkSample


def _row(battle: str, family: str, side: str, index: int) -> ForkSample:
    source = CounterfactualSource(
        source_state_hash=f"{battle}-state",
        agent_side=side,
        battle_id=battle,
        source_state_id=f"{battle}:state_000",
        tokens=[[[0] * 25] * 13],
        mask_slot0=[True],
        mask_slot1=[True],
        roster_species=("a", "b", "c", "d", "e", "f"),
        request_type="move",
        force_switch=(False, False),
        team_provenance={"agent_family_id": family},
    )
    candidate = CounterfactualCandidate(7 + index, 8, "move 1, move 1", True, None)
    return ForkSample(
        source_state_hash=source.source_state_hash,
        source_state_id=source.source_state_id,
        action=candidate.to_dict(),
        candidate=candidate,
        return_value=1.0,
        prng_seed=index,
        opponent_policy_id="opp",
        opponent_checkpoint=None,
        horizon=1,
        terminal=True,
        state_hash=f"final-{index}",
        simulator_commit="commit",
        source=source,
    )


def test_parse_scales_supports_percent_and_multipliers() -> None:
    parsed = parse_scales("25%, 50%, 100%, 2x, 4x")
    assert [item["label"] for item in parsed] == ["25%", "50%", "100%", "2x", "4x"]
    assert [item["factor"] for item in parsed] == [0.25, 0.5, 1.0, 2.0, 4.0]


def test_select_battles_keeps_siblings_and_reports_independent_units() -> None:
    rows = [
        _row("battle-a", "family-a", "p1", 0),
        _row("battle-a", "family-a", "p1", 1),
        _row("battle-b", "family-b", "p2", 2),
        _row("battle-b", "family-b", "p2", 3),
        _row("battle-c", "family-c", "p1", 4),
        _row("battle-c", "family-c", "p1", 5),
    ]
    selected, report = select_battles(rows, 2, seed=7)
    assert report["status"] == "available"
    assert len({row.source.battle_id for row in selected}) == 2
    # Sibling rows from a selected battle stay together.
    counts = {}
    for row in selected:
        counts[row.source.battle_id] = counts.get(row.source.battle_id, 0) + 1
    assert all(value == 2 for value in counts.values())


def test_select_battles_does_not_fake_two_x_data() -> None:
    rows = [_row("battle-a", "family-a", "p1", 0)]
    selected, report = select_battles(rows, 2)
    assert selected == []
    assert report["status"] == "unavailable"
    assert "independent battles" in report["reason"]


def test_scaling_v2_separates_fixed_budget_and_converged_regimes() -> None:
    args = type(
        "Args",
        (),
        {
            "epochs": 3,
            "max_updates": 17,
            "convergence_epochs": 9,
            "convergence_max_updates": 71,
            "early_stop_patience": 2,
            "early_stop_min_delta": 1e-3,
        },
    )()
    fixed = _namespace_for_regime(args, "compute_matched")
    converged = _namespace_for_regime(args, "converged")
    assert (fixed.epochs, fixed.max_updates, fixed.early_stop_patience) == (3, 17, 0)
    assert (converged.epochs, converged.max_updates, converged.early_stop_patience) == (9, 71, 2)
    assert _regimes("compute_matched, converged, compute_matched") == ["compute_matched", "converged"]


def test_scaling_v2_accepts_joint_representation_arm() -> None:
    assert _modes("frozen,partial,joint,partial") == ["frozen", "partial", "joint"]
