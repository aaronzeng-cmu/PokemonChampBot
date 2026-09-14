from pathlib import Path
from types import SimpleNamespace

from scripts.run_counterfactual_general_team import _summary
from scripts.run_counterfactual_q_confirmation import _confirmation_gate
from scripts.run_counterfactual_pilot import _available_target_offsets, _request_target_offsets


class _FakeTarget:
    policy_id = "bc_v3a_typed_recovered"

    def to_dict(self):
        return {"policy_id": self.policy_id}


class _FakeRegistry:
    target_policy_id = "bc_v3a_typed_recovered"
    target = _FakeTarget()
    registry_sha256 = "a" * 64

    def resolve(self, policy_id):
        return SimpleNamespace(policy_id=policy_id)


def test_general_summary_reports_effective_action_group_censoring(tmp_path: Path) -> None:
    source_hash = "source-1"
    source = {
        "source_state_hash": source_hash,
        "battle_id": "battle-1",
        "agent_side": "p1",
        "coverage_strata": ["ordinary"],
        "team_provenance": {
            "agent_family_id": "family-1",
            "agent_team": {"team_id": "team-1"},
        },
    }
    action = {"slot0": 1, "slot1": 2}
    forks = [
        {
            "source_state_hash": source_hash,
            "opponent_policy_id": "opponent:max-damage-v1",
            "candidate": action,
            "terminal": True,
            "censored": False,
            "return_value": 1.0,
        },
        {
            "source_state_hash": source_hash,
            "opponent_policy_id": "opponent:max-damage-v1",
            "candidate": action,
            "terminal": False,
            "censored": True,
            "return_value": None,
        },
        {
            "source_state_hash": source_hash,
            "opponent_policy_id": "opponent:max-damage-v1",
            "candidate": {"slot0": 3, "slot1": 4},
            "terminal": False,
            "censored": True,
            "return_value": None,
        },
    ]
    args = SimpleNamespace(
        corpus_manifest=tmp_path / "manifest.json",
        corpus_manifest_sha256="b" * 64,
        split="validation",
        out_dir=tmp_path,
        horizon=16,
        censored_horizon=32,
        max_state_requests=64,
        phase_quotas="early=1",
        strata_quotas="forced_switch=1",
        future_seeds=4,
        adaptive_future_seeds=4,
        pin=tmp_path / "pin.json",
        simulator_root=tmp_path / "showdown",
    )

    report = _summary(
        schedule={"sha256": "c" * 64, "battles": 1},
        sources=[source],
        forks=forks,
        args=args,
        registry=_FakeRegistry(),
        registry_path=tmp_path / "registry.json",
        status="completed",
    )

    censoring = report["effective_action_group_censoring"]
    assert censoring["groups"] == 2
    assert censoring["censored_groups"] == 1
    assert censoring["censor_rate"] == 0.5


def test_confirmation_gate_uses_battle_ci_and_validation_censoring() -> None:
    seed_reports = [
        {
            "seed": seed,
            "metrics": {
                "paired_q_minus_policy": {
                    "battle_macro_means": {"best_action_regret": -0.1},
                    "battle_bootstrap_ci": {"best_action_regret": [-0.2, -0.01]},
                }
            },
        }
        for seed in (0, 1, 2)
    ]
    gate = _confirmation_gate(
        seed_reports,
        {"rows_written": 100, "censored_rows": 10},
    )
    assert gate["criteria"]["overall_regret_ci_upper_below_zero"] is True
    assert gate["criteria"]["at_least_two_seed_regret_improvements"] is True
    assert gate["criteria"]["validation_censoring_below_threshold"] is False
    assert gate["criteria"]["validation_censoring_by_policy_below_threshold"] is False
    assert gate["status"] == "fail"


def test_trapped_foe_move_still_requires_a_target() -> None:
    assert _request_target_offsets(
        {"id": "flareblitz", "target": ""}, {"trapped": True}
    ) == [1, 2]
    assert _request_target_offsets(
        {"id": "protect", "target": ""}, {"trapped": True}
    ) == [0]
    assert _request_target_offsets(
        {"id": "phantomforce", "target": ""}, {"trapped": True, "moves": [{"id": "phantomforce"}]}
    ) == [0]


def test_target_offsets_drop_fainted_board_slots() -> None:
    request = {
        "summary": {
            "sides": [
                {"id": "p1", "active": [{"hp": 100, "fainted": False}, {"hp": 0, "fainted": True}]},
                {"id": "p2", "active": [{"hp": 100, "fainted": False}, {"hp": 0, "fainted": True}]},
            ]
        }
    }
    assert _available_target_offsets(request, side="p1", pos=0, offsets=[1, 2]) == [1]
