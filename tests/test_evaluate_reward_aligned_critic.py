import numpy as np

from scripts.evaluate_reward_aligned_critic import (
    _bootstrap_metric,
    _load_packets,
)
from src.core.data.state_tokenizer import N_FIELDS, STACKED_N_TOKENS
from src.doubles.data.action_space_spec import ACTION_SIZE


def _transition(value: float, index: int = 0) -> dict:
    return {
        "transition_index": index,
        "observation": np.zeros((STACKED_N_TOKENS, N_FIELDS), dtype=np.float32).tolist(),
        "action_mask": np.ones(ACTION_SIZE * 2, dtype=bool).tolist(),
        "action": [0, 0],
        "reward": value,
        "discount": 0.0,
        "terminated": True,
        "truncated": False,
        "reward_contract_hash": "r",
        "transition_contract_hash": "t",
        "return_to_go": value,
    }


def _row(*, episode_index: int, family: str, value: float, censored: bool = False) -> dict:
    return {
        "schedule_index": episode_index,
        "policy_id": "bc_v3a_parent",
        "censored": censored,
        "truncated": censored,
        "points": 1.0,
        "team_assignment": {
            "episode_index": episode_index,
            "orientation": "candidate_challenges",
            "learner": {"team_id": f"team-{episode_index}", "family_id": family},
            "opponent": {"team_id": "opp", "family_id": "opp-family"},
        },
        "transitions": [_transition(value)],
    }


def test_reward_aligned_loader_excludes_censored_rows() -> None:
    report = {
        "status": "completed_with_errors",
        "split": "validation",
        "reward_contract_hash": "r",
        "transition_contract_hash": "t",
        "rows": [
            {**_row(episode_index=0, family="f0", value=2.0), "reward_contract_hash": "r", "transition_contract_hash": "t"},
            {**_row(episode_index=1, family="f1", value=1.0, censored=True), "reward_contract_hash": "r", "transition_contract_hash": "t"},
        ],
    }
    packets, counts, skipped = _load_packets(report)
    assert len(packets) == 1
    assert counts == {"rows": 2, "usable_rows": 1, "censored_rows": 1, "error_rows": 0}
    assert any("censored" in item for item in skipped)


def test_family_bootstrap_reports_grouped_interval() -> None:
    result = _bootstrap_metric(
        [(0.0, 0.1), (1.0, 0.9), (2.0, 1.8)], seed=4, replicates=50
    )
    assert result["groups"] == 3
    assert result["replicates"] == 50
    assert result["pearson_return_correlation"]["estimate"] > 0.99
