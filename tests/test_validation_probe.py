import json
import math
from pathlib import Path

import numpy as np
import torch

from src.core.data.state_tokenizer import N_FIELDS, STACKED_N_TOKENS
from src.doubles.data.action_space_spec import ACTION_SIZE, ACTION_UNKNOWN
from src.doubles.rl.validation_probe import (
    ValidationProbe,
    evaluate_validation_probes,
    evaluate_zero_update_parity,
    write_validation_probe_report,
)
from src.core.model.transformer_bot import (
    VGCBehaviorCloner,
    VGCBehaviorClonerConfig,
    save_model,
)
from src.doubles.rl.custom_policy import VGCBehaviorMaskablePolicy
from gymnasium.spaces import Box, MultiDiscrete


class _FakePolicy:
    device = torch.device("cpu")

    def obs_to_tensor(self, observations):
        return torch.as_tensor(observations, dtype=torch.float32), False

    def evaluate_actions(self, obs, actions, action_masks=None):
        del obs, actions, action_masks
        return (
            torch.zeros(2),
            torch.log(torch.tensor([0.5, 0.25])),
            torch.tensor([1.0, 2.0]),
        )


class _FakeModel:
    policy = _FakePolicy()

    def predict(self, observations, deterministic=True, action_masks=None):
        assert deterministic
        assert observations.shape[0] == 2
        assert action_masks.shape == (2, ACTION_SIZE * 2)
        return np.asarray([[1, 2], [3, 4]], dtype=np.int64), None


def _probe(index: int, truth: tuple[int, int]) -> ValidationProbe:
    return ValidationProbe(
        global_index=index,
        category="test",
        replay_id=f"replay-{index}",
        turn=index,
        side="p1",
        sample_kind="turn",
        state=f"state {index}",
        token_ids=np.zeros((STACKED_N_TOKENS, N_FIELDS), dtype=np.float32),
        mask0=np.ones(ACTION_SIZE, dtype=bool),
        mask1=np.ones(ACTION_SIZE, dtype=bool),
        truth=truth,
        truth_label=f"truth {index}",
    )


def test_probe_metrics_and_reports_are_stable(tmp_path: Path) -> None:
    probes = [_probe(1, (1, 2)), _probe(2, (ACTION_UNKNOWN, 4))]
    report = evaluate_validation_probes(
        _FakeModel(),
        probes,
        step=2048,
        candidate_id="candidate",
        run_start_actions=[(1, 2), (5, 6)],
    )
    metrics = report["metrics"]
    assert metrics["slot_top1"] == 1.0
    assert metrics["joint_top1"] == 1.0
    assert metrics["legal_rate"] == 1.0
    assert metrics["run_start_joint_agreement"] == 0.5
    assert math.isclose(metrics["mean_selected_probability"], 0.375)
    assert report["examples"][1]["changed_from_run_start"]

    write_validation_probe_report(report, tmp_path)
    assert json.loads((tmp_path / "latest.json").read_text())["step"] == 2048
    rows = (tmp_path / "history.jsonl").read_text().splitlines()
    assert len(rows) == 1
    assert json.loads(rows[0])["candidate_id"] == "candidate"


def test_zero_update_parity_uses_the_deployed_joint_decoder(tmp_path: Path) -> None:
    config = VGCBehaviorClonerConfig(
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        slot1_conditioned=True,
        condition_action_dim=8,
    )
    checkpoint = tmp_path / "bc.pt"
    save_model(VGCBehaviorCloner(config), checkpoint)
    observation_space = Box(
        low=0,
        high=1,
        shape=(STACKED_N_TOKENS, N_FIELDS),
        dtype=np.float32,
    )
    policy = VGCBehaviorMaskablePolicy(
        observation_space,
        MultiDiscrete([ACTION_SIZE, ACTION_SIZE]),
        lr_schedule=lambda _: 1e-4,
        bc_model_path=checkpoint,
    )
    probes = [_probe(1, (1, 2))]
    report = evaluate_zero_update_parity(
        policy,
        probes,
        bc_model_path=checkpoint,
        device="cpu",
    )
    assert report["passed"] is True
    assert report["exact_matches"] == 1
