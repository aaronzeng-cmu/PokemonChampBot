from __future__ import annotations

import numpy as np
import torch

from src.core.data.log_tracker import BattleLogState
from src.core.data.perspective import MonPerspective
from src.cv_bridge.marginal_shadow import MarginalShadowAdapter, MarginalShadowGateConfig
from src.doubles.battle.joint_action_scorer import JointActionSelection
from src.doubles.data.action_space_spec import ACTION_SIZE
from src.doubles.data.semantic_action import SEMANTIC_FEATURE_DIM


class _Policy:
    model_sha256 = "v3a"

    def contract_metadata(self):
        return {
            "policy_kind": "bc",
            "action_space": "doubles",
            "checkpoint_sha256": self.model_sha256,
        }

    def rank_joint_actions(self, _obs, _masks, *, top_k, roster_species=None):
        del top_k, roster_species
        return [
            JointActionSelection(7, 7, 0.0, 2),
            JointActionSelection(8, 7, -0.1, 2),
        ]


class _Model:
    def __call__(self, tokens, *_args, **_kwargs):
        # The second candidate wins; the test also verifies one batched call.
        self.batch_size = int(tokens.shape[0])
        return torch.arange(tokens.shape[0], dtype=torch.float32, device=tokens.device)


def _adapter() -> MarginalShadowAdapter:
    adapter = object.__new__(MarginalShadowAdapter)
    adapter.device = "cpu"
    adapter.top_k = 6
    adapter.max_elapsed_ms = 10_000.0
    adapter.expected_selector_sha256 = "selector"
    adapter.expected_v3a_sha256 = "v3a"
    adapter.selector_path = None
    adapter.v3a_checkpoint = None
    adapter.reset()
    adapter.model = _Model()
    adapter.label_mean = 0.0
    adapter.label_std = 1.0
    adapter.typed_vocab = None
    return adapter


def _masks() -> dict[str, np.ndarray]:
    slot_a = np.zeros(ACTION_SIZE, dtype=bool)
    slot_b = np.zeros(ACTION_SIZE, dtype=bool)
    slot_a[[7, 8]] = True
    slot_b[7] = True
    return {"slot_a": slot_a, "slot_b": slot_b}


def test_marginal_shadow_falls_back_for_forced_switch() -> None:
    adapter = _adapter()
    selected, trace = adapter.rerank(
        (7, 7), _Policy(), np.zeros((13, 25), dtype=np.int64), _masks(),
        BattleLogState(), player_side="p1", force_switch=True,
    )
    assert selected == (7, 7)
    assert trace["reason"] == "excluded_forced_switch"
    assert trace["forced_switch_reranking"] is False


def test_marginal_shadow_scores_candidates_in_one_batch(monkeypatch) -> None:
    features = np.zeros((ACTION_SIZE, SEMANTIC_FEATURE_DIM), dtype=np.float32)
    ids = np.zeros(ACTION_SIZE, dtype=np.int64)
    monkeypatch.setattr(
        "src.cv_bridge.marginal_shadow.semantic_candidate_feature_tensors",
        lambda *args, **kwargs: (features, ids, ids),
    )
    adapter = _adapter()
    state = BattleLogState(team_roster={"p1": ["pikachu"] * 6})
    selected, trace = adapter.rerank(
        (7, 7), _Policy(), np.zeros((13, 25), dtype=np.int64), _masks(),
        state, player_side="p1", force_switch=False,
    )
    assert selected == (8, 7)
    assert trace["changed"] is True
    assert trace["reason"] == "selected"
    assert adapter.model.batch_size == 2
    assert trace["candidates"][1]["score"] > trace["candidates"][0]["score"]


def test_marginal_shadow_rejects_v3a_top1_mismatch() -> None:
    adapter = _adapter()
    policy = _Policy()
    selected, trace = adapter.rerank(
        (8, 7), policy, np.zeros((13, 25), dtype=np.int64), _masks(),
        BattleLogState(), player_side="p1", force_switch=False,
    )
    assert selected == (8, 7)
    assert trace["reason"] == "v3a_top1_mismatch"


def test_marginal_shadow_gate_requires_tactical_trigger_and_budget(monkeypatch) -> None:
    features = np.zeros((ACTION_SIZE, SEMANTIC_FEATURE_DIM), dtype=np.float32)
    ids = np.zeros(ACTION_SIZE, dtype=np.int64)
    monkeypatch.setattr(
        "src.cv_bridge.marginal_shadow.semantic_candidate_feature_tensors",
        lambda *args, **kwargs: (features, ids, ids),
    )
    adapter = _adapter()
    adapter.gate = MarginalShadowGateConfig(
        min_marginal_gain=0.4,
        max_v3a_policy_margin=0.35,
        residual_beta=0.25,
        tactical_only=True,
        max_overrides_per_battle=1,
    )
    low_hp_state = BattleLogState(
        mons={"p2a": MonPerspective(slot="p2a", hp=20, max_hp=100, active=True)},
    )
    selected, trace = adapter.rerank(
        (7, 7), _Policy(), np.zeros((13, 25), dtype=np.int64), _masks(),
        low_hp_state, player_side="p1", force_switch=False,
    )
    assert selected == (8, 7)
    assert trace["tactical_reasons"] == ["low_enemy_hp"]
    assert trace["overrides_used"] == 1

    # The same battle key is budgeted after the first override.
    selected, trace = adapter.rerank(
        (7, 7), _Policy(), np.zeros((13, 25), dtype=np.int64), _masks(),
        low_hp_state, player_side="p1", force_switch=False,
    )
    assert selected == (7, 7)
    assert trace["reason"] == "override_budget_exhausted"


def test_marginal_shadow_gate_falls_back_without_tactical_context(monkeypatch) -> None:
    features = np.zeros((ACTION_SIZE, SEMANTIC_FEATURE_DIM), dtype=np.float32)
    ids = np.zeros(ACTION_SIZE, dtype=np.int64)
    monkeypatch.setattr(
        "src.cv_bridge.marginal_shadow.semantic_candidate_feature_tensors",
        lambda *args, **kwargs: (features, ids, ids),
    )
    adapter = _adapter()
    adapter.gate = MarginalShadowGateConfig(tactical_only=True)
    selected, trace = adapter.rerank(
        (7, 7), _Policy(), np.zeros((13, 25), dtype=np.int64), _masks(),
        BattleLogState(), player_side="p1", force_switch=False,
    )
    assert selected == (7, 7)
    assert trace["reason"] == "no_tactical_trigger"


def test_marginal_shadow_logs_ungated_suggestion_on_fallback(monkeypatch) -> None:
    features = np.zeros((ACTION_SIZE, SEMANTIC_FEATURE_DIM), dtype=np.float32)
    ids = np.zeros(ACTION_SIZE, dtype=np.int64)
    monkeypatch.setattr(
        "src.cv_bridge.marginal_shadow.semantic_candidate_feature_tensors",
        lambda *args, **kwargs: (features, ids, ids),
    )
    adapter = _adapter()
    adapter.gate = MarginalShadowGateConfig(tactical_only=True)
    selected, trace = adapter.rerank(
        (7, 7), _Policy(), np.zeros((13, 25), dtype=np.int64), _masks(),
        BattleLogState(), player_side="p1", force_switch=False,
    )
    assert selected == (7, 7)
    assert trace["reason"] == "no_tactical_trigger"
    assert trace["ungated_selected"] == [8, 7]
    assert trace["ungated_changed"] is True
    assert trace["changed"] is False


def test_unsupported_controller_fails_closed_but_preserves_ungated(monkeypatch) -> None:
    features = np.zeros((ACTION_SIZE, SEMANTIC_FEATURE_DIM), dtype=np.float32)
    ids = np.zeros(ACTION_SIZE, dtype=np.int64)
    monkeypatch.setattr(
        "src.cv_bridge.marginal_shadow.semantic_candidate_feature_tensors",
        lambda *args, **kwargs: (features, ids, ids),
    )
    adapter = _adapter()
    adapter.gate = MarginalShadowGateConfig(tactical_only=False)
    adapter.controller_supported = False
    selected, trace = adapter.rerank(
        (7, 7), _Policy(), np.zeros((13, 25), dtype=np.int64), _masks(),
        BattleLogState(), player_side="p1", force_switch=False,
    )
    assert selected == (7, 7)
    assert trace["reason"] == "controller_unsupported"
    assert trace["ungated_selected"] == [8, 7]
    assert trace["changed"] is False
