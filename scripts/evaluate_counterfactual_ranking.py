#!/usr/bin/env python3
"""Evaluate Q rankings against self-contained simulator counterfactuals.

Rows are aggregated by ``(source state, canonical slot0, canonical slot1)``
before scoring. Repeated future seeds therefore provide one noisy return
estimate per action, while capped/nonterminal rollouts remain censored rather
than becoming artificial zero labels. New artifacts carry their token frame
and masks directly; ``--state-index`` is retained only as a legacy fallback.
Q scoring and the policy baseline use separate model instances so a
jointly-trained Q encoder cannot contaminate the untouched-policy comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_transition_ranking import _q_scores  # noqa: E402
from scripts.train_transition_value import _TransitionValueHeads  # noqa: E402
from src.core.data.typed_vocab import load_typed_vocab, vocab_fingerprint  # noqa: E402
from src.core.model.transformer_bot import load_model  # noqa: E402
from src.core.training.data_contract import (  # noqa: E402
    assert_contract_compatible,
    build_feature_contract,
    contract_fingerprint,
)
from src.core.training.mmap_dataset import DoublesMmapStore  # noqa: E402
from src.doubles.data.semantic_action import (  # noqa: E402
    SEMANTIC_ACTION_SCHEMA_VERSION,
    semantic_candidate_from_tokens,
)
from src.doubles.rl.state_fork_collector import (  # noqa: E402
    aggregate_rollouts,
    assert_artifact_simulator_pin,
    load_jsonl,
    SimulatorPin,
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Average ranks with ties, without adding a scipy dependency."""
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    pos = 0
    while pos < len(values):
        end = pos + 1
        while end < len(values) and values[order[end]] == values[order[pos]]:
            end += 1
        ranks[order[pos:end]] = 0.5 * (pos + end - 1) + 1.0
        pos = end
    return ranks


def _spearman(predicted: np.ndarray, observed: np.ndarray) -> float | None:
    if len(predicted) < 2 or len(observed) != len(predicted):
        return None
    x = _rankdata(predicted)
    y = _rankdata(observed)
    x -= x.mean()
    y -= y.mean()
    denom = float(np.sqrt(np.dot(x, x) * np.dot(y, y)))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(x, y) / denom)


def _normalized_rank_mae(predicted: np.ndarray, observed: np.ndarray) -> float:
    if len(predicted) < 2:
        return 0.0
    pred = (_rankdata(predicted) - 1.0) / max(1.0, len(predicted) - 1.0)
    obs = (_rankdata(observed) - 1.0) / max(1.0, len(observed) - 1.0)
    return float(np.abs(pred - obs).mean())


def _surface_metrics(
    scores: np.ndarray,
    observed: np.ndarray,
    pairs: list[tuple[int, int]],
    *,
    prefix: str,
) -> dict[str, float | bool | None]:
    """Return overall, switch-selection, and switch-only metrics.

    ``switch_selection`` is conditioned on the measured best action being a
    switch.  ``switch_only`` restricts the predicted surface to switch
    candidates and asks whether it ranks the best switch correctly.  The old
    implementation copied the overall result into a misleading switch field.
    """
    best = int(np.argmax(scores))
    true_best_value = float(np.max(observed))
    true_best = np.flatnonzero(observed == true_best_value)
    regret = true_best_value - float(observed[best])
    switch_mask = np.asarray(
        [1 <= pair[0] <= 6 or 1 <= pair[1] <= 6 for pair in pairs], dtype=bool
    )
    switch_indices = np.flatnonzero(switch_mask)
    true_best_is_switch = bool(np.isin(true_best, switch_indices).any())
    switch_selection_accuracy = (
        bool(switch_mask[best] and best in true_best)
        if true_best_is_switch
        else None
    )
    switch_selection_regret = regret if true_best_is_switch else None
    result: dict[str, float | bool | None] = {
        f"{prefix}_spearman": _spearman(scores, observed),
        f"{prefix}_best_action_accuracy": bool(best in true_best),
        f"{prefix}_best_action_regret": regret,
        f"{prefix}_rank_calibration_mae": _normalized_rank_mae(scores, observed),
        f"{prefix}_switch_action_count": float(len(switch_indices)),
        f"{prefix}_switch_selection_accuracy": switch_selection_accuracy,
        f"{prefix}_switch_selection_regret": switch_selection_regret,
        f"{prefix}_switch_only_spearman": None,
        f"{prefix}_switch_only_best_action_accuracy": None,
        f"{prefix}_switch_only_best_action_regret": None,
        f"{prefix}_switch_only_rank_calibration_mae": None,
    }
    if len(switch_indices) >= 1:
        switch_scores = scores[switch_indices]
        switch_observed = observed[switch_indices]
        switch_best_local = int(np.argmax(switch_scores))
        switch_best_value = float(np.max(switch_observed))
        switch_true_best = np.flatnonzero(switch_observed == switch_best_value)
        result.update(
            {
                f"{prefix}_switch_only_spearman": _spearman(
                    switch_scores, switch_observed
                ),
                f"{prefix}_switch_only_best_action_accuracy": bool(
                    switch_best_local in switch_true_best
                ),
                f"{prefix}_switch_only_best_action_regret": switch_best_value
                - float(switch_observed[switch_best_local]),
                f"{prefix}_switch_only_rank_calibration_mae": _normalized_rank_mae(
                    switch_scores, switch_observed
                ),
            }
        )
    return result


def _expected_random_metrics(
    observed: np.ndarray,
    pairs: list[tuple[int, int]],
    *,
    prefix: str = "random",
) -> dict[str, float | bool | None]:
    """Return exact metrics for a uniformly random action choice.

    Accuracy and regret are expectations over the legal surface, not one
    sampled permutation.  Rank calibration has an exact finite-surface
    expectation as well; expected Spearman is zero for a non-constant target.
    """
    observed = np.asarray(observed, dtype=np.float64)
    n_actions = len(observed)
    if n_actions == 0:
        return {}
    true_best_value = float(np.max(observed))
    true_best = np.flatnonzero(observed == true_best_value)
    if n_actions < 2:
        rank_mae = 0.0
    else:
        observed_rank = (_rankdata(observed) - 1.0) / (n_actions - 1.0)
        possible_rank = np.arange(n_actions, dtype=np.float64) / (n_actions - 1.0)
        rank_mae = float(
            np.abs(observed_rank[:, None] - possible_rank[None, :]).mean()
        )
    switch_mask = np.asarray(
        [1 <= pair[0] <= 6 or 1 <= pair[1] <= 6 for pair in pairs], dtype=bool
    )
    switch_indices = np.flatnonzero(switch_mask)
    true_best_is_switch = bool(np.isin(true_best, switch_indices).any())
    result: dict[str, float | bool | None] = {
        f"{prefix}_spearman": 0.0,
        f"{prefix}_best_action_accuracy": float(len(true_best)) / n_actions,
        f"{prefix}_best_action_regret": true_best_value - float(observed.mean()),
        f"{prefix}_rank_calibration_mae": rank_mae,
        f"{prefix}_switch_action_count": float(len(switch_indices)),
        f"{prefix}_switch_selection_accuracy": (
            float(np.intersect1d(true_best, switch_indices).size) / n_actions
            if true_best_is_switch
            else None
        ),
        f"{prefix}_switch_selection_regret": (
            true_best_value - float(observed.mean()) if true_best_is_switch else None
        ),
        f"{prefix}_switch_only_spearman": None,
        f"{prefix}_switch_only_best_action_accuracy": None,
        f"{prefix}_switch_only_best_action_regret": None,
        f"{prefix}_switch_only_rank_calibration_mae": None,
    }
    if len(switch_indices) >= 1:
        switch_observed = observed[switch_indices]
        switch_best_value = float(np.max(switch_observed))
        switch_true_best = np.flatnonzero(switch_observed == switch_best_value)
        if len(switch_indices) < 2:
            switch_rank_mae = 0.0
        else:
            switch_rank = (_rankdata(switch_observed) - 1.0) / (len(switch_indices) - 1.0)
            possible_rank = np.arange(len(switch_indices), dtype=np.float64) / (len(switch_indices) - 1.0)
            switch_rank_mae = float(
                np.abs(switch_rank[:, None] - possible_rank[None, :]).mean()
            )
        result.update(
            {
                f"{prefix}_switch_only_spearman": 0.0,
                f"{prefix}_switch_only_best_action_accuracy": float(
                    len(switch_true_best)
                )
                / len(switch_indices),
                f"{prefix}_switch_only_best_action_regret": switch_best_value
                - float(switch_observed.mean()),
                f"{prefix}_switch_only_rank_calibration_mae": switch_rank_mae,
            }
        )
    return result


def _action_pair(action: object) -> tuple[int, int]:
    if isinstance(action, dict):
        for left, right in (("slot0", "slot1"), ("action_slot0", "action_slot1")):
            if left in action and right in action:
                return int(action[left]), int(action[right])
    if isinstance(action, (list, tuple)) and len(action) == 2:
        return int(action[0]), int(action[1])
    raise ValueError(
        "Counterfactual action must be {slot0, slot1} canonical IDs or a two-item list; "
        f"got {action!r}"
    )


def _load_forks(
    path: Path,
    *,
    split_opponent_policies: bool = False,
) -> dict[str, list[dict]]:
    """Load and aggregate repeated rows by source/canonical action.

    The historical pooled surface remains the default.  Evaluation also uses
    ``split_opponent_policies=True`` so V3a and simulator-native MaxDamage
    continuation strata cannot be averaged into one unlabeled target.
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in aggregate_rollouts(
        load_jsonl(path), group_by_opponent_policy=split_opponent_policies
    ):
        source_hash = str(row["source_state_hash"])
        if split_opponent_policies:
            source_hash = f"{source_hash}::opponent::{row.get('opponent_policy_id') or '<unknown>'}"
        groups[source_hash].append(row)
    return dict(groups)


def _tokens_from_source(source: dict | None) -> torch.Tensor | None:
    if not source or source.get("tokens") is None:
        return None
    try:
        tokens = torch.as_tensor(source["tokens"], dtype=torch.long)
    except (TypeError, ValueError):
        return None
    if tokens.ndim == 3 and tokens.shape[0] > 1 and tokens.shape[1] == 13:
        tokens = tokens.reshape(1, -1, tokens.shape[-1])
    return tokens if tokens.ndim in {2, 3} else None


def _score_group(
    heads: _TransitionValueHeads,
    q_model,
    policy_model,
    source: dict | None,
    fork_rows: list[dict],
    *,
    typed_vocab: Path,
    device: str,
) -> dict[str, float | int | bool | None]:
    """Score one source state's terminal-return-labelled action groups."""
    usable = [row for row in fork_rows if row.get("return_mean") is not None]
    zero_range = sum(bool(row.get("zero_return_range")) for row in fork_rows)
    no_terminal = sum(int(row.get("terminal_count", 0)) == 0 for row in fork_rows)
    action_return_range = (
        max(float(row["return_mean"]) for row in usable)
        - min(float(row["return_mean"]) for row in usable)
        if usable else None
    )
    base = {
        "actions": len(fork_rows),
        "rankable_actions": len(usable),
        "zero_return_range_actions": zero_range,
        "no_terminal_actions": no_terminal,
        "zero_return_group": bool(action_return_range is not None and action_return_range <= 1e-12),
    }
    if len(usable) < 2 or (action_return_range is not None and action_return_range <= 1e-12):
        return {
            **base,
            "rankable": False,
            "missing_observation": False,
            "spearman": None,
            "best_action_accuracy": None,
            "best_action_regret": None,
            "rank_calibration_mae": None,
            "has_switch_action": None,
            "switch_selection_accuracy": None,
            "switch_selection_regret": None,
            "switch_only_best_action_accuracy": None,
            "switch_only_best_action_regret": None,
        }
    tokens = _tokens_from_source(source)
    if tokens is None:
        return {
            **base,
            "rankable": False,
            "missing_observation": True,
            "spearman": None,
            "best_action_accuracy": None,
            "best_action_regret": None,
            "rank_calibration_mae": None,
            "has_switch_action": None,
            "switch_selection_accuracy": None,
            "switch_selection_regret": None,
            "switch_only_best_action_accuracy": None,
            "switch_only_best_action_regret": None,
        }
    roster = list((source or {}).get("roster_species") or [])
    candidates = []
    for item in usable:
        pair = _action_pair(item.get("candidate") or item.get("action"))
        candidates.append(
            (
                pair,
                semantic_candidate_from_tokens(
                    tokens, pair[0], actor_slot=0,
                    vocab_path=typed_vocab, roster_species=roster,
                ),
                semantic_candidate_from_tokens(
                    tokens, pair[1], actor_slot=1,
                    vocab_path=typed_vocab, roster_species=roster,
                ),
                float(item["return_mean"]),
            )
        )
    model_tokens = tokens.unsqueeze(0) if tokens.ndim == 2 else tokens
    model_tokens = model_tokens.to(device)
    with torch.no_grad():
        q_pooled = q_model.encode_state(model_tokens)
        policy_pooled = policy_model.encode_state(model_tokens)
    if q_pooled.shape[0] != 1:
        q_pooled = q_pooled[-1:].contiguous()
    if policy_pooled.shape[0] != 1:
        policy_pooled = policy_pooled[-1:].contiguous()
    features0 = torch.from_numpy(np.stack([x[1].features for x in candidates])).to(device)
    features1 = torch.from_numpy(np.stack([x[2].features for x in candidates])).to(device)
    species0 = torch.tensor([x[1].species_vocab_id for x in candidates], dtype=torch.long, device=device)
    move0 = torch.tensor([x[1].move_vocab_id for x in candidates], dtype=torch.long, device=device)
    species1 = torch.tensor([x[2].species_vocab_id for x in candidates], dtype=torch.long, device=device)
    move1 = torch.tensor([x[2].move_vocab_id for x in candidates], dtype=torch.long, device=device)
    with torch.no_grad():
        q_scores = _q_scores(
            heads, q_pooled, features0, features1,
            species0=species0, move0=move0, species1=species1, move1=move1,
        ).detach().cpu().numpy()
    observed = np.asarray([x[3] for x in candidates], dtype=np.float64)     
    pairs = [x[0] for x in candidates]
    # The deployed flat policy is a useful baseline: score the same joint
    # candidates with the model's two autoregressive logits.  A deterministic
    # empirical random surface gives a reproducible single draw; the primary
    # ``random`` metrics below are exact expectations over the legal surface.
    with torch.no_grad():
        flat0 = policy_model.slot0_logits_from_pooled(policy_pooled)[0]
        pair0 = torch.tensor([pair[0] for pair in pairs], dtype=torch.long, device=device)
        pair1 = torch.tensor([pair[1] for pair in pairs], dtype=torch.long, device=device)
        flat1 = policy_model.slot1_logits_from_pooled(
            policy_pooled.expand(len(pairs), -1), pair0
        )
        policy_scores = (flat0[pair0] + flat1[torch.arange(len(pairs), device=device), pair1]).detach().cpu().numpy()
    # Keep an auditable per-action surface alongside aggregate ranking
    # metrics.  The tactical decision audit consumes these records to show
    # exactly which legal candidates each arm selected and what terminal
    # evidence was available for that candidate.  ``usable`` is deliberately
    # retained as the source of the aligned score arrays; censored rows are
    # represented by ``censor_count`` rather than fabricated returns.
    action_details = []
    for index, item in enumerate(usable):
        candidate = item.get("candidate") or item.get("action")
        action_details.append(
            {
                "candidate": candidate,
                "choice_variants": list(item.get("choice_variants") or []),
                "q_score": float(q_scores[index]),
                "policy_score": float(policy_scores[index]),
                "empirical_return": float(item["return_mean"]),
                "return_values": list(item.get("return_values") or []),
                "censor_count": int(item.get("censored_count", 0)),
                "terminal_count": int(item.get("terminal_count", 0)),
                "row_count": int(item.get("row_count", 0)),
                "prng_seeds": list(item.get("prng_seeds") or []),
            }
        )
    seed_material = str((source or {}).get("source_state_hash", "")).encode("utf-8")
    random_seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "big")
    random_scores = np.random.default_rng(random_seed).standard_normal(len(pairs))
    q_metrics = _surface_metrics(q_scores, observed, pairs, prefix="q")
    policy_metrics = _surface_metrics(policy_scores, observed, pairs, prefix="policy")
    random_metrics = _expected_random_metrics(observed, pairs, prefix="random")
    empirical_random_metrics = _surface_metrics(
        random_scores, observed, pairs, prefix="random_empirical"
    )
    return {
        **base,
        "rankable": True,
        "missing_observation": False,
        **q_metrics,
        **policy_metrics,
        **random_metrics,
        **empirical_random_metrics,
        "spearman": q_metrics["q_spearman"],
        "best_action_accuracy": q_metrics["q_best_action_accuracy"],
        "best_action_regret": q_metrics["q_best_action_regret"],
        "rank_calibration_mae": q_metrics["q_rank_calibration_mae"],
        "has_switch_action": any(1 <= pair[0] <= 6 or 1 <= pair[1] <= 6 for pair in pairs),
        "switch_selection_accuracy": q_metrics["q_switch_selection_accuracy"],
        "switch_selection_regret": q_metrics["q_switch_selection_regret"],
        "switch_only_best_action_accuracy": q_metrics[
            "q_switch_only_best_action_accuracy"
        ],
        "switch_only_best_action_regret": q_metrics[
            "q_switch_only_best_action_regret"
        ],
        "opponent_policy_id": (
            str(fork_rows[0].get("opponent_policy_id"))
            if fork_rows and fork_rows[0].get("opponent_policy_id")
            else None
        ),
        "opponent_policy_ids": sorted(
            {
                str(value)
                for row in fork_rows
                for value in (
                    row.get("opponent_policy_ids") or ([row.get("opponent_policy_id")] if row.get("opponent_policy_id") else [])
                )
                if value
            }
        ),
        "orientation": (source or {}).get("agent_side"),
        "request_type": (source or {}).get("request_type"),
        "force_switch": list((source or {}).get("force_switch") or []),
        "coverage_strata": list((source or {}).get("coverage_strata") or []),
        "agent_family_id": (
            (source or {}).get("agent_family_id")
            or ((source or {}).get("team_provenance") or {}).get("agent_family_id")
            or (((source or {}).get("team_provenance") or {}).get("agent_team") or {}).get("family_id")
        ),
        "action_details": action_details,
    }


def _mean(rows: list[dict], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return sum(values) / len(values) if values else None


def _battle_key(row: Mapping[str, object]) -> str:
    """Return the source battle identity used by point estimates and CIs."""
    return str(row.get("source_battle_id") or row.get("source_state_hash"))


def _battle_macro_mean(rows: list[dict], key: str) -> float | None:
    """Average per-battle means so each source battle has equal weight."""
    values: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        values[_battle_key(row)].append(float(value))
    if not values:
        return None
    battle_means = [sum(group) / len(group) for group in values.values()]
    return float(sum(battle_means) / len(battle_means))


def _paired_battle_macro_mean(
    rows: list[dict], q_key: str, policy_key: str
) -> float | None:
    """Average per-battle paired differences for a matched comparison."""
    values: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        q_value = row.get(q_key)
        policy_value = row.get(policy_key)
        if q_value is None or policy_value is None:
            continue
        values[_battle_key(row)].append(float(q_value) - float(policy_value))
    if not values:
        return None
    battle_means = [sum(group) / len(group) for group in values.values()]
    return float(sum(battle_means) / len(battle_means))


def _metric_bundle(
    rows: list[dict], prefix: str, mean_fn: Callable[[list[dict], str], float | None]
) -> dict[str, float | None]:
    """Build the standard ranking bundle with an explicit row weighting."""
    return {
        "within_state_spearman": mean_fn(rows, f"{prefix}_spearman"),
        "best_action_accuracy": mean_fn(rows, f"{prefix}_best_action_accuracy"),
        "best_action_regret": mean_fn(rows, f"{prefix}_best_action_regret"),
        "rank_calibration_mae": mean_fn(rows, f"{prefix}_rank_calibration_mae"),
    }


def _bootstrap_ci(
    rows: list[dict], key: str, *, seed: int, n_bootstrap: int = 1000
) -> list[float] | None:
    """Bootstrap by source battle, never by sibling fork row."""
    values: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        battle = _battle_key(row)
        values[battle].append(float(value))
    if not values:
        return None
    battle_values = np.asarray([sum(v) / len(v) for v in values.values()], dtype=np.float64)
    if len(battle_values) == 1:
        value = float(battle_values[0])
        return [value, value]
    rng = np.random.default_rng(seed)
    draws = np.empty(n_bootstrap, dtype=np.float64)
    for index in range(n_bootstrap):
        draws[index] = float(rng.choice(battle_values, size=len(battle_values), replace=True).mean())
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def _paired_delta(
    rows: list[dict],
    q_key: str,
    policy_key: str,
) -> list[float]:
    values: list[float] = []
    for row in rows:
        q_value = row.get(q_key)
        policy_value = row.get(policy_key)
        if q_value is None or policy_value is None:
            continue
        values.append(float(q_value) - float(policy_value))
    return values


def _paired_bootstrap_ci(
    rows: list[dict],
    q_key: str,
    policy_key: str,
    *,
    seed: int,
    n_bootstrap: int = 1000,
) -> list[float] | None:
    """Bootstrap paired Q-minus-policy differences by source battle."""
    values: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        q_value = row.get(q_key)
        policy_value = row.get(policy_key)
        if q_value is None or policy_value is None:
            continue
        battle = _battle_key(row)
        values[battle].append(float(q_value) - float(policy_value))
    if not values:
        return None
    battle_values = np.asarray(
        [sum(group) / len(group) for group in values.values()], dtype=np.float64
    )
    if len(battle_values) == 1:
        value = float(battle_values[0])
        return [value, value]
    rng = np.random.default_rng(seed)
    draws = np.empty(n_bootstrap, dtype=np.float64)
    for index in range(n_bootstrap):
        draws[index] = float(
            rng.choice(battle_values, size=len(battle_values), replace=True).mean()
        )
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def _bootstrap_ci_by_field(
    rows: list[dict],
    key: str,
    *,
    field: str,
    seed: int,
    n_bootstrap: int = 1000,
) -> list[float] | None:
    """Bootstrap a metric by an explicit source/family grouping field."""

    values: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = row.get(key)
        group = row.get(field)
        if value is None or group in (None, ""):
            continue
        values[str(group)].append(float(value))
    if not values:
        return None
    group_values = np.asarray(
        [sum(items) / len(items) for items in values.values()], dtype=np.float64
    )
    if len(group_values) == 1:
        value = float(group_values[0])
        return [value, value]
    rng = np.random.default_rng(seed)
    draws = np.empty(n_bootstrap, dtype=np.float64)
    for index in range(n_bootstrap):
        draws[index] = float(
            rng.choice(group_values, size=len(group_values), replace=True).mean()
        )
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def _paired_bootstrap_ci_by_field(
    rows: list[dict],
    q_key: str,
    policy_key: str,
    *,
    field: str,
    seed: int,
    n_bootstrap: int = 1000,
) -> list[float] | None:
    """Bootstrap paired Q-minus-policy deltas by battle, family, or another key."""

    values: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        q_value = row.get(q_key)
        policy_value = row.get(policy_key)
        group = row.get(field)
        if q_value is None or policy_value is None or group in (None, ""):
            continue
        values[str(group)].append(float(q_value) - float(policy_value))
    if not values:
        return None
    group_values = np.asarray(
        [sum(items) / len(items) for items in values.values()], dtype=np.float64
    )
    if len(group_values) == 1:
        value = float(group_values[0])
        return [value, value]
    rng = np.random.default_rng(seed)
    draws = np.empty(n_bootstrap, dtype=np.float64)
    for index in range(n_bootstrap):
        draws[index] = float(
            rng.choice(group_values, size=len(group_values), replace=True).mean()
        )
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def _source_slice_labels(row: Mapping[str, object], dimension: str) -> set[str]:
    """Return normalized labels for stratified ranking reports."""

    if dimension == "orientation":
        return {str(row.get("orientation"))} if row.get("orientation") else set()
    if dimension == "opponent_policy":
        scalar = row.get("opponent_policy_id")
        if scalar:
            return {str(scalar)}
        return {str(value) for value in row.get("opponent_policy_ids") or [] if value}
    if dimension == "family":
        return {str(row.get("agent_family_id"))} if row.get("agent_family_id") else set()
    if dimension == "request_surface":
        labels = {str(value) for value in row.get("coverage_strata") or []}
        request_type = str(row.get("request_type") or "")
        force_flags = [bool(value) for value in row.get("force_switch") or []]
        if any(force_flags):
            labels.add("double_forced_switch" if sum(force_flags) > 1 else "single_forced_switch")
            labels.add("forced_switch")
        elif request_type == "switch":
            labels.add("voluntary_switch")
        if request_type == "move" and not labels.intersection(
            {"single_forced_switch", "double_forced_switch"}
        ):
            labels.add("ordinary")
        if labels.intersection({"single_forced_switch", "double_forced_switch"}):
            labels.add("forced_switch")
        if "voluntary_switch_eligible" in labels:
            labels.add("voluntary_switch")
        if "pivot_history" in labels:
            labels.add("pivot")
        return labels
    return set()


def _stratified_metrics(
    rows: list[dict],
    *,
    dimensions: tuple[str, ...] = (
        "opponent_policy",
        "orientation",
        "request_surface",
        "family",
    ),
    seed: int = 0,
    n_bootstrap: int = 1000,
) -> dict[str, dict[str, dict[str, object]]]:
    """Report battle/family-aware paired metrics for each evaluation slice."""

    rankable = [row for row in rows if row.get("rankable")]
    report: dict[str, dict[str, dict[str, object]]] = {}
    for dimension in dimensions:
        labels = sorted(
            {
                label
                for row in rankable
                for label in _source_slice_labels(row, dimension)
            }
        )
        dimension_report: dict[str, dict[str, object]] = {}
        for label in labels:
            subset = [
                row
                for row in rankable
                if label in _source_slice_labels(row, dimension)
            ]
            paired = _paired_delta(subset, "q_best_action_regret", "policy_best_action_regret")
            dimension_report[label] = {
                "rankable_groups": len(subset),
                "source_battles": len({_battle_key(row) for row in subset}),
                "families": len({str(row.get("agent_family_id")) for row in subset if row.get("agent_family_id")}),
                "q_battle_macro": _metric_bundle(subset, "q", _battle_macro_mean),
                "policy_battle_macro": _metric_bundle(subset, "policy", _battle_macro_mean),
                "q_minus_policy_regret_battle_macro": _paired_battle_macro_mean(
                    subset, "q_best_action_regret", "policy_best_action_regret"
                ),
                "q_minus_policy_regret_battle_bootstrap_ci": _paired_bootstrap_ci(
                    subset,
                    "q_best_action_regret",
                    "policy_best_action_regret",
                    seed=seed,
                    n_bootstrap=n_bootstrap,
                ),
                "q_minus_policy_regret_family_bootstrap_ci": _paired_bootstrap_ci_by_field(
                    subset,
                    "q_best_action_regret",
                    "policy_best_action_regret",
                    field="agent_family_id",
                    seed=seed + 1,
                    n_bootstrap=n_bootstrap,
                ),
                "paired_best_action_accuracy_battle_bootstrap_ci": _paired_bootstrap_ci(
                    subset,
                    "q_best_action_accuracy",
                    "policy_best_action_accuracy",
                    seed=seed + 2,
                    n_bootstrap=n_bootstrap,
                ),
            }
        report[dimension] = dimension_report
    return report


def _legacy_state_row(store: DoublesMmapStore | None, state_index: dict | None, source_hash: str) -> dict | None:
    if store is None or not state_index or source_hash not in state_index:
        return None
    return store.get(int(state_index[source_hash]))


def _validate_q_artifact(
    payload: Mapping[str, object],
    *,
    model_path: Path,
    typed_vocab: Path,
    expected_contract: Mapping[str, object] | None,
    source_commits: set[str],
    source_dist_hashes: set[str],
) -> dict[str, object]:
    """Validate Q-head lineage before scoring any counterfactual rows."""
    required = (
        "model_checkpoint_sha256",
        "typed_vocab_sha256",
        "feature_contract",
        "feature_contract_sha256",
        "simulator_commits",
        "simulator_dist_sha256",
        "semantic_action_schema_version",
    )
    missing = [key for key in required if payload.get(key) in (None, "")]
    if missing:
        raise SystemExit(
            "Counterfactual Q artifact is missing required compatibility metadata: "
            + ", ".join(missing)
        )
    actual_model_hash = _sha256_file(model_path)
    if str(payload["model_checkpoint_sha256"]).lower() != actual_model_hash:
        raise SystemExit(
            "Counterfactual Q source checkpoint hash mismatch: "
            f"{payload['model_checkpoint_sha256']} != {actual_model_hash}"
        )
    actual_vocab_hash = vocab_fingerprint(typed_vocab)
    if str(payload["typed_vocab_sha256"]).lower() != actual_vocab_hash:
        raise SystemExit(
            "Counterfactual Q typed-vocabulary hash mismatch: "
            f"{payload['typed_vocab_sha256']} != {actual_vocab_hash}"
        )
    artifact_contract = payload.get("feature_contract")
    if not isinstance(artifact_contract, Mapping):
        raise SystemExit("Counterfactual Q artifact feature_contract must be an object")
    recorded_contract_hash = str(payload["feature_contract_sha256"])
    actual_contract_hash = contract_fingerprint(artifact_contract)
    if recorded_contract_hash != actual_contract_hash:
        raise SystemExit(
            "Counterfactual Q feature-contract hash mismatch: "
            f"{recorded_contract_hash} != {actual_contract_hash}"
        )
    if expected_contract:
        assert_contract_compatible(
            expected_contract,
            artifact_contract,
            context="counterfactual Q artifact",
        )
    artifact_commits = {str(value) for value in payload["simulator_commits"]}
    artifact_dist_hashes = {
        str(value).lower() for value in payload["simulator_dist_sha256"]
    }
    if source_commits and artifact_commits != source_commits:
        raise SystemExit(
            "Counterfactual Q simulator commit mismatch: "
            f"artifact={sorted(artifact_commits)}, rows={sorted(source_commits)}"
        )
    if source_dist_hashes and artifact_dist_hashes != source_dist_hashes:
        raise SystemExit(
            "Counterfactual Q generated-simulator hash mismatch: "
            f"artifact={sorted(artifact_dist_hashes)}, rows={sorted(source_dist_hashes)}"
        )
    return {
        "model_checkpoint_sha256": actual_model_hash,
        "typed_vocab_sha256": actual_vocab_hash,
        "feature_contract_sha256": actual_contract_hash,
        "simulator_commits": sorted(artifact_commits),
        "simulator_dist_sha256": sorted(artifact_dist_hashes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--policy-model",
        type=Path,
        default=None,
        help="Untouched checkpoint used for the policy baseline (defaults to --model)",
    )
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--forks", type=Path, required=True)
    parser.add_argument("--typed-vocab", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--state-index", type=Path, default=None, help="Legacy source-hash to mmap row fallback")
    parser.add_argument("--source", default="reg_mb_typed_v3")
    parser.add_argument("--simulator-pin", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    forks_path = args.forks.resolve()
    typed_vocab = args.typed_vocab.resolve()
    raw_samples = load_jsonl(forks_path)
    if args.simulator_pin is not None:
        assert_artifact_simulator_pin(raw_samples, SimulatorPin.from_file(args.simulator_pin.resolve()))
    groups = _load_forks(forks_path)
    # Keep a second, policy-arm-separated view for the required V3a versus
    # simulator-native MaxDamage continuation slices.  The historical pooled
    # view remains the primary aggregate so existing reports are comparable.
    policy_groups = _load_forks(forks_path, split_opponent_policies=True)
    all_sources = [
        row.get("source") for rows in groups.values() for row in rows
        if isinstance(row.get("source"), dict)
    ]
    source_contracts = [row.get("feature_contract") for row in all_sources if row.get("feature_contract")]
    expected_contract = source_contracts[0] if source_contracts else None
    for contract in source_contracts[1:]:
        assert_contract_compatible(expected_contract, contract, context="counterfactual sources")
    if expected_contract is None and args.manifest is not None:
        from src.core.training.replay_splits import load_split_indices
        _mmap_dir, _indices, source = load_split_indices(args.manifest.resolve(), args.source, "validation")
        expected_contract = (source.get("report") or {}).get("feature_contract")
    requested_contract = build_feature_contract(
        typed_vocab_path=typed_vocab,
        mechanics_encoding=bool((expected_contract or {}).get("mechanics_encoding", False)),
    )
    if expected_contract:
        assert_contract_compatible(expected_contract, requested_contract, context="counterfactual source")
    model_path = args.model.resolve()
    policy_model_path = (args.policy_model or args.model).resolve()
    source_commits = {
        str(row.get("simulator_commit", ""))
        for rows in groups.values()
        for row in rows
        if row.get("simulator_commit")
    }
    source_dist_hashes = {
        str(row.get("simulator_dist_sha256", "")).lower()
        for rows in groups.values()
        for row in rows
        if row.get("simulator_dist_sha256")
    }
    source_vocab_hashes = {
        str((row.get("source") or {}).get("typed_vocab_sha256", "")).lower()
        for rows in groups.values()
        for row in rows
        if isinstance(row.get("source"), dict)
        and (row.get("source") or {}).get("typed_vocab_sha256")
    }
    requested_vocab_hash = vocab_fingerprint(typed_vocab)
    if source_vocab_hashes and source_vocab_hashes != {requested_vocab_hash}:
        raise SystemExit(
            "Counterfactual source typed-vocabulary hash mismatch: "
            f"rows={sorted(source_vocab_hashes)}, requested={requested_vocab_hash}"
        )
    payload = torch.load(args.heads.resolve(), map_location=args.device, weights_only=False)
    if payload.get("semantic_action_schema_version") != SEMANTIC_ACTION_SCHEMA_VERSION:
        raise SystemExit("Transition heads were not trained with semantic candidates")
    artifact_lineage = _validate_q_artifact(
        payload,
        model_path=model_path,
        typed_vocab=typed_vocab,
        expected_contract=expected_contract or requested_contract,
        source_commits=source_commits,
        source_dist_hashes=source_dist_hashes,
    )
    q_model = load_model(model_path, device=args.device, expected_contract=expected_contract)
    # Keep this instance untouched.  The Q artifact may contain a jointly
    # trained encoder, but policy logits must always come from the frozen
    # checkpoint requested by the caller.
    policy_model = load_model(
        policy_model_path,
        device=args.device,
        expected_contract=expected_contract,
    )
    if payload.get("model_state_dict") is not None:
        q_model.load_state_dict(payload["model_state_dict"], strict=True)
    elif payload.get("train_encoder"):
        raise SystemExit("Joint transition artifact is missing its trained model_state_dict")
    tables = load_typed_vocab(str(typed_vocab))
    species_vocab_size = max(tables.get("species", {}).values(), default=0) + 1
    move_vocab_size = max(tables.get("move", {}).values(), default=0) + 1
    heads = _TransitionValueHeads(
        q_model.config.d_model,
        q_model.config.action_size,
        species_vocab_size=species_vocab_size,
        move_vocab_size=move_vocab_size,
    ).to(args.device)
    heads.load_state_dict(payload["heads"])
    heads.eval()
    q_model.eval()
    policy_model.eval()

    store = None
    state_index = None
    if args.manifest is not None and args.state_index is not None:
        from src.core.training.replay_splits import load_split_indices
        mmap_dir, _indices, _source = load_split_indices(args.manifest.resolve(), args.source, "validation")
        store = DoublesMmapStore(mmap_dir)
        state_index = json.loads(args.state_index.resolve().read_text(encoding="utf-8"))
    def _score_group_map(
        group_map: dict[str, list[dict]],
    ) -> tuple[list[dict], list[str]]:
        scored_rows: list[dict] = []
        missing: list[str] = []
        for group_key, rows in sorted(group_map.items()):
            source_hash = str(rows[0].get("source_state_hash") or group_key)
            source = next(
                (row.get("source") for row in rows if isinstance(row.get("source"), dict)),
                None,
            )
            legacy = _legacy_state_row(store, state_index, source_hash)
            if source is None and legacy is not None:
                source = {
                    "source_state_hash": source_hash,
                    "tokens": legacy["tokens"].tolist(),
                    "mask_slot0": legacy["mask_slot0"].tolist(),
                    "mask_slot1": legacy["mask_slot1"].tolist(),
                    "roster_species": list((legacy.get("meta") or {}).get("roster_species") or []),
                }
            if source is None or _tokens_from_source(source) is None:
                missing.append(source_hash)
                continue
            result = _score_group(
                heads,
                q_model,
                policy_model,
                source,
                rows,
                typed_vocab=typed_vocab,
                device=args.device,
            )
            result["source_state_hash"] = source_hash
            result["source_battle_id"] = source.get("battle_id") or source.get("trajectory_id") or source_hash
            # Legacy/fallback sources may not have explicit metadata.  Keep
            # these fields populated whenever the nested scheduler provenance
            # is available so family/orientation slices remain auditable.
            provenance = source.get("team_provenance") or {}
            result.setdefault("orientation", source.get("agent_side"))
            result.setdefault("agent_family_id", provenance.get("agent_family_id"))
            result.setdefault("coverage_strata", list(source.get("coverage_strata") or []))
            scored_rows.append(result)
        return scored_rows, missing

    scored, missing_observations = _score_group_map(groups)
    policy_scored, policy_missing_observations = _score_group_map(policy_groups)
    missing_observations = sorted(set(missing_observations) | set(policy_missing_observations))
    rankable = [row for row in scored if row.get("rankable")]
    switch_selection_rows = [
        row for row in rankable if row.get("switch_selection_accuracy") is not None
    ]
    switch_only_rows = [
        row
        for row in rankable
        if float(row.get("q_switch_action_count", 0.0)) >= 2
    ]
    simulator_commits = sorted({
        str(row.get("simulator_commit", ""))
        for rows in groups.values() for row in rows if row.get("simulator_commit")
    })
    simulator_dist_hashes = sorted({
        str(row.get("simulator_dist_sha256", ""))
        for rows in groups.values() for row in rows if row.get("simulator_dist_sha256")
    })
    metrics = {
        "within_state_spearman": _mean(rankable, "spearman"),
        "best_action_accuracy": _mean(rankable, "best_action_accuracy"),
        "best_action_regret": _mean(rankable, "best_action_regret"),
        "rank_calibration_mae": _mean(rankable, "rank_calibration_mae"),
        "policy_logit": {
            "within_state_spearman": _mean(rankable, "policy_spearman"),
            "best_action_accuracy": _mean(rankable, "policy_best_action_accuracy"),
            "best_action_regret": _mean(rankable, "policy_best_action_regret"),
            "rank_calibration_mae": _mean(rankable, "policy_rank_calibration_mae"),
        },
        "random": {
            "within_state_spearman": _mean(rankable, "random_spearman"),
            "best_action_accuracy": _mean(rankable, "random_best_action_accuracy"),
            "best_action_regret": _mean(rankable, "random_best_action_regret"),
            "rank_calibration_mae": _mean(rankable, "random_rank_calibration_mae"),
        },
        "random_empirical": {
            "within_state_spearman": _mean(rankable, "random_empirical_spearman"),
            "best_action_accuracy": _mean(
                rankable, "random_empirical_best_action_accuracy"
            ),
            "best_action_regret": _mean(
                rankable, "random_empirical_best_action_regret"
            ),
            "rank_calibration_mae": _mean(
                rankable, "random_empirical_rank_calibration_mae"
            ),
        },
        "switch_selection_groups": len(switch_selection_rows),
        "switch_selection": {
            "q": {
                "best_action_accuracy": _mean(
                    switch_selection_rows, "q_switch_selection_accuracy"
                ),
                "best_action_regret": _mean(
                    switch_selection_rows, "q_switch_selection_regret"
                ),
            },
            "policy": {
                "best_action_accuracy": _mean(
                    switch_selection_rows, "policy_switch_selection_accuracy"
                ),
                "best_action_regret": _mean(
                    switch_selection_rows, "policy_switch_selection_regret"
                ),
            },
            "random_expected": {
                "best_action_accuracy": _mean(
                    switch_selection_rows, "random_switch_selection_accuracy"
                ),
                "best_action_regret": _mean(
                    switch_selection_rows, "random_switch_selection_regret"
                ),
            },
            "random_empirical": {
                "best_action_accuracy": _mean(
                    switch_selection_rows, "random_empirical_switch_selection_accuracy"
                ),
                "best_action_regret": _mean(
                    switch_selection_rows, "random_empirical_switch_selection_regret"
                ),
            },
        },
        "switch_only_groups": len(switch_only_rows),
        "switch_only": {
            "q": {
                "within_state_spearman": _mean(
                    switch_only_rows, "q_switch_only_spearman"
                ),
                "best_action_accuracy": _mean(
                    switch_only_rows, "q_switch_only_best_action_accuracy"
                ),
                "best_action_regret": _mean(
                    switch_only_rows, "q_switch_only_best_action_regret"
                ),
                "rank_calibration_mae": _mean(
                    switch_only_rows, "q_switch_only_rank_calibration_mae"
                ),
            },
            "policy": {
                "within_state_spearman": _mean(
                    switch_only_rows, "policy_switch_only_spearman"
                ),
                "best_action_accuracy": _mean(
                    switch_only_rows, "policy_switch_only_best_action_accuracy"
                ),
                "best_action_regret": _mean(
                    switch_only_rows, "policy_switch_only_best_action_regret"
                ),
                "rank_calibration_mae": _mean(
                    switch_only_rows, "policy_switch_only_rank_calibration_mae"
                ),
            },
            "random_expected": {
                "within_state_spearman": _mean(
                    switch_only_rows, "random_switch_only_spearman"
                ),
                "best_action_accuracy": _mean(
                    switch_only_rows, "random_switch_only_best_action_accuracy"
                ),
                "best_action_regret": _mean(
                    switch_only_rows, "random_switch_only_best_action_regret"
                ),
                "rank_calibration_mae": _mean(
                    switch_only_rows, "random_switch_only_rank_calibration_mae"
                ),
            },
            "random_empirical": {
                "within_state_spearman": _mean(
                    switch_only_rows, "random_empirical_switch_only_spearman"
                ),
                "best_action_accuracy": _mean(
                    switch_only_rows,
                    "random_empirical_switch_only_best_action_accuracy",
                ),
                "best_action_regret": _mean(
                    switch_only_rows,
                    "random_empirical_switch_only_best_action_regret",
                ),
                "rank_calibration_mae": _mean(
                    switch_only_rows,
                    "random_empirical_switch_only_rank_calibration_mae",
                ),
            },
        },
        "bootstrap_ci": {
            key: _bootstrap_ci(rankable, key, seed=args.seed + offset, n_bootstrap=args.bootstrap)
            for offset, key in enumerate(("spearman", "best_action_accuracy", "best_action_regret"))
        },
        "policy_bootstrap_ci": {
            key: _bootstrap_ci(rankable, f"policy_{key}", seed=args.seed + 10 + offset, n_bootstrap=args.bootstrap)
            for offset, key in enumerate(("spearman", "best_action_accuracy", "best_action_regret"))
        },
        "random_bootstrap_ci": {
            key: _bootstrap_ci(rankable, f"random_{key}", seed=args.seed + 20 + offset, n_bootstrap=args.bootstrap)
            for offset, key in enumerate(("spearman", "best_action_accuracy", "best_action_regret"))
        },
        "random_empirical_bootstrap_ci": {
            key: _bootstrap_ci(
                rankable,
                f"random_empirical_{key}",
                seed=args.seed + 30 + offset,
                n_bootstrap=args.bootstrap,
            )
            for offset, key in enumerate(("spearman", "best_action_accuracy", "best_action_regret"))
        },
        "paired_q_minus_policy": {
            "means": {
                key: (
                    float(np.mean(_paired_delta(rankable, f"q_{key}", f"policy_{key}")))
                    if _paired_delta(rankable, f"q_{key}", f"policy_{key}")
                    else None
                )
                for key in ("spearman", "best_action_accuracy", "best_action_regret")
            },
            "bootstrap_ci": {
                key: _paired_bootstrap_ci(
                    rankable,
                    f"q_{key}",
                    f"policy_{key}",
                    seed=args.seed + 40 + offset,
                    n_bootstrap=args.bootstrap,
                )
                for offset, key in enumerate(
                    ("spearman", "best_action_accuracy", "best_action_regret")
                )
            },
        },
    }
    # The historical top-level values are state-weighted means.  Add
    # battle-macro point estimates so they target the same population as the
    # battle-bootstrap intervals below when battles contribute different
    # numbers of source states.
    metrics["battle_macro"] = {
        "q": _metric_bundle(rankable, "q", _battle_macro_mean),
        "policy": _metric_bundle(rankable, "policy", _battle_macro_mean),
        "random": _metric_bundle(rankable, "random", _battle_macro_mean),
        "random_empirical": _metric_bundle(
            rankable, "random_empirical", _battle_macro_mean
        ),
        "switch_selection_groups": len(switch_selection_rows),
        "switch_selection": {
            "q": {
                "best_action_accuracy": _battle_macro_mean(
                    switch_selection_rows, "q_switch_selection_accuracy"
                ),
                "best_action_regret": _battle_macro_mean(
                    switch_selection_rows, "q_switch_selection_regret"
                ),
            },
            "policy": {
                "best_action_accuracy": _battle_macro_mean(
                    switch_selection_rows, "policy_switch_selection_accuracy"
                ),
                "best_action_regret": _battle_macro_mean(
                    switch_selection_rows, "policy_switch_selection_regret"
                ),
            },
            "random_expected": {
                "best_action_accuracy": _battle_macro_mean(
                    switch_selection_rows, "random_switch_selection_accuracy"
                ),
                "best_action_regret": _battle_macro_mean(
                    switch_selection_rows, "random_switch_selection_regret"
                ),
            },
            "random_empirical": {
                "best_action_accuracy": _battle_macro_mean(
                    switch_selection_rows,
                    "random_empirical_switch_selection_accuracy",
                ),
                "best_action_regret": _battle_macro_mean(
                    switch_selection_rows,
                    "random_empirical_switch_selection_regret",
                ),
            },
        },
        "switch_only_groups": len(switch_only_rows),
        "switch_only": {
            prefix: {
                "within_state_spearman": _battle_macro_mean(
                    switch_only_rows, f"{prefix}_switch_only_spearman"
                ),
                "best_action_accuracy": _battle_macro_mean(
                    switch_only_rows, f"{prefix}_switch_only_best_action_accuracy"
                ),
                "best_action_regret": _battle_macro_mean(
                    switch_only_rows, f"{prefix}_switch_only_best_action_regret"
                ),
                "rank_calibration_mae": _battle_macro_mean(
                    switch_only_rows, f"{prefix}_switch_only_rank_calibration_mae"
                ),
            }
            for prefix in (
                "q",
                "policy",
                "random",
                "random_empirical",
            )
        },
    }
    metrics["point_estimate_weighting"] = "state_weighted_over_rankable_source_states"
    metrics["battle_macro_point_estimates"] = "equal_weight_per_source_battle"
    metrics["confidence_interval_weighting"] = "source_battle_bootstrap"
    metrics["surface_scope"] = "collected_candidate_surface_only_not_entire_legal_action_space"
    metrics["paired_q_minus_policy"]["battle_macro_means"] = {
        key: _paired_battle_macro_mean(
            rankable, f"q_{key}", f"policy_{key}"
        )
        for key in ("spearman", "best_action_accuracy", "best_action_regret")
    }
    # Expose uncertainty for the same battle-macro estimand used by the point
    # estimates.  The legacy ``bootstrap_ci`` above is state-weighted; these
    # paired intervals are the promotion-facing battle/family gates.
    metrics["paired_q_minus_policy"]["battle_bootstrap_ci"] = {
        key: _paired_bootstrap_ci(
            rankable,
            f"q_{key}",
            f"policy_{key}",
            seed=args.seed + 60 + offset,
            n_bootstrap=args.bootstrap,
        )
        for offset, key in enumerate(
            ("spearman", "best_action_accuracy", "best_action_regret")
        )
    }
    metrics["paired_q_minus_policy"]["family_bootstrap_ci"] = {
        key: _paired_bootstrap_ci_by_field(
            rankable,
            f"q_{key}",
            f"policy_{key}",
            field="agent_family_id",
            seed=args.seed + 70 + offset,
            n_bootstrap=args.bootstrap,
        )
        for offset, key in enumerate(
            ("spearman", "best_action_accuracy", "best_action_regret")
        )
    }
    # Slice reports use the scheduler-bound provenance carried by each source
    # artifact.  Opponent-policy slices come from the policy-separated view;
    # all other dimensions are also exposed on the pooled view for backwards
    # compatible overall metrics.
    metrics["stratified"] = _stratified_metrics(
        rankable,
        seed=args.seed + 100,
        n_bootstrap=args.bootstrap,
    )
    metrics["opponent_policy_stratified"] = _stratified_metrics(
        [row for row in policy_scored if row.get("rankable")],
        seed=args.seed + 200,
        n_bootstrap=args.bootstrap,
    )
    metrics["stratified_notes"] = {
        "bootstrap_unit": "source_battle and roster_family",
        "opponent_policy_view": "each continuation policy is aggregated separately before scoring",
        "surface_scope": "collected candidate surface only; not the entire legal action space",
    }
    report = {
        "schema_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": str(args.model.resolve()),
        "policy_model": str(policy_model_path),
        "heads": str(args.heads.resolve()),
        "forks": str(forks_path),
        "state_index": str(args.state_index.resolve()) if args.state_index else None,
        "simulator_pin": str(args.simulator_pin.resolve()) if args.simulator_pin else None,
        "measurement_manifest": str(args.manifest.resolve()) if args.manifest else None,
        "source": args.source,
        "typed_vocab": str(typed_vocab),
        "feature_contract": expected_contract,
        "feature_contract_sha256": contract_fingerprint(expected_contract) if expected_contract else None,
        "semantic_action_schema_version": SEMANTIC_ACTION_SCHEMA_VERSION,
        "q_model_state_loaded": payload.get("model_state_dict") is not None,
        "policy_model_untouched": True,
        "artifact_lineage": artifact_lineage,
        "simulator_commits": simulator_commits,
        "simulator_dist_sha256": simulator_dist_hashes,
        "counterfactual_labels_available": True,
        "surface_scope": "collected_candidate_surface_only_not_entire_legal_action_space",
        "point_estimate_weighting": "state_weighted_over_rankable_source_states",
        "battle_macro_point_estimates": "equal_weight_per_source_battle",
        "confidence_interval_weighting": "source_battle_bootstrap",
        "groups_requested": len(groups),
        "groups_scored": len(scored),
        "rankable_groups": len(rankable),
        "policy_arm_groups_scored": len(policy_scored),
        "policy_arm_rankable_groups": sum(int(row.get("rankable", False)) for row in policy_scored),
        "fork_rows_loaded": len(raw_samples),
        "zero_return_range_actions": sum(int(row.get("zero_return_range_actions", 0)) for row in scored),
        "no_terminal_actions": sum(int(row.get("no_terminal_actions", 0)) for row in scored),
        "missing_observation_hashes": missing_observations,
        "metrics": metrics,
        "group_details": scored,
        "status": "validated" if rankable and not missing_observations else "incomplete",
        "metric_note": (
            "Returns are aggregated by source/action; censored rows are excluded. "
            "Overall bootstrap resamples source battles, while stratified reports "
            "also resample roster families. Opponent-policy arms are scored separately."
        ),
    }
    args.out.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.out.resolve().write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
