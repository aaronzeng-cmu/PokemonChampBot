#!/usr/bin/env python3
"""Train/evaluate an action-conditioned dense transition model.

The script consumes the versioned artifact emitted by
``collect_dense_decision_transitions.py``.  It refuses artifacts that fail
their collector integrity gate unless ``--allow-blocked`` is explicitly used
for debugging.  Splits are family-isolated, and the validation report keeps
immediate candidate-ranking regret separate from the dense mechanics losses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.data.state_tokenizer import N_FIELDS  # noqa: E402
from src.doubles.rl.dense_dynamics import DenseDynamicsModel, vectorize_dense_target  # noqa: E402
from src.doubles.rl.dense_transition import (  # noqa: E402
    DENSE_REQUEST_TYPES,
    DenseDecisionTransition,
    dense_target_contract_hash,
    load_dense_artifact,
)
from src.doubles.data.semantic_action import SEMANTIC_FEATURE_DIM  # noqa: E402
from src.doubles.rl.counterfactual_strata import endgame_flags, snapshot_strata  # noqa: E402


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _provenance(transition: DenseDecisionTransition, sources: dict[str, Any]) -> dict[str, Any]:
    value = transition.team_provenance or sources[transition.source_state_hash].team_provenance or {}
    return dict(value) if isinstance(value, dict) else {}


def _family_id(transition: DenseDecisionTransition, sources: dict[str, Any]) -> str:
    provenance = _provenance(transition, sources)
    return str(
        provenance.get("agent_family_id")
        or provenance.get("learner", {}).get("family_id")
        or sources[transition.source_state_hash].battle_id
        or transition.source_state_hash
    )


def _both_family_ids(transition: DenseDecisionTransition, sources: dict[str, Any]) -> tuple[str, str]:
    provenance = _provenance(transition, sources)
    learner = provenance.get("learner") if isinstance(provenance.get("learner"), dict) else {}
    opponent = provenance.get("opponent") if isinstance(provenance.get("opponent"), dict) else {}
    left = str(
        provenance.get("agent_family_id")
        or learner.get("family_id")
        or provenance.get("learner_family_id")
        or transition.source_state_hash
    )
    right = str(
        provenance.get("opponent_family_id")
        or opponent.get("family_id")
        or provenance.get("opponent_family")
        or left
    )
    return left, right


def _split_by_family(
    transitions: list[DenseDecisionTransition],
    sources: dict[str, Any],
    *,
    validation_fraction: float,
    seed: int,
    manifest: Mapping[str, Any] | None = None,
) -> tuple[list[DenseDecisionTransition], list[DenseDecisionTransition], dict[str, str]]:
    # A train-only artifact (for example, the expanded training corpus) is
    # intentionally allowed to skip an internal validation split.  Its
    # promotion metrics are computed on the separately sealed validation
    # benchmark, so forcing a family split here would either leak linked
    # opponent families or reject a perfectly valid train-only manifest.
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in [0, 1)")
    all_pairs = {_both_family_ids(row, sources) for row in transitions}
    explicit_train = set(str(value) for value in (manifest or {}).get("train_families", []) if value is not None)
    explicit_validation = set(str(value) for value in (manifest or {}).get("validation_families", []) if value is not None)
    if explicit_train and explicit_validation and explicit_train & explicit_validation:
        raise ValueError("artifact train/validation family declarations overlap")
    families = sorted({family for pair in all_pairs for family in pair})
    if validation_fraction == 0.0:
        if explicit_validation:
            raise ValueError("validation_fraction=0 requires a train-only artifact")
        assignments = {family: "train" for family in families}
        return list(transitions), [], assignments
    assignments: dict[str, str] = {}
    if explicit_train or explicit_validation:
        unknown = set(families) - explicit_train - explicit_validation
        if unknown:
            raise ValueError(f"artifact families missing an explicit split: {sorted(unknown)[:5]}")
        assignments.update({family: "train" for family in explicit_train})
        assignments.update({family: "validation" for family in explicit_validation})
    else:
        # A source links both team families.  Assign connected components as
        # units so a fallback split cannot put one side of a battle in train
        # and the other in validation.  New medium artifacts should still
        # carry explicit train_families/validation_families metadata.
        parent = {family: family for family in families}

        def find(value: str) -> str:
            while parent[value] != value:
                parent[value] = parent[parent[value]]
                value = parent[value]
            return value

        def union(left: str, right: str) -> None:
            root_left, root_right = find(left), find(right)
            if root_left != root_right:
                parent[root_right] = root_left

        for left, right in all_pairs:
            union(left, right)
        components: dict[str, list[str]] = defaultdict(list)
        for family in families:
            components[find(family)].append(family)
        threshold = int(validation_fraction * 10_000)
        for component in sorted(components.values(), key=lambda item: (len(item), item)):
            digest = hashlib.sha256(f"{seed}:{'|'.join(sorted(component))}".encode("utf-8")).digest()
            split = "validation" if int.from_bytes(digest[:4], "big") % 10_000 < threshold else "train"
            for family in component:
                assignments[family] = split
    if len(families) == 1:
        # A one-family smoke artifact cannot support a family-isolated
        # validation split.  Keep it entirely in training and report an empty
        # validation set rather than leaking the family into both partitions.
        assignments[families[0]] = "train"
    else:
        if families and not any(value == "validation" for value in assignments.values()):
            assignments[families[-1]] = "validation"
        if families and not any(value == "train" for value in assignments.values()):
            assignments[families[0]] = "train"
    cross_split = [pair for pair in all_pairs if assignments.get(pair[0]) != assignments.get(pair[1])]
    if cross_split:
        raise ValueError(
            "two-sided family isolation failed; a source contains families from different splits: "
            f"{sorted(cross_split)[:3]}"
        )
    train = [row for row in transitions if assignments[_both_family_ids(row, sources)[0]] == "train"]
    validation = [row for row in transitions if assignments[_both_family_ids(row, sources)[0]] == "validation"]
    return train, validation, assignments


def _semantic_tensors(transition: DenseDecisionTransition, device: str) -> tuple[torch.Tensor, ...]:
    if transition.agent_semantic is None or transition.opponent_semantic is None:
        raise ValueError("dense transition is missing semantic action payloads")
    def one(payload: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = np.asarray(payload.get("features") or [], dtype=np.float32)
        if features.shape != (SEMANTIC_FEATURE_DIM,):
            raise ValueError(f"semantic feature width mismatch: {features.shape}")
        return (
            torch.from_numpy(features).to(device),
            torch.tensor(int(payload.get("species_vocab_id", 0)), dtype=torch.long, device=device),
            torch.tensor(int(payload.get("move_vocab_id", 0)), dtype=torch.long, device=device),
        )
    a0 = one(dict(transition.agent_semantic.get("slot0") or {}))
    a0_b = one(dict(transition.agent_semantic.get("slot1") or {}))
    a1 = one(dict(transition.opponent_semantic.get("slot0") or {}))
    a1_b = one(dict(transition.opponent_semantic.get("slot1") or {}))
    # Keep slot-A and slot-B as separate tensors all the way into the model.
    # Summing them would make a move on A plus a move on B collide with the
    # swapped joint action, which is precisely the action-conditioning signal
    # this artifact is meant to teach.
    agent_features = a0[0]
    agent_features_b = a0_b[0]
    opponent_features = a1[0]
    opponent_features_b = a1_b[0]
    # ``DenseDynamicsModel`` receives one vector for each physical slot.  Keep
    # all four vectors separate; averaging them here would erase slot identity
    # and make swapped joint actions indistinguishable.
    return (
        agent_features,
        agent_features_b,
        opponent_features,
        opponent_features_b,
        a0[1],
        a0_b[1],
        a0[2],
        a0_b[2],
        a1[1],
        a1_b[1],
        a1[2],
        a1_b[2],
    )


def _transition_key(transition: DenseDecisionTransition) -> str:
    """Stable row key used by legal same-source shuffle controls."""

    if transition.replay_key:
        return str(transition.replay_key)
    return json.dumps(
        {
            "source": transition.source_state_hash,
            "agent": transition.agent_candidate.to_dict(),
            "opponent": transition.opponent_candidate.to_dict(),
            "future_seed": transition.future_seed,
            "opponent_policy": transition.opponent_policy_id,
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def _action_signature(transition: DenseDecisionTransition, side: str) -> tuple[Any, ...]:
    candidate = transition.agent_candidate if side == "agent" else transition.opponent_candidate
    return (int(candidate.slot0), int(candidate.slot1), str(candidate.choice))


def _is_ordinary_move_transition(transition: DenseDecisionTransition) -> bool:
    """Whether a row is eligible for the opponent-action control."""

    boundary = transition.before_boundary or {}
    return bool(
        str(boundary.get("request_type") or "").casefold() == "move"
        and not any(bool(value) for value in boundary.get("force_switch") or [])
    )


def _build_legal_action_shuffle_map(
    rows: list[DenseDecisionTransition],
    mode: str,
) -> tuple[dict[str, DenseDecisionTransition], dict[str, Any]]:
    """Build legal, within-source action permutations.

    State, target, simulator seed, and the held-fixed side remain unchanged.
    Donors are selected only from rows that were accepted as legal by the
    collector, so this is a correspondence control rather than an OOD zeroing
    ablation.  Coverage is reported explicitly when a source has only one
    available action.
    """

    mode = str(mode).casefold()
    if mode == "shuffled":
        mode = "shuffle_both"
    if mode not in {"shuffle_agent", "shuffle_opponent", "shuffle_both"}:
        return {}, {"mode": mode, "rows": len(rows), "eligible_rows": 0, "changed_rows": 0}

    groups: dict[tuple[Any, ...], list[DenseDecisionTransition]] = defaultdict(list)
    for row in rows:
        seed = json.dumps(row.future_seed, sort_keys=True, separators=(",", ":"))
        if mode == "shuffle_agent":
            key = (
                row.source_state_hash,
                row.opponent_policy_id,
                _action_signature(row, "opponent"),
                seed,
            )
        elif mode == "shuffle_opponent":
            # This control intentionally spans labeled continuation policies:
            # the held-fixed quantities are source state, learner action, and
            # common future seed.  Forced-switch/wait rows are excluded because
            # the opponent has no ordinary legal action surface there.
            if not _is_ordinary_move_transition(row):
                continue
            key = (row.source_state_hash, _action_signature(row, "agent"), seed)
        else:
            key = (row.source_state_hash, row.opponent_policy_id, seed)
        groups[key].append(row)

    mapping: dict[str, DenseDecisionTransition] = {}
    eligible = 0
    changed = 0
    denominator = len(rows)
    if mode == "shuffle_opponent":
        # The 80% opponent-shuffle gate is defined over eligible ordinary
        # rows: rows whose fixed source/learner-action/seed group actually
        # contains at least two distinct legal opponent choices.  Counting
        # every ordinary row in the denominator would conflate unavailable
        # controls (single-choice groups) with failed coverage.
        denominator = sum(
            len(values)
            for values in groups.values()
            if len(
                {
                    _action_signature(value, "opponent")
                    for value in values
                }
            )
            >= 2
        )
    for values in groups.values():
        # De-duplicate rows that only differ in target metadata; each donor
        # still has to be a distinct legal canonical action.
        values = sorted(values, key=_transition_key)
        signatures = {
            tuple(_action_signature(value, side) for side in ("agent", "opponent"))
            for value in values
        }
        if len(values) < 2 or len(signatures) < 2:
            continue
        eligible += len(values)
        for index, row in enumerate(values):
            donor = values[(index + 1) % len(values)]
            if mode == "shuffle_agent" and _action_signature(donor, "agent") == _action_signature(row, "agent"):
                donor = next((item for item in values if _action_signature(item, "agent") != _action_signature(row, "agent")), donor)
            if mode == "shuffle_opponent" and _action_signature(donor, "opponent") == _action_signature(row, "opponent"):
                donor = next((item for item in values if _action_signature(item, "opponent") != _action_signature(row, "opponent")), donor)
            if mode == "shuffle_both" and _action_signature(donor, "agent") == _action_signature(row, "agent") and _action_signature(donor, "opponent") == _action_signature(row, "opponent"):
                donor = next((item for item in values if _action_signature(item, "agent") != _action_signature(row, "agent") or _action_signature(item, "opponent") != _action_signature(row, "opponent")), donor)
            mapping[_transition_key(row)] = donor
            if (
                _action_signature(donor, "agent") != _action_signature(row, "agent")
                or _action_signature(donor, "opponent") != _action_signature(row, "opponent")
            ):
                changed += 1
    return mapping, {
        "mode": mode,
        "rows": len(rows),
        "coverage_denominator_rows": denominator,
        "coverage_denominator_definition": (
            "ordinary rows in groups with at least two distinct legal opponent choices"
            if mode == "shuffle_opponent"
            else "all rows"
        ),
        "eligible_rows": eligible,
        "changed_rows": changed,
        "coverage": eligible / denominator if denominator else 0.0,
        "changed_rate": changed / len(rows) if rows else 0.0,
        "minimum_coverage": 0.8 if mode == "shuffle_opponent" else None,
        "coverage_gate_passed": (
            eligible / denominator >= 0.8
            if mode == "shuffle_opponent" and denominator
            else None
        ),
    }


def _batch_inputs(
    rows: list[DenseDecisionTransition],
    sources: dict[str, Any],
    device: str,
    *,
    action_mode: str = "exact",
    action_overrides: Mapping[str, DenseDecisionTransition] | None = None,
):
    action_mode = str(action_mode).casefold()
    if action_mode not in {"exact", "zero", "shuffled", "shuffle_agent", "shuffle_opponent", "shuffle_both"}:
        raise ValueError("unknown action_mode")
    tokens = []
    features0a = []
    features0b = []
    features1a = []
    features1b = []
    species0a = []
    species0b = []
    move0a = []
    move0b = []
    species1a = []
    species1b = []
    move1a = []
    move1b = []
    targets: dict[str, list[torch.Tensor]] = defaultdict(list)
    for transition in rows:
        source = sources[transition.source_state_hash]
        array = np.asarray(source.tokens, dtype=np.int64)
        if array.ndim == 3:
            array = array[-1]
        if array.ndim != 2 or array.shape[-1] != N_FIELDS:
            raise ValueError(f"source token shape is not [tokens,{N_FIELDS}]: {array.shape}")
        tokens.append(torch.from_numpy(array).long())
        action_transition = (action_overrides or {}).get(_transition_key(transition), transition)
        (
            a0a,
            a0b,
            a1a,
            a1b,
            s0a,
            s0b,
            m0a,
            m0b,
            s1a,
            s1b,
            m1a,
            m1b,
        ) = _semantic_tensors(action_transition, device)
        features0a.append(a0a)
        features0b.append(a0b)
        features1a.append(a1a)
        features1b.append(a1b)
        species0a.append(s0a)
        species0b.append(s0b)
        move0a.append(m0a)
        move0b.append(m0b)
        species1a.append(s1a)
        species1b.append(s1b)
        move1a.append(m1a)
        move1b.append(m1b)
        vector = vectorize_dense_target(transition.target, device=device)
        for key, value in vector.items():
            targets[key].append(value)
    batch_targets = {
        key: torch.stack(values) if values[0].ndim else torch.stack(values)
        for key, values in targets.items()
    }
    action_tensors = (
        torch.stack(features0a).to(device),
        torch.stack(features0b).to(device),
        torch.stack(features1a).to(device),
        torch.stack(features1b).to(device),
        torch.stack(species0a).to(device),
        torch.stack(species0b).to(device),
        torch.stack(move0a).to(device),
        torch.stack(move0b).to(device),
        torch.stack(species1a).to(device),
        torch.stack(species1b).to(device),
        torch.stack(move1a).to(device),
        torch.stack(move1b).to(device),
    )
    if action_mode == "zero":
        action_tensors = tuple(torch.zeros_like(value) for value in action_tensors)
    # Legal shuffles are applied through action_overrides.  Do not silently
    # fall back to rolling an arbitrary batch: that control was out of
    # distribution and could not distinguish a correspondence failure from a
    # malformed action.
    return (
        torch.stack(tokens).to(device),
        *action_tensors,
        batch_targets,
    )


def _empirical_utility(transition: DenseDecisionTransition) -> float:
    vector = vectorize_dense_target(transition.target)
    damage = vector["damage"].numpy()
    faint = vector["faint_event"].numpy()
    # Dense v2 is agent-relative: the first six entities are always ours.
    agent = float(damage[:6].sum() + 0.25 * faint[:6].sum())
    opponent = float(damage[6:].sum() + 0.25 * faint[6:].sum())
    return opponent - agent


def _predicted_utility(outputs: dict[str, torch.Tensor], index: int, agent_side: str) -> float:
    damage = outputs["damage"][index].detach().cpu().numpy()
    faint = outputs["faint_event"][index].detach().cpu().numpy()
    agent = float(damage[:6].sum() + 0.25 * faint[:6].sum())
    opponent = float(damage[6:].sum() + 0.25 * faint[6:].sum())
    return opponent - agent


def _phase_label(transition: DenseDecisionTransition) -> str:
    turn = int((transition.before_boundary or {}).get("turn") or 0)
    if turn <= 3:
        return "early"
    if turn <= 7:
        return "middle"
    return "late"


def _is_forced_switch(transition: DenseDecisionTransition) -> bool:
    boundary = transition.before_boundary or {}
    return bool(
        str(boundary.get("request_type") or "").casefold() == "switch"
        or any(bool(value) for value in boundary.get("force_switch") or [])
    )


def _endgame_flags(transition: DenseDecisionTransition, sources: dict[str, Any]) -> tuple[bool, bool]:
    source = sources.get(transition.source_state_hash)
    snapshot = getattr(source, "snapshot", None) if source is not None else None
    if not isinstance(snapshot, Mapping):
        return False, False
    return endgame_flags({"snapshot": snapshot})


def _is_endgame(transition: DenseDecisionTransition, sources: dict[str, Any]) -> bool:
    """Historical strict alias: both sides have at most two usable Pokémon."""

    return _endgame_flags(transition, sources)[1]


def _orientation_pair_key(
    transition: DenseDecisionTransition,
    sources: dict[str, Any],
) -> str | None:
    """Return a stable key for a genuinely matched p1/p2 source pair.

    New scheduler artifacts carry an explicit ``orientation_pair_id``.  Older
    rows are intentionally treated as unpaired even when they happen to reuse
    the same teams: a matchup/seed coincidence is not evidence that the two
    trajectories were scheduled as a matched orientation control.
    """

    source = sources.get(transition.source_state_hash)
    assignment = getattr(source, "schedule_assignment", None) if source is not None else None
    if isinstance(assignment, Mapping) and assignment.get("orientation_pair_id"):
        return str(assignment["orientation_pair_id"])
    provenance = _provenance(transition, sources)
    if provenance.get("orientation_pair_id"):
        return str(provenance["orientation_pair_id"])
    return None


def _matched_orientation_summary(details: list[dict[str, Any]], *, seed: int = 0) -> dict[str, Any]:
    """Summarize paired p1/p2 regret with a bootstrap over pair groups."""

    # A scheduler orientation pair is the statistical unit.  Do not treat
    # each policy/phase cell within a pair as an independent bootstrap row:
    # the same two scheduled battles can contribute many such cells.
    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"p1": [], "p2": []})
    for item in details:
        pair = item.get("orientation_pair_id")
        side = str(item.get("orientation") or "")
        if not pair or side not in {"p1", "p2"}:
            continue
        grouped[str(pair)][side].append(float(item.get("model_regret") or 0.0))
    pairs = [
        {
            "pair_key": pair,
            "p1_regret": float(np.mean(value["p1"])),
            "p2_regret": float(np.mean(value["p2"])),
            "regret_delta_p2_minus_p1": float(np.mean(value["p2"]) - np.mean(value["p1"])),
            "p1_cells": len(value["p1"]),
            "p2_cells": len(value["p2"]),
        }
        for pair, value in grouped.items()
        if value["p1"] and value["p2"]
    ]
    pair_values = [float(item["regret_delta_p2_minus_p1"]) for item in pairs]
    rng = random.Random(int(seed))
    draws: list[float] = []
    for _ in range(2000):
        if pair_values:
            draws.append(float(np.mean([pair_values[rng.randrange(len(pair_values))] for _ in pair_values])))
    return {
        "available": bool(pairs),
        "pairs": len(pairs),
        "pair_keys": len(pairs),
        "pair_cells": int(sum(item["p1_cells"] + item["p2_cells"] for item in pairs)),
        "p1_regret": float(np.mean([item["p1_regret"] for item in pairs])) if pairs else None,
        "p2_regret": float(np.mean([item["p2_regret"] for item in pairs])) if pairs else None,
        "regret_delta_p2_minus_p1": float(np.mean(pair_values)) if pair_values else None,
        "regret_delta_ci95": {
            "lower": float(np.quantile(draws, 0.025)) if draws else None,
            "upper": float(np.quantile(draws, 0.975)) if draws else None,
        },
        "bootstrap_unit": "orientation_pair",
        "bootstrap_replicates": 2000,
        "note": "Only exact scheduler-matched team pairs are included; unpaired p1/p2 rows remain in orientation slices.",
    }


def _ranking_slice_labels(
    transition: DenseDecisionTransition,
    sources: dict[str, Any],
) -> tuple[str, ...]:
    labels = [
        f"opponent_policy:{transition.opponent_policy_id}",
        f"orientation:{transition.agent_side}",
        f"phase:{_phase_label(transition)}",
        "forced_switch" if _is_forced_switch(transition) else "ordinary_move",
    ]
    one_side_endgame, mutual_endgame = _endgame_flags(transition, sources)
    if one_side_endgame:
        labels.extend(("one_side_endgame", "endgame"))
    if mutual_endgame:
        labels.append("mutual_endgame")
    source = sources.get(transition.source_state_hash)
    source_strata = {
        str(value).casefold()
        for value in (getattr(source, "coverage_strata", ()) or ())
    }
    if not source_strata and source is not None:
        try:
            source_strata = {
                str(value).casefold()
                for value in snapshot_strata(source.to_dict())
            }
        except (AttributeError, TypeError, ValueError):
            source_strata = set()
    tie_sensitive = "speed_order_sensitive" in source_strata or "tie_sensitive" in source_strata
    labels.append("tie_sensitive" if tie_sensitive else "non_tie")
    return tuple(labels)


def _immediate_opponent_damage(transition: DenseDecisionTransition) -> float:
    vector = vectorize_dense_target(transition.target)
    damage = vector["damage"].detach().cpu().numpy()
    # The packed target is agent-relative: opponent entities occupy [6:12].
    return float(damage[6:].sum())


def _ranking_detail(
    values: list[tuple[float, float, DenseDecisionTransition]],
    *,
    sources: dict[str, Any],
    action_mode: str,
) -> dict[str, Any]:
    selected = max(values, key=lambda item: item[0])
    best_value = max(item[1] for item in values)
    first = values[0]
    max_damage = max(
        values,
        key=lambda item: (_immediate_opponent_damage(item[2]), item[1]),
    )
    random_regret = best_value - float(np.mean([item[1] for item in values]))
    transition = selected[2]
    source = sources.get(transition.source_state_hash)
    provenance = _provenance(transition, sources)
    learner = provenance.get("learner") if isinstance(provenance.get("learner"), Mapping) else {}
    opponent = provenance.get("opponent") if isinstance(provenance.get("opponent"), Mapping) else {}
    orientation_pair_id = _orientation_pair_key(transition, sources)
    slices = _ranking_slice_labels(transition, sources)
    key = (
        transition.source_state_hash,
        transition.opponent_policy_id,
        json.dumps(transition.future_seed, sort_keys=True),
    )
    return {
        "group_key": "|".join(str(value) for value in key),
        "source_state_hash": transition.source_state_hash,
        "battle_id": getattr(sources.get(transition.source_state_hash), "battle_id", None),
        "family_id": _family_id(transition, sources),
        "opponent_family_id": _both_family_ids(transition, sources)[1],
        "opponent_policy_id": transition.opponent_policy_id,
        "orientation": transition.agent_side,
        "orientation_pair_id": orientation_pair_id,
        "future_seed": transition.future_seed,
        "learner_team_id": learner.get("team_id"),
        "opponent_team_id": opponent.get("team_id"),
        "phase": _phase_label(transition),
        "forced_switch": _is_forced_switch(transition),
        "one_side_endgame": _endgame_flags(transition, sources)[0],
        "mutual_endgame": _endgame_flags(transition, sources)[1],
        # Historical alias retained for readers of older reports.  It uses
        # the old strict evaluator definition (both sides <= 2).
        "endgame": _is_endgame(transition, sources),
        "tie_sensitive": "tie_sensitive" in slices,
        "non_tie": "non_tie" in slices,
        "action_mode": action_mode,
        "candidate_count": len(values),
        "model_regret": float(best_value - selected[1]),
        "model_hit": bool(selected[1] >= best_value - 1e-8),
        "v3a_top1_regret": float(best_value - first[1]),
        "v3a_top1_hit": bool(first[1] >= best_value - 1e-8),
        "max_damage_regret": float(best_value - max_damage[1]),
        "max_damage_hit": bool(max_damage[1] >= best_value - 1e-8),
        "empirical_random_regret": float(random_regret),
        "empirical_random_hit": float(
            sum(item[1] >= best_value - 1e-8 for item in values) / len(values)
        ),
        "model_action": selected[2].agent_candidate.to_dict(),
        "v3a_top1_action": first[2].agent_candidate.to_dict(),
        "empirical_damage_oracle_action": max_damage[2].agent_candidate.to_dict(),
        # Backwards-compatible alias for historical reports.  New consumers
        # should use empirical_damage_oracle explicitly.
        "max_damage_action": max_damage[2].agent_candidate.to_dict(),
        "candidate_scores": [
            {
                "action": item[2].agent_candidate.to_dict(),
                "predicted_utility": float(item[0]),
                "empirical_utility": float(item[1]),
            }
            for item in values
        ],
        "slices": list(slices),
    }


def _summary_from_details(
    details: list[dict[str, Any]],
    *,
    regret_key: str = "model_regret",
    hit_key: str = "model_hit",
) -> dict[str, Any]:
    regrets = [float(item[regret_key]) for item in details]
    hits = [float(item[hit_key]) for item in details]
    return {
        "groups": len(details),
        "regret": float(np.mean(regrets)) if regrets else None,
        "hit_rate": float(np.mean(hits)) if hits else None,
    }


def _slice_summaries(details: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for detail in details:
        for label in detail.get("slices") or []:
            grouped[str(label)].append(detail)
    return {
        label: _summary_from_details(values)
        for label, values in sorted(grouped.items())
    }


def _paired_cluster_bootstrap(
    exact_details: list[dict[str, Any]],
    reference_details: list[dict[str, Any]],
    *,
    cluster_key: str,
    seed: int,
    replicates: int = 2000,
) -> dict[str, Any]:
    exact_by_key = {str(item["group_key"]): item for item in exact_details}
    reference_by_key = {str(item["group_key"]): item for item in reference_details}
    pairs = []
    for key in sorted(set(exact_by_key) & set(reference_by_key)):
        left = exact_by_key[key]
        right = reference_by_key[key]
        cluster = str(left.get(cluster_key) or "unknown")
        pairs.append(
            {
                "cluster": cluster,
                "regret_delta": float(left["model_regret"]) - float(right["model_regret"]),
                "accuracy_delta": float(left["model_hit"]) - float(right["model_hit"]),
            }
        )
    grouped: dict[str, list[dict[str, float]]] = defaultdict(list)
    for pair in pairs:
        grouped[pair["cluster"]].append(pair)
    cluster_values = {
        cluster: {
            "regret": float(np.mean([item["regret_delta"] for item in values])),
            "accuracy": float(np.mean([item["accuracy_delta"] for item in values])),
        }
        for cluster, values in grouped.items()
    }
    clusters = sorted(cluster_values)
    rng = random.Random(int(seed))
    draws = {"regret": [], "accuracy": []}
    for _ in range(max(1, int(replicates))):
        sampled = [cluster_values[rng.choice(clusters)] for _ in clusters] if clusters else []
        if sampled:
            draws["regret"].append(float(np.mean([item["regret"] for item in sampled])))
            draws["accuracy"].append(float(np.mean([item["accuracy"] for item in sampled])))
    return {
        "pairs": len(pairs),
        "clusters": len(clusters),
        "cluster_key": cluster_key,
        "regret_delta": float(np.mean([item["regret_delta"] for item in pairs])) if pairs else None,
        "accuracy_delta": float(np.mean([item["accuracy_delta"] for item in pairs])) if pairs else None,
        "regret_ci95": {
            "lower": float(np.quantile(draws["regret"], 0.025)) if draws["regret"] else None,
            "upper": float(np.quantile(draws["regret"], 0.975)) if draws["regret"] else None,
        },
        "accuracy_ci95": {
            "lower": float(np.quantile(draws["accuracy"], 0.025)) if draws["accuracy"] else None,
            "upper": float(np.quantile(draws["accuracy"], 0.975)) if draws["accuracy"] else None,
        },
        "bootstrap_replicates": int(replicates),
        "direction": "negative_regret_delta_favors_exact_conditioning",
    }


def _paired_control_summary(
    exact_details: list[dict[str, Any]],
    reference_details: list[dict[str, Any]],
    *,
    seed: int,
) -> dict[str, Any]:
    return {
        "battle_bootstrap": _paired_cluster_bootstrap(
            exact_details,
            reference_details,
            cluster_key="battle_id",
            seed=seed,
        ),
        "source_bootstrap": _paired_cluster_bootstrap(
            exact_details,
            reference_details,
            cluster_key="source_state_hash",
            seed=seed + 1,
        ),
        "family_bootstrap": _paired_cluster_bootstrap(
            exact_details,
            reference_details,
            cluster_key="family_id",
            seed=seed + 2,
        ),
    }


@torch.no_grad()
def evaluate(
    model: DenseDynamicsModel,
    rows: list[DenseDecisionTransition],
    sources: dict[str, Any],
    *,
    device: str,
    batch_size: int,
    action_mode: str = "exact",
    majority_request_id: int | None = None,
    include_group_details: bool = False,
) -> dict[str, Any]:
    if not rows:
        return {"rows": 0, "families": 0, "ranking_groups": 0}
    model.eval()
    sums: dict[str, float] = defaultdict(float)
    denominators: dict[str, float] = defaultdict(float)
    count = 0
    predicted: dict[tuple[str, str, str], list[tuple[float, float, DenseDecisionTransition]]] = defaultdict(list)
    request_targets: list[int] = []
    request_predictions: list[int] = []
    shuffle_map, shuffle_info = _build_legal_action_shuffle_map(rows, action_mode)
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        (
            tokens,
            f0a,
            f0b,
            f1a,
            f1b,
            s0a,
            s0b,
            m0a,
            m0b,
            s1a,
            s1b,
            m1a,
            m1b,
            targets,
        ) = _batch_inputs(
            batch_rows,
            sources,
            device,
            action_mode=action_mode,
            action_overrides=shuffle_map,
        )
        outputs = model(
            tokens,
            f0a,
            f1a,
            action_features0b=f0b,
            action_features1b=f1b,
            species_ids0=s0a,
            move_ids0=m0a,
            species_ids1=s1a,
            move_ids1=m1a,
            species_ids0b=s0b,
            move_ids0b=m0b,
            species_ids1b=s1b,
            move_ids1b=m1b,
        )
        presence = targets.get("presence_mask", torch.ones_like(targets["next_hp"]))
        pweight = presence
        sums["next_hp_mse"] += float(((outputs["next_hp"] - targets["next_hp"]).square() * pweight).sum().item())
        hp_changed = ((targets["next_hp"] - targets["current_hp"]).abs() > 1e-6) & (pweight > 0)
        sums["affected_next_hp_abs_error"] += float(
            ((outputs["next_hp"] - targets["next_hp"]).abs() * hp_changed).sum().item()
        )
        damage_changed = (targets["damage"] > 1e-6) & (pweight > 0)
        sums["affected_damage_abs_error"] += float(
            ((outputs["damage"] - targets["damage"]).abs() * damage_changed).sum().item()
        )
        sums["hp_residual_mse"] += float(((outputs["hp_residual"] - targets["hp_residual"]).square() * pweight).sum().item())
        sums["damage_mse"] += float(((outputs["damage"] - targets["damage"]).square() * pweight).sum().item())
        sums["faint_event_brier"] += float(((outputs["faint_event"] - targets["faint_event"]).square() * pweight).sum().item())
        sums["faint_state_brier"] += float(((outputs["faint_state"] - targets["faint_state"]).square() * pweight).sum().item())
        sums["status_changed_brier"] += float(((outputs["status_changed"] - targets["status_changed"]).square() * pweight).sum().item())
        boost_weight = pweight.unsqueeze(-1).expand_as(targets["boost_delta"])
        sums["boost_delta_mse"] += float(((outputs["boost_delta"] - targets["boost_delta"]).square() * boost_weight).sum().item())
        sums["presence_brier"] += float((outputs["presence"] - presence).square().sum().item())
        eligibility = targets.get("eligibility_mask", presence)
        sums["eligibility_brier"] += float((outputs["eligibility"] - eligibility).square().sum().item())
        for event_key in ("executed_move", "move_failed", "move_protected", "move_immune", "pivot", "field_changed"):
            sums[f"{event_key}_brier"] += float((outputs[event_key] - targets[event_key]).square().sum().item())
        sums["faint_correct"] += float((((outputs["faint_event"] >= 0.5) == (targets["faint_event"] >= 0.5)) * (pweight > 0)).sum().item())
        sums["status_correct"] += float((((outputs["status_changed"] >= 0.5) == (targets["status_changed"] >= 0.5)) * (pweight > 0)).sum().item())
        sums["request_correct"] += float((outputs["next_request"].argmax(dim=1) == targets["next_request"]).sum().item())
        request_targets.extend(int(value) for value in targets["next_request"].detach().cpu().tolist())
        request_predictions.extend(int(value) for value in outputs["next_request"].argmax(dim=1).detach().cpu().tolist())
        # State-only controls use the exact current observation and never see
        # the candidate action.  These are intentionally simple but essential
        # for detecting a model that merely copies the state.
        sums["copy_hp_mse"] += float(((targets["current_hp"] - targets["next_hp"]).square() * pweight).sum().item())
        sums["zero_damage_mse"] += float((targets["damage"].square() * pweight).sum().item())
        sums["zero_change_faint_brier"] += float((targets["faint_event"].square() * pweight).sum().item())
        sums["zero_change_status_brier"] += float((targets["status_changed"].square() * pweight).sum().item())
        denominators["entities"] += float(pweight.sum().item())
        denominators["affected_entities"] += float(hp_changed.sum().item())
        denominators["damaged_entities"] += float(damage_changed.sum().item())
        denominators["boosts"] += float(boost_weight.sum().item())
        denominators["requests"] += float(len(batch_rows))
        count += len(batch_rows)
        for index, transition in enumerate(batch_rows):
            key = (transition.source_state_hash, transition.opponent_policy_id, json.dumps(transition.future_seed, sort_keys=True))
            predicted[key].append((_predicted_utility(outputs, index, transition.agent_side), _empirical_utility(transition), transition))
    ranking_regrets = []
    ranking_hits = []
    ranking_details: list[dict[str, Any]] = []
    for values in predicted.values():
        if len(values) < 2:
            continue
        selected = max(values, key=lambda item: item[0])
        best = max(item[1] for item in values)
        ranking_regrets.append(best - selected[1])
        ranking_hits.append(float(selected[1] >= best - 1e-8))
        ranking_details.append(
            _ranking_detail(values, sources=sources, action_mode=action_mode)
        )
    metrics = {
        "rows": count,
        "families": len({_family_id(row, sources) for row in rows}),
        "next_hp_mse": sums["next_hp_mse"] / max(1.0, denominators["entities"]),
        "affected_next_hp_mae": sums["affected_next_hp_abs_error"] / max(1.0, denominators["affected_entities"]),
        "affected_entities": int(denominators["affected_entities"]),
        "damaged_entities": int(denominators["damaged_entities"]),
        "affected_damage_mae": sums["affected_damage_abs_error"] / max(1.0, denominators["damaged_entities"]),
        "hp_residual_mse": sums["hp_residual_mse"] / max(1.0, denominators["entities"]),
        "damage_mse": sums["damage_mse"] / max(1.0, denominators["entities"]),
        "faint_event_brier": sums["faint_event_brier"] / max(1.0, denominators["entities"]),
        "faint_state_brier": sums["faint_state_brier"] / max(1.0, denominators["entities"]),
        "status_changed_brier": sums["status_changed_brier"] / max(1.0, denominators["entities"]),
        "boost_delta_mse": sums["boost_delta_mse"] / max(1.0, denominators["boosts"]),
        "presence_brier": sums["presence_brier"] / max(1.0, count * 12),
        "eligibility_brier": sums["eligibility_brier"] / max(1.0, count * 12),
        "executed_move_brier": sums["executed_move_brier"] / max(1.0, count * 4),
        "move_failed_brier": sums["move_failed_brier"] / max(1.0, count * 4),
        "move_protected_brier": sums["move_protected_brier"] / max(1.0, count * 4),
        "move_immune_brier": sums["move_immune_brier"] / max(1.0, count * 4),
        "pivot_brier": sums["pivot_brier"] / max(1.0, count * 4),
        "field_changed_brier": sums["field_changed_brier"] / max(1.0, count * 3),
        "copy_hp_mse": sums["copy_hp_mse"] / max(1.0, denominators["entities"]),
        "zero_damage_mse": sums["zero_damage_mse"] / max(1.0, denominators["entities"]),
        "zero_change_faint_brier": sums["zero_change_faint_brier"] / max(1.0, denominators["entities"]),
        "zero_change_status_brier": sums["zero_change_status_brier"] / max(1.0, denominators["entities"]),
        "faint_event_accuracy": sums["faint_correct"] / max(1.0, denominators["entities"]),
        "status_accuracy": sums["status_correct"] / max(1.0, denominators["entities"]),
        "next_request_accuracy": sums["request_correct"] / max(1, count),
        "ranking_groups": len(ranking_regrets),
        "immediate_ranking_regret": float(np.mean(ranking_regrets)) if ranking_regrets else None,
        "immediate_ranking_hit_rate": float(np.mean(ranking_hits)) if ranking_hits else None,
    }
    metrics["policy_baselines"] = {
        "v3a_top1": {
            **_summary_from_details(ranking_details, regret_key="v3a_top1_regret", hit_key="v3a_top1_hit"),
            "definition": "first candidate emitted by the recovered V3a top-K surface; preserved in collection order",
        },
        "empirical_damage_oracle": {
            **_summary_from_details(ranking_details, regret_key="max_damage_regret", hit_key="max_damage_hit"),
            "definition": "highest realized immediate opponent-damage candidate on the collected surface; empirical oracle diagnostic, not deployable simulator-native MaxDamage",
        },
        "empirical_random": {
            "groups": len(ranking_details),
            "regret": float(np.mean([item["empirical_random_regret"] for item in ranking_details])) if ranking_details else None,
            "hit_rate": float(np.mean([item["empirical_random_hit"] for item in ranking_details])) if ranking_details else None,
            "definition": "exact expectation over the collected candidate surface",
        },
    }
    # Preserve the old key for downstream historical readers, but make the
    # non-deployable nature impossible to miss.  The canonical name above is
    # used by all new reports and promotion logic.
    metrics["policy_baselines"]["max_damage"] = {
        **metrics["policy_baselines"]["empirical_damage_oracle"],
        "deprecated_alias_for": "empirical_damage_oracle",
    }
    metrics["ranking_slices"] = _slice_summaries(ranking_details)
    metrics["matched_orientation"] = _matched_orientation_summary(ranking_details, seed=0)
    if majority_request_id is not None:
        metrics["majority_request_accuracy"] = float(
            sum(int(vectorize_dense_target(row.target)["next_request"].item()) == int(majority_request_id) for row in rows)
            / max(1, len(rows))
        )
    f1_values = []
    for class_id in range(len(DENSE_REQUEST_TYPES)):
        true_positive = sum(target == class_id and prediction == class_id for target, prediction in zip(request_targets, request_predictions))
        false_positive = sum(target != class_id and prediction == class_id for target, prediction in zip(request_targets, request_predictions))
        false_negative = sum(target == class_id and prediction != class_id for target, prediction in zip(request_targets, request_predictions))
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        f1_values.append(2 * precision * recall / max(1e-12, precision + recall) if precision + recall else 0.0)
    metrics["next_request_macro_f1"] = float(np.mean(f1_values)) if f1_values else 0.0
    metrics["action_control"] = shuffle_info
    family_values: dict[str, list[float]] = defaultdict(list)
    for values in predicted.values():
        for _predicted, empirical, transition in values:
            family_values[_family_id(transition, sources)].append(empirical)
    metrics["family_macro_immediate_utility"] = float(np.mean([np.mean(value) for value in family_values.values()])) if family_values else None
    family_regrets: dict[str, list[float]] = defaultdict(list)
    for key, values in predicted.items():
        if len(values) < 2:
            continue
        selected = max(values, key=lambda item: item[0])
        best = max(item[1] for item in values)
        family_regrets[_family_id(selected[2], sources)].append(best - selected[1])
    metrics["family_macro_immediate_ranking_regret"] = float(
        np.mean([np.mean(value) for value in family_regrets.values()])
    ) if family_regrets else None
    if include_group_details:
        metrics["_ranking_group_details"] = ranking_details
    return metrics


@torch.no_grad()
def predict_transition_utilities(
    model: DenseDynamicsModel,
    rows: list[DenseDecisionTransition],
    sources: dict[str, Any],
    *,
    device: str,
    batch_size: int,
) -> list[dict[str, Any]]:
    """Return model/empirical utilities for every transition in ``rows``.

    The helper is intentionally separate from :func:`evaluate`: hidden-
    opponent scoring needs the per-candidate predictions, while the ordinary
    report only needs aggregate ranking details.  Inputs remain exact and
    legal; no realized opponent action is hidden from this prediction pass
    itself—the holdout is enforced by the aggregation function below.
    """

    model.eval()
    output: list[dict[str, Any]] = []
    for start in range(0, len(rows), max(1, int(batch_size))):
        batch_rows = rows[start : start + max(1, int(batch_size))]
        tensors = _batch_inputs(batch_rows, sources, device, action_mode="exact")
        (
            tokens,
            f0a,
            f0b,
            f1a,
            f1b,
            s0a,
            s0b,
            m0a,
            m0b,
            s1a,
            s1b,
            m1a,
            m1b,
            _targets,
        ) = tensors
        outputs = model(
            tokens,
            f0a,
            f1a,
            action_features0b=f0b,
            action_features1b=f1b,
            species_ids0=s0a,
            move_ids0=m0a,
            species_ids1=s1a,
            move_ids1=m1a,
            species_ids0b=s0b,
            move_ids0b=m0b,
            species_ids1b=s1b,
            move_ids1b=m1b,
        )
        for index, transition in enumerate(batch_rows):
            output.append(
                {
                    "transition": transition,
                    "predicted_utility": _predicted_utility(outputs, index, transition.agent_side),
                    "empirical_utility": _empirical_utility(transition),
                }
            )
    return output


def aggregate_hidden_opponent_predictions(
    records: Iterable[Mapping[str, Any]],
    sources: dict[str, Any],
    *,
    modes: tuple[str, ...] = ("uniform", "policy_weighted", "lower_quantile", "minimax"),
    policy_weights: Mapping[str, float] | None = None,
    lower_quantile: float = 0.25,
) -> dict[str, Any]:
    """Evaluate learner choices without revealing the realized opponent action.

    Rows are grouped by source state and common future seed.  For each held-out
    opponent-policy stratum, candidate scores are aggregated using only the
    *other* policy strata, then the selected learner action is scored against
    the held-out empirical transition.  This leave-one-policy-out construction
    prevents the exact opponent action from leaking into the decision.
    """

    modes = tuple(str(mode).casefold() for mode in modes)
    allowed = {"uniform", "policy_weighted", "lower_quantile", "minimax"}
    unknown = sorted(set(modes) - allowed)
    if unknown:
        raise ValueError(f"unknown hidden-opponent aggregation modes: {unknown}")
    if not 0.0 <= float(lower_quantile) <= 1.0:
        raise ValueError("lower_quantile must be in [0, 1]")
    weights = {str(key): max(0.0, float(value)) for key, value in (policy_weights or {}).items()}
    groups: dict[tuple[str, str], dict[str, list[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        transition = record.get("transition")
        if not isinstance(transition, DenseDecisionTransition):
            continue
        key = (
            transition.source_state_hash,
            json.dumps(transition.future_seed, sort_keys=True, separators=(",", ":")),
        )
        groups[key][str(transition.opponent_policy_id)].append(record)

    details_by_mode: dict[str, list[dict[str, Any]]] = {mode: [] for mode in modes}
    for (source_hash, seed_key), by_policy in groups.items():
        if len(by_policy) < 2:
            continue
        for heldout_policy, heldout_rows in sorted(by_policy.items()):
            context_rows = [
                record
                for policy, values in by_policy.items()
                if policy != heldout_policy
                for record in values
            ]
            if not context_rows:
                continue
            candidate_values: dict[tuple[int, int, str], list[tuple[str, float]]] = defaultdict(list)
            for record in context_rows:
                transition = record["transition"]
                candidate_values[transition.agent_candidate.action_pair].append(
                    (str(transition.opponent_policy_id), float(record["predicted_utility"]))
                )
            aggregate_scores: dict[str, dict[tuple[int, int, str], float]] = {
                mode: {} for mode in modes
            }
            for action, values in candidate_values.items():
                numeric = [value for _policy, value in values]
                uniform = float(np.mean(numeric))
                if weights:
                    weighted_pairs = [(weights.get(policy, 0.0), value) for policy, value in values]
                    total_weight = sum(weight for weight, _value in weighted_pairs)
                    weighted = (
                        sum(weight * value for weight, value in weighted_pairs) / total_weight
                        if total_weight > 0
                        else uniform
                    )
                else:
                    weighted = uniform
                for mode in modes:
                    if mode == "uniform":
                        score = uniform
                    elif mode == "policy_weighted":
                        score = weighted
                    elif mode == "lower_quantile":
                        score = float(np.quantile(numeric, lower_quantile))
                    else:
                        score = float(min(numeric))
                    aggregate_scores[mode][action] = score
            source = sources.get(source_hash)
            for mode in modes:
                scores = aggregate_scores[mode]
                if not scores:
                    continue
                selected_action, selected_score = max(scores.items(), key=lambda item: (item[1], item[0]))
                heldout_by_action = {
                    row["transition"].agent_candidate.action_pair: row
                    for row in heldout_rows
                    if row["transition"].agent_candidate.action_pair in scores
                }
                if selected_action not in heldout_by_action:
                    continue
                selected_record = heldout_by_action[selected_action]
                best_empirical = max(
                    float(row["empirical_utility"])
                    for row in heldout_by_action.values()
                )
                transition = selected_record["transition"]
                one_side_endgame, mutual_endgame = _endgame_flags(transition, sources)
                details_by_mode[mode].append(
                    {
                        "source_state_hash": source_hash,
                        "future_seed": transition.future_seed,
                        "heldout_opponent_policy_id": heldout_policy,
                        "orientation": transition.agent_side,
                        "family_id": _family_id(transition, sources),
                        "opponent_family_id": _both_family_ids(transition, sources)[1],
                        "phase": _phase_label(transition),
                        "forced_switch": _is_forced_switch(transition),
                        "one_side_endgame": one_side_endgame,
                        "mutual_endgame": mutual_endgame,
                        "endgame": mutual_endgame,
                        "candidate_count": len(heldout_by_action),
                        "selected_action": selected_record["transition"].agent_candidate.to_dict(),
                        "selected_score": float(selected_score),
                        "selected_empirical_utility": float(selected_record["empirical_utility"]),
                        "best_empirical_utility": float(best_empirical),
                        "regret": float(best_empirical - float(selected_record["empirical_utility"])),
                        "hit": bool(float(selected_record["empirical_utility"]) >= best_empirical - 1e-8),
                        "context_opponent_policies": sorted({
                            str(row["transition"].opponent_policy_id) for row in context_rows
                        }),
                        "heldout_rows": len(heldout_rows),
                    }
                )

    def summarize(values: list[dict[str, Any]]) -> dict[str, Any]:
        family_values: dict[str, list[float]] = defaultdict(list)
        for value in values:
            family_values[str(value.get("family_id") or "unknown")].append(float(value["regret"]))
        return {
            "groups": len(values),
            "regret": float(np.mean([value["regret"] for value in values])) if values else None,
            "hit_rate": float(np.mean([value["hit"] for value in values])) if values else None,
            "family_macro_regret": float(np.mean([np.mean(items) for items in family_values.values()])) if family_values else None,
            "families": len(family_values),
            "slices": _slice_summaries(
                [
                    {
                        "model_regret": value["regret"],
                        "model_hit": value["hit"],
                        "slices": [
                            f"orientation:{value['orientation']}",
                            f"phase:{value['phase']}",
                            f"opponent_policy:{value['heldout_opponent_policy_id']}",
                            "forced_switch" if value["forced_switch"] else "ordinary_move",
                            *(["one_side_endgame"] if value["one_side_endgame"] else []),
                            *(["mutual_endgame"] if value["mutual_endgame"] else []),
                        ],
                    }
                    for value in values
                ]
            ),
        }

    return {
        "definition": "leave-one-opponent-policy-out hidden-action selection over common source/future-seed groups",
        "modes": {mode: {**summarize(values), "details": values} for mode, values in details_by_mode.items()},
        "policy_weights": weights,
        "lower_quantile": float(lower_quantile),
        "groups_total": len(groups),
        "groups_with_multiple_opponent_policies": sum(len(policies) >= 2 for policies in groups.values()),
    }


def _train(
    model: DenseDynamicsModel,
    rows: list[DenseDecisionTransition],
    sources: dict[str, Any],
    *,
    device: str,
    epochs: int,
    max_updates: int,
    batch_size: int,
    lr: float,
    encoder_lr: float | None = None,
) -> list[dict[str, float]]:
    encoder_parameters: list[torch.nn.Parameter] = []
    head_parameters: list[torch.nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (encoder_parameters if name.startswith("v3a_encoder.") else head_parameters).append(parameter)
    groups = [{"params": head_parameters, "lr": lr}]
    if encoder_parameters:
        groups.append({"params": encoder_parameters, "lr": float(encoder_lr if encoder_lr is not None else lr)})
    optimizer = torch.optim.AdamW(groups)
    history: list[dict[str, float]] = []
    update = 0
    model.train()
    if getattr(model, "encoder_kind", None) == "v3a" and getattr(model, "v3a_encoder", None) is not None:
        if model.encoder_mode == "frozen":
            model.v3a_encoder.eval()
        elif model.encoder_mode == "partial":
            # Keep dropout disabled in frozen transformer blocks; only the
            # final block participates in the partial representation update.
            for layer in model.v3a_encoder.encoder.layers[:-1]:
                layer.eval()
    for epoch in range(max(1, epochs)):
        order = list(range(len(rows)))
        random.shuffle(order)
        for start in range(0, len(order), batch_size):
            batch_rows = [rows[index] for index in order[start : start + batch_size]]
            tensors = _batch_inputs(batch_rows, sources, device, action_mode="exact")
            (
                tokens,
                f0a,
                f0b,
                f1a,
                f1b,
                s0a,
                s0b,
                m0a,
                m0b,
                s1a,
                s1b,
                m1a,
                m1b,
                targets,
            ) = tensors
            outputs = model(
                tokens,
                f0a,
                f1a,
                action_features0b=f0b,
                action_features1b=f1b,
                species_ids0=s0a,
                move_ids0=m0a,
                species_ids1=s1a,
                move_ids1=m1a,
                species_ids0b=s0b,
                move_ids0b=m0b,
                species_ids1b=s1b,
                move_ids1b=m1b,
            )
            loss, metrics = model.loss(outputs, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            history.append({"epoch": float(epoch), "update": float(update), **metrics})
            update += 1
            if update >= max_updates:
                return history
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--encoder", dest="encoder_kind", choices=("v3a", "compact"), default="v3a", help="state encoder; v3a is the production representation")
    parser.add_argument("--v3a-checkpoint", type=Path, default=Path("models/experiments/bc_reg_mb_policy_v3a_pos_w1_5_typed_recovered.pt"))
    parser.add_argument("--encoder-mode", choices=("frozen", "partial", "joint"), default="frozen")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.2,
        help="family-isolated internal validation fraction; use 0 for train-only artifacts evaluated on an external benchmark",
    )
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--max-updates", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--tiny-overfit", action="store_true")
    parser.add_argument("--overfit-count", type=int, default=8)
    parser.add_argument("--overfit-updates", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--allow-blocked", action="store_true")
    parser.add_argument(
        "--hidden-opponent",
        action="store_true",
        help="evaluate leave-one-opponent-policy-out action selection on validation",
    )
    parser.add_argument(
        "--hidden-opponent-modes",
        default="uniform,policy_weighted,lower_quantile,minimax",
        help="comma-separated hidden-opponent aggregation modes",
    )
    args = parser.parse_args()
    args.artifact = args.artifact.resolve()
    args.out_dir = args.out_dir.resolve()
    args.v3a_checkpoint = args.v3a_checkpoint.resolve()
    _seed_everything(args.seed)
    manifest, sources, transitions = load_dense_artifact(args.artifact)
    artifact_root = args.artifact.parent if args.artifact.is_file() else args.artifact
    report_path = artifact_root / "dense_canary_report.json"
    if report_path.is_file() and not args.allow_blocked:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        gate = report.get("canary_gate") or {}
        if not gate.get("ready_for_dynamics", False):
            raise SystemExit("dense collector gate is blocked; pass --allow-blocked only for debugging")
    train_rows, validation_rows, assignments = _split_by_family(
        transitions,
        sources,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        manifest=manifest,
    )
    token_max = 2
    species_max = 2
    move_max = 2
    for source in sources.values():
        array = np.asarray(source.tokens, dtype=np.int64)
        if array.size:
            token_max = max(token_max, int(array.max()) + 1)
    for row in transitions:
        for payload in (row.agent_semantic or {}, row.opponent_semantic or {}):
            for slot in payload.values():
                if isinstance(slot, dict):
                    species_max = max(species_max, int(slot.get("species_vocab_id", 0)) + 1)
                    move_max = max(move_max, int(slot.get("move_vocab_id", 0)) + 1)
    model = DenseDynamicsModel(
        vocab_size=max(4096, token_max),
        species_vocab_size=max(4096, species_max),
        move_vocab_size=max(4096, move_max),
        encoder_mode=args.encoder_mode,
        encoder_kind=args.encoder_kind,
        v3a_checkpoint=args.v3a_checkpoint if args.encoder_kind == "v3a" else None,
        encoder_lr=args.encoder_lr,
    ).to(args.device)
    overfit_report = None
    if args.tiny_overfit:
        subset = train_rows[: max(1, min(args.overfit_count, len(train_rows)))]
        before = evaluate(model, subset, sources, device=args.device, batch_size=args.batch_size)
        history = _train(model, subset, sources, device=args.device, epochs=max(1, args.epochs), max_updates=args.overfit_updates, batch_size=args.batch_size, lr=args.lr, encoder_lr=args.encoder_lr)
        after = evaluate(model, subset, sources, device=args.device, batch_size=args.batch_size)
        start_loss = history[0]["loss"] if history else None
        end_loss = history[-1]["loss"] if history else None
        overfit_report = {"rows": len(subset), "before": before, "after": after, "start_loss": start_loss, "end_loss": end_loss, "passed": bool(start_loss is not None and end_loss is not None and end_loss < start_loss)}
    majority_counts = Counter(int(vectorize_dense_target(row.target)["next_request"].item()) for row in train_rows)
    majority_request_id = majority_counts.most_common(1)[0][0] if majority_counts else None
    history = _train(model, train_rows, sources, device=args.device, epochs=args.epochs, max_updates=args.max_updates, batch_size=args.batch_size, lr=args.lr, encoder_lr=args.encoder_lr)
    train_metrics = evaluate(model, train_rows, sources, device=args.device, batch_size=args.batch_size, majority_request_id=majority_request_id)
    validation_metrics = evaluate(
        model,
        validation_rows,
        sources,
        device=args.device,
        batch_size=args.batch_size,
        majority_request_id=majority_request_id,
        include_group_details=True,
    )
    validation_details = list(validation_metrics.pop("_ranking_group_details", []))
    if args.hidden_opponent and validation_rows:
        hidden_records = predict_transition_utilities(
            model,
            validation_rows,
            sources,
            device=args.device,
            batch_size=args.batch_size,
        )
        hidden_modes = tuple(
            value.strip().casefold()
            for value in str(args.hidden_opponent_modes).split(",")
            if value.strip()
        )
        hidden = aggregate_hidden_opponent_predictions(
            hidden_records,
            sources,
            modes=hidden_modes,
            policy_weights={
                "bc_v3a_typed_recovered": 0.5,
                "opponent:max-damage-v1": 0.5,
            },
        )
        # The hidden evaluator is a decision-level report; preserve the
        # detailed rows for tactical audit while keeping the ordinary ranking
        # metrics untouched.
        validation_metrics["hidden_opponent"] = hidden
    action_ablation = {
        "zero": evaluate(
            model,
            validation_rows,
            sources,
            device=args.device,
            batch_size=args.batch_size,
            action_mode="zero",
            majority_request_id=majority_request_id,
            include_group_details=True,
        ),
        "shuffle_agent": evaluate(
            model,
            validation_rows,
            sources,
            device=args.device,
            batch_size=args.batch_size,
            action_mode="shuffle_agent",
            majority_request_id=majority_request_id,
            include_group_details=True,
        ),
        "shuffle_opponent": evaluate(
            model,
            validation_rows,
            sources,
            device=args.device,
            batch_size=args.batch_size,
            action_mode="shuffle_opponent",
            majority_request_id=majority_request_id,
            include_group_details=True,
        ),
    }
    control_details = {
        name: list(value.pop("_ranking_group_details", []))
        for name, value in action_ablation.items()
    }
    paired_controls = {
        name: _paired_control_summary(
            validation_details,
            details,
            seed=args.seed * 100 + index * 10,
        )
        for index, (name, details) in enumerate(control_details.items())
    }
    opponent_control = action_ablation["shuffle_opponent"].get("action_control", {})
    pointwise_shuffle_gate = all(
        validation_metrics.get("immediate_ranking_regret") is not None
        and action_ablation[name].get("immediate_ranking_regret") is not None
        and validation_metrics["immediate_ranking_regret"]
        < action_ablation[name]["immediate_ranking_regret"]
        for name in ("shuffle_agent", "shuffle_opponent")
    )
    family_shuffle_intervals = {
        name: (
            paired_controls.get(name, {})
            .get("family_bootstrap", {})
            .get("regret_ci95", {})
        )
        for name in ("shuffle_agent", "shuffle_opponent")
    }
    family_shuffle_gate = all(
        isinstance(interval, Mapping)
        and interval.get("upper") is not None
        and float(interval["upper"]) < 0.0
        for interval in family_shuffle_intervals.values()
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out_dir / f"dense_dynamics_{args.encoder_mode}_seed{args.seed}.pt"
    torch.save({
        "schema_version": 2,
        "artifact_kind": "dense_action_conditioned_dynamics",
        "action_conditioning_schema": "agent_and_opponent_slot_a_slot_b_v2_legal_shuffle",
        "dense_target_schema_version": int(manifest.get("target_contract", {}).get("schema_version", 0)),
        "encoder_kind": args.encoder_kind,
        "v3a_checkpoint": str(args.v3a_checkpoint) if args.encoder_kind == "v3a" else None,
        "v3a_checkpoint_sha256": hashlib.sha256(args.v3a_checkpoint.read_bytes()).hexdigest() if args.encoder_kind == "v3a" else None,
        "encoder_lr": args.encoder_lr,
        "encoder_mode": args.encoder_mode,
        "seed": args.seed,
        "artifact_manifest_sha256": hashlib.sha256((artifact_root / "manifest.json").read_bytes()).hexdigest(),
        "target_contract_sha256": dense_target_contract_hash(),
        "model_config": {"vocab_size": max(4096, token_max), "species_vocab_size": max(4096, species_max), "move_vocab_size": max(4096, move_max), "encoder_mode": args.encoder_mode, "encoder_kind": args.encoder_kind, "v3a_checkpoint": str(args.v3a_checkpoint) if args.encoder_kind == "v3a" else None, "action_slots_per_side": 2},
        "model_state_dict": model.state_dict(),
    }, checkpoint)
    report = {
        "schema_version": 2,
        "artifact": str(args.artifact),
        "artifact_manifest_sha256": hashlib.sha256((artifact_root / "manifest.json").read_bytes()).hexdigest(),
        "target_contract_sha256": dense_target_contract_hash(),
        "encoder_mode": args.encoder_mode,
        "seed": args.seed,
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "train_families": sorted(family for family, split in assignments.items() if split == "train"),
        "validation_families": sorted(family for family, split in assignments.items() if split == "validation"),
        "train_metrics": train_metrics,
        "validation_metrics": validation_metrics,
        # Persist exact candidate-level predictions so a later report can
        # build a true equal-weight seed ensemble without re-running the
        # simulator or reconstructing a handwritten state index.
        "validation_ranking_group_details": validation_details,
        "action_ablation_validation": action_ablation,
        "paired_exact_vs_controls": paired_controls,
        "evaluation_scope": {
            "ranking_surface": "collected legal candidate surface only",
            "exact_vs_controls": "paired by source state, continuation policy, and future seed",
            "bootstrap_units": ["source_state_hash", "battle_id", "agent_family_id"],
        },
        "promotion_gates": {
            "opponent_shuffle_coverage": {
                "minimum": 0.8,
                "observed": opponent_control.get("coverage"),
                "passed": opponent_control.get("coverage_gate_passed"),
                "eligible_rows": opponent_control.get("eligible_rows", 0),
                "denominator_rows": opponent_control.get("coverage_denominator_rows", 0),
                "denominator_definition": opponent_control.get(
                    "coverage_denominator_definition"
                ),
            },
            "exact_regret_better_than_legal_shuffles": bool(
                pointwise_shuffle_gate and family_shuffle_gate
            ),
            "exact_regret_pointwise_better": pointwise_shuffle_gate,
            "family_bootstrap_regret_excludes_zero": {
                name: bool(
                    isinstance(interval, Mapping)
                    and interval.get("upper") is not None
                    and float(interval["upper"]) < 0.0
                )
                for name, interval in family_shuffle_intervals.items()
            },
            "family_bootstrap_regret_intervals": family_shuffle_intervals,
            "status": "diagnostic_only_until_family_bootstrap_and_late_endgame_gates_pass",
        },
        "action_conditioning_schema": "agent_and_opponent_slot_a_slot_b_v2_legal_shuffle",
        "encoder_kind": args.encoder_kind,
        "v3a_checkpoint_sha256": hashlib.sha256(args.v3a_checkpoint.read_bytes()).hexdigest() if args.encoder_kind == "v3a" else None,
        "history_tail": history[-10:],
        "tiny_overfit": overfit_report,
        "checkpoint": str(checkpoint),
        "promotion": "dynamics_only_disconnected_from_live_reranking_ppo_and_terminal_q",
    }
    report_path = args.out_dir / f"dense_dynamics_{args.encoder_mode}_seed{args.seed}_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
