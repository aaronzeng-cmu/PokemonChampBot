#!/usr/bin/env python3
"""Run a source-state, end-to-end p1/p2 mirror audit for dense dynamics.

This audit starts from the exact self-contained source snapshot, rebuilds the
agent-facing packet on both physical sides, resolves the exact Showdown choice
against the current request, commits the same joint choice in the pinned
simulator, and runs the dense dynamics checkpoint on both packets.  It keeps
the transformations explicit at every boundary:

* packet and legality masks;
* canonical action plus physical actor/target identity;
* state and action embeddings;
* every predicted target head and predicted utility;
* one-step empirical target and final candidate ranking.

The command is diagnostic only.  It does not train, alter a checkpoint, add
rows to a corpus, connect reranking, or touch live play.  The default source
selector starts with the historically failing ``09bdb1a`` state when it is
present in the supplied fork/source artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.collect_dense_decision_transitions import (  # noqa: E402
    _callback_reset,
    _normal_target_view,
    _semantic_action_payload,
    _terminal_status,
)
from scripts.evaluate_dense_dynamics_checkpoint import _model_from_checkpoint  # noqa: E402
from scripts.run_counterfactual_mirrored_validation import (  # noqa: E402
    _packet,
    mirror_source,
)
from scripts.recensor_counterfactual_forks import _callbacks  # noqa: E402
from scripts.train_dense_dynamics import (  # noqa: E402
    _batch_inputs,
    _empirical_utility,
    _predicted_utility,
)
from src.core.data.typed_vocab import load_typed_vocab, vocab_fingerprint  # noqa: E402
from src.doubles.battle.move_order import decode_move_action_index  # noqa: E402
from src.doubles.data.action_space_spec import (  # noqa: E402
    TARGET_ALLY_SLOT_A,
    TARGET_ALLY_SLOT_B,
    TARGET_DEFAULT,
    TARGET_OPP_SLOT_A,
    TARGET_OPP_SLOT_B,
    target_offset_label,
)
from src.doubles.data.semantic_action import (  # noqa: E402
    move_mechanics,
    semantic_candidate_from_flat,
)
from src.doubles.rl.counterfactual_strata import endgame_flags, snapshot_strata  # noqa: E402
from src.doubles.planning.meta_database import MetaDatabase  # noqa: E402
from src.doubles.rl.dense_transition import (  # noqa: E402
    DenseDecisionTransition,
    candidate_from_showdown_choice,
    commit_joint_choice,
    derive_dense_target,
    load_dense_artifact,
)
from src.doubles.rl.policy_registry import PolicyRegistry  # noqa: E402
from src.doubles.rl.state_fork_collector import (  # noqa: E402
    CounterfactualCandidate,
    CounterfactualSource,
    ForkSample,
    ShowdownBattleBridge,
    SimulatorPin,
    assert_artifact_simulator_pin,
    load_jsonl,
)
from src.doubles.rl.symmetry import (  # noqa: E402
    normalize_split_event_line,
    swap_side_identifier,
)


_CHOICE_FRAGMENT_RE = re.compile(
    r"^\s*(?:move\s+\d+|switch\s+\d+)(?:\s+([+-]?\d+))?(?:\s+(?:mega|tera|terastallize))?\s*$",
    re.I,
)


def _json_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _float_stats(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "max_abs": None, "rms": None, "mean_abs": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "max_abs": float(np.max(np.abs(array))),
        "rms": float(np.sqrt(np.mean(array * array))),
        "mean_abs": float(np.mean(np.abs(array))),
    }


def _array_diff(left: Any, right: Any) -> dict[str, Any]:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != b.shape:
        return {
            "shape_equal": False,
            "left_shape": list(a.shape),
            "right_shape": list(b.shape),
            "stats": None,
        }
    delta = (a - b).reshape(-1)
    return {"shape_equal": True, "shape": list(a.shape), "stats": _float_stats(delta.tolist())}


def _recursive_swap(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            swap_side_identifier(str(key)): _recursive_swap(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_recursive_swap(item) for item in value]
    if isinstance(value, str):
        return swap_side_identifier(value)
    return value


def _strip_timestamps(value: Any, *, key: str = "") -> Any:
    if isinstance(value, Mapping):
        return {str(k): _strip_timestamps(v, key=str(k)) for k, v in value.items()}
    if isinstance(value, list):
        values = [_strip_timestamps(v, key=key) for v in value]
        if key in {"log", "event_lines"}:
            values = [v for v in values if not str(v).startswith("|t:|")]
        return values
    if isinstance(value, tuple):
        return [_strip_timestamps(v, key=key) for v in value]
    return value


def _first_difference(left: Any, right: Any, path: str = "") -> dict[str, Any] | None:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        for key in sorted(set(left) | set(right), key=str):
            child = f"{path}/{key}"
            if key not in left or key not in right:
                return {"path": child, "left": left.get(key), "right": right.get(key)}
            difference = _first_difference(left[key], right[key], child)
            if difference is not None:
                return difference
        return None
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return {"path": path or "/", "left_length": len(left), "right_length": len(right)}
        for index, (a, b) in enumerate(zip(left, right)):
            difference = _first_difference(a, b, f"{path}/{index}")
            if difference is not None:
                return difference
        return None
    if left != right:
        return {"path": path or "/", "left": left, "right": right}
    return None


def _source_map(samples: Iterable[ForkSample]) -> dict[str, CounterfactualSource]:
    result: dict[str, CounterfactualSource] = {}
    for sample in samples:
        if sample.source is not None:
            result.setdefault(sample.source_state_hash, sample.source)
    return result


def _candidate_key(candidate: CounterfactualCandidate) -> tuple[int, int, str]:
    return int(candidate.slot0), int(candidate.slot1), str(candidate.choice)


def _seed_key(seed: Any) -> str:
    return _json_key(seed)


def _state_index(source: CounterfactualSource) -> int:
    match = re.search(r"(?:^|:)state_(\d+)", str(source.source_state_id or ""))
    return int(match.group(1)) if match else 0


def _source_family_id(source: CounterfactualSource) -> str:
    """Resolve the learner family from scheduler-owned provenance."""

    provenance = source.team_provenance or {}
    for key in ("agent_family_id", "family_id"):
        value = provenance.get(key)
        if value:
            return str(value)
    for key in ("learner", "agent_team"):
        row = provenance.get(key)
        if isinstance(row, Mapping) and row.get("family_id"):
            return str(row["family_id"])
    assignment = source.schedule_assignment or {}
    learner = assignment.get("learner") if isinstance(assignment, Mapping) else None
    if isinstance(learner, Mapping) and learner.get("family_id"):
        return str(learner["family_id"])
    return "unknown"


def _move_target_category(move_id: str) -> str:
    """Map a move's default target into the audit's physical categories."""

    profile = move_mechanics(move_id)
    if bool(profile.get("is_spread")):
        return "spread"
    target = re.sub(r"[^a-z0-9]", "", str(profile.get("target") or "").casefold())
    if target == "self":
        return "self"
    if "ally" in target:
        return "ally"
    # Normal/random/unknown targets are opponent-directed in the doubles
    # action space; keeping them under ``foe`` makes the coverage report
    # conservative instead of silently dropping unresolved moves.
    return "foe"


def _transition_target_categories(transition: DenseDecisionTransition) -> set[str]:
    categories: set[str] = set()
    semantic = transition.agent_semantic or {}
    for position, action in enumerate(
        (transition.agent_candidate.slot0, transition.agent_candidate.slot1)
    ):
        row = semantic.get(f"slot{position}") if isinstance(semantic, Mapping) else None
        kind = str((row or {}).get("kind") or "")
        if kind == "switch" or 1 <= int(action) <= 6:
            categories.add("switch")
            continue
        offset = int((row or {}).get("target_offset", TARGET_DEFAULT))
        if offset in {TARGET_ALLY_SLOT_A, TARGET_ALLY_SLOT_B}:
            categories.add("ally")
        elif offset in {TARGET_OPP_SLOT_A, TARGET_OPP_SLOT_B}:
            categories.add("foe")
        else:
            categories.add(_move_target_category(str((row or {}).get("move_id") or "")))
    return categories


def _source_selection_features(
    source: CounterfactualSource,
    transitions_by_source: Mapping[str, Sequence[DenseDecisionTransition]],
) -> set[str]:
    """Return deterministic strata used by the expanded mirror screen."""

    features = {
        f"family:{_source_family_id(source)}",
        f"orientation:{source.agent_side}",
    }
    snapshot = source.snapshot if isinstance(source.snapshot, Mapping) else {}
    explicit = set(snapshot_strata({
        "snapshot": snapshot,
        "request_type": source.request_type,
        "force_switch": source.force_switch,
        "coverage_tags": list(source.coverage_strata),
        "strata": list(source.coverage_strata),
        "mask_slot0": source.mask_slot0,
        "mask_slot1": source.mask_slot1,
    }))
    for label in explicit:
        features.add(f"stratum:{label}")
    if source.request_type == "move" and not any(bool(v) for v in (source.force_switch or [])):
        features.add("request:ordinary")
    if source.request_type == "switch" or any(bool(v) for v in (source.force_switch or [])):
        features.add("request:forced_switch")
    one_side, mutual = endgame_flags({"snapshot": snapshot})
    if one_side:
        features.add("endgame:one_side")
    if mutual:
        features.add("endgame:mutual")
    turn = int(snapshot.get("turn") or 0)
    if turn <= 3:
        features.add("phase:early")
    elif turn <= 7:
        features.add("phase:middle")
    else:
        features.add("phase:late")
    for transition in transitions_by_source.get(source.source_state_hash, ()):
        features.update(f"target:{value}" for value in _transition_target_categories(transition))
    return features


def _stratified_source_selection(
    sources: Mapping[str, CounterfactualSource],
    transitions: Sequence[DenseDecisionTransition],
    *,
    limit: int,
    seed: int,
) -> tuple[list[CounterfactualSource], dict[str, Any]]:
    """Select a deterministic, coverage-aware source subset.

    The selector first covers every available learner family and orientation,
    then greedily covers request/endgame/target strata.  It never invents a
    missing stratum: the report records unavailable requirements explicitly.
    """

    if limit <= 0:
        return [], {"mode": "stratified", "requested": limit, "selected": 0}
    transitions_by_source: dict[str, list[DenseDecisionTransition]] = defaultdict(list)
    for transition in transitions:
        transitions_by_source[transition.source_state_hash].append(transition)
    features = {
        source_hash: _source_selection_features(source, transitions_by_source)
        for source_hash, source in sources.items()
    }
    available = set().union(*features.values()) if features else set()
    required = {
        feature
        for feature in available
        if feature.startswith(("family:", "orientation:", "request:", "endgame:", "target:"))
    }
    # Keep the seed in the tie-break order without relying on process-global
    # randomness; the selected artifact is therefore reproducible.
    rng = random.Random(int(seed))
    tie_rank = {key: rng.random() for key in sorted(features)}
    selected_hashes: list[str] = []
    covered: set[str] = set()

    def add_best(candidates: Iterable[str], *, prefer: set[str] | None = None) -> None:
        nonlocal covered
        remaining = set(candidates) - set(selected_hashes)
        while remaining and len(selected_hashes) < limit:
            best = max(
                remaining,
                key=lambda key: (
                    len((features[key] & (required - covered)))
                    + (len(features[key] & prefer) if prefer else 0),
                    -tie_rank[key],
                    key,
                ),
            )
            selected_hashes.append(best)
            covered.update(features[best])
            remaining.remove(best)
            if prefer is None or not (prefer - covered):
                break

    # A family-first pass gives each family a chance before target-stratum
    # balancing.  If the limit allows it, add a second source for missing
    # orientation within that same family.
    family_ids = sorted(
        feature.split(":", 1)[1]
        for feature in required
        if feature.startswith("family:")
    )
    for family in family_ids:
        add_best(
            (key for key, values in features.items() if f"family:{family}" in values),
            prefer={f"family:{family}"},
        )
    if len(selected_hashes) < limit:
        for family in family_ids:
            family_rows = [
                key for key, values in features.items() if f"family:{family}" in values
            ]
            present = {
                value
                for key in selected_hashes
                if key in family_rows
                for value in features[key]
                if value.startswith("orientation:")
            }
            missing_orientation = {"orientation:p1", "orientation:p2"} - present
            if missing_orientation:
                add_best(family_rows, prefer=missing_orientation)
    if len(selected_hashes) < limit:
        add_best(features.keys())

    selected = [sources[key] for key in selected_hashes]
    selected_features = set().union(*(features[key] for key in selected_hashes)) if selected_hashes else set()
    counts = {
        feature: sum(feature in features[key] for key in selected_hashes)
        for feature in sorted(selected_features)
    }
    missing = sorted(required - selected_features)
    return selected, {
        "mode": "stratified",
        "seed": int(seed),
        "requested": int(limit),
        "selected": len(selected),
        "available_feature_count": len(available),
        "required_features": sorted(required),
        "missing_features": missing,
        "feature_counts": counts,
        "family_count": len({feature for feature in selected_features if feature.startswith("family:")}),
        "orientation_count": {
            side: counts.get(f"orientation:{side}", 0) for side in ("p1", "p2")
        },
        "selected_source_hashes": selected_hashes,
    }


def _rebuild_source(
    bridge: ShowdownBattleBridge,
    source: CounterfactualSource,
    *,
    typed_vocab: Path,
    feature_contract: Mapping[str, Any],
    meta_db: MetaDatabase,
) -> CounterfactualSource:
    """Rebuild the current agent packet from the stored source snapshot."""

    from scripts.run_counterfactual_pilot import _view_and_source

    bridge.restore(source.snapshot)
    rebuilt, _view, _mask0, _mask1, _request = _view_and_source(
        bridge,
        battle_id=source.battle_id or source.source_state_hash,
        state_index=_state_index(source),
        history=[],
        typed_vocab=typed_vocab,
        feature_contract=dict(feature_contract),
        meta_db=meta_db,
        agent_side=source.agent_side,
    )
    return rebuilt


def _active_entity(snapshot: Mapping[str, Any], slot: str) -> dict[str, Any]:
    from src.doubles.rl.dense_transition import snapshot_active

    value = snapshot_active(snapshot).get(slot)
    return dict(value) if isinstance(value, Mapping) else {}


def _active_slots(snapshot: Mapping[str, Any], side: str) -> list[str]:
    return [f"{side}a", f"{side}b"]


def _active_speed_ties(snapshot: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return active equal-speed pairs that can take a side-dependent tie path.

    Showdown resolves equal-priority/equal-speed actions with a PRNG shuffle
    over the physical action list.  A side swap changes the physical labels in
    that list even when the normalized packet is identical, so these pairs
    are useful diagnostics when a mirror's derived target diverges for an
    otherwise identical action/seed.
    """

    rows = []
    for side_row in snapshot.get("sides") or []:
        if not isinstance(side_row, Mapping) or side_row.get("id") not in {"p1", "p2"}:
            continue
        side = str(side_row["id"])
        pokemon = {
            int(mon.get("position", index)): mon
            for index, mon in enumerate(side_row.get("pokemon") or [])
            if isinstance(mon, Mapping)
        }
        for index, reference in enumerate(side_row.get("active") or []):
            match = re.search(r"\b(p[12])([a-f])\b", str(reference), re.I)
            slot = f"{side}{chr(ord('a') + index)}"
            position = index
            if match:
                slot = f"{match.group(1).lower()}{match.group(2).lower()}"
                position = ord(match.group(2).lower()) - ord("a")
            mon = pokemon.get(position) or {}
            if not mon or bool(mon.get("fainted")) or int(mon.get("hp") or 0) <= 0:
                continue
            speed = mon.get("speed")
            if speed is None:
                speed = (mon.get("storedStats") or {}).get("spe")
            try:
                speed_value = int(speed)
            except (TypeError, ValueError):
                continue
            rows.append((slot, f"{side}:position:{position}", speed_value))
    ties: list[dict[str, Any]] = []
    for index, left in enumerate(rows):
        for right in rows[index + 1 :]:
            if left[2] != right[2]:
                continue
            ties.append(
                {
                    "left_slot": left[0],
                    "left_entity_id": left[1],
                    "right_slot": right[0],
                    "right_entity_id": right[1],
                    "effective_speed": left[2],
                }
            )
    return ties


def _physical_action_payload(
    snapshot: Mapping[str, Any],
    *,
    side: str,
    candidate: CounterfactualCandidate,
    semantic: Mapping[str, Any],
) -> dict[str, Any]:
    """Add physical actor/target identity to the agent-relative semantic row."""

    opponent = "p2" if side == "p1" else "p1"
    roster = []
    side_row = next((row for row in snapshot.get("sides") or [] if row and row.get("id") == side), {})
    for index, mon in enumerate(side_row.get("pokemon") or []):
        if isinstance(mon, Mapping):
            roster.append(str(mon.get("species") or mon.get("baseSpecies") or ""))
    actions = []
    for position, action in enumerate((candidate.slot0, candidate.slot1)):
        key = f"slot{position}"
        row = dict((semantic.get(key) or {}))
        actor_slot = f"{side}{'a' if position == 0 else 'b'}"
        actor = _active_entity(snapshot, actor_slot)
        target_slots: list[str] = []
        target_kind = "none"
        if 1 <= int(action) <= 6:
            target_kind = "switch_roster_position"
            if int(action) <= len(roster):
                target_entity_ids = [f"{side}:position:{int(action) - 1}"]
                target_species = [roster[int(action) - 1]]
            else:
                target_entity_ids = []
                target_species = []
        elif int(action) == 0:
            target_entity_ids = []
            target_species = []
        else:
            offset = int(row.get("target_offset", TARGET_DEFAULT))
            if offset == TARGET_ALLY_SLOT_A:
                target_slots = [f"{side}a"]
                target_kind = "ally_slot_a"
            elif offset == TARGET_ALLY_SLOT_B:
                target_slots = [f"{side}b"]
                target_kind = "ally_slot_b"
            elif offset == TARGET_OPP_SLOT_A:
                target_slots = [f"{opponent}a"]
                target_kind = "opponent_slot_a"
            elif offset == TARGET_OPP_SLOT_B:
                target_slots = [f"{opponent}b"]
                target_kind = "opponent_slot_b"
            else:
                profile = move_mechanics(str(row.get("move_id") or ""))
                target = str(profile.get("target") or "").casefold().replace("_", "")
                if target == "self":
                    target_slots = [actor_slot]
                    target_kind = "self"
                elif target in {"alladjacentfoes", "foeside"} or "foe" in target:
                    target_slots = _active_slots(snapshot, opponent)
                    target_kind = "opponent_default_scope"
                elif target in {"alladjacent", "all", "allyside", "allyteam", "allies"} or "ally" in target:
                    target_slots = _active_slots(snapshot, side)
                    target_kind = "ally_or_spread_default_scope"
                elif target in {"field", "weather", "terrain"}:
                    target_kind = "field"
                else:
                    target_kind = "default_unresolved"
            target_entity_ids = [
                str(_active_entity(snapshot, slot).get("entity_id") or "")
                for slot in target_slots
            ]
            target_entity_ids = [value for value in target_entity_ids if value]
            target_species = [
                str(_active_entity(snapshot, slot).get("species") or "")
                for slot in target_slots
            ]
            target_species = [value for value in target_species if value]
        row.update(
            {
                "actor_physical_slot": actor_slot,
                "actor_entity_id": str(actor.get("entity_id") or ""),
                "actor_species": str(actor.get("species") or ""),
                "target_kind": target_kind,
                "target_physical_slots": target_slots,
                "target_entity_ids": target_entity_ids,
                "target_species": target_species,
                "target_label": target_offset_label(int(row.get("target_offset", TARGET_DEFAULT))),
            }
        )
        actions.append(row)
    return {"slot0": actions[0], "slot1": actions[1], "agent_side": side}


def _semantic_mirror_check(
    original: Mapping[str, Any],
    mirrored: Mapping[str, Any],
) -> dict[str, Any]:
    mapped = _recursive_swap(original)
    difference = _first_difference(mapped, mirrored)
    return {"equal_after_explicit_map": difference is None, "first_difference": difference}


def _make_transition(
    bridge: ShowdownBattleBridge,
    *,
    source: CounterfactualSource,
    agent_choice: str,
    opponent_choice: str,
    opponent_policy_id: str,
    future_seed: Any,
    feature_contract: Mapping[str, Any],
    typed_vocab_tables: Mapping[str, Mapping[str, int]],
    typed_vocab_hash: str,
    simulator_pin: SimulatorPin,
    max_auto_steps: int,
) -> tuple[DenseDecisionTransition, dict[str, Any]]:
    bridge.restore(source.snapshot)
    request = bridge.request()
    mask_hash = None
    resolved_agent = candidate_from_showdown_choice(
        request,
        side=source.agent_side,
        choice=agent_choice,
        legality_mask_hash_value=mask_hash,
    )
    opponent_side = "p2" if source.agent_side == "p1" else "p1"
    resolved_opponent = candidate_from_showdown_choice(
        request,
        side=opponent_side,
        choice=opponent_choice,
        legality_mask_hash_value=mask_hash,
    )
    committed = commit_joint_choice(
        bridge,
        snapshot=source.snapshot,
        agent_side=source.agent_side,
        agent_choice=resolved_agent.choice,
        opponent_choice=resolved_opponent.choice,
        prng_seed=future_seed,
        max_auto_steps=max_auto_steps,
    )
    after_snapshot = committed["after_snapshot"]
    target = derive_dense_target(
        committed["before_snapshot"],
        after_snapshot,
        before_boundary=committed["before_boundary"],
        after_boundary=committed["after_boundary"],
        terminal_status=_terminal_status(after_snapshot, source.agent_side),
        agent_side=source.agent_side,
    )
    target["return_value"] = (
        1.0 if target.get("terminal_status") == "win" else
        -1.0 if target.get("terminal_status") == "loss" else
        0.0 if target.get("terminal_status") == "tie" else None
    )
    target["action_conditioning"] = {
        "agent_side": source.agent_side,
        "agent_choice": resolved_agent.choice,
        "opponent_side": opponent_side,
        "opponent_choice": resolved_opponent.choice,
    }
    agent_semantic = _semantic_action_payload(
        committed["before_snapshot"],
        side=source.agent_side,
        candidate=resolved_agent,
        vocab=typed_vocab_tables,
    )
    opponent_semantic = _semantic_action_payload(
        committed["before_snapshot"],
        side=opponent_side,
        candidate=resolved_opponent,
        vocab=typed_vocab_tables,
    )
    transition = DenseDecisionTransition(
        source_state_hash=source.source_state_hash,
        source_state_id=source.source_state_id,
        agent_side=source.agent_side,
        agent_candidate=resolved_agent,
        opponent_candidate=resolved_opponent,
        future_seed=future_seed,
        agent_policy_id="mirror-audit",
        opponent_policy_id=opponent_policy_id,
        before_boundary=committed["before_boundary"],
        after_boundary=committed["after_boundary"],
        target=target,
        before_state_hash=committed["before_state_hash"],
        after_state_hash=committed["after_state_hash"],
        simulator_commit=simulator_pin.commit,
        simulator_dist_sha256=simulator_pin.dist_sha256,
        feature_contract_sha256=source.feature_contract_sha256,
        typed_vocab_sha256=typed_vocab_hash,
        team_provenance=source.team_provenance,
        comparable=bool(committed["synchronized"]),
        replay_key=f"mirror-audit|{source.source_state_hash}|{_seed_key(future_seed)}|{agent_choice}",
        agent_semantic=agent_semantic,
        opponent_semantic=opponent_semantic,
    )
    return transition, committed


def _model_inputs(
    model: torch.nn.Module,
    transition: DenseDecisionTransition,
    source: CounterfactualSource,
    *,
    device: str,
) -> dict[str, Any]:
    tensors = _batch_inputs(
        [transition],
        {source.source_state_hash: source},
        device,
        action_mode="exact",
    )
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
    with torch.no_grad():
        state_embedding = model.encode_state(tokens)[0].detach().cpu().numpy()
        action_embeddings = [
            model.action_encoder(features, species_ids=species, move_ids=move)[0].detach().cpu().numpy()
            for features, species, move in (
                (f0a, s0a, m0a),
                (f0b, s0b, m0b),
                (f1a, s1a, m1a),
                (f1b, s1b, m1b),
            )
        ]
    return {
        "outputs": {key: value[0].detach().cpu().numpy() for key, value in outputs.items()},
        "state_embedding": state_embedding,
        "action_embeddings": action_embeddings,
        "predicted_utility": float(_predicted_utility(outputs, 0, transition.agent_side)),
    }


def _candidate_rows(
    source_hash: str,
    *,
    samples: Sequence[ForkSample],
    transitions: Sequence[DenseDecisionTransition],
    opponent_policy_id: str | None,
    max_candidates: int,
) -> tuple[list[dict[str, Any]], ForkSample | None]:
    rows: list[dict[str, Any]] = []
    if transitions:
        filtered = [
            row for row in transitions
            if row.source_state_hash == source_hash
            and (opponent_policy_id is None or str(row.opponent_policy_id) == str(opponent_policy_id))
        ]
        grouped: dict[tuple[str, str], list[DenseDecisionTransition]] = defaultdict(list)
        for row in filtered:
            grouped[(str(row.opponent_policy_id), _seed_key(row.future_seed))].append(row)
        if grouped:
            selected = max(grouped.values(), key=lambda value: len(value))
            seen: set[tuple[int, int, str]] = set()
            for row in selected:
                key = _candidate_key(row.agent_candidate)
                if key in seen:
                    continue
                seen.add(key)
                rows.append({"candidate": row.agent_candidate, "opponent": row.opponent_candidate, "seed": row.future_seed, "policy": row.opponent_policy_id, "sample": None})
    else:
        filtered_samples = [
            row for row in samples
            if row.source_state_hash == source_hash
            and row.candidate is not None
            and (opponent_policy_id is None or str(row.opponent_policy_id) == str(opponent_policy_id))
        ]
        grouped_samples: dict[tuple[str, str], list[ForkSample]] = defaultdict(list)
        for row in filtered_samples:
            grouped_samples[(str(row.opponent_policy_id), _seed_key(row.prng_seed))].append(row)
        if grouped_samples:
            selected = max(grouped_samples.values(), key=lambda value: len(value))
            seen = set()
            for row in selected:
                assert row.candidate is not None
                key = _candidate_key(row.candidate)
                if key in seen:
                    continue
                seen.add(key)
                rows.append({"candidate": row.candidate, "opponent": None, "seed": row.prng_seed, "policy": row.opponent_policy_id, "sample": row})
    rows.sort(key=lambda value: _candidate_key(value["candidate"]))
    if max_candidates > 0:
        rows = rows[:max_candidates]
    representative = next((row.get("sample") for row in rows if row.get("sample") is not None), None)
    return rows, representative


def _rank_summary(values: Sequence[tuple[tuple[int, int, str], float]]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "selected": None, "order": [], "spearman": None}
    ordered = sorted(values, key=lambda item: (-float(item[1]), item[0]))
    return {
        "count": len(values),
        "selected": list(ordered[0][0]),
        "order": [list(item[0]) for item in ordered],
    }


def _target_mirror_view(target: Mapping[str, Any]) -> Any:
    # ``_normal_target_view`` sorts entity IDs after the explicit side swap;
    # comparing raw entity-list positions would manufacture false mismatches
    # because Showdown serializes p1/p2 rosters in physical order.
    return _normal_target_view(target, swap_sides=True)


def _event_difference(original: Mapping[str, Any], mirrored: Mapping[str, Any]) -> dict[str, Any]:
    left = [
        normalize_split_event_line(swap_side_identifier(str(value)))
        for value in (original.get("event_lines") or [])
        if not str(value).startswith("|t:|")
    ]
    right = [
        normalize_split_event_line(str(value))
        for value in (mirrored.get("event_lines") or [])
        if not str(value).startswith("|t:|")
    ]
    split_markers = sum(
        normalize_split_event_line(str(value)) == "|split|<side>"
        for value in (*list(original.get("event_lines") or []), *list(mirrored.get("event_lines") or []))
    )
    first_difference = None
    for index, (left_value, right_value) in enumerate(zip(left, right)):
        if left_value != right_value:
            first_difference = {
                "path": f"/{index}",
                "left": left_value,
                "right": right_value,
            }
            break
    if first_difference is None and len(left) != len(right):
        index = min(len(left), len(right))
        first_difference = {
            "path": f"/{index}",
            "left": left[index] if index < len(left) else None,
            "right": right[index] if index < len(right) else None,
            "left_length": len(left),
            "right_length": len(right),
        }
    return {
        "equal_after_explicit_map": left == right,
        "left_length": len(left),
        "right_length": len(right),
        "normalizations": {
            "split_side_markers": int(split_markers),
            "note": "Showdown viewer-only |split|p1/p2 labels are canonicalized to |split|<side>",
        },
        "first_difference": first_difference,
    }


def _target_or_rng_difference(
    *,
    target_difference: Mapping[str, Any] | None,
    event_difference: Mapping[str, Any] | None,
    boundary_equal: bool,
    prng_values: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Return the first actionable mirror divergence in transition order.

    Target semantics are checked after entity/side normalization.  Event
    lines, comparable decision boundary, and PRNG state are kept separate so
    a report can distinguish a real mechanics mismatch from bookkeeping or
    RNG-path drift.
    """

    if target_difference:
        return {"kind": "derived_target", **dict(target_difference)}
    if event_difference and not bool(event_difference.get("equal_after_explicit_map")):
        return {
            "kind": "event_trace",
            "first_difference": event_difference.get("first_difference"),
        }
    if not boundary_equal:
        return {"kind": "decision_boundary", "first_difference": "after_boundary"}
    for key in (
        "prng_seed_before_original",
        "prng_seed_before_mirrored",
        "prng_seed_after_original",
        "prng_seed_after_mirrored",
    ):
        # The caller supplies the four values with an explicit pairwise
        # comparison below; this branch is retained for a stable schema when
        # future callers omit one of the values.
        if key not in prng_values:
            return {"kind": "prng", "first_difference": key}
    if prng_values.get("prng_seed_before_original") != prng_values.get("prng_seed_before_mirrored"):
        return {
            "kind": "prng",
            "phase": "before",
            "left": prng_values.get("prng_seed_before_original"),
            "right": prng_values.get("prng_seed_before_mirrored"),
        }
    if prng_values.get("prng_seed_after_original") != prng_values.get("prng_seed_after_mirrored"):
        return {
            "kind": "prng",
            "phase": "after",
            "left": prng_values.get("prng_seed_after_original"),
            "right": prng_values.get("prng_seed_after_mirrored"),
        }
    return None


def _load_inputs(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, CounterfactualSource], list[ForkSample], list[DenseDecisionTransition]]:
    if bool(args.forks) == bool(args.artifact):
        raise SystemExit("provide exactly one of --forks or --artifact")
    if args.forks:
        samples = load_jsonl(args.forks)
        pin = SimulatorPin.from_file(args.pin)
        assert_artifact_simulator_pin(samples, pin)
        return {"kind": "forks", "path": args.forks, "pin": pin}, _source_map(samples), samples, []
    manifest, sources, transitions = load_dense_artifact(args.artifact)
    return {"kind": "dense_artifact", "path": args.artifact, "manifest": manifest, "pin": None}, sources, [], transitions


def _diagnosis(source_results: Sequence[Mapping[str, Any]]) -> str:
    if not source_results:
        return "inconclusive_no_sources"
    packet = [row for row in source_results if not row.get("packet", {}).get("mirror_packet_equal", False)]
    semantic = [row for row in source_results if not row.get("semantic_action", {}).get("all_equal_after_explicit_map", False)]
    prediction = [row for row in source_results if not row.get("prediction", {}).get("all_heads_equal", False)]
    target = [row for row in source_results if not row.get("target", {}).get("all_equal_after_explicit_map", False)]
    utility = [row for row in source_results if not row.get("utility", {}).get("all_equal_after_explicit_map", False)]
    if packet or semantic:
        return "mirror_transform_or_production_normalization"
    if prediction:
        return "model_preprocessing_or_learned_orientation_dependence"
    # A seeded equal-speed shuffle can legitimately select a different
    # physical action after a side swap.  Keep that simulator-path diagnosis
    # distinct from a genuine utility/target normalization defect.  The
    # candidate-level target rows carry the tie classification; utility rows
    # are joined by their canonical learner choice.
    expected_tie_choices = {
        str(candidate.get("agent_choice"))
        for row in source_results
        for candidate in (row.get("target", {}).get("candidates") or [])
        if not bool(candidate.get("equal_after_explicit_map"))
        and bool(candidate.get("expected_simulator_tie_path"))
    }
    unexpected_target = [
        candidate
        for row in source_results
        for candidate in (row.get("target", {}).get("candidates") or [])
        if not bool(candidate.get("equal_after_explicit_map"))
        and not bool(candidate.get("expected_simulator_tie_path"))
    ]
    unexpected_utility = [
        candidate
        for row in source_results
        for candidate in (row.get("utility", {}).get("candidates") or [])
        if not bool(candidate.get("equal_after_explicit_map"))
        and str(candidate.get("agent_choice")) not in expected_tie_choices
    ]
    if (target or utility) and expected_tie_choices and not unexpected_target and not unexpected_utility:
        return "simulator_equal_speed_tie_path"
    if utility:
        return "utility_mirror_mismatch"
    if target:
        return "simulator_path_asymmetry_or_target_boundary_difference"
    return "mirror_end_to_end_pass"


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    inputs, sources, samples, transitions = _load_inputs(args)
    selection_metadata: dict[str, Any]
    if args.source_hash:
        exact = [source for source in sources.values() if source.source_state_hash == args.source_hash]
        if not exact:
            raise SystemExit(f"source hash not found: {args.source_hash}")
        selected = exact
        selection_metadata = {
            "mode": "exact_source",
            "source_hash": args.source_hash,
            "requested": 1,
            "selected": len(selected),
            "selected_source_hashes": [source.source_state_hash for source in selected],
        }
    elif args.stratified:
        selected, selection_metadata = _stratified_source_selection(
            sources,
            transitions,
            limit=max(1, int(args.source_count)),
            seed=int(args.selection_seed),
        )
    else:
        selected = [
            source
            for source in sources.values()
            if str(source.source_state_hash).startswith(str(args.source_prefix))
        ]
        if not selected:
            selected = sorted(
                sources.values(), key=lambda source: source.source_state_hash
            )[: max(1, int(args.source_count))]
        else:
            selected = selected[: max(1, int(args.source_count))]
        selection_metadata = {
            "mode": "prefix_or_sorted",
            "prefix": args.source_prefix,
            "requested": int(args.source_count),
            "selected": len(selected),
            "selected_source_hashes": [source.source_state_hash for source in selected],
        }
    if not selected:
        raise SystemExit("no self-contained source snapshots selected")
    transitions_by_source: dict[str, list[DenseDecisionTransition]] = defaultdict(list)
    for transition in transitions:
        transitions_by_source[transition.source_state_hash].append(transition)
    selected_features_by_hash = {
        source.source_state_hash: sorted(
            _source_selection_features(source, transitions_by_source)
        )
        for source in selected
    }
    contracts = [source.feature_contract for source in selected if source.feature_contract]
    feature_contract = dict(contracts[0]) if contracts else {}
    # ``semantic_candidate_from_flat`` expects the normalized field tables
    # (species/move/ability/item), not the on-disk wrapper containing a
    # top-level ``fields`` key.  Loading through the shared helper keeps the
    # audit's categorical IDs identical to production dense training.
    typed_tables = load_typed_vocab(str(args.typed_vocab))
    typed_hash = vocab_fingerprint(args.typed_vocab)
    registry = PolicyRegistry.from_file(args.policy_registry, root=ROOT, require_files=True)
    meta_db = MetaDatabase(live_fetch=False)
    model_entries = []
    for path in args.checkpoint:
        model, payload = _model_from_checkpoint(path, device=args.device)
        model.eval()
        model_entries.append((str(path), model, payload))
    pin = inputs.get("pin")
    if pin is None:
        manifest = inputs.get("manifest") or {}
        pin_path = Path(str(manifest.get("simulator_pin") or args.pin)).resolve()
        pin = SimulatorPin.from_file(pin_path)
    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    with ShowdownBattleBridge(simulator_root=args.simulator_root) as bridge:
        for source in selected:
            try:
                original_current = _rebuild_source(
                    bridge,
                    source,
                    typed_vocab=args.typed_vocab,
                    feature_contract=feature_contract,
                    meta_db=meta_db,
                )
                mirrored = mirror_source(
                    source,
                    bridge=bridge,
                    typed_vocab=args.typed_vocab,
                    feature_contract=feature_contract,
                    meta_db=meta_db,
                )
                packet_original = _packet(original_current)
                packet_mirrored = _packet(mirrored)
                source_result: dict[str, Any] = {
                    "source_state_hash": source.source_state_hash,
                    "source_state_id": source.source_state_id,
                    "agent_side_original": source.agent_side,
                    "agent_side_mirrored": mirrored.agent_side,
                    "family_id": _source_family_id(source),
                    "selection_features": selected_features_by_hash.get(
                        source.source_state_hash, []
                    ),
                    "packet": {
                        "stored_original_equals_rebuilt": _packet(source) == packet_original,
                        "mirror_packet_equal": packet_original == packet_mirrored,
                        "first_difference": _first_difference(packet_original, packet_mirrored),
                    },
                    "simulator": {
                        "active_speed_ties_original": _active_speed_ties(
                            original_current.snapshot
                        ),
                        "active_speed_ties_mirrored": _active_speed_ties(
                            mirrored.snapshot
                        ),
                    },
                    "semantic_action": {"candidates": [], "all_equal_after_explicit_map": True},
                    "target": {"candidates": [], "all_equal_after_explicit_map": True},
                    "utility": {"candidates": [], "all_equal_after_explicit_map": True},
                    "prediction": {"candidates": [], "all_heads_equal": True},
                    "ranking": {},
                }
                candidate_rows, representative = _candidate_rows(
                    source.source_state_hash,
                    samples=samples,
                    transitions=transitions,
                    opponent_policy_id=args.opponent_policy,
                    max_candidates=args.max_candidates,
                )
                if not candidate_rows:
                    raise ValueError("no candidate rows for selected source")
                original_request = None
                bridge.restore(source.snapshot)
                original_request = bridge.request()
                opponent_choice: str | None = None
                if representative is not None:
                    callback_bundle = _callbacks(
                        bridge=bridge,
                        sample=representative,
                        registry=registry,
                        typed_vocab=args.typed_vocab,
                        feature_contract=feature_contract,
                        meta_db=meta_db,
                        policy_device=args.policy_device,
                        adapter_cache={},
                    )
                    _callback_reset(callback_bundle)
                    opponent_choice = str(callback_bundle[1](original_request) or "pass")
                elif candidate_rows[0].get("opponent") is not None:
                    opponent_choice = str(candidate_rows[0]["opponent"].choice)
                if not opponent_choice:
                    raise ValueError("could not resolve representative opponent choice")
                source_result["representative_opponent_side"] = (
                    "p2" if original_current.agent_side == "p1" else "p1"
                )
                source_result["representative_opponent_choice"] = opponent_choice
                ranking_original: dict[tuple[int, int, str], list[float]] = defaultdict(list)
                ranking_mirrored: dict[tuple[int, int, str], list[float]] = defaultdict(list)
                candidate_details: list[dict[str, Any]] = []
                for row in candidate_rows:
                    candidate = row["candidate"]
                    future_seed = row["seed"]
                    agent_choice = str(candidate.choice)
                    original_transition, original_commit = _make_transition(
                        bridge,
                        source=original_current,
                        agent_choice=agent_choice,
                        opponent_choice=opponent_choice,
                        opponent_policy_id=str(row["policy"]),
                        future_seed=future_seed,
                        feature_contract=feature_contract,
                        typed_vocab_tables=typed_tables,
                        typed_vocab_hash=typed_hash,
                        simulator_pin=pin,
                        max_auto_steps=args.max_auto_steps,
                    )
                    mirrored_transition, mirrored_commit = _make_transition(
                        bridge,
                        source=mirrored,
                        agent_choice=agent_choice,
                        opponent_choice=opponent_choice,
                        opponent_policy_id=str(row["policy"]),
                        future_seed=future_seed,
                        feature_contract=feature_contract,
                        typed_vocab_tables=typed_tables,
                        typed_vocab_hash=typed_hash,
                        simulator_pin=pin,
                        max_auto_steps=args.max_auto_steps,
                    )
                    original_semantic = _physical_action_payload(
                        original_commit["before_snapshot"],
                        side=original_current.agent_side,
                        candidate=original_transition.agent_candidate,
                        semantic=original_transition.agent_semantic or {},
                    )
                    mirrored_semantic = _physical_action_payload(
                        mirrored_commit["before_snapshot"],
                        side=mirrored.agent_side,
                        candidate=mirrored_transition.agent_candidate,
                        semantic=mirrored_transition.agent_semantic or {},
                    )
                    original_opponent_side = "p2" if original_current.agent_side == "p1" else "p1"
                    mirrored_opponent_side = "p2" if mirrored.agent_side == "p1" else "p1"
                    original_opponent_semantic = _physical_action_payload(
                        original_commit["before_snapshot"],
                        side=original_opponent_side,
                        candidate=original_transition.opponent_candidate,
                        semantic=original_transition.opponent_semantic or {},
                    )
                    mirrored_opponent_semantic = _physical_action_payload(
                        mirrored_commit["before_snapshot"],
                        side=mirrored_opponent_side,
                        candidate=mirrored_transition.opponent_candidate,
                        semantic=mirrored_transition.opponent_semantic or {},
                    )
                    agent_semantic_check = _semantic_mirror_check(original_semantic, mirrored_semantic)
                    opponent_semantic_check = _semantic_mirror_check(
                        original_opponent_semantic, mirrored_opponent_semantic
                    )
                    semantic_check = {
                        "equal_after_explicit_map": bool(
                            agent_semantic_check["equal_after_explicit_map"]
                            and opponent_semantic_check["equal_after_explicit_map"]
                            and original_transition.agent_candidate.action_pair
                            == mirrored_transition.agent_candidate.action_pair
                            and original_transition.opponent_candidate.action_pair
                            == mirrored_transition.opponent_candidate.action_pair
                        ),
                        "first_difference": (
                            agent_semantic_check.get("first_difference")
                            or opponent_semantic_check.get("first_difference")
                            or (
                                "agent_canonical_action"
                                if original_transition.agent_candidate.action_pair
                                != mirrored_transition.agent_candidate.action_pair
                                else None
                            )
                            or (
                                "opponent_canonical_action"
                                if original_transition.opponent_candidate.action_pair
                                != mirrored_transition.opponent_candidate.action_pair
                                else None
                            )
                        ),
                    }
                    source_result["semantic_action"]["candidates"].append({
                        "agent_choice": agent_choice,
                        "opponent_choice": opponent_choice,
                        "canonical_original": list(original_transition.agent_candidate.action_pair),
                        "canonical_mirrored": list(mirrored_transition.agent_candidate.action_pair),
                        "canonical_equal": original_transition.agent_candidate.action_pair == mirrored_transition.agent_candidate.action_pair,
                        "opponent_canonical_original": list(original_transition.opponent_candidate.action_pair),
                        "opponent_canonical_mirrored": list(mirrored_transition.opponent_candidate.action_pair),
                        "opponent_canonical_equal": original_transition.opponent_candidate.action_pair == mirrored_transition.opponent_candidate.action_pair,
                        "agent": {
                            "original": original_semantic,
                            "mirrored": mirrored_semantic,
                            **agent_semantic_check,
                        },
                        "opponent": {
                            "original": original_opponent_semantic,
                            "mirrored": mirrored_opponent_semantic,
                            **opponent_semantic_check,
                        },
                        # Legacy aliases retain the previous report shape for
                        # tactical-audit consumers; they refer to the learner
                        # action and are now supplemented by the opponent row.
                        "original": original_semantic,
                        "mirrored": mirrored_semantic,
                        **semantic_check,
                    })
                    if not semantic_check["equal_after_explicit_map"]:
                        source_result["semantic_action"]["all_equal_after_explicit_map"] = False
                    original_target_view = _target_mirror_view(original_transition.target)
                    mirrored_target_view = _normal_target_view(mirrored_transition.target, swap_sides=False)
                    target_difference = _first_difference(original_target_view, mirrored_target_view)
                    target_check = {
                        "equal_after_explicit_map": target_difference is None,
                        "first_difference": target_difference,
                    }
                    event_check = _event_difference(original_transition.target, mirrored_transition.target)
                    target_row = {
                        "agent_choice": agent_choice,
                        "original_after_state_hash": original_transition.after_state_hash,
                        "mirrored_after_state_hash": mirrored_transition.after_state_hash,
                        "equal_after_explicit_map": target_check["equal_after_explicit_map"],
                        "first_difference": target_check["first_difference"],
                        "event_trace": event_check,
                        "after_boundary_equal": original_transition.after_boundary == mirrored_transition.after_boundary,
                        "prng_seed_before_original": original_commit["before_snapshot"].get("prngSeed"),
                        "prng_seed_before_mirrored": mirrored_commit["before_snapshot"].get("prngSeed"),
                        "prng_seed_after_original": original_commit["after_snapshot"].get("prngSeed"),
                        "prng_seed_after_mirrored": mirrored_commit["after_snapshot"].get("prngSeed"),
                        "original_empirical_utility": _empirical_utility(original_transition),
                        "mirrored_empirical_utility": _empirical_utility(mirrored_transition),
                        "opponent_choice": opponent_choice,
                    }
                    utility_difference = abs(
                        float(target_row["original_empirical_utility"])
                        - float(target_row["mirrored_empirical_utility"])
                    )
                    target_row["empirical_utility_abs_diff"] = utility_difference
                    target_row["empirical_utility_equal_after_map"] = utility_difference <= args.tolerance
                    source_result["utility"]["candidates"].append(
                        {
                            "agent_choice": agent_choice,
                            "original": target_row["original_empirical_utility"],
                            "mirrored": target_row["mirrored_empirical_utility"],
                            "abs_diff": utility_difference,
                            "equal_after_explicit_map": target_row["empirical_utility_equal_after_map"],
                        }
                    )
                    if not target_row["empirical_utility_equal_after_map"]:
                        source_result["utility"]["all_equal_after_explicit_map"] = False
                    target_row["first_divergence"] = _target_or_rng_difference(
                        target_difference=target_difference,
                        event_difference=event_check,
                        boundary_equal=target_row["after_boundary_equal"],
                        prng_values=target_row,
                    )
                    target_row["speed_tie_sensitive"] = bool(
                        source_result["simulator"]["active_speed_ties_original"]
                    )
                    target_row["expected_simulator_tie_path"] = bool(
                        target_row["first_divergence"]
                        and target_row["speed_tie_sensitive"]
                    )
                    source_result["target"]["candidates"].append(target_row)
                    if not target_check["equal_after_explicit_map"]:
                        source_result["target"]["all_equal_after_explicit_map"] = False
                    model_rows: list[dict[str, Any]] = []
                    for checkpoint, model, payload in model_entries:
                        with torch.no_grad():
                            left = _model_inputs(model, original_transition, original_current, device=args.device)
                            right = _model_inputs(model, mirrored_transition, mirrored, device=args.device)
                        head_diffs = {
                            key: _array_diff(left["outputs"][key], right["outputs"][key])
                            for key in sorted(left["outputs"])
                        }
                        embeddings = {
                            "state": _array_diff(left["state_embedding"], right["state_embedding"]),
                            "actions": [
                                _array_diff(a, b)
                                for a, b in zip(left["action_embeddings"], right["action_embeddings"])
                            ],
                        }
                        heads_equal = all(
                            bool(value.get("shape_equal")) and float((value.get("stats") or {}).get("max_abs") or 0.0) <= args.tolerance
                            for value in head_diffs.values()
                        )
                        model_rows.append({
                            "checkpoint": checkpoint,
                            "checkpoint_sha256": _sha256(Path(checkpoint)),
                            "predicted_utility_original": left["predicted_utility"],
                            "predicted_utility_mirrored": right["predicted_utility"],
                            "predicted_utility_abs_diff": abs(left["predicted_utility"] - right["predicted_utility"]),
                            "heads": head_diffs,
                            "embeddings": embeddings,
                            "heads_equal": heads_equal,
                        })
                        if not heads_equal:
                            source_result["prediction"]["all_heads_equal"] = False
                        ranking_original[_candidate_key(original_transition.agent_candidate)].append(left["predicted_utility"])
                        ranking_mirrored[_candidate_key(mirrored_transition.agent_candidate)].append(right["predicted_utility"])
                    candidate_details.append({
                        "agent_choice": agent_choice,
                        "canonical_action": list(original_transition.agent_candidate.action_pair),
                        "models": model_rows,
                        "empirical_utility_original": _empirical_utility(original_transition),
                        "empirical_utility_mirrored": _empirical_utility(mirrored_transition),
                    })
                source_result["prediction"]["candidates"] = candidate_details
                source_result["prediction"]["max_predicted_utility_abs_diff"] = max(
                    (float(model.get("predicted_utility_abs_diff") or 0.0) for row in candidate_details for model in row["models"]),
                    default=0.0,
                )
                source_result["target"]["first_divergence"] = next(
                    (
                        row.get("first_divergence")
                        for row in source_result["target"]["candidates"]
                        if row.get("first_divergence") is not None
                    ),
                    None,
                )
                ensemble_original = [
                    (key, float(np.mean(values))) for key, values in ranking_original.items()
                ]
                ensemble_mirrored = [
                    (key, float(np.mean(values))) for key, values in ranking_mirrored.items()
                ]
                rank_left = _rank_summary(ensemble_original)
                rank_right = _rank_summary(ensemble_mirrored)
                source_result["ranking"] = {
                    "explicit_mirror_map": "agent-relative canonical action identity is unchanged; physical IDs are side-swapped",
                    "ensemble_checkpoints": [entry[0] for entry in model_entries],
                    "original": rank_left,
                    "mirrored": rank_right,
                    "selected_action_equal_after_map": rank_left.get("selected") == rank_right.get("selected"),
                    "order_equal_after_map": rank_left.get("order") == rank_right.get("order"),
                }
                results.append(source_result)
                print(f"[dense-mirror] audited {source.source_state_hash[:12]} candidates={len(candidate_rows)}", flush=True)
            except Exception as exc:
                failures.append({"source_state_hash": source.source_state_hash, "error": repr(exc)})
    mirror_failures = sum(not bool(row.get("packet", {}).get("mirror_packet_equal")) for row in results)
    semantic_failures = sum(not bool(row.get("semantic_action", {}).get("all_equal_after_explicit_map")) for row in results)
    target_failures = sum(not bool(row.get("target", {}).get("all_equal_after_explicit_map")) for row in results)
    utility_failures = sum(not bool(row.get("utility", {}).get("all_equal_after_explicit_map")) for row in results)
    failed_target_rows = [
        (row, target)
        for row in results
        for target in (row.get("target", {}).get("candidates") or [])
        if not bool(target.get("equal_after_explicit_map"))
    ]
    expected_tie_target_failures = sum(
        bool(target.get("expected_simulator_tie_path"))
        for _row, target in failed_target_rows
    )
    unexpected_target_failures = sum(
        not bool(target.get("expected_simulator_tie_path"))
        for _row, target in failed_target_rows
    )
    failed_utility_rows = [
        (row, target)
        for row in results
        for target in (row.get("target", {}).get("candidates") or [])
        if not bool(target.get("empirical_utility_equal_after_map"))
    ]
    expected_tie_utility_failures = sum(
        bool(target.get("expected_simulator_tie_path"))
        for _row, target in failed_utility_rows
    )
    unexpected_utility_failures = sum(
        not bool(target.get("expected_simulator_tie_path"))
        for _row, target in failed_utility_rows
    )
    prediction_failures = sum(not bool(row.get("prediction", {}).get("all_heads_equal")) for row in results)
    return {
        "schema_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "audit": "dense_end_to_end_mirror",
        "inputs": {
            "kind": inputs["kind"],
            "path": str(inputs["path"]),
            "path_sha256": (
                _sha256(Path(inputs["path"]))
                if Path(inputs["path"]).is_file()
                else _sha256(Path(inputs["path"]) / "manifest.json")
                if (Path(inputs["path"]) / "manifest.json").is_file()
                else None
            ),
            "source_prefix": args.source_prefix,
            "source_hash": args.source_hash,
            "source_count": len(selected),
            "selection": selection_metadata,
            "max_candidates": args.max_candidates,
            "opponent_policy": args.opponent_policy,
        },
        "simulator": {
            "root": str(args.simulator_root),
            "commit": pin.commit,
            "dist_sha256": pin.dist_sha256,
        },
        "typed_vocab": {"path": str(args.typed_vocab), "sha256": typed_hash},
        "checkpoints": [
            {"path": path, "sha256": _sha256(Path(path)), "seed": payload.get("seed"), "encoder_kind": payload.get("encoder_kind"), "encoder_mode": payload.get("encoder_mode")}
            for path, _model, payload in model_entries
        ],
        "summary": {
            "sources_selected": len(selected),
            "sources_audited": len(results),
            "failures": len(failures),
            "packet_mirror_failures": mirror_failures,
            "semantic_action_failures": semantic_failures,
            "target_mirror_failures": target_failures,
            "utility_mirror_failures": utility_failures,
            "expected_tie_target_failures": expected_tie_target_failures,
            "unexpected_target_failures": unexpected_target_failures,
            "expected_tie_utility_failures": expected_tie_utility_failures,
            "unexpected_utility_failures": unexpected_utility_failures,
            "speed_tie_sensitive_sources": sum(
                bool((row.get("simulator") or {}).get("active_speed_ties_original"))
                for row in results
            ),
            "expected_simulator_tie_path_divergences": sum(
                bool(target.get("expected_simulator_tie_path"))
                for row in results
                for target in (row.get("target", {}).get("candidates") or [])
            ),
            "prediction_failures": prediction_failures,
            "ranking_selected_mismatches": sum(not bool(row.get("ranking", {}).get("selected_action_equal_after_map")) for row in results),
            "ranking_order_mismatches": sum(not bool(row.get("ranking", {}).get("order_equal_after_map")) for row in results),
            "strict_mirror_pass": all(
                value == 0
                for value in (
                    mirror_failures,
                    semantic_failures,
                    target_failures,
                    utility_failures,
                    prediction_failures,
                )
            ) and all(
                bool(row.get("ranking", {}).get("selected_action_equal_after_map"))
                and bool(row.get("ranking", {}).get("order_equal_after_map"))
                for row in results
            ),
            "non_tie_mirror_pass": all(
                value == 0
                for value in (
                    mirror_failures,
                    semantic_failures,
                    unexpected_target_failures,
                    unexpected_utility_failures,
                    prediction_failures,
                )
            ) and all(
                bool(row.get("ranking", {}).get("selected_action_equal_after_map"))
                and bool(row.get("ranking", {}).get("order_equal_after_map"))
                for row in results
            ),
            "selection": selection_metadata,
            "selection_feature_coverage": {
                feature: sum(
                    feature in set(row.get("selection_features") or [])
                    for row in results
                )
                for feature in sorted(
                    {
                        feature
                        for row in results
                        for feature in (row.get("selection_features") or [])
                    }
                )
            },
        },
        "results": results,
        "failures": failures,
        "diagnosis": _diagnosis(results),
        "promotion": "diagnostic_only; sealed_holdout_reranking_and_live_play_remain_disconnected",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument("--forks", type=Path, help="Self-contained ForkSample JSONL artifact")
    group.add_argument("--artifact", type=Path, help="Dense artifact directory with sources/transitions")
    parser.add_argument("--typed-vocab", type=Path, required=True)
    parser.add_argument("--policy-registry", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--simulator-root", type=Path, default=Path("..") / "pokemon-showdown")
    parser.add_argument("--pin", type=Path, default=Path("config/simulator/pokemon_showdown.json"))
    parser.add_argument("--source-prefix", default="09bdb1a", help="Preferred source hash prefix; falls back to deterministic sources")
    parser.add_argument("--source-hash", default=None, help="Exact source hash to audit")
    parser.add_argument("--source-count", type=int, default=1)
    parser.add_argument(
        "--stratified",
        action="store_true",
        help="select a deterministic family/orientation/request/endgame/target coverage screen",
    )
    parser.add_argument(
        "--selection-seed",
        type=int,
        default=0,
        help="stable tie-break seed for --stratified source selection",
    )
    parser.add_argument("--max-candidates", type=int, default=8)
    parser.add_argument("--opponent-policy", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--policy-device", default="cpu")
    parser.add_argument("--max-auto-steps", type=int, default=8)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.forks is None and args.artifact is None:
        parser.error("provide --forks or --artifact")
    if args.source_count <= 0 or args.max_candidates <= 0 or args.max_auto_steps < 0 or args.tolerance < 0:
        parser.error("source-count/max-candidates must be positive; max-auto-steps/tolerance must be non-negative")
    args.typed_vocab = args.typed_vocab.resolve()
    args.policy_registry = args.policy_registry.resolve()
    args.checkpoint = [path.resolve() for path in args.checkpoint]
    args.simulator_root = args.simulator_root.resolve()
    args.pin = args.pin.resolve()
    args.out = args.out.resolve()
    for path in [args.typed_vocab, args.policy_registry, args.pin, *args.checkpoint]:
        if not path.is_file():
            parser.error(f"required file not found: {path}")
    if args.forks is not None:
        args.forks = args.forks.resolve()
        if not args.forks.is_file():
            parser.error(f"forks file not found: {args.forks}")
    if args.artifact is not None:
        args.artifact = args.artifact.resolve()
        if not (args.artifact / "manifest.json").is_file():
            parser.error(f"dense artifact manifest not found: {args.artifact / 'manifest.json'}")
    report = build_report(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "summary": report["summary"], "diagnosis": report["diagnosis"]}, indent=2))
    if report["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
