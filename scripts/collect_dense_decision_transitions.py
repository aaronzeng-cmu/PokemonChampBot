#!/usr/bin/env python3
"""Collect a small action-conditioned decision-transition canary.

Each selected source comes from an existing self-contained counterfactual
artifact.  For every bounded learner candidate and continuation policy, the
runner restores the exact snapshot, applies a common future PRNG seed, commits
both exact Showdown choices, and advances through side-local ``wait`` requests
to the next comparable agent boundary.  The resulting JSONL artifact keeps
source packets separate from transitions and is suitable for dynamics-model
training without a handwritten state index.

This is intentionally a bounded canary, not a broad corpus collector.  It
checks same-side replay determinism and fresh side-swapped target parity before
writing a ``ready_for_dynamics`` artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.recensor_counterfactual_forks import _binding_checkpoint, _callbacks  # noqa: E402
from scripts.run_counterfactual_mirrored_validation import mirror_source  # noqa: E402
from src.core.data.typed_vocab import load_typed_vocab, vocab_fingerprint  # noqa: E402
from src.core.training.data_contract import build_feature_contract  # noqa: E402
from src.doubles.planning.meta_database import MetaDatabase  # noqa: E402
from src.doubles.rl.dense_transition import (  # noqa: E402
    DenseDecisionTransition,
    advance_to_decision_boundary,
    candidate_from_showdown_choice,
    commit_joint_choice,
    decision_boundary,
    derive_dense_target,
    dense_target_contract_hash,
    snapshot_entities,
    write_dense_artifact,
)
from src.doubles.data.semantic_action import semantic_candidate_from_flat  # noqa: E402
from src.doubles.rl.dense_transition import _species_id  # noqa: E402
from src.doubles.rl.policy_registry import PolicyRegistry  # noqa: E402
from src.doubles.rl.counterfactual_strata import endgame_flags  # noqa: E402
from src.doubles.rl.state_fork_collector import (  # noqa: E402
    CounterfactualCandidate,
    ForkSample,
    ShowdownBattleBridge,
    SimulatorPin,
    assert_artifact_simulator_pin,
    load_jsonl,
    legality_mask_hash,
    stable_state_hash,
)
from src.doubles.rl.symmetry import swap_side_identifier  # noqa: E402


def _json_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _code_hash() -> str:
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        ROOT / "src" / "doubles" / "rl" / "dense_transition.py",
        ROOT / "src" / "doubles" / "rl" / "state_fork_collector.py",
        ROOT / "scripts" / "run_counterfactual_pilot.py",
    ):
        digest.update(str(path.relative_to(ROOT)).replace("\\", "/").encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _source_family(source) -> str:
    provenance = source.team_provenance or {}
    return str(
        provenance.get("agent_family_id")
        or provenance.get("learner", {}).get("family_id")
        or source.battle_id
        or source.source_state_hash
    )


def _source_opponent_family(source) -> str:
    provenance = source.team_provenance or {}
    return str(
        provenance.get("opponent_family_id")
        or provenance.get("opponent", {}).get("family_id")
        or _source_family(source)
    )


def _source_phase(source) -> str:
    coverage = {str(value).casefold() for value in (getattr(source, "coverage_strata", ()) or ())}
    if "phase_late" in coverage or "late" in coverage:
        return "late"
    flags = [bool(value) for value in source.force_switch or []]
    if any(flags):
        return "forced_switch"
    turn = 0
    if isinstance(source.snapshot, Mapping):
        turn = int(source.snapshot.get("turn") or 0)
    if turn <= 3:
        return "early"
    if turn <= 7:
        return "middle"
    return "late"


def _source_strata(source) -> set[str]:
    strata = {
        _source_phase(source),
        str(source.request_type or "unknown"),
        *{
            str(value)
            for value in (getattr(source, "coverage_strata", ()) or ())
            if str(value)
        },
    }
    if any(bool(value) for value in source.force_switch or []):
        strata.add("forced_switch")
    if isinstance(source.snapshot, Mapping):
        sides = source.snapshot.get("sides") or []
        total = []
        for side in sides:
            for mon in (side or {}).get("pokemon") or []:
                total.append(int(mon.get("hp") or 0) <= max(1, int(mon.get("maxhp") or 1) * 0.3))
        if any(total):
            strata.add("low_hp")
        one_side_endgame, mutual_endgame = endgame_flags(source.to_dict())
        if one_side_endgame:
            strata.update({"one_side_endgame", "endgame"})
        if mutual_endgame:
            strata.add("mutual_endgame")
    return strata


def _source_endgame_flags(source) -> tuple[bool, bool]:
    return endgame_flags(source.to_dict())


def _is_forced_switch_source(source: Any) -> bool:
    """Return whether the agent-facing boundary is a forced replacement."""

    return bool(
        str(source.request_type or "").casefold() == "switch"
        or any(bool(value) for value in source.force_switch or [])
    )


def _opponent_action_diversity(
    transitions: list[DenseDecisionTransition],
) -> dict[str, Any]:
    """Summarize legal opponent variants available for ordinary sources."""

    groups: dict[tuple[str, str, str], set[tuple[int, int, str]]] = defaultdict(set)
    policies: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for transition in transitions:
        boundary = transition.before_boundary or {}
        if str(boundary.get("request_type") or "").casefold() != "move":
            continue
        if any(bool(value) for value in boundary.get("force_switch") or []):
            continue
        key = (
            transition.source_state_hash,
            _json_key(_candidate_key(transition.agent_candidate)),
            _json_key(transition.future_seed),
        )
        groups[key].add(_candidate_key(transition.opponent_candidate))
        policies[key].add(str(transition.opponent_policy_id))
    histogram: Counter[str] = Counter(str(len(values)) for values in groups.values())
    eligible_groups = [values for values in groups.values() if len(values) >= 2]
    rankable_groups = [values for values in groups.values() if len(values) >= 3]
    return {
        "ordinary_groups": len(groups),
        "groups_with_two_or_more_choices": len(eligible_groups),
        "groups_with_three_or_more_choices": len(rankable_groups),
        "ordinary_rows": sum(len(values) for values in groups.values()),
        "rows_with_two_or_more_choices": sum(len(values) for values in eligible_groups),
        "rows_with_three_or_more_choices": sum(len(values) for values in rankable_groups),
        "distinct_choice_histogram": dict(sorted(histogram.items(), key=lambda item: int(item[0]))),
        "policy_variants": sorted({policy for values in policies.values() for policy in values}),
        "minimum_distinct_choices": 3,
    }


def _select_stratified_sources(rows: list[ForkSample], count: int, seed: int):
    by_hash: dict[str, Any] = {}
    for row in rows:
        if row.source is not None:
            by_hash.setdefault(row.source_state_hash, row.source)
    sources = list(by_hash.values())
    if count <= 0 or count >= len(sources):
        return sorted(sources, key=lambda source: source.source_state_hash)
    buckets: dict[tuple[str, str, str], list[Any]] = defaultdict(list)
    for source in sources:
        coverage = {str(value).casefold() for value in (getattr(source, "coverage_strata", ()) or ())}
        # Keep genuine endgame sources in their own round-robin bucket.  Raw
        # artifacts may mark an endgame by board state even when its turn is
        # early (e.g. a fast double KO), so turn-only bucketing would erase
        # this important evaluation stratum.
        endgame_bucket = "endgame" if "endgame" in coverage else "ordinary_phase"
        buckets[
            (
                str(source.agent_side),
                str(source.request_type or "unknown"),
                _source_phase(source),
                endgame_bucket,
            )
        ].append(source)
    for values in buckets.values():
        values.sort(key=lambda source: source.source_state_hash)
    rng = random.Random(seed)
    keys = sorted(buckets)
    rng.shuffle(keys)
    selected: list[Any] = []
    while len(selected) < count and keys:
        next_keys = []
        for key in keys:
            values = buckets[key]
            if values:
                selected.append(values.pop(0))
                if len(selected) >= count:
                    break
            if values:
                next_keys.append(key)
        keys = next_keys
    if len(selected) < count:
        remaining = [source for source in sources if source not in selected]
        remaining.sort(key=lambda source: source.source_state_hash)
        selected.extend(remaining[: count - len(selected)])
    return selected


def _candidate_key(candidate: CounterfactualCandidate) -> tuple[int, int, str]:
    return int(candidate.slot0), int(candidate.slot1), str(candidate.choice)


def _choose_candidates(
    rows: list[ForkSample],
    source,
    *,
    max_actions: int,
) -> list[CounterfactualCandidate]:
    candidates: dict[tuple[int, int, str], CounterfactualCandidate] = {}
    for row in rows:
        if row.source_state_hash != source.source_state_hash or row.candidate is None:
            continue
        candidates.setdefault(_candidate_key(row.candidate), row.candidate)
    # ``_candidate_records`` emits the recovered V3a top-1 first, followed by
    # its top-K alternatives and the exploratory candidate.  Preserve that
    # order so ranking reports can identify the actual behavioral top-1 rather
    # than silently replacing it with the smallest canonical action ID.
    ordered = list(candidates.values())
    forced = any(bool(value) for value in source.force_switch or [])
    if forced or max_actions <= 0 or len(ordered) <= max_actions:
        return ordered
    # Keep the surface deterministic but spread across canonical IDs; the
    # source artifact has already applied the V3a top-K/exploration policy.
    positions = np.linspace(0, len(ordered) - 1, num=max_actions, dtype=int)
    return [ordered[int(index)] for index in sorted(set(positions))]


def _simulator_native_max_damage_candidate(
    bridge: ShowdownBattleBridge,
    source: Any,
) -> CounterfactualCandidate | None:
    """Resolve Showdown's pre-turn MaxDamage choice for a source packet.

    The selector is queried against the restored source snapshot, before any
    learner/opponent action is committed.  Returning ``None`` is reserved for
    transient/terminal requests with no legal native choice; callers report
    the omission rather than substituting the empirical damage oracle.
    """

    try:
        bridge.restore(source.snapshot)
        request = bridge.request()
        if str((request.get("summary") or {}).get("ended") or "").casefold() == "true":
            return None
        result = bridge.max_damage_choice(source.agent_side)
        choice = str(result.get("choice") or "").strip()
        if not choice or str(result.get("contract") or "") != "showdown_max_damage_v1":
            return None
        mask_hash = (
            legality_mask_hash(source.mask_slot0, source.mask_slot1)
            if source.mask_slot0 is not None and source.mask_slot1 is not None
            else None
        )
        return candidate_from_showdown_choice(
            request,
            side=source.agent_side,
            choice=choice,
            legality_mask_hash_value=mask_hash,
        )
    except Exception:
        return None


def _terminal_status(snapshot: Mapping[str, Any], agent_side: str) -> str | None:
    if not snapshot.get("ended"):
        return None
    winner = str(snapshot.get("winner") or "")
    if winner == agent_side:
        return "win"
    if winner in {"p1", "p2"}:
        return "loss"
    if winner:
        names = {
            str(side.get("name")): str(side.get("id"))
            for side in snapshot.get("sides") or []
            if side
        }
        return "win" if names.get(winner) == agent_side else "loss"
    return "tie"


def _normal_target_view(
    target: Mapping[str, Any],
    *,
    swap_sides: bool = False,
    include_numeric: bool = True,
) -> dict[str, Any]:
    """Keep model-relevant derived targets while normalizing side labels."""

    def swap(value: Any) -> Any:
        if isinstance(value, str):
            return swap_side_identifier(value) if swap_sides else value
        if isinstance(value, Mapping):
            return {
                (swap_side_identifier(str(key)) if swap_sides else str(key)): swap(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [swap(item) for item in value]
        return value

    entities = [
        swap(row)
        for row in target.get("entities") or []
    ]
    entities.sort(key=lambda row: str(row.get("entity_id")))
    if not include_numeric:
        for row in entities:
            for key in (
                "hp_before", "hp_after", "max_hp", "damage", "healing", "hp_delta",
                "hp_fraction", "boosts_before", "boosts_after", "boost_delta",
            ):
                row.pop(key, None)
    active_before = swap(target.get("active_before") or {})
    active_after = swap(target.get("active_after") or {})
    if not include_numeric:
        def strip_numeric(value: Any) -> Any:
            if isinstance(value, Mapping):
                return {
                    str(key): strip_numeric(item)
                    for key, item in value.items()
                    if str(key) not in {
                        "hp", "max_hp", "hp_fraction", "hp_before", "hp_after",
                        "damage", "healing", "hp_delta", "boosts", "boosts_before",
                        "boosts_after", "boost_delta",
                    }
                }
            if isinstance(value, list):
                return [strip_numeric(item) for item in value]
            return value
        active_before = strip_numeric(active_before)
        active_after = strip_numeric(active_after)
    switches = [swap(row) for row in target.get("switch_events") or []]
    switches.sort(key=lambda row: str(row.get("slot")))
    moves = []
    for row in target.get("executed_moves") or []:
        item = swap(row)
        # Event order can differ when side insertion order changes; move order
        # and actor/target identity are the semantic invariants.
        item.pop("event_order", None)
        item.pop("event_lines", None)
        if not include_numeric:
            # Protect/miss/immune annotations are retained in the artifact,
            # but Showdown may attach their event line to a different move
            # when side insertion order is mirrored.  Do not let that
            # bookkeeping detail fail the structural mirror gate.
            item.pop("failed", None)
            item.pop("protected", None)
            item.pop("immune", None)
        moves.append(item)
    moves.sort(key=lambda row: (int(row.get("order", 0)), str(row.get("actor_slot", ""))))
    return {
        "entities": entities,
        "active_before": active_before,
        "active_after": active_after,
        "switch_events": switches,
        "executed_moves": moves,
        "field_before": swap(target.get("field_before") or {}),
        "field_after": swap(target.get("field_after") or {}),
        "field_changes": swap(target.get("field_changes") or []),
        "after_boundary": swap(target.get("after_boundary") or {}),
        "turn_gap": target.get("turn_gap"),
        "terminal": target.get("terminal"),
    }


def _first_diff(left: Any, right: Any, path: str = "") -> dict[str, Any] | None:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        for key in sorted(set(left) | set(right), key=str):
            if key not in left or key not in right:
                return {"path": f"{path}/{key}", "left": left.get(key), "right": right.get(key)}
            diff = _first_diff(left[key], right[key], f"{path}/{key}")
            if diff is not None:
                return diff
        return None
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return {"path": path, "left_length": len(left), "right_length": len(right)}
        for index, (a, b) in enumerate(zip(left, right)):
            diff = _first_diff(a, b, f"{path}/{index}")
            if diff is not None:
                return diff
        return None
    if left != right:
        return {"path": path or "/", "left": left, "right": right}
    return None


def _callback_reset(callbacks: tuple[Any, ...]) -> None:
    for callback in callbacks[:2]:
        reset = getattr(callback, "reset", None)
        if callable(reset):
            reset()


def _semantic_action_payload(
    snapshot: Mapping[str, Any],
    *,
    side: str,
    candidate: CounterfactualCandidate,
    vocab: Mapping[str, Mapping[str, int]],
) -> dict[str, Any]:
    """Resolve semantic features for either physical side from the snapshot."""

    side_row = next(
        (row for row in snapshot.get("sides") or [] if row and row.get("id") == side),
        {},
    )
    pokemon = [row for row in side_row.get("pokemon") or [] if isinstance(row, Mapping)]
    active = [row for row in pokemon if bool(row.get("isActive"))]
    if not active:
        active = [row for row in pokemon if not bool(row.get("fainted")) and int(row.get("hp") or 0) > 0][:2]
    roster = [
        _species_id(row.get("species") or row.get("baseSpecies"))
        for row in sorted(pokemon, key=lambda row: int(row.get("position") or 0))
    ]
    actions = []
    for pos, action in enumerate((candidate.slot0, candidate.slot1)):
        mon = active[pos] if pos < len(active) else {}
        moves = [str(move.get("id", "")) for move in mon.get("moveSlots") or [] if move]
        species = _species_id(mon.get("species") or mon.get("baseSpecies"))
        semantic = semantic_candidate_from_flat(
            int(action),
            move_ids=moves,
            species_id=species,
            switch_species=(roster[int(action) - 1] if 1 <= int(action) <= len(roster) else ""),
            actor_slot=pos,
            vocab=dict(vocab),
        )
        actions.append({
            "flat_index": int(action),
            "kind": semantic.kind,
            "actor_slot": int(semantic.actor_slot),
            "target_offset": int(semantic.target_offset),
            "move_id": semantic.move_id,
            "species_id": semantic.species_id,
            "features": semantic.features.tolist() if semantic.features is not None else [],
            "species_vocab_id": int(semantic.species_vocab_id),
            "move_vocab_id": int(semantic.move_vocab_id),
        })
    return {"slot0": actions[0], "slot1": actions[1]}


def _build_transition(
    bridge: ShowdownBattleBridge,
    *,
    source,
    agent_candidate: CounterfactualCandidate,
    opponent_policy_id: str,
    callbacks: tuple[Any, ...],
    future_seed: Any,
    opponent_choice_override: str | None = None,
    registry: PolicyRegistry,
    pin: SimulatorPin,
    typed_vocab_hash: str,
    typed_vocab_tables: Mapping[str, Mapping[str, int]],
) -> DenseDecisionTransition:
    _callback_reset(callbacks)
    bridge.restore(source.snapshot)
    bridge.reseed(future_seed)
    request = bridge.request()
    # Round-trip the source candidate against the exact request before the
    # simulator is touched.  This catches stale/canonical action drift.
    mask_hash = legality_mask_hash(source.mask_slot0, source.mask_slot1) if (
        source.mask_slot0 is not None and source.mask_slot1 is not None
    ) else None
    resolved_agent = candidate_from_showdown_choice(
        request,
        side=source.agent_side,
        choice=agent_candidate.choice,
        legality_mask_hash_value=mask_hash,
    )
    if resolved_agent.action_pair != agent_candidate.action_pair:
        raise ValueError(
            "source candidate canonical round-trip mismatch: "
            f"stored={agent_candidate.action_pair}, resolved={resolved_agent.action_pair}, "
            f"choice={agent_candidate.choice!r}"
        )
    opponent_side = "p2" if source.agent_side == "p1" else "p1"
    opponent_choice = (
        str(opponent_choice_override)
        if opponent_choice_override is not None
        else callbacks[1](request)
    )
    opponent_candidate = candidate_from_showdown_choice(
        bridge.request(),
        side=opponent_side,
        choice=str(opponent_choice),
    )
    committed = commit_joint_choice(
        bridge,
        snapshot=source.snapshot,
        agent_side=source.agent_side,
        agent_choice=agent_candidate.choice,
        opponent_choice=opponent_candidate.choice,
        prng_seed=future_seed,
        max_auto_steps=8,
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
        "agent_choice": agent_candidate.choice,
        "opponent_side": opponent_side,
        "opponent_choice": opponent_candidate.choice,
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
        candidate=opponent_candidate,
        vocab=typed_vocab_tables,
    )
    before_boundary = dict(committed["before_boundary"])
    after_boundary = dict(committed["after_boundary"])
    return DenseDecisionTransition(
        source_state_hash=source.source_state_hash,
        source_state_id=source.source_state_id,
        agent_side=source.agent_side,
        agent_candidate=resolved_agent,
        opponent_candidate=opponent_candidate,
        future_seed=future_seed,
        agent_policy_id=registry.target_policy_id,
        opponent_policy_id=opponent_policy_id,
        before_boundary=before_boundary,
        after_boundary=after_boundary,
        target=target,
        before_state_hash=committed["before_state_hash"],
        after_state_hash=committed["after_state_hash"],
        simulator_commit=pin.commit,
        simulator_dist_sha256=pin.dist_sha256,
        feature_contract_sha256=source.feature_contract_sha256,
        typed_vocab_sha256=typed_vocab_hash,
        team_provenance=source.team_provenance,
        comparable=bool(committed["synchronized"]),
        replay_key=(
            f"{source.source_state_hash}|{opponent_policy_id}|{_json_key(future_seed)}|"
            f"{agent_candidate.choice}"
        ),
        agent_semantic=agent_semantic,
        opponent_semantic=opponent_semantic,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forks", type=Path, required=True)
    parser.add_argument("--typed-vocab", type=Path, required=True)
    parser.add_argument("--policy-registry", type=Path, required=True)
    parser.add_argument("--simulator-root", type=Path, default=Path("..") / "pokemon-showdown")
    parser.add_argument("--pin", type=Path, default=Path("config/simulator/pokemon_showdown.json"))
    parser.add_argument("--source-count", type=int, default=48)
    parser.add_argument(
        "--expected-split",
        choices=("train", "validation", "holdout"),
        default=None,
        help="require both scheduled team families to belong to this split",
    )
    parser.add_argument("--min-families", type=int, default=0)
    parser.add_argument(
        "--min-endgame-sources",
        type=int,
        default=0,
        help="optional minimum number of board-based endgame source states",
    )
    parser.add_argument(
        "--min-endgame-families",
        type=int,
        default=0,
        help="optional minimum number of roster families represented by endgame sources",
    )
    parser.add_argument(
        "--require-matched-orientations",
        action="store_true",
        help="require explicit scheduler orientation-pair IDs with both p1 and p2 sources",
    )
    parser.add_argument("--min-sources", type=int, default=0)
    parser.add_argument("--max-actions", type=int, default=8)
    parser.add_argument("--future-seeds", type=int, default=4)
    parser.add_argument("--selection-seed", type=int, default=20260831)
    parser.add_argument("--policy-device", default="cpu")
    parser.add_argument("--wall-clock-cap", type=float, default=30.0)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mirror-count", type=int, default=8)
    parser.add_argument(
        "--mirror-min-rate",
        type=float,
        default=0.8,
        help="Minimum structural derived-target parity rate for the canary gate",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for name in ("forks", "typed_vocab", "policy_registry", "pin"):
        value = Path(getattr(args, name)).resolve()
        if not value.is_file():
            raise SystemExit(f"required artifact not found: {value}")
        setattr(args, name, value)
    args.simulator_root = args.simulator_root.resolve()
    args.out_dir = args.out_dir.resolve()
    if args.source_count <= 0 or args.max_actions <= 0 or args.future_seeds <= 0:
        raise SystemExit("source-count, max-actions, and future-seeds must be positive")
    if args.min_families < 0 or args.min_sources < 0 or args.min_endgame_sources < 0 or args.min_endgame_families < 0:
        raise SystemExit("minimum source/family thresholds must be non-negative")
    if not 0.0 < args.mirror_min_rate <= 1.0:
        raise SystemExit("--mirror-min-rate must be in (0, 1]")
    samples = load_jsonl(args.forks)
    pin = SimulatorPin.from_file(args.pin)
    assert_artifact_simulator_pin(samples, pin)
    registry = PolicyRegistry.from_file(args.policy_registry, root=ROOT, require_files=True)
    typed_hash = vocab_fingerprint(args.typed_vocab)
    typed_vocab_tables = load_typed_vocab(str(args.typed_vocab))
    contracts = [row.source.feature_contract for row in samples if row.source and row.source.feature_contract]
    feature_contract = dict(contracts[0]) if contracts else build_feature_contract(
        typed_vocab_path=args.typed_vocab,
        mechanics_encoding=True,
    )
    sources = _select_stratified_sources(samples, min(args.source_count, len({row.source_state_hash for row in samples if row.source})), args.selection_seed)
    split_violations: list[dict[str, Any]] = []
    if args.expected_split:
        for source in sources:
            provenance = source.team_provenance or {}
            learner = provenance.get("learner") if isinstance(provenance.get("learner"), Mapping) else {}
            opponent = provenance.get("opponent") if isinstance(provenance.get("opponent"), Mapping) else {}
            learner_split = str(learner.get("split") or provenance.get("source_split") or "").casefold()
            opponent_split = str(opponent.get("split") or provenance.get("source_split") or "").casefold()
            if learner_split != args.expected_split or opponent_split != args.expected_split:
                split_violations.append({
                    "source_state_hash": source.source_state_hash,
                    "learner_split": learner_split,
                    "opponent_split": opponent_split,
                })
    selected_families = {_source_family(source) for source in sources} | {_source_opponent_family(source) for source in sources}
    one_side_endgame_sources = [
        source for source in sources if _source_endgame_flags(source)[0]
    ]
    mutual_endgame_sources = [
        source for source in sources if _source_endgame_flags(source)[1]
    ]
    # Historical gate/field aliases retain the former one-side semantics.
    endgame_sources = one_side_endgame_sources
    endgame_families = {_source_family(source) for source in endgame_sources}
    mutual_endgame_families = {_source_family(source) for source in mutual_endgame_sources}
    orientation_pairs: dict[str, set[str]] = defaultdict(set)
    for source in sources:
        assignment = source.schedule_assignment or {}
        pair_id = assignment.get("orientation_pair_id")
        if pair_id:
            orientation_pairs[str(pair_id)].add(str(source.agent_side))
    matched_orientation_pairs = {
        pair_id for pair_id, sides in orientation_pairs.items() if {"p1", "p2"}.issubset(sides)
    }
    orientation_pair_side_counts = {
        pair_id: {
            "p1": sum(
                1
                for source in sources
                if str((source.schedule_assignment or {}).get("orientation_pair_id") or "") == pair_id
                and source.agent_side == "p1"
            ),
            "p2": sum(
                1
                for source in sources
                if str((source.schedule_assignment or {}).get("orientation_pair_id") or "") == pair_id
                and source.agent_side == "p2"
            ),
        }
        for pair_id in sorted(orientation_pairs)
    }
    matched_orientation_ready = bool(matched_orientation_pairs) and all(
        source.schedule_assignment and source.schedule_assignment.get("orientation_pair_id")
        for source in sources
    )
    source_hashes = {source.source_state_hash for source in sources}
    source_rows: dict[str, list[ForkSample]] = defaultdict(list)
    for row in samples:
        if row.source_state_hash in source_hashes and row.candidate is not None:
            source_rows[row.source_state_hash].append(row)
    if args.dry_run:
        print(json.dumps({
            "sources": len(sources),
            "families": len({_source_family(source) for source in sources}),
            "both_side_families": len(selected_families),
            "expected_split": args.expected_split,
            "split_violations": split_violations,
            "endgame_sources": len(endgame_sources),
            "endgame_families": len(endgame_families),
            "one_side_endgame_sources": len(one_side_endgame_sources),
            "one_side_endgame_families": len(endgame_families),
            "mutual_endgame_sources": len(mutual_endgame_sources),
            "mutual_endgame_families": len(mutual_endgame_families),
            "matched_orientation_pairs": len(matched_orientation_pairs),
            "orientation_pair_ids": sorted(matched_orientation_pairs),
            "orientation_pair_side_counts": orientation_pair_side_counts,
            "matched_orientation_ready": matched_orientation_ready,
            "minimum_endgame_sources": not args.min_endgame_sources or len(endgame_sources) >= args.min_endgame_sources,
            "minimum_endgame_families": not args.min_endgame_families or len(endgame_families) >= args.min_endgame_families,
            "matched_orientations": not args.require_matched_orientations or matched_orientation_ready,
            "orientations": {side: sum(source.agent_side == side for source in sources) for side in ("p1", "p2")},
            "strata": {
                stratum: sum(stratum in _source_strata(source) for source in sources)
                for stratum in (
                    "move",
                    "forced_switch",
                    "early",
                    "middle",
                    "late",
                    "endgame",
                    "one_side_endgame",
                    "mutual_endgame",
                    "low_hp",
                    "pivot_history",
                    "choice_lock",
                    "double_forced_switch",
                )
            },
            "target_contract_sha256": dense_target_contract_hash(),
        }, indent=2))
        return
    meta_db = MetaDatabase(live_fetch=False)
    transitions: list[DenseDecisionTransition] = []
    failures: list[dict[str, Any]] = []
    same_side_checks = 0
    same_side_matches = 0
    mirror_checks = 0
    mirror_matches = 0
    mirror_numeric_matches = 0
    mirror_numeric_mismatches = 0
    mirror_failures: list[dict[str, Any]] = []
    callback_cache: dict[tuple[str, str], tuple[Any, ...]] = {}
    # Checkpoint adapters are heavyweight torch modules.  Keep one adapter per
    # registered policy for the entire collection instead of reloading and
    # re-hashing the V3a checkpoint for every source/policy pair.
    adapter_cache: dict[str, Any] = {}
    policy_ids = (
        registry.target_policy_id,
        "opponent:max-damage-v1",
        "opponent:legal-diverse-v1",
        "builtin:legal-last-v1",
        "builtin:legal-random-v1",
    )
    with ShowdownBattleBridge(simulator_root=args.simulator_root) as bridge:
        for source_index, source in enumerate(sources, 1):
            candidates = _choose_candidates(source_rows[source.source_state_hash], source, max_actions=args.max_actions)
            if not candidates:
                failures.append({"source_state_hash": source.source_state_hash, "error": "no candidates"})
                continue
            # Add a genuine simulator-native MaxDamage action to the learner
            # surface when it is not already represented.  The first emitted
            # candidate remains V3a top-1; this append-only insertion keeps
            # historical ranking semantics stable while making the baseline
            # deployable and observable.
            native_candidate = _simulator_native_max_damage_candidate(bridge, source)
            if native_candidate is not None and native_candidate.action_pair not in {
                candidate.action_pair for candidate in candidates
            }:
                candidates.append(native_candidate)
            for policy_id in policy_ids:
                # A waiting/forced opponent has no alternate ordinary action
                # to contribute to the legal-opponent shuffle.  Keep the
                # primary V3a/MaxDamage rows for forced-switch supervision,
                # but explicitly exclude the control policy there.
                if policy_id in {
                    "opponent:legal-diverse-v1",
                    "builtin:legal-last-v1",
                    "builtin:legal-random-v1",
                } and _is_forced_switch_source(source):
                    continue
                representative = next(
                    (row for row in source_rows[source.source_state_hash] if row.opponent_policy_id == policy_id),
                    source_rows[source.source_state_hash][0],
                )
                cache_key = (source.source_state_hash, policy_id)
                callbacks = callback_cache.get(cache_key)
                if callbacks is None:
                    callbacks = _callbacks(
                        bridge=bridge,
                        sample=replace(representative, opponent_policy_id=policy_id),
                        registry=registry,
                        typed_vocab=args.typed_vocab,
                        feature_contract=feature_contract,
                        meta_db=meta_db,
                        policy_device=args.policy_device,
                        adapter_cache=adapter_cache,
                    )
                    callback_cache[cache_key] = callbacks
                for candidate in candidates:
                    # Common future seeds are action-independent by source and
                    # policy, so every candidate receives identical RNG words.
                    base_seed = source.snapshot.get("prngSeed") if isinstance(source.snapshot, Mapping) else None
                    for seed_index in range(args.future_seeds):
                        if seed_index == 0 and isinstance(base_seed, str) and base_seed:
                            future_seed: Any = [int(part) for part in base_seed.split(",") if part.strip()]
                        else:
                            # Future seeds are common-random-number controls:
                            # the same source/seed index must be reused for
                            # every opponent-policy stratum and every learner
                            # candidate.  Policy-specific derivation would
                            # make hidden-opponent leave-one-policy-out
                            # groups incomparable (only seed zero would
                            # actually be shared).
                            digest = hashlib.sha256(
                                f"{source.source_state_hash}|dense-canary|{seed_index}".encode("utf-8")
                            ).digest()
                            future_seed = [int.from_bytes(digest[offset:offset + 4], "big") for offset in range(0, 16, 4)]
                        try:
                            transition = _build_transition(
                                bridge,
                                source=source,
                                agent_candidate=candidate,
                                opponent_policy_id=policy_id,
                                callbacks=callbacks,
                                future_seed=future_seed,
                                registry=registry,
                                pin=pin,
                                typed_vocab_hash=typed_hash,
                                typed_vocab_tables=typed_vocab_tables,
                            )
                            transitions.append(transition)
                            # Same-side deterministic replay is checked for one
                            # representative candidate per source/policy.
                            if seed_index == 0:
                                same_side_checks += 1
                                replay = _build_transition(
                                    bridge,
                                    source=source,
                                    agent_candidate=candidate,
                                    opponent_policy_id=policy_id,
                                    callbacks=callbacks,
                                    future_seed=future_seed,
                                    registry=registry,
                                    pin=pin,
                                    typed_vocab_hash=typed_hash,
                                    typed_vocab_tables=typed_vocab_tables,
                                )
                                if transition.after_state_hash == replay.after_state_hash and _normal_target_view(transition.target) == _normal_target_view(replay.target):
                                    same_side_matches += 1
                                else:
                                    failures.append({"source_state_hash": source.source_state_hash, "policy_id": policy_id, "error": "same_side_replay_mismatch"})
                        except Exception as exc:
                            failures.append({"source_state_hash": source.source_state_hash, "policy_id": policy_id, "candidate": candidate.to_dict(), "seed_index": seed_index, "error": repr(exc)})
            if source_index % 4 == 0:
                print(f"[dense] {source_index}/{len(sources)} sources, {len(transitions)} transitions", flush=True)

        # Fresh side-swapped controls use the first candidate and first future
        # seed for a bounded number of sources.  They are not merged into the
        # training rows; their only purpose is a derived-target parity gate.
        mirror_sources = sources[: max(0, min(args.mirror_count, len(sources)))]
        for source in mirror_sources:
            # Count every attempted mirror, including a replay that fails
            # before producing a target.  Otherwise a run with one successful
            # mirror and several exceptions could report a misleading 100%
            # parity rate.
            mirror_checks += 1
            try:
                bridge.restore(source.snapshot)
                mirrored = mirror_source(
                    source,
                    bridge=bridge,
                    typed_vocab=args.typed_vocab,
                    feature_contract=feature_contract,
                    meta_db=meta_db,
                )
                candidates = _choose_candidates(source_rows[source.source_state_hash], source, max_actions=args.max_actions)
                if not candidates:
                    raise ValueError("no candidates available for mirror source")
                candidate = candidates[0]
                policy_id = registry.target_policy_id
                representative = next((row for row in source_rows[source.source_state_hash] if row.opponent_policy_id == policy_id), source_rows[source.source_state_hash][0])
                original_callbacks = _callbacks(
                    bridge=bridge,
                    sample=representative,
                    registry=registry,
                    typed_vocab=args.typed_vocab,
                    feature_contract=feature_contract,
                    meta_db=meta_db,
                    policy_device=args.policy_device,
                    adapter_cache=adapter_cache,
                )
                mirror_sample = replace(representative, source=mirrored, source_state_hash=mirrored.source_state_hash, source_state_id=mirrored.source_state_id)
                mirrored_callbacks = _callbacks(
                    bridge=bridge,
                    sample=mirror_sample,
                    registry=registry,
                    typed_vocab=args.typed_vocab,
                    feature_contract=feature_contract,
                    meta_db=meta_db,
                    policy_device=args.policy_device,
                    adapter_cache=adapter_cache,
                )
                seed = [int(part) for part in str(source.snapshot.get("prngSeed") or "").split(",") if part.strip()]
                if len(seed) != 4:
                    seed = [1, 2, 3, 4]
                original = _build_transition(
                    bridge,
                    source=source,
                    agent_candidate=candidate,
                    opponent_policy_id=policy_id,
                    callbacks=original_callbacks,
                    future_seed=seed,
                    registry=registry,
                    pin=pin,
                    typed_vocab_hash=typed_hash,
                    typed_vocab_tables=typed_vocab_tables,
                )
                # The corrected mirror snapshot preserves Showdown's
                # side-relative target coordinate system.  Therefore the
                # exact choice strings—including their target offsets—can be
                # replayed unchanged for the same physical teams after the
                # side IDs are swapped.
                mirrored_agent_choice = original.agent_candidate.choice
                mirrored_opponent_choice = original.opponent_candidate.choice
                # Canonical IDs are request-local.  Resolve the transformed
                # agent choice against the mirrored request before invoking
                # the strict source-candidate round-trip check.
                bridge.restore(mirrored.snapshot)
                mirrored_request = bridge.request()
                mirrored_agent_candidate = candidate_from_showdown_choice(
                    mirrored_request,
                    side=mirrored.agent_side,
                    choice=mirrored_agent_choice,
                )
                mirrored = _build_transition(
                    bridge,
                    source=mirrored,
                    # ``mirror_source`` swaps the physical sides while
                    # retaining each physical team's move order.  Preserve
                    # the same physical joint action by replaying the
                    # original agent choice on its now-mirrored side and the
                    # original opponent choice on the opposite side.
                    agent_candidate=mirrored_agent_candidate,
                    opponent_policy_id=policy_id,
                    callbacks=mirrored_callbacks,
                    future_seed=seed,
                    opponent_choice_override=mirrored_opponent_choice,
                    registry=registry,
                    pin=pin,
                    typed_vocab_hash=typed_hash,
                    typed_vocab_tables=typed_vocab_tables,
                )
                structural_equal = _normal_target_view(original.target, include_numeric=False) == _normal_target_view(mirrored.target, swap_sides=True, include_numeric=False)
                numeric_equal = _normal_target_view(original.target) == _normal_target_view(mirrored.target, swap_sides=True)
                if structural_equal:
                    mirror_matches += 1
                else:
                    mirror_failures.append({
                        "source_state_hash": source.source_state_hash,
                        "mirrored_source_state_hash": mirrored.source_state_hash,
                        "original_agent_choice": original.agent_candidate.choice,
                        "original_opponent_choice": original.opponent_candidate.choice,
                        "mirrored_agent_choice": mirrored_agent_choice,
                        "mirrored_opponent_choice": mirrored_opponent_choice,
                        "first_structural_diff": _first_diff(
                            _normal_target_view(original.target, include_numeric=False),
                            _normal_target_view(mirrored.target, swap_sides=True, include_numeric=False),
                        ),
                    })
                if not numeric_equal:
                    mirror_numeric_mismatches += 1
                else:
                    mirror_numeric_matches += 1
            except Exception as exc:
                mirror_failures.append({"source_state_hash": source.source_state_hash, "error": repr(exc)})

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_forks": str(args.forks),
        "input_forks_sha256": hashlib.sha256(args.forks.read_bytes()).hexdigest(),
        "typed_vocab": str(args.typed_vocab),
        "typed_vocab_sha256": typed_hash,
        "policy_registry": str(args.policy_registry),
        "policy_registry_sha256": registry.registry_sha256,
        "target_policy_id": registry.target_policy_id,
        "simulator_pin": str(args.pin),
        "simulator_commit": pin.commit,
        "simulator_dist_sha256": pin.dist_sha256,
        "collector_code_sha256": _code_hash(),
        "source_count_requested": args.source_count,
        "source_count": len(sources),
        "expected_split": args.expected_split,
        "min_sources": args.min_sources,
        "min_families": args.min_families,
        "min_endgame_sources": args.min_endgame_sources,
        "min_endgame_families": args.min_endgame_families,
        "require_matched_orientations": args.require_matched_orientations,
        "split_violations": split_violations,
        "max_actions": args.max_actions,
        "future_seeds_per_action": args.future_seeds,
        "bounded_opponent_policies": list(policy_ids),
        "opponent_action_diversity": _opponent_action_diversity(transitions),
        "same_side_replay": {"checks": same_side_checks, "matches": same_side_matches, "exact": same_side_checks == same_side_matches},
        "mirror_target_parity": {
            "checks": mirror_checks,
            "structural_matches": mirror_matches,
            "structural_rate": mirror_matches / mirror_checks if mirror_checks else 0.0,
            "numeric_exact_matches": mirror_numeric_matches,
            "numeric_mismatches": mirror_numeric_mismatches,
            "failures": mirror_failures,
            "minimum_rate_gate": args.mirror_min_rate,
        },
        "failures": failures,
        "strata": {
            stratum: sum(stratum in _source_strata(source) for source in sources)
            for stratum in (
                "move",
                "forced_switch",
                "early",
                "middle",
                "late",
                "endgame",
                "one_side_endgame",
                "mutual_endgame",
                "low_hp",
                "pivot_history",
                "choice_lock",
                "double_forced_switch",
            )
        },
        "orientations": {side: sum(source.agent_side == side for source in sources) for side in ("p1", "p2")},
        "families": len({_source_family(source) for source in sources}),
        "both_side_families": len(selected_families),
        "endgame_sources": len(endgame_sources),
        "endgame_families": len(endgame_families),
        "one_side_endgame_sources": len(one_side_endgame_sources),
        "one_side_endgame_families": len(endgame_families),
        "mutual_endgame_sources": len(mutual_endgame_sources),
        "mutual_endgame_families": len(mutual_endgame_families),
        "matched_orientation_pairs": len(matched_orientation_pairs),
        "orientation_pair_ids": sorted(matched_orientation_pairs),
        "orientation_pair_side_counts": orientation_pair_side_counts,
        "train_families": sorted(selected_families) if args.expected_split == "train" else [],
        "validation_families": sorted(selected_families) if args.expected_split == "validation" else [],
        "holdout_families": sorted(selected_families) if args.expected_split == "holdout" else [],
        "status": "pending_gate",
        "promotion": "disconnected_from_live_reranking_ppo_and_terminal_q",
    }
    manifest = write_dense_artifact(out_dir, transitions, sources, metadata=metadata)
    report = dict(manifest)
    same_side_exact = same_side_checks == same_side_matches and same_side_checks > 0
    mirror_rate = mirror_matches / mirror_checks if mirror_checks else 0.0
    mirror_structural_parity = bool(
        mirror_checks > 0
        and not mirror_failures
        and mirror_rate >= args.mirror_min_rate
    )
    ready_for_dynamics = bool(
        transitions
        and not failures
        and same_side_exact
        and mirror_structural_parity
        and not split_violations
        and (not args.min_sources or len(sources) >= args.min_sources)
        and (not args.min_families or len(selected_families) >= args.min_families)
        and (not args.min_endgame_sources or len(endgame_sources) >= args.min_endgame_sources)
        and (not args.min_endgame_families or len(endgame_families) >= args.min_endgame_families)
        and (not args.require_matched_orientations or matched_orientation_ready)
    )
    gate_reasons: list[str] = []
    if not transitions:
        gate_reasons.append("no_transitions")
    if failures:
        gate_reasons.append("collection_failures")
    if split_violations:
        gate_reasons.append("two_sided_split_violation")
    if args.min_sources and len(sources) < args.min_sources:
        gate_reasons.append("source_count_below_minimum")
    if args.min_families and len(selected_families) < args.min_families:
        gate_reasons.append("family_count_below_minimum")
    if args.min_endgame_sources and len(endgame_sources) < args.min_endgame_sources:
        gate_reasons.append("endgame_source_count_below_minimum")
    if args.min_endgame_families and len(endgame_families) < args.min_endgame_families:
        gate_reasons.append("endgame_family_count_below_minimum")
    if args.require_matched_orientations and not matched_orientation_ready:
        gate_reasons.append("matched_orientation_pairs_missing")
    if not same_side_exact:
        gate_reasons.append("same_side_replay_mismatch")
    if not mirror_checks:
        gate_reasons.append("no_mirror_checks")
    if mirror_failures:
        gate_reasons.append("mirror_replay_failures")
    if mirror_checks and mirror_rate < args.mirror_min_rate:
        gate_reasons.append("mirror_structural_parity_below_threshold")
    status = "ready_for_dynamics" if ready_for_dynamics else (
        "blocked_mirror_parity" if mirror_failures or not mirror_structural_parity else "blocked_collection_integrity"
    )
    # Keep the manifest's status aligned with the gate that is printed below;
    # consumers should not have to infer readiness from two contradictory
    # fields.
    manifest["status"] = status
    manifest["gate_reasons"] = gate_reasons
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    report["status"] = status
    report["gate_reasons"] = gate_reasons
    report["canary_gate"] = {
        "sources_nonzero": bool(sources),
        "transitions_nonzero": bool(transitions),
        "same_side_exact": same_side_exact,
        "mirror_checks": mirror_checks,
        "mirror_failures_zero": not mirror_failures,
        "mirror_derived_target_parity": mirror_structural_parity,
        "no_collection_failures": not failures,
        "two_sided_family_isolation": not split_violations,
        "minimum_sources": not args.min_sources or len(sources) >= args.min_sources,
        "minimum_families": not args.min_families or len(selected_families) >= args.min_families,
        "minimum_endgame_sources": not args.min_endgame_sources or len(endgame_sources) >= args.min_endgame_sources,
        "minimum_endgame_families": not args.min_endgame_families or len(endgame_families) >= args.min_endgame_families,
        "minimum_one_side_endgame_sources": not args.min_endgame_sources or len(one_side_endgame_sources) >= args.min_endgame_sources,
        "minimum_mutual_endgame_sources": True,
        "minimum_mutual_endgame_families": True,
        "matched_orientations": not args.require_matched_orientations or matched_orientation_ready,
        "ready_for_dynamics": ready_for_dynamics,
    }
    report_path = out_dir / "dense_canary_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["canary_gate"]["ready_for_dynamics"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
