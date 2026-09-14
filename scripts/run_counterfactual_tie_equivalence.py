#!/usr/bin/env python3
"""Measure distributional p1/p2 equivalence for equal-speed tie sources.

An exact mirrored trace is not a useful invariant when Showdown has to break
an equal-speed tie: the same seeded shuffle can consume side-ordered entries
and legitimately produce different downstream paths.  This runner therefore
keeps the source, learner candidate, opponent first choice, and future seed
paired, but compares the resulting *distributions* instead of requiring one
trace to be identical.

The report is diagnostic only.  It does not train a model or connect a Q
score to reranking, PPO, or live play.  A group is rankable only when the
paired original and mirrored rollouts have enough non-censored terminal
returns.  Top-action probabilities split mass uniformly across tied returns,
so constant-return groups are not silently counted as one winner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_counterfactual_mirror_controls import (  # noqa: E402
    _code_hash as _mirror_code_hash,
)
from scripts.audit_dense_mirror_end_to_end import _active_speed_ties  # noqa: E402
from scripts.recensor_counterfactual_forks import (  # noqa: E402
    _binding_checkpoint,
    _callbacks,
)
from scripts.run_counterfactual_mirrored_validation import mirror_source  # noqa: E402
from src.core.data.typed_vocab import vocab_fingerprint  # noqa: E402
from src.core.training.data_contract import build_feature_contract  # noqa: E402
from src.doubles.planning.meta_database import MetaDatabase  # noqa: E402
from src.doubles.rl.policy_registry import PolicyRegistry  # noqa: E402
from src.doubles.rl.state_fork_collector import (  # noqa: E402
    CounterfactualCandidate,
    CounterfactualSource,
    ForkSample,
    ShowdownBattleBridge,
    ShowdownForkBackend,
    SimulatorPin,
    assert_artifact_simulator_pin,
    stable_state_hash,
)


def _json_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_sources(path: Path) -> dict[str, CounterfactualSource]:
    sources: dict[str, CounterfactualSource] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                source = CounterfactualSource.from_dict(row)
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid source row {path}:{line_number}: {exc}") from exc
            if source.source_state_hash in sources:
                raise ValueError(f"duplicate source_state_hash in {path}: {source.source_state_hash}")
            sources[source.source_state_hash] = source
    return sources


def _load_transitions(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid transition row {path}:{line_number}: {exc}") from exc
            if not isinstance(row, Mapping):
                raise ValueError(f"transition row {path}:{line_number} is not an object")
            rows.append(dict(row))
    return rows


def _candidate_key(candidate: CounterfactualCandidate) -> tuple[int, int, str]:
    return int(candidate.slot0), int(candidate.slot1), str(candidate.choice)


def _source_sort_key(source: CounterfactualSource) -> tuple[str, str, str]:
    return (
        str(source.agent_side),
        str((source.team_provenance or {}).get("agent_family_id") or ""),
        str(source.source_state_hash),
    )


def _select_tie_sources(
    sources: Mapping[str, CounterfactualSource],
    *,
    source_count: int,
    source_hashes: Sequence[str],
    selection_seed: int,
) -> list[CounterfactualSource]:
    candidates = [
        source
        for source in sources.values()
        if source.snapshot is not None and _active_speed_ties(source.snapshot)
    ]
    if source_hashes:
        selected: list[CounterfactualSource] = []
        for prefix in source_hashes:
            matches = [
                source
                for source in candidates
                if str(source.source_state_hash).startswith(str(prefix))
            ]
            if not matches:
                raise ValueError(f"no speed-tie source matches --source-hash {prefix!r}")
            selected.extend(matches)
        candidates = list({source.source_state_hash: source for source in selected}.values())
    candidates.sort(key=_source_sort_key)
    if source_count <= 0 or source_count >= len(candidates):
        return candidates
    # Round-robin p1/p2 first, then use a seeded permutation inside each side.
    rng = np.random.default_rng(selection_seed)
    by_side: dict[str, list[CounterfactualSource]] = {"p1": [], "p2": []}
    for source in candidates:
        by_side[source.agent_side].append(source)
    for side in by_side:
        order = rng.permutation(len(by_side[side])) if by_side[side] else []
        by_side[side] = [by_side[side][int(index)] for index in order]
    selected = []
    cursor = 0
    sides = ("p1", "p2")
    while len(selected) < source_count and any(by_side.values()):
        side = sides[cursor % len(sides)]
        if by_side[side]:
            selected.append(by_side[side].pop(0))
        cursor += 1
    return selected


def _representative_candidates(
    transitions: Iterable[Mapping[str, Any]],
    *,
    source_hash: str,
    opponent_policies: Sequence[str],
    limit: int,
) -> dict[str, list[dict[str, Any]]]:
    """Select legal candidate/opponent pairs for each continuation policy."""

    by_policy: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in transitions:
        if str(row.get("source_state_hash")) != str(source_hash):
            continue
        policy = str(row.get("opponent_policy_id") or "")
        if policy in opponent_policies:
            by_policy[policy].append(row)

    output: dict[str, list[dict[str, Any]]] = {}
    for policy in opponent_policies:
        rows = by_policy.get(policy, [])
        # Candidate sets are repeated for several seeds.  Choose the largest
        # same-seed group so all selected actions share one legal opponent
        # command and source boundary.
        grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for row in rows:
            grouped[_json_key(row.get("future_seed"))].append(row)
        selected_group = max(grouped.values(), key=len, default=[])
        selected: list[dict[str, Any]] = []
        seen: set[tuple[int, int, str]] = set()
        for row in selected_group:
            candidate_value = row.get("agent_candidate") or row.get("candidate")
            opponent_value = row.get("opponent_candidate")
            if not isinstance(candidate_value, Mapping) or not isinstance(opponent_value, Mapping):
                continue
            try:
                candidate = CounterfactualCandidate.from_dict(candidate_value)
                opponent = CounterfactualCandidate.from_dict(opponent_value)
            except (TypeError, ValueError):
                continue
            if not candidate.legal or not opponent.legal:
                continue
            key = _candidate_key(candidate)
            if key in seen:
                continue
            seen.add(key)
            selected.append(
                {
                    "candidate": candidate,
                    "opponent": opponent,
                    "agent_policy_id": str(row.get("agent_policy_id") or ""),
                    "base_seed": row.get("future_seed"),
                    "transition_replay_key": row.get("replay_key"),
                }
            )
        selected.sort(key=lambda item: _candidate_key(item["candidate"]))
        output[policy] = selected[: max(1, int(limit))] if selected else []
    return output


def _common_seed(source_hash: str, index: int, base_seed: Any) -> Any:
    """Build a source-level CRN seed independent of candidate choice."""

    if index == 0 and base_seed is not None:
        return base_seed
    digest = hashlib.sha256(
        f"{source_hash}|tie-equivalence|future-seed|{index}".encode("utf-8")
    ).digest()
    return [int.from_bytes(digest[offset : offset + 4], "big") for offset in range(0, 16, 4)]


def _outcome_payload(outcome: Any) -> dict[str, Any]:
    return {
        "return_value": (
            float(outcome.return_value)
            if outcome.return_value is not None and outcome.terminal and not outcome.censored
            else None
        ),
        "terminal": bool(outcome.terminal),
        "censored": bool(outcome.censored),
        "terminal_status": outcome.terminal_status,
        "horizon": int(outcome.horizon),
        "state_hash": outcome.final_state_hash,
        "prng_seed": outcome.prng_seed,
    }


def _run_with_fixed_opponent_first_choice(
    bridge: ShowdownBattleBridge,
    backend: ShowdownForkBackend,
    sample: ForkSample,
    *,
    registry: PolicyRegistry,
    typed_vocab: Path,
    feature_contract: dict[str, Any],
    meta_db: MetaDatabase,
    policy_device: str,
    seed: Any,
    horizon: int,
    wall_clock_cap: float,
    adapter_cache: dict[str, Any],
) -> Any:
    if sample.source is None or sample.source.snapshot is None or sample.candidate is None:
        raise ValueError("tie equivalence requires a source snapshot and candidate")
    bridge.restore(sample.source.snapshot)
    callbacks = _callbacks(
        bridge=bridge,
        sample=sample,
        registry=registry,
        typed_vocab=typed_vocab,
        feature_contract=feature_contract,
        meta_db=meta_db,
        policy_device=policy_device,
        adapter_cache=adapter_cache,
    )
    for callback in callbacks[:2]:
        reset = getattr(callback, "reset", None)
        if callable(reset):
            reset()
    fixed_opponent = str(sample.policy_context.get("fixed_opponent_choice") or "") if sample.policy_context else ""
    if not fixed_opponent:
        raise ValueError("tie sample is missing fixed opponent first choice")
    base_opponent = callbacks[1]
    used = False

    def opponent_policy(request: Mapping[str, Any]) -> Any:
        nonlocal used
        if not used:
            used = True
            return fixed_opponent
        return base_opponent(request)

    return backend.rollout(
        sample.candidate.choice,
        agent_side=sample.source.agent_side,
        agent_policy=callbacks[0],
        opponent_policy=opponent_policy,
        horizon=horizon,
        prng_seed=seed,
        wall_clock_cap_s=wall_clock_cap,
    )


def _average_ranks(scores: Mapping[str, float], *, tie_tolerance: float) -> dict[str, float]:
    ordered = sorted(scores, key=lambda key: (-float(scores[key]), str(key)))
    ranks: dict[str, float] = {}
    index = 0
    while index < len(ordered):
        group = [ordered[index]]
        cursor = index + 1
        while cursor < len(ordered) and abs(float(scores[ordered[cursor]]) - float(scores[group[0]])) <= tie_tolerance:
            group.append(ordered[cursor])
            cursor += 1
        rank = (index + 1 + cursor) / 2.0
        for key in group:
            ranks[key] = rank
        index = cursor
    return ranks


def _spearman(left: Mapping[str, float], right: Mapping[str, float], *, tie_tolerance: float) -> float | None:
    keys = sorted(set(left) & set(right))
    if len(keys) < 2:
        return None
    left_rank = _average_ranks({key: left[key] for key in keys}, tie_tolerance=tie_tolerance)
    right_rank = _average_ranks({key: right[key] for key in keys}, tie_tolerance=tie_tolerance)
    left_values = np.asarray([left_rank[key] for key in keys], dtype=np.float64)
    right_values = np.asarray([right_rank[key] for key in keys], dtype=np.float64)
    if float(np.std(left_values)) == 0.0 or float(np.std(right_values)) == 0.0:
        return 1.0 if np.allclose(left_values, right_values) else 0.0
    return float(np.corrcoef(left_values, right_values)[0, 1])


def _top_action_probabilities(
    returns_by_seed: Mapping[str, Mapping[int, float | None]],
    *,
    tie_tolerance: float,
) -> tuple[dict[str, float], int]:
    seeds = sorted({seed for values in returns_by_seed.values() for seed in values})
    probabilities = {key: 0.0 for key in returns_by_seed}
    usable = 0
    for seed in seeds:
        values = {key: values_by_seed.get(seed) for key, values_by_seed in returns_by_seed.items()}
        if any(value is None for value in values.values()):
            continue
        usable += 1
        best = max(float(value) for value in values.values() if value is not None)
        winners = [key for key, value in values.items() if value is not None and abs(float(value) - best) <= tie_tolerance]
        share = 1.0 / max(1, len(winners))
        for key in winners:
            probabilities[key] += share
    if usable:
        probabilities = {key: value / usable for key, value in probabilities.items()}
    return probabilities, usable


def summarize_groups(
    records: Sequence[Mapping[str, Any]],
    *,
    tie_tolerance: float,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[(str(record["source_state_hash"]), str(record["opponent_policy_id"]))].append(record)
    output: list[dict[str, Any]] = []
    for (source_hash, policy_id), values in sorted(grouped.items()):
        by_candidate: dict[str, dict[str, Any]] = {}
        for record in values:
            key = str(record["candidate_key"])
            row = by_candidate.setdefault(
                key,
                {
                    "candidate": record["candidate"],
                    "original": {},
                    "mirrored": {},
                },
            )
            seed_index = int(record["seed_index"])
            row["original"][seed_index] = record["original"].get("return_value")
            row["mirrored"][seed_index] = record["mirrored"].get("return_value")
        original_means: dict[str, float] = {}
        mirrored_means: dict[str, float] = {}
        paired_deltas: list[float] = []
        candidate_rows = []
        for key, row in sorted(by_candidate.items()):
            original_values = [float(value) for value in row["original"].values() if value is not None]
            mirrored_values = [float(value) for value in row["mirrored"].values() if value is not None]
            paired = [
                float(row["mirrored"][seed]) - float(row["original"][seed])
                for seed in sorted(set(row["original"]) & set(row["mirrored"]))
                if row["original"].get(seed) is not None and row["mirrored"].get(seed) is not None
            ]
            if original_values:
                original_means[key] = float(np.mean(original_values))
            if mirrored_values:
                mirrored_means[key] = float(np.mean(mirrored_values))
            paired_deltas.extend(paired)
            candidate_rows.append(
                {
                    "candidate_key": key,
                    "candidate": row["candidate"],
                    "original_terminal_count": len(original_values),
                    "mirrored_terminal_count": len(mirrored_values),
                    "paired_terminal_count": len(paired),
                    "original_mean_return": original_means.get(key),
                    "mirrored_mean_return": mirrored_means.get(key),
                    "paired_mean_return_delta": float(np.mean(paired)) if paired else None,
                    "paired_return_deltas": paired,
                }
            )
        rank = _spearman(original_means, mirrored_means, tie_tolerance=tie_tolerance)
        original_probs, original_usable = _top_action_probabilities(
            {key: row["original"] for key, row in by_candidate.items()},
            tie_tolerance=tie_tolerance,
        )
        mirrored_probs, mirrored_usable = _top_action_probabilities(
            {key: row["mirrored"] for key, row in by_candidate.items()},
            tie_tolerance=tie_tolerance,
        )
        common_keys = sorted(set(original_means) & set(mirrored_means))
        mean_deltas = [abs(mirrored_means[key] - original_means[key]) for key in common_keys]
        prob_deltas = [abs(mirrored_probs.get(key, 0.0) - original_probs.get(key, 0.0)) for key in by_candidate]
        total_pairs = len(values)
        paired_terminal_count = sum(
            1
            for record in values
            if record["original"].get("return_value") is not None
            and record["mirrored"].get("return_value") is not None
        )
        output.append(
            {
                "source_state_hash": source_hash,
                "opponent_policy_id": policy_id,
                "candidate_count": len(by_candidate),
                "seed_count_requested": max((len(row["original"]) for row in by_candidate.values()), default=0),
                "paired_rollout_rows": total_pairs,
                "paired_terminal_rows": paired_terminal_count,
                "paired_terminal_rate": paired_terminal_count / total_pairs if total_pairs else 0.0,
                "mean_utility_abs_delta": float(np.mean(mean_deltas)) if mean_deltas else None,
                "max_mean_utility_abs_delta": max(mean_deltas) if mean_deltas else None,
                "paired_return_delta_mean": float(np.mean(paired_deltas)) if paired_deltas else None,
                "expected_ranking_spearman": rank,
                "ranking_agreement": bool(rank is not None and rank >= 0.75),
                "original_top_action_probabilities": original_probs,
                "mirrored_top_action_probabilities": mirrored_probs,
                "top_action_probability_max_abs_delta": max(prob_deltas) if prob_deltas else None,
                "top_action_probability_usable_seed_count": min(original_usable, mirrored_usable),
                "censored_rows": total_pairs - paired_terminal_count,
                "candidates": candidate_rows,
            }
        )
    return output


def evaluate_gates(
    groups: Sequence[Mapping[str, Any]],
    *,
    mean_utility_tolerance: float,
    min_ranking_spearman: float,
    max_top_probability_delta: float,
    min_paired_terminal_rate: float,
) -> dict[str, Any]:
    rankable = [group for group in groups if group.get("expected_ranking_spearman") is not None]
    mean_deltas = [
        float(group["max_mean_utility_abs_delta"])
        for group in groups
        if group.get("max_mean_utility_abs_delta") is not None
    ]
    rank_values = [float(group["expected_ranking_spearman"]) for group in rankable]
    top_deltas = [
        float(group["top_action_probability_max_abs_delta"])
        for group in groups
        if group.get("top_action_probability_max_abs_delta") is not None
    ]
    terminal_rates = [float(group.get("paired_terminal_rate") or 0.0) for group in groups]
    checks = {
        "group_count_positive": bool(groups),
        "all_group_mean_utility_within_tolerance": bool(groups)
        and all(
            group.get("max_mean_utility_abs_delta") is not None
            and float(group["max_mean_utility_abs_delta"]) <= mean_utility_tolerance
            for group in groups
        ),
        "all_groups_rankable": len(rankable) == len(groups) and bool(groups),
        "all_rankable_groups_meet_spearman": bool(rankable)
        and all(float(group["expected_ranking_spearman"]) >= min_ranking_spearman for group in rankable),
        "all_group_top_probability_within_tolerance": bool(groups)
        and all(
            group.get("top_action_probability_max_abs_delta") is not None
            and float(group["top_action_probability_max_abs_delta"]) <= max_top_probability_delta
            for group in groups
        ),
        "all_group_paired_terminal_rate_above_threshold": bool(groups)
        and all(float(group.get("paired_terminal_rate") or 0.0) >= min_paired_terminal_rate for group in groups),
    }
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "rankable_group_count": len(rankable),
        "groups": len(groups),
        "aggregate": {
            "mean_of_group_max_mean_utility_abs_delta": float(np.mean(mean_deltas)) if mean_deltas else None,
            "max_group_mean_utility_abs_delta": max(mean_deltas) if mean_deltas else None,
            "mean_expected_ranking_spearman": float(np.mean(rank_values)) if rank_values else None,
            "ranking_agreement_rate": (
                float(sum(value >= min_ranking_spearman for value in rank_values) / len(rank_values))
                if rank_values
                else 0.0
            ),
            "mean_top_action_probability_max_abs_delta": float(np.mean(top_deltas)) if top_deltas else None,
            "max_top_action_probability_abs_delta": max(top_deltas) if top_deltas else None,
            "mean_paired_terminal_rate": float(np.mean(terminal_rates)) if terminal_rates else None,
        },
        "thresholds": {
            "mean_utility_tolerance": mean_utility_tolerance,
            "min_ranking_spearman": min_ranking_spearman,
            "max_top_action_probability_delta": max_top_probability_delta,
            "min_paired_terminal_rate": min_paired_terminal_rate,
        },
        "note": (
            "Distributional equivalence is primary for equal-speed ties; exact trace equality is intentionally not a gate."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True, help="Dense artifact directory with sources/transitions")
    parser.add_argument("--typed-vocab", type=Path, required=True)
    parser.add_argument("--policy-registry", type=Path, required=True)
    parser.add_argument("--simulator-root", type=Path, default=Path("..") / "pokemon-showdown")
    parser.add_argument("--pin", type=Path, default=Path("config/simulator/pokemon_showdown.json"))
    parser.add_argument("--source-count", type=int, default=0, help="0 selects every speed-tie source")
    parser.add_argument("--source-hash", action="append", default=[], help="Exact hash or prefix; may be repeated")
    parser.add_argument("--selection-seed", type=int, default=20260902)
    parser.add_argument("--candidates-per-source", type=int, default=4)
    parser.add_argument(
        "--opponent-policies",
        default="bc_v3a_typed_recovered,opponent:max-damage-v1",
        help="Comma-separated executable continuation policy IDs",
    )
    parser.add_argument("--future-seeds", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=48)
    parser.add_argument("--wall-clock-cap", type=float, default=60.0)
    parser.add_argument("--policy-device", default="cpu")
    parser.add_argument("--mean-utility-tolerance", type=float, default=0.05)
    parser.add_argument("--min-ranking-spearman", type=float, default=0.75)
    parser.add_argument("--max-top-action-probability-delta", type=float, default=0.15)
    parser.add_argument("--min-paired-terminal-rate", type=float, default=0.90)
    parser.add_argument("--tie-tolerance", type=float, default=1e-6)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if min(args.candidates_per_source, args.future_seeds, args.horizon) <= 0:
        raise SystemExit("candidates-per-source, future-seeds, and horizon must be positive")
    if args.wall_clock_cap <= 0:
        raise SystemExit("wall-clock-cap must be positive")
    if not 0.0 <= args.min_paired_terminal_rate <= 1.0:
        raise SystemExit("min-paired-terminal-rate must be in [0, 1]")
    for name in ("artifact", "typed_vocab", "policy_registry", "pin"):
        value = Path(getattr(args, name)).resolve()
        if name == "artifact":
            if not value.is_dir():
                raise SystemExit(f"required artifact directory not found: {value}")
        elif not value.is_file():
            raise SystemExit(f"required artifact not found: {value}")
        setattr(args, name, value)
    args.simulator_root = args.simulator_root.resolve()
    args.out_dir = args.out_dir.resolve()
    sources_path = args.artifact / "sources.jsonl"
    transitions_path = args.artifact / "transitions.jsonl"
    if not sources_path.is_file() or not transitions_path.is_file():
        raise SystemExit(f"artifact must contain sources.jsonl and transitions.jsonl: {args.artifact}")
    sources = _load_sources(sources_path)
    transitions = _load_transitions(transitions_path)
    pin = SimulatorPin.from_file(args.pin)
    # Dense transitions carry simulator lineage even though they are not
    # ForkSample objects, so validate it directly before running anything.
    commits = {str(row.get("simulator_commit")) for row in transitions if row.get("simulator_commit")}
    if commits and commits != {pin.commit}:
        raise SystemExit(f"transition simulator commit mismatch: expected {pin.commit}, got {sorted(commits)}")
    dist_hashes = {str(row.get("simulator_dist_sha256")).lower() for row in transitions if row.get("simulator_dist_sha256")}
    if dist_hashes and dist_hashes != {str(pin.dist_sha256).lower()}:
        raise SystemExit("transition simulator dist SHA-256 mismatch")
    registry = PolicyRegistry.from_file(args.policy_registry, root=ROOT, require_files=True)
    opponent_policies = [value.strip() for value in str(args.opponent_policies).split(",") if value.strip()]
    for policy_id in opponent_policies:
        registry.resolve(policy_id)
    selected_sources = _select_tie_sources(
        sources,
        source_count=args.source_count,
        source_hashes=args.source_hash,
        selection_seed=args.selection_seed,
    )
    if not selected_sources:
        raise SystemExit("no equal-speed tie sources found")
    candidates_by_source_policy = {
        source.source_state_hash: _representative_candidates(
            transitions,
            source_hash=source.source_state_hash,
            opponent_policies=opponent_policies,
            limit=args.candidates_per_source,
        )
        for source in selected_sources
    }
    missing = [
        {
            "source_state_hash": source.source_state_hash,
            "policies": [policy for policy in opponent_policies if not candidates_by_source_policy[source.source_state_hash].get(policy)],
        }
        for source in selected_sources
        if not any(candidates_by_source_policy[source.source_state_hash].values())
    ]
    if missing:
        raise SystemExit(f"selected tie sources have no candidate rows: {missing[:3]}")
    contracts = [source.feature_contract for source in selected_sources if source.feature_contract]
    feature_contract = dict(contracts[0]) if contracts else build_feature_contract(
        typed_vocab_path=args.typed_vocab,
        mechanics_encoding=True,
    )
    meta_db = MetaDatabase(live_fetch=False)
    adapter_cache: dict[str, Any] = {}
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    source_reports: list[dict[str, Any]] = []
    with ShowdownBattleBridge(simulator_root=args.simulator_root) as bridge:
        backend = ShowdownForkBackend(bridge, wall_clock_cap_s=None)
        for source_number, source in enumerate(selected_sources, 1):
            mirrored: CounterfactualSource | None = None
            try:
                bridge.restore(source.snapshot)
                if stable_state_hash(source.snapshot) != source.source_state_hash:
                    raise ValueError("source snapshot hash does not match source_state_hash")
                mirrored = mirror_source(
                    source,
                    bridge=bridge,
                    typed_vocab=args.typed_vocab,
                    feature_contract=feature_contract,
                    meta_db=meta_db,
                )
                policy_rows = candidates_by_source_policy[source.source_state_hash]
                source_record = {
                    "source_state_hash": source.source_state_hash,
                    "mirrored_source_state_hash": mirrored.source_state_hash,
                    "agent_side_original": source.agent_side,
                    "agent_side_mirrored": mirrored.agent_side,
                    "family_id": (source.team_provenance or {}).get("agent_family_id"),
                    "active_speed_ties_original": _active_speed_ties(source.snapshot),
                    "active_speed_ties_mirrored": _active_speed_ties(mirrored.snapshot),
                    "candidate_counts": {policy: len(rows) for policy, rows in policy_rows.items()},
                }
                source_reports.append(source_record)
                for policy_id in opponent_policies:
                    for item in policy_rows.get(policy_id, []):
                        candidate = item["candidate"]
                        opponent = item["opponent"]
                        policy_context = {
                            "fixed_opponent_choice": opponent.choice,
                            "tie_experiment": True,
                            "opponent_policy_id": policy_id,
                        }
                        sample = ForkSample(
                            source_state_hash=source.source_state_hash,
                            source_state_id=source.source_state_id,
                            action=candidate.to_dict(),
                            candidate=candidate,
                            return_value=None,
                            prng_seed=item.get("base_seed"),
                            opponent_policy_id=policy_id,
                            opponent_checkpoint=None,
                            horizon=args.horizon,
                            requested_horizon=args.horizon,
                            terminal=False,
                            censored=False,
                            state_hash=source.source_state_hash,
                            simulator_commit=pin.commit,
                            simulator_dist_sha256=pin.dist_sha256,
                            agent_policy_id=item.get("agent_policy_id") or registry.target_policy_id,
                            agent_checkpoint=None,
                            policy_context=policy_context,
                            team_provenance=source.team_provenance,
                            source=source,
                        )
                        mirror_sample = replace(
                            sample,
                            source_state_hash=mirrored.source_state_hash,
                            source_state_id=mirrored.source_state_id,
                            source=mirrored,
                            team_provenance=mirrored.team_provenance,
                        )
                        for seed_index in range(args.future_seeds):
                            seed = _common_seed(source.source_state_hash, seed_index, item.get("base_seed"))
                            original_outcome = _run_with_fixed_opponent_first_choice(
                                bridge,
                                backend,
                                sample,
                                registry=registry,
                                typed_vocab=args.typed_vocab,
                                feature_contract=feature_contract,
                                meta_db=meta_db,
                                policy_device=args.policy_device,
                                seed=seed,
                                horizon=args.horizon,
                                wall_clock_cap=args.wall_clock_cap,
                                adapter_cache=adapter_cache,
                            )
                            mirrored_outcome = _run_with_fixed_opponent_first_choice(
                                bridge,
                                backend,
                                mirror_sample,
                                registry=registry,
                                typed_vocab=args.typed_vocab,
                                feature_contract=feature_contract,
                                meta_db=meta_db,
                                policy_device=args.policy_device,
                                seed=seed,
                                horizon=args.horizon,
                                wall_clock_cap=args.wall_clock_cap,
                                adapter_cache=adapter_cache,
                            )
                            records.append(
                                {
                                    "source_state_hash": source.source_state_hash,
                                    "mirrored_source_state_hash": mirrored.source_state_hash,
                                    "source_state_id": source.source_state_id,
                                    "agent_side_original": source.agent_side,
                                    "agent_side_mirrored": mirrored.agent_side,
                                    "family_id": (source.team_provenance or {}).get("agent_family_id"),
                                    "opponent_policy_id": policy_id,
                                    "candidate": candidate.to_dict(),
                                    "candidate_key": _json_key(_candidate_key(candidate)),
                                    "opponent_first_choice": opponent.to_dict(),
                                    "seed_index": seed_index,
                                    "prng_seed": seed,
                                    "original": _outcome_payload(original_outcome),
                                    "mirrored": _outcome_payload(mirrored_outcome),
                                }
                            )
                print(
                    f"[tie-equivalence] {source_number}/{len(selected_sources)} "
                    f"{source.source_state_hash[:12]}",
                    flush=True,
                )
            except Exception as exc:  # pragma: no cover - simulator transport path
                failures.append(
                    {
                        "source_state_hash": source.source_state_hash,
                        "error": repr(exc),
                    }
                )
    groups = summarize_groups(records, tie_tolerance=args.tie_tolerance)
    gates = evaluate_gates(
        groups,
        mean_utility_tolerance=args.mean_utility_tolerance,
        min_ranking_spearman=args.min_ranking_spearman,
        max_top_probability_delta=args.max_top_action_probability_delta,
        min_paired_terminal_rate=args.min_paired_terminal_rate,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact": str(args.artifact),
        "artifact_sources_sha256": _sha256(sources_path),
        "artifact_transitions_sha256": _sha256(transitions_path),
        "typed_vocab": str(args.typed_vocab),
        "typed_vocab_sha256": vocab_fingerprint(args.typed_vocab),
        "policy_registry": str(args.policy_registry),
        "policy_registry_sha256": registry.registry_sha256,
        "target_policy_id": registry.target_policy_id,
        "simulator_pin": str(args.pin),
        "simulator_commit": pin.commit,
        "simulator_dist_sha256": pin.dist_sha256,
        "code_sha256": hashlib.sha256(
            (Path(__file__).read_bytes() + _mirror_code_hash().encode("ascii"))
        ).hexdigest(),
        "selection": {
            "source_count_requested": args.source_count,
            "source_count_selected": len(selected_sources),
            "source_hashes_requested": list(args.source_hash),
            "selection_seed": args.selection_seed,
            "candidates_per_source": args.candidates_per_source,
            "opponent_policies": opponent_policies,
        },
        "rollout": {
            "future_seeds_per_candidate": args.future_seeds,
            "horizon_requested": args.horizon,
            "wall_clock_cap_s": args.wall_clock_cap,
            "common_random_numbers": True,
            "candidate_independent_seed_derivation": True,
            "fixed_first_opponent_choice": True,
        },
        "source_reports": source_reports,
        "paired_records": records,
        "groups": groups,
        "gates": gates,
        "failures": failures,
        "status": "completed" if not failures else "incomplete",
        "promotion": "diagnostic_only_disconnected_from_q_reranking_ppo_and_live_play",
    }
    path = args.out_dir / "tie_equivalence_report.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(path),
                "status": report["status"],
                "gates": gates,
                "sources": len(selected_sources),
                "paired_rows": len(records),
                "failures": len(failures),
            },
            indent=2,
        )
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
