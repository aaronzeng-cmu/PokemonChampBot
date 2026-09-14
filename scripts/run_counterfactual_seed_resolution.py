#!/usr/bin/env python3
"""Run a bounded common-random seed-resolution canary.

The canary deliberately reuses a small, stratified set of self-contained
validation snapshots.  It adds future seeds to every shared candidate surface
for the recovered V3a and simulator-native MaxDamage continuation policies,
then adds seeds 16--31 only to action pairs whose 16-seed top gap is still
ambiguous.  No Q head is trained and no result is connected to reranking,
PPO, or live play.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

# Force a non-interactive backend: the canary runs from conda/CI shells and
# should never try to open a desktop window while writing its diagnostic plot.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_counterfactual_label_reliability import analyze_rows  # noqa: E402
from scripts.recensor_counterfactual_forks import _binding_checkpoint, _callbacks  # noqa: E402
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
    StateForkCollector,
    assert_artifact_simulator_pin,
    load_jsonl,
    write_jsonl,
)


POLICY_IDS = ("bc_v3a_typed_recovered", "opponent:max-damage-v1")
SEED_CURVE = (4, 8, 16, 32)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _seed_key(value: Any) -> str:
    return _json_key(value)


def _seed_sort_key(value: Any) -> tuple[Any, ...]:
    if isinstance(value, (list, tuple)):
        try:
            return (0, *tuple(int(item) for item in value))
        except (TypeError, ValueError):
            return (1, _json_key(value))
    return (1, _json_key(value))


def _source_phase(source: CounterfactualSource) -> str:
    snapshot = source.snapshot if isinstance(source.snapshot, Mapping) else {}
    try:
        turn = int(snapshot.get("turn") or 0)
    except (TypeError, ValueError):
        turn = 0
    if turn <= 2:
        return "early"
    if turn <= 8:
        return "middle"
    return "late"


def _source_kind(source: CounterfactualSource) -> str:
    flags = tuple(bool(value) for value in (source.force_switch or ()))
    if any(flags):
        return "forced_switch"
    if str(source.request_type or "") == "switch":
        return "switch"
    if str(source.request_type or "") == "move":
        return "move"
    return str(source.request_type or "unknown")


def _source_family(source: CounterfactualSource) -> str:
    provenance = dict(source.team_provenance or {})
    learner = provenance.get("learner")
    if isinstance(learner, Mapping) and learner.get("family_id"):
        return str(learner["family_id"])
    return str(provenance.get("agent_family_id") or "unknown")


def _source_meta(source: CounterfactualSource) -> dict[str, Any]:
    provenance = dict(source.team_provenance or {})
    learner = provenance.get("learner") if isinstance(provenance.get("learner"), Mapping) else {}
    opponent = provenance.get("opponent") if isinstance(provenance.get("opponent"), Mapping) else {}
    return {
        "source_state_hash": source.source_state_hash,
        "source_state_id": source.source_state_id,
        "battle_id": source.battle_id,
        "orientation": source.agent_side,
        "request_type": source.request_type,
        "source_kind": _source_kind(source),
        "phase": _source_phase(source),
        "force_switch": list(source.force_switch or []),
        "agent_family_id": _source_family(source),
        "opponent_family_id": provenance.get("opponent_family_id") or opponent.get("family_id"),
        "agent_team_id": learner.get("team_id") or provenance.get("agent_team_id"),
        "opponent_team_id": opponent.get("team_id") or provenance.get("opponent_team_id"),
    }


def _select_sources(rows: list[ForkSample], count: int, seed: int) -> list[CounterfactualSource]:
    """Select sources round-robin across orientation, kind, phase, and family."""

    by_hash: dict[str, CounterfactualSource] = {}
    for row in rows:
        if row.source is not None and row.source.snapshot is not None:
            by_hash.setdefault(row.source_state_hash, row.source)
    if len(by_hash) < count:
        raise ValueError(f"requested {count} sources but artifact has only {len(by_hash)} snapshots")
    buckets: dict[tuple[str, str, str], list[CounterfactualSource]] = defaultdict(list)
    for source in by_hash.values():
        buckets[(source.agent_side, _source_kind(source), _source_phase(source))].append(source)
    rng = random.Random(seed)
    for bucket in buckets.values():
        bucket.sort(key=lambda source: source.source_state_hash)
        rng.shuffle(bucket)

    selected: list[CounterfactualSource] = []
    selected_hashes: set[str] = set()
    selected_families: Counter[str] = Counter()

    def take(source: CounterfactualSource) -> None:
        if len(selected) >= count or source.source_state_hash in selected_hashes:
            return
        selected.append(source)
        selected_hashes.add(source.source_state_hash)
        selected_families[_source_family(source)] += 1

    # Reserve both orientations for each major decision kind where available.
    for kind in ("forced_switch", "switch", "move"):
        for orientation in ("p1", "p2"):
            candidates = [
                source
                for key, values in buckets.items()
                if key[0] == orientation and key[1] == kind
                for source in values
            ]
            candidates.sort(key=lambda source: (selected_families[_source_family(source)], source.source_state_hash))
            if candidates:
                take(candidates[0])

    # Fill phase bins in deterministic round-robin order, preferring families
    # not already represented so a single common roster cannot dominate.
    keys = sorted(buckets)
    cursor = 0
    while len(selected) < count and keys:
        key = keys[cursor % len(keys)]
        cursor += 1
        candidates = [source for source in buckets[key] if source.source_state_hash not in selected_hashes]
        if not candidates:
            if cursor >= len(keys) * 2:
                break
            continue
        candidates.sort(key=lambda source: (selected_families[_source_family(source)], source.source_state_hash))
        take(candidates[0])
    if len(selected) < count:
        for source in sorted(by_hash.values(), key=lambda value: value.source_state_hash):
            take(source)
            if len(selected) >= count:
                break
    return selected[:count]


def _candidate_maps(
    rows: Iterable[ForkSample],
    selected_hashes: set[str],
) -> dict[tuple[str, str], dict[tuple[int, int, str], ForkSample]]:
    maps: dict[tuple[str, str], dict[tuple[int, int, str], ForkSample]] = defaultdict(dict)
    for row in rows:
        if row.source_state_hash not in selected_hashes or row.candidate is None:
            continue
        if row.opponent_policy_id not in POLICY_IDS:
            continue
        key = (row.source_state_hash, row.opponent_policy_id)
        candidate_key = (row.candidate.slot0, row.candidate.slot1, row.candidate.choice)
        maps[key].setdefault(candidate_key, row)
    return maps


def _common_candidate_groups(
    rows: list[ForkSample],
    sources: list[CounterfactualSource],
) -> dict[tuple[str, str], dict[tuple[int, int, str], ForkSample]]:
    maps = _candidate_maps(rows, {source.source_state_hash for source in sources})
    groups: dict[tuple[str, str], dict[tuple[int, int, str], ForkSample]] = {}
    for source in sources:
        left = maps.get((source.source_state_hash, POLICY_IDS[0]), {})
        right = maps.get((source.source_state_hash, POLICY_IDS[1]), {})
        common = sorted(set(left) & set(right))
        if not common:
            continue
        for policy in POLICY_IDS:
            policy_map = left if policy == POLICY_IDS[0] else right
            groups[(source.source_state_hash, policy)] = {key: policy_map[key] for key in common}
    return groups


def _rollout_seed_base(source: CounterfactualSource) -> int:
    provenance = dict(source.team_provenance or {})
    value = provenance.get("rollout_seed")
    if value is None:
        raise ValueError(f"source {source.source_state_hash} has no scheduler rollout_seed")
    return int(value)


def _future_seed(source: CounterfactualSource, index: int) -> list[int]:
    base = _rollout_seed_base(source)
    return [base + index, 17 + index, 101 + index, 1001 + index]


def _filter_seed_count(rows: list[ForkSample], count: int) -> list[ForkSample]:
    """Keep the first ``count`` common seeds per source/continuation policy."""

    grouped: dict[tuple[str, str], set[str]] = defaultdict(set)
    seed_values: dict[str, Any] = {}
    for row in rows:
        if row.source is None or row.candidate is None or row.opponent_policy_id not in POLICY_IDS:
            continue
        key = (row.source_state_hash, row.opponent_policy_id)
        seed = _seed_key(row.prng_seed)
        grouped[key].add(seed)
        seed_values[seed] = row.prng_seed
    allowed: dict[tuple[str, str], set[str]] = {}
    for key, seeds in grouped.items():
        ordered = sorted(seeds, key=lambda value: _seed_sort_key(seed_values[value]))
        allowed[key] = set(ordered[:count])
    return [
        row
        for row in rows
        if row.candidate is not None
        and row.opponent_policy_id in POLICY_IDS
        and _seed_key(row.prng_seed) in allowed.get((row.source_state_hash, row.opponent_policy_id), set())
    ]


def _curve_entry(
    rows: list[ForkSample],
    seed_count: int,
    *,
    adaptive_pair_keys: Iterable[tuple[str, str, tuple[int, int, str]]] | None = None,
) -> dict[str, Any]:
    filtered = _filter_seed_count(rows, seed_count)
    analysis = analyze_rows(filtered, min_seeds_per_half=seed_count // 2)
    # At 32 seeds phase two intentionally contains only the full-surface
    # top/runner-up pair.  A full-surface analysis would intersect those
    # actions with the other 16-seed candidates and report no rankable move
    # groups.  Analyze the adaptive pairs separately so the 32-seed point is a
    # real paired tie-resolution measurement rather than an empty bucket.
    adaptive_analysis: dict[str, Any] | None = None
    if adaptive_pair_keys is not None:
        pair_key_set = set(adaptive_pair_keys)
        pair_rows = [
            row
            for row in filtered
            if row.candidate is not None
            and (
                row.source_state_hash,
                row.opponent_policy_id,
                (row.candidate.slot0, row.candidate.slot1, row.candidate.choice),
            )
            in pair_key_set
        ]
        adaptive_analysis = analyze_rows(pair_rows, min_seeds_per_half=seed_count // 2)
    plotted_analysis = adaptive_analysis or analysis
    summary = analysis["summary"]
    plotted_summary = plotted_analysis["summary"]
    move = plotted_analysis["by_request_type"].get("move") or {}
    per_policy = {
        policy: plotted_analysis["by_opponent_policy"].get(policy) or {}
        for policy in POLICY_IDS
    }
    return {
        "seed_count": seed_count,
        "rows": len(filtered),
        "analysis": analysis,
        "adaptive_pair_analysis": adaptive_analysis,
        "summary": summary,
        "plot_summary": plotted_summary,
        "move_summary": move,
        "per_policy": per_policy,
        "scope": (
            "adaptive_top_runner_pairs"
            if adaptive_analysis is not None
            else "full_candidate_surface"
        ),
        "gate": {
            "move_selected_action_agreement_at_least_85pct": (
                move.get("selected_action_agreement_rate") is not None
                and move.get("selected_action_agreement_rate") >= 0.85
            ),
            "move_cross_half_regret_at_most_0_08": (
                move.get("mean_cross_half_regret") is not None
                and move.get("mean_cross_half_regret") <= 0.08
            ),
            "move_top_gaps_resolved_at_least_50pct": (
                move.get("top_gap_exceeds_95_rate") is not None
                and move.get("top_gap_exceeds_95_rate") >= 0.50
            ),
            "scope": (
                "adaptive_top_runner_pairs"
                if adaptive_analysis is not None
                else "full_candidate_surface"
            ),
        },
    }


def _ambiguous_actions(curve_entry: Mapping[str, Any]) -> list[tuple[str, str, tuple[int, int, str]]]:
    """Return top/runner-up action keys for unresolved 16-seed groups."""

    result: list[tuple[str, str, tuple[int, int, str]]] = []
    analysis = curve_entry["analysis"]
    for group in analysis.get("groups", []):
        if not group.get("rankable") or not group.get("informative"):
            continue
        if group.get("full_top_gap_exceeds_95"):
            continue
        source_hash = str(group.get("source_state_hash"))
        policy = str(group.get("opponent_policy_id"))
        for field in ("full_best_action", "full_runner_up_action"):
            action = group.get(field)
            if isinstance(action, list) and len(action) == 2:
                # The choice string is resolved from the selected group map.
                result.append((source_hash, policy, (int(action[0]), int(action[1]), "")))
    return result


def _resolve_action_keys(
    ambiguous: Iterable[tuple[str, str, tuple[int, int, str]]],
    groups: Mapping[tuple[str, str], Mapping[tuple[int, int, str], ForkSample]],
) -> list[tuple[str, str, tuple[int, int, str]]]:
    resolved: list[tuple[str, str, tuple[int, int, str]]] = []
    seen: set[tuple[str, str, tuple[int, int, str]]] = set()
    for source_hash, policy, (slot0, slot1, _choice) in ambiguous:
        group = groups.get((source_hash, policy), {})
        match = next(
            (key for key in group if key[0] == slot0 and key[1] == slot1),
            None,
        )
        if match is None:
            continue
        key = (source_hash, policy, match)
        if key not in seen:
            seen.add(key)
            resolved.append(key)
    return resolved


def _plot_curve(curves: list[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    seeds = [int(entry["seed_count"]) for entry in curves]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    metrics = (
        ("selected_action_agreement_rate", "Selected-action agreement", (0.0, 1.0)),
        ("mean_cross_half_regret", "Cross-half regret", None),
        ("top_gap_exceeds_95_rate", "Resolved top gaps", (0.0, 1.0)),
    )
    colors = {POLICY_IDS[0]: "#2563eb", POLICY_IDS[1]: "#d97706"}
    labels = {POLICY_IDS[0]: "V3a continuation", POLICY_IDS[1]: "MaxDamage continuation"}
    for axis, (field, title, limits) in zip(axes, metrics):
        for policy in POLICY_IDS:
            values = [
                (entry["per_policy"][policy].get(field) if entry["per_policy"].get(policy) else None)
                for entry in curves
            ]
            x = [seed for seed, value in zip(seeds, values) if value is not None]
            y = [value for value in values if value is not None]
            if x:
                axis.plot(x, y, marker="o", label=labels[policy], color=colors[policy])
        axis.set_xticks(seeds)
        axis.set_title(title)
        axis.set_xlabel("Common future seeds per action")
        axis.grid(alpha=0.25)
        if limits is not None:
            axis.set_ylim(*limits)
    axes[0].set_ylabel("Rate")
    axes[1].set_ylabel("Lower is better")
    axes[2].set_ylabel("Rate")
    axes[0].legend(loc="best", fontsize=8)
    fig.suptitle("Counterfactual terminal-label reliability")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _binding_callbacks(
    bridge: ShowdownBattleBridge,
    sample: ForkSample,
    registry: PolicyRegistry,
    typed_vocab: Path,
    feature_contract: dict[str, Any],
    meta_db: MetaDatabase,
    policy_device: str,
    cache: dict[str, Any],
) -> tuple[Any, Any, Any, Any]:
    return _callbacks(
        bridge=bridge,
        sample=sample,
        registry=registry,
        typed_vocab=typed_vocab,
        feature_contract=feature_contract,
        meta_db=meta_db,
        policy_device=policy_device,
        adapter_cache=cache,
    )


def _collect_extra(
    *,
    groups: Mapping[tuple[str, str], Mapping[tuple[int, int, str], ForkSample]],
    sources: Mapping[str, CounterfactualSource],
    keys: Iterable[tuple[str, str, tuple[int, int, str]]],
    seed_indices: Iterable[int],
    args: argparse.Namespace,
    registry: PolicyRegistry,
    feature_contract: dict[str, Any],
) -> list[ForkSample]:
    keys = list(keys)
    seed_indices = tuple(int(index) for index in seed_indices)
    if not keys:
        return []
    meta_db = MetaDatabase(live_fetch=False)
    adapter_cache: dict[str, Any] = {}
    grouped_keys: dict[tuple[str, str], list[tuple[int, int, str]]] = defaultdict(list)
    for source_hash, policy, candidate_key in keys:
        grouped_keys[(source_hash, policy)].append(candidate_key)
    output: list[ForkSample] = []
    with ShowdownBattleBridge(simulator_root=args.simulator_root) as bridge:
        backend = ShowdownForkBackend(bridge, wall_clock_cap_s=None)
        collector = StateForkCollector(
            backend,
            simulator_commit=args.pin_payload["commit"],
            simulator_dist_sha256=args.pin_payload["dist_sha256"],
        )
        for index, ((source_hash, policy), candidate_keys) in enumerate(sorted(grouped_keys.items()), 1):
            source = sources[source_hash]
            representative = groups[(source_hash, policy)][candidate_keys[0]]
            bridge.restore(source.snapshot)
            agent_callback, opponent_callback, agent_binding, opponent_binding = _binding_callbacks(
                bridge,
                representative,
                registry,
                args.typed_vocab,
                feature_contract,
                meta_db,
                args.policy_device,
                adapter_cache,
            )
            candidates = [groups[(source_hash, policy)][key].candidate for key in candidate_keys]
            candidates = [candidate for candidate in candidates if candidate is not None]
            if not candidates:
                continue
            seed_values = [_future_seed(source, seed_index) for seed_index in seed_indices]
            context = dict(representative.policy_context or {})
            context["seed_resolution"] = {
                "seed_indices": list(seed_indices),
                "requested_horizon": args.horizon,
                "canary_id": args.canary_id,
            }
            rows = collector.collect(
                candidates,
                agent_side=source.agent_side,
                opponent_policy_id=policy,
                opponent_checkpoint=_binding_checkpoint(opponent_binding),
                opponent_policy=opponent_callback,
                agent_policy=agent_callback,
                horizon=args.horizon,
                requested_horizon=args.horizon,
                prng_seeds=seed_values,
                source_state_id=source.source_state_id,
                source=source,
                strict_candidates=True,
                wall_clock_cap_s=args.wall_clock_cap,
                agent_policy_id=representative.agent_policy_id or registry.target_policy_id,
                agent_checkpoint=_binding_checkpoint(agent_binding),
                policy_context=context,
            )
            output.extend(rows)
            print(
                f"[seed-resolution] {index}/{len(grouped_keys)} groups, "
                f"{len(output)} rows",
                flush=True,
            )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forks", type=Path, required=True)
    parser.add_argument("--typed-vocab", type=Path, required=True)
    parser.add_argument("--policy-registry", type=Path, required=True)
    parser.add_argument("--simulator-root", type=Path, default=Path("..") / "pokemon-showdown")
    parser.add_argument("--pin", type=Path, default=Path("config/simulator/pokemon_showdown.json"))
    parser.add_argument("--source-count", type=int, default=24)
    parser.add_argument("--selection-seed", type=int, default=20260831)
    parser.add_argument("--horizon", type=int, default=48)
    parser.add_argument("--wall-clock-cap", type=float, default=60.0)
    parser.add_argument("--policy-device", default="cpu")
    parser.add_argument("--canary-id", default="seed_resolution_v1")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.source_count <= 0 or args.horizon <= 0 or args.wall_clock_cap <= 0:
        raise SystemExit("source-count, horizon, and wall-clock-cap must be positive")
    for name in ("forks", "typed_vocab", "policy_registry", "pin"):
        value = Path(getattr(args, name)).resolve()
        if not value.is_file():
            raise SystemExit(f"required artifact not found: {value}")
        setattr(args, name, value)
    args.simulator_root = args.simulator_root.resolve()
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(args.forks)
    pin = SimulatorPin.from_file(args.pin)
    assert_artifact_simulator_pin(rows, pin)
    args.pin_payload = {
        "repository": pin.repository,
        "commit": pin.commit,
        "package_version": pin.package_version,
        "format_id": pin.format_id,
        "dist_sha256": pin.dist_sha256,
    }
    registry = PolicyRegistry.from_file(args.policy_registry, root=ROOT, require_files=True)
    if registry.target_policy_id != "bc_v3a_typed_recovered":
        raise SystemExit(
            "seed-resolution canary requires recovered typed V3a as registry target; "
            f"got {registry.target_policy_id!r}"
        )
    if any(row.source is None or row.source.snapshot is None for row in rows):
        raise SystemExit("every input row must carry a self-contained source snapshot")
    sources = _select_sources(rows, args.source_count, args.selection_seed)
    source_by_hash = {source.source_state_hash: source for source in sources}
    groups = _common_candidate_groups(rows, sources)
    if not groups:
        raise SystemExit("selected sources have no common V3a/MaxDamage candidate surfaces")
    # Reuse only the candidate surface that is present for both continuation
    # policies.  Keeping policy-specific candidates here would make the
    # 4/8/16/32-seed curves compare different action sets and could also
    # create misleading non-rankable groups.
    selected_rows = []
    for row in rows:
        if row.source_state_hash not in source_by_hash:
            continue
        if row.opponent_policy_id not in POLICY_IDS or row.candidate is None:
            continue
        candidate_key = (row.candidate.slot0, row.candidate.slot1, row.candidate.choice)
        if candidate_key in groups.get((row.source_state_hash, row.opponent_policy_id), {}):
            selected_rows.append(row)
    feature_contracts = [source.feature_contract for source in sources if source.feature_contract]
    feature_contract = dict(feature_contracts[0]) if feature_contracts else build_feature_contract(
        typed_vocab_path=args.typed_vocab,
        mechanics_encoding=True,
    )

    # Phase 1 adds seeds 4--15 to every common action for both continuations.
    all_group_keys = [
        (source_hash, policy, candidate_key)
        for (source_hash, policy), candidate_map in sorted(groups.items())
        for candidate_key in sorted(candidate_map)
    ]
    phase1_rows = _collect_extra(
        groups=groups,
        sources=source_by_hash,
        keys=all_group_keys,
        seed_indices=range(4, 16),
        args=args,
        registry=registry,
        feature_contract=feature_contract,
    )
    combined = selected_rows + phase1_rows
    curve_4_8_16 = [_curve_entry(combined, seed_count) for seed_count in (4, 8, 16)]
    ambiguous = _resolve_action_keys(_ambiguous_actions(curve_4_8_16[-1]), groups)

    # Phase 2 adds seeds 16--31 only to unresolved top/runner-up action pairs.
    phase2_rows = _collect_extra(
        groups=groups,
        sources=source_by_hash,
        keys=ambiguous,
        seed_indices=range(16, 32),
        args=args,
        registry=registry,
        feature_contract=feature_contract,
    )
    combined.extend(phase2_rows)
    curves = curve_4_8_16 + [
        _curve_entry(combined, 32, adaptive_pair_keys=ambiguous)
    ]
    report_path = args.out_dir / "seed_resolution_report.json"
    forks_path = args.out_dir / "forks.jsonl"
    sources_path = args.out_dir / "sources.jsonl"
    write_jsonl(forks_path, combined)
    # ``write_jsonl`` is intentionally typed for ForkSample rows.  Sources
    # have a separate ``to_dict`` schema, so serialize them explicitly rather
    # than relying on an accidental ``as_dict`` compatibility path.
    sources_path.parent.mkdir(parents=True, exist_ok=True)
    with sources_path.open("w", encoding="utf-8") as handle:
        for source in sources:
            handle.write(json.dumps(source.to_dict(), ensure_ascii=False) + "\n")
    plot_path = args.out_dir / "seed_resolution_curve.png"
    _plot_curve(curves, plot_path)

    by_kind = Counter(_source_kind(source) for source in sources)
    by_phase = Counter(_source_phase(source) for source in sources)
    by_orientation = Counter(source.agent_side for source in sources)
    families = sorted({_source_family(source) for source in sources})
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "canary_id": args.canary_id,
        "input_forks": str(args.forks),
        "input_forks_sha256": _sha256(args.forks),
        "runner_code_sha256": _sha256(Path(__file__).resolve()),
        "typed_vocab": str(args.typed_vocab),
        "typed_vocab_sha256": vocab_fingerprint(args.typed_vocab),
        "policy_registry": str(args.policy_registry),
        "policy_registry_sha256": registry.registry_sha256,
        "target_policy_id": registry.target_policy_id,
        "continuation_policies": list(POLICY_IDS),
        "simulator_pin": args.pin_payload,
        "simulator_root": str(args.simulator_root),
        "selection": {
            "source_count_requested": args.source_count,
            "source_count_selected": len(sources),
            "selection_seed": args.selection_seed,
            "by_kind": dict(sorted(by_kind.items())),
            "by_phase": dict(sorted(by_phase.items())),
            "by_orientation": dict(sorted(by_orientation.items())),
            "family_count": len(families),
            "family_ids": families,
            "source_metadata": [_source_meta(source) for source in sources],
        },
        "collection": {
            "horizon": args.horizon,
            "wall_clock_cap_s": args.wall_clock_cap,
            "base_seed_count": 4,
            "phase1_seed_indices": list(range(4, 16)),
            "phase2_seed_indices": list(range(16, 32)),
            "common_candidate_groups": len(all_group_keys),
            "ambiguous_action_groups_at_16": len(ambiguous),
            "ambiguous_source_policy_groups_at_16": len(
                {(source_hash, policy) for source_hash, policy, _ in ambiguous}
            ),
            "base_rows_reused": len(selected_rows),
            "phase1_rows_written": len(phase1_rows),
            "phase2_rows_written": len(phase2_rows),
            "rows_written": len(combined),
            "sources_artifact": str(sources_path),
            "forks_artifact": str(forks_path),
        },
        "reliability_curve": curves,
        "gate": {
            "definition": {
                "move_selected_action_agreement": ">= 0.85",
                "move_cross_half_regret": "<= 0.08",
                "move_top_gap_resolution": ">= 0.50",
            },
            "seed_16": curves[2]["gate"],
            "seed_32": curves[3]["gate"],
            "passes_at_16": all(curves[2]["gate"].values()),
            "passes_at_32": all(curves[3]["gate"].values()),
        },
        "plot": str(plot_path),
        "status": "completed",
        "promotion": "diagnostic_only_disconnected_from_q_training_reranking_ppo_and_live_play",
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(report_path),
                "sources": len(sources),
                "common_candidate_groups": len(all_group_keys),
                "ambiguous_action_groups_at_16": len(ambiguous),
                "rows": len(combined),
                "passes_at_16": report["gate"]["passes_at_16"],
                "passes_at_32": report["gate"]["passes_at_32"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
