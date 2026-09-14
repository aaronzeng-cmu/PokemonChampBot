#!/usr/bin/env python3
"""Replay a paired p1/p2 mirror of self-contained counterfactual states.

The input artifact already contains the exact teams, brought-four order,
source snapshot, canonical candidate, continuation policy, and future PRNG
seed.  This runner side-swaps each selected snapshot, rebuilds the
first-person packet for the opposite protocol side, and replays the same
candidate/policy/seed/horizon.  Stored original outcomes are compared with the
fresh mirrored outcomes.  A mismatch is retained in the report rather than
being hidden behind an aggregate win rate.

This is a validation control only.  It writes a paired artifact and report but
never trains, reranks, or changes live-play behavior.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.recensor_counterfactual_forks import _callbacks  # noqa: E402
from scripts.run_counterfactual_pilot import _view_and_source  # noqa: E402
from src.core.data.typed_vocab import vocab_fingerprint  # noqa: E402
from src.core.training.data_contract import build_feature_contract  # noqa: E402
from src.doubles.planning.meta_database import MetaDatabase  # noqa: E402
from src.doubles.rl.policy_registry import PolicyRegistry  # noqa: E402
from src.doubles.rl.state_fork_collector import (  # noqa: E402
    CounterfactualSource,
    ForkSample,
    ShowdownBattleBridge,
    ShowdownForkBackend,
    SimulatorPin,
    StateForkCollector,
    assert_artifact_simulator_pin,
    load_jsonl,
    stable_state_hash,
    write_jsonl,
)
from src.doubles.rl.symmetry import mirror_snapshot  # noqa: E402


_STATE_INDEX_RE = re.compile(r"(?:^|:)state_(\d+)")


def opposite_side(side: str) -> str:
    if side not in {"p1", "p2"}:
        raise ValueError(f"unknown side {side!r}")
    return "p2" if side == "p1" else "p1"


def state_index(source: CounterfactualSource) -> int:
    match = _STATE_INDEX_RE.search(str(source.source_state_id or ""))
    return int(match.group(1)) if match else 0


def _json_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _mirror_mapping(value: Mapping[str, Any] | None, *, source_hash: str, agent_side: str) -> dict[str, Any] | None:
    if value is None:
        return None
    result = json.loads(json.dumps(dict(value), ensure_ascii=False))
    result["mirrored"] = True
    result["mirror_of_source_state_hash"] = source_hash
    result["original_agent_side"] = agent_side
    result["agent_side"] = opposite_side(agent_side)
    result["opponent_side"] = agent_side
    return result


def mirror_source(
    source: CounterfactualSource,
    *,
    bridge: ShowdownBattleBridge,
    typed_vocab: Path,
    feature_contract: dict[str, Any],
    meta_db: MetaDatabase,
) -> CounterfactualSource:
    """Side-swap and rebuild a source packet from the pinned simulator."""

    if source.snapshot is None:
        raise ValueError(f"source {source.source_state_hash} has no snapshot")
    original_side = source.agent_side
    mirrored_side = opposite_side(original_side)
    mirrored_snapshot = mirror_snapshot(source.snapshot)
    bridge.restore(mirrored_snapshot)
    captured = bridge.snapshot()
    if str(captured.get("state_hash")) != stable_state_hash(mirrored_snapshot):
        raise ValueError(
            "restored mirror snapshot hash differs from the exact side-swapped snapshot"
        )
    if stable_state_hash(mirrored_snapshot) == source.source_state_hash:
        raise ValueError("mirror transform did not change source state hash")
    rebuilt, _view, _mask0, _mask1, _request = _view_and_source(
        bridge,
        # Keep the physical battle identity stable so deterministic move
        # imputation and packet construction use the same seed material.
        battle_id=source.battle_id or source.source_state_hash,
        state_index=state_index(source),
        history=[],
        typed_vocab=typed_vocab,
        feature_contract=feature_contract,
        meta_db=meta_db,
        agent_side=mirrored_side,
    )
    provenance = _mirror_mapping(
        source.team_provenance,
        source_hash=source.source_state_hash,
        agent_side=original_side,
    )
    return replace(
        rebuilt,
        source_state_id=f"{source.source_state_id or source.source_state_hash}:mirror",
        team_provenance=provenance,
    )


def _packet(source: CounterfactualSource) -> dict[str, Any]:
    tokens = source.tokens
    # Stored artifacts use either a flattened (39, 25) trajectory or an
    # explicit (depth, 13, 25) list.  Compare the current frame only: prior
    # history is intentionally not reconstructed when a source snapshot is
    # mirrored and is not part of the side-symmetry invariant.
    try:
        import numpy as np

        array = np.asarray(tokens, dtype=np.int64)
        if array.ndim == 2 and array.shape[0] >= 13:
            tokens = array[-13:].tolist()
        elif array.ndim == 3:
            tokens = array[-1].tolist()
    except (TypeError, ValueError):
        if isinstance(tokens, list) and tokens and isinstance(tokens[0], list) and tokens[0] and isinstance(tokens[0][0], list):
            tokens = tokens[-1]
    return {
        "tokens": tokens,
        "mask_slot0": list(source.mask_slot0 or []),
        "mask_slot1": list(source.mask_slot1 or []),
        "roster_species": list(source.roster_species),
        "request_type": source.request_type,
        "force_switch": list(source.force_switch or []),
    }


def select_sources(samples: list[ForkSample], limit: int = 0) -> list[CounterfactualSource]:
    """Select a deterministic, orientation/request-stratified source sample."""

    sources: dict[str, CounterfactualSource] = {}
    for sample in samples:
        if sample.source is not None:
            sources.setdefault(sample.source_state_hash, sample.source)
    ordered = sorted(sources.values(), key=lambda source: source.source_state_hash)
    if limit <= 0 or limit >= len(ordered):
        return ordered
    buckets: dict[tuple[str, str, bool], list[CounterfactualSource]] = defaultdict(list)
    for source in ordered:
        flags = [bool(value) for value in source.force_switch or []]
        buckets[(source.agent_side, str(source.request_type or ""), any(flags))].append(source)
    keys = sorted(buckets)
    selected: list[CounterfactualSource] = []
    cursor = 0
    while len(selected) < limit and keys:
        key = keys[cursor % len(keys)]
        if buckets[key]:
            selected.append(buckets[key].pop(0))
        keys = [item for item in keys if buckets[item]]
        cursor += 1
    return selected


def _candidate_key(sample: ForkSample) -> tuple[int, int, str]:
    candidate = sample.candidate
    if candidate is None:
        raise ValueError("mirrored validation requires canonical candidate rows")
    return candidate.slot0, candidate.slot1, candidate.choice


def _action_seed_key(sample: ForkSample) -> tuple[int, int, str, str]:
    """Identify a candidate/seed within one source/policy/horizon group."""

    candidate = sample.candidate
    if candidate is None:
        raise ValueError("mirrored validation requires canonical candidates")
    return (
        int(candidate.slot0),
        int(candidate.slot1),
        str(candidate.choice),
        _json_key(sample.prng_seed),
    )


def _paired_comparison(original: ForkSample, mirrored: ForkSample) -> dict[str, Any]:
    seed_match = _json_key(original.prng_seed) == _json_key(mirrored.prng_seed)
    return_match = (
        (original.return_value is None and mirrored.return_value is None)
        or (
            original.return_value is not None
            and mirrored.return_value is not None
            and abs(float(original.return_value) - float(mirrored.return_value)) <= 1e-6
        )
    )
    numeric_return_match = (
        original.return_value is not None
        and mirrored.return_value is not None
        and abs(float(original.return_value) - float(mirrored.return_value)) <= 1e-6
    )
    return {
        "source_state_hash": original.source_state_hash,
        "mirrored_source_state_hash": mirrored.source_state_hash,
        "source_state_id": original.source_state_id,
        "opponent_policy_id": original.opponent_policy_id,
        "candidate": original.candidate.to_dict() if original.candidate else original.action,
        "prng_seed": original.prng_seed,
        "horizon": original.horizon,
        "original": {
            "return_value": original.return_value,
            "terminal": bool(original.terminal),
            "censored": bool(original.censored),
            "terminal_status": original.terminal_status,
            "state_hash": original.state_hash,
        },
        "mirrored": {
            "return_value": mirrored.return_value,
            "terminal": bool(mirrored.terminal),
            "censored": bool(mirrored.censored),
            "terminal_status": mirrored.terminal_status,
            "state_hash": mirrored.state_hash,
        },
        "outcome_match": (
            bool(original.terminal) == bool(mirrored.terminal)
            and bool(original.censored) == bool(mirrored.censored)
            and original.terminal_status == mirrored.terminal_status
            and return_match
            and seed_match
        ),
        "return_match": return_match,
        "numeric_return_match": numeric_return_match,
        "both_returns_missing": original.return_value is None and mirrored.return_value is None,
        "seed_match": seed_match,
        "status_match": original.terminal_status == mirrored.terminal_status,
        "censor_match": bool(original.censored) == bool(mirrored.censored),
    }


def _pair_slice_stats(
    pairs: list[dict[str, Any]],
    sources: Mapping[str, CounterfactualSource],
) -> dict[str, dict[str, Any]]:
    """Summarize mirror agreement by policy, orientation, and request slice."""

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        source = sources.get(str(pair.get("source_state_hash")))
        if source is None:
            continue
        force = tuple(bool(value) for value in source.force_switch or [])
        key = "|".join(
            (
                str(pair.get("opponent_policy_id") or "<unknown>"),
                str(source.agent_side),
                str(source.request_type or "<unknown>"),
                "forced" if any(force) else "ordinary",
            )
        )
        buckets[key].append(pair)
    output: dict[str, dict[str, Any]] = {}
    for key, values in sorted(buckets.items()):
        output[key] = {
            "rows": len(values),
            "outcome_matches": sum(bool(value.get("outcome_match")) for value in values),
            "outcome_match_rate": sum(bool(value.get("outcome_match")) for value in values) / len(values),
            "return_matches": sum(bool(value.get("return_match")) for value in values),
            "numeric_return_matches": sum(bool(value.get("numeric_return_match")) for value in values),
            "both_returns_missing": sum(bool(value.get("both_returns_missing")) for value in values),
            "status_matches": sum(bool(value.get("status_match")) for value in values),
            "censor_matches": sum(bool(value.get("censor_match")) for value in values),
            "seed_matches": sum(bool(value.get("seed_match")) for value in values),
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forks", type=Path, required=True)
    parser.add_argument("--typed-vocab", type=Path, required=True)
    parser.add_argument("--policy-registry", type=Path, required=True)
    parser.add_argument("--simulator-root", type=Path, default=Path("..") / "pokemon-showdown")
    parser.add_argument("--pin", type=Path, default=Path("config/simulator/pokemon_showdown.json"))
    parser.add_argument("--sample-count", type=int, default=24, help="Maximum source states (0 = all)")
    parser.add_argument("--policy-device", default="cpu")
    parser.add_argument("--wall-clock-cap", type=float, default=60.0)
    parser.add_argument("--no-wall-clock-cap", action="store_true")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    for name in ("forks", "typed_vocab", "policy_registry", "pin"):
        path = Path(getattr(args, name)).resolve()
        if not path.is_file():
            raise SystemExit(f"required artifact not found: {path}")
        setattr(args, name, path)
    args.simulator_root = args.simulator_root.resolve()
    args.out_dir = args.out_dir.resolve()
    if args.sample_count < 0 or args.wall_clock_cap <= 0:
        raise SystemExit("--sample-count must be non-negative and --wall-clock-cap positive")

    samples = load_jsonl(args.forks)
    pin = SimulatorPin.from_file(args.pin)
    assert_artifact_simulator_pin(samples, pin)
    registry = PolicyRegistry.from_file(args.policy_registry, root=ROOT, require_files=True)
    sources = select_sources(samples, args.sample_count)
    if not sources:
        raise SystemExit("no self-contained source snapshots found")
    source_rows: dict[str, list[ForkSample]] = defaultdict(list)
    selected_hashes = {source.source_state_hash for source in sources}
    for sample in samples:
        if sample.source_state_hash in selected_hashes:
            source_rows[sample.source_state_hash].append(sample)
    contracts = [source.feature_contract for source in sources if source.feature_contract]
    feature_contract = dict(contracts[0]) if contracts else build_feature_contract(
        typed_vocab_path=args.typed_vocab,
        mechanics_encoding=True,
    )
    meta_db = MetaDatabase(live_fetch=False)
    mirrored_rows: list[ForkSample] = []
    pairs: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    packet_checks = 0
    packet_failures = 0
    requested_rows = 0
    with ShowdownBattleBridge(simulator_root=args.simulator_root) as bridge:
        backend = ShowdownForkBackend(bridge, wall_clock_cap_s=None)
        collector = StateForkCollector(
            backend,
            simulator_commit=pin.commit,
            simulator_dist_sha256=pin.dist_sha256,
        )
        for source_number, source in enumerate(sources, 1):
            try:
                bridge.restore(source.snapshot)
                mirrored = mirror_source(
                    source,
                    bridge=bridge,
                    typed_vocab=args.typed_vocab,
                    feature_contract=feature_contract,
                    meta_db=meta_db,
                )
                original_packet = _packet(source)
                mirrored_packet = _packet(mirrored)
                packet_checks += 1
                if original_packet != mirrored_packet:
                    packet_failures += 1
                    failures.append(
                        {
                            "source_state_hash": source.source_state_hash,
                            "kind": "packet_mismatch",
                            "original": original_packet,
                            "mirrored": mirrored_packet,
                        }
                    )
                rows = source_rows[source.source_state_hash]
                # Keep every exact candidate/seed/horizon/policy combination,
                # but deduplicate duplicate artifact rows before replaying.
                # Group by one exact future seed as well as policy/horizon.
                # The collector API applies one seed list to every action in
                # a call; grouping only by policy/horizon would create a
                # Cartesian product for sparse artifacts and fabricate rows
                # that were never in the original validation surface.
                grouped: dict[tuple[str, int, str], list[ForkSample]] = defaultdict(list)
                seen: set[tuple[str, int, int, int, str]] = set()
                for sample in rows:
                    key = _candidate_key(sample)
                    dedup = (str(sample.opponent_policy_id), int(sample.horizon), key[0], key[1], _json_key(sample.prng_seed))
                    if dedup in seen:
                        continue
                    seen.add(dedup)
                    grouped[(str(sample.opponent_policy_id), int(sample.horizon), _json_key(sample.prng_seed))].append(sample)
                for (opponent_policy_id, horizon, _seed_key), group_rows in sorted(grouped.items()):
                    if mirrored.snapshot is None:
                        raise ValueError("mirrored source did not carry snapshot")
                    action_map: dict[tuple[int, int, str], Any] = {}
                    seeds: list[Any] = []
                    for row in group_rows:
                        action_map[_candidate_key(row)] = row.candidate
                        # Every row in this group has the same seed key.
                        if not seeds:
                            seeds.append(row.prng_seed)
                    requested_rows += len(action_map) * len(seeds)
                    representative = group_rows[0]
                    mirror_sample = replace(
                        representative,
                        source_state_hash=mirrored.source_state_hash,
                        source_state_id=mirrored.source_state_id,
                        source=mirrored,
                        policy_context=_mirror_mapping(
                            representative.policy_context,
                            source_hash=source.source_state_hash,
                            agent_side=source.agent_side,
                        ),
                        team_provenance=mirrored.team_provenance,
                    )
                    agent_callback, opponent_callback, agent_binding, opponent_binding = _callbacks(
                        bridge=bridge,
                        sample=mirror_sample,
                        registry=registry,
                        typed_vocab=args.typed_vocab,
                        feature_contract=feature_contract,
                        meta_db=meta_db,
                        policy_device=args.policy_device,
                    )
                    replayed = collector.collect(
                        list(action_map.values()),
                        agent_side=mirrored.agent_side,
                        opponent_policy_id=opponent_policy_id,
                        opponent_checkpoint=(str(opponent_binding.checkpoint) if opponent_binding.checkpoint else None),
                        opponent_policy=opponent_callback,
                        agent_policy=agent_callback,
                        horizon=max(1, int(horizon)),
                        prng_seeds=seeds,
                        source_state_id=mirrored.source_state_id,
                        source=mirrored,
                        strict_candidates=True,
                        wall_clock_cap_s=None if args.no_wall_clock_cap else args.wall_clock_cap,
                        agent_policy_id=representative.agent_policy_id or registry.target_policy_id,
                        agent_checkpoint=(str(agent_binding.checkpoint) if agent_binding.checkpoint else None),
                        policy_context=mirror_sample.policy_context,
                    )
                    mirrored_rows.extend(replayed)
                    original_index = {_action_seed_key(row): row for row in group_rows}
                    for row in replayed:
                        key = _action_seed_key(row)
                        original = original_index.get(key)
                        if original is None:
                            failures.append({"source_state_hash": source.source_state_hash, "kind": "unmatched_mirrored_row", "key": key})
                            continue
                        pairs.append(_paired_comparison(original, row))
                if source_number % 4 == 0:
                    print(f"[mirror] {source_number}/{len(sources)} sources", flush=True)
            except Exception as exc:
                failures.append({"source_state_hash": source.source_state_hash, "kind": "exception", "error": repr(exc)})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    forks_out = args.out_dir / "mirrored_forks.jsonl"
    write_jsonl(forks_out, mirrored_rows)
    pair_out = args.out_dir / "mirrored_pairs.jsonl"
    pair_out.write_text("".join(json.dumps(pair, ensure_ascii=False) + "\n" for pair in pairs), encoding="utf-8")
    matches = [pair for pair in pairs if pair["outcome_match"]]
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_forks": str(args.forks),
        "input_forks_sha256": hashlib.sha256(args.forks.read_bytes()).hexdigest(),
        "output_forks": str(forks_out),
        "output_pairs": str(pair_out),
        "typed_vocab": str(args.typed_vocab),
        "typed_vocab_sha256": vocab_fingerprint(args.typed_vocab),
        "policy_registry": str(args.policy_registry),
        "simulator_pin": str(args.pin),
        "sample_count_requested": args.sample_count,
        "source_states": len(sources),
        "packet_checks": packet_checks,
        "packet_failures": packet_failures,
        "rows_requested": requested_rows,
        "rows_replayed": len(mirrored_rows),
        "paired_rows": len(pairs),
        "outcome_matches": len(matches),
        "outcome_match_rate": len(matches) / len(pairs) if pairs else None,
        "return_matches": sum(bool(pair["return_match"]) for pair in pairs),
        "numeric_return_matches": sum(bool(pair["numeric_return_match"]) for pair in pairs),
        "both_returns_missing": sum(bool(pair["both_returns_missing"]) for pair in pairs),
        "seed_matches": sum(bool(pair["seed_match"]) for pair in pairs),
        "status_matches": sum(bool(pair["status_match"]) for pair in pairs),
        "censor_matches": sum(bool(pair["censor_match"]) for pair in pairs),
        "pair_slices": _pair_slice_stats(pairs, {source.source_state_hash: source for source in sources}),
        "failures": failures,
        "status": "pass" if pairs and not failures and len(matches) == len(pairs) else "fail",
        "interpretation": "Exact paired side-swapped replay; outcomes are compared in the same physical agent perspective. This is a control, not a promotion gate.",
    }
    report_path = args.out_dir / "mirrored_validation_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
