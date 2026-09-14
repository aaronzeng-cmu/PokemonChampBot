#!/usr/bin/env python3
"""Run a fresh original/mirrored counterfactual validation control.

Unlike the historical mirror harness, this runner does not compare a newly
mirrored rollout with an old terminal label.  It reruns both sides from the
same repaired source artifact, gives both runs the same configured horizon,
and records continuation choices plus PRNG/event traces.  Exact same-seed
parity and distributional parity across the future-seed batch are reported
separately because Showdown may legitimately normalize side-indexed state
differently after a side swap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.recensor_counterfactual_forks import _binding_checkpoint, _callbacks  # noqa: E402
from scripts.run_counterfactual_mirrored_validation import (  # noqa: E402
    _candidate_key,
    _mirror_mapping,
    _packet,
    mirror_source,
    select_sources,
)
from src.core.data.typed_vocab import vocab_fingerprint  # noqa: E402
from src.core.training.data_contract import build_feature_contract  # noqa: E402
from src.doubles.planning.meta_database import MetaDatabase  # noqa: E402
from src.doubles.rl.policy_registry import PolicyRegistry  # noqa: E402
from src.doubles.rl.state_fork_collector import (  # noqa: E402
    ForkSample,
    ShowdownBattleBridge,
    ShowdownForkBackend,
    SimulatorPin,
    assert_artifact_simulator_pin,
    load_jsonl,
    write_jsonl,
)
from src.doubles.rl.symmetry import (  # noqa: E402
    normalize_split_event_line,
    swap_side_identifier,
)


def _json_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _code_hash() -> str:
    paths = [
        ROOT / "scripts" / "run_counterfactual_mirrored_validation_fresh.py",
        ROOT / "scripts" / "run_counterfactual_mirrored_validation.py",
        ROOT / "scripts" / "run_counterfactual_pilot.py",
        ROOT / "src" / "doubles" / "rl" / "state_fork_collector.py",
        ROOT / "src" / "doubles" / "rl" / "symmetry.py",
    ]
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda value: str(value)):
        if path.is_file():
            digest.update(str(path.relative_to(ROOT)).replace("\\", "/").encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _canonical_trace_event(event: Mapping[str, Any]) -> dict[str, Any]:
    logs = []
    for choice_event in event.get("choice_events") or []:
        for line in choice_event.get("log_tail") or []:
            text = str(line)
            if text.startswith("|t:|"):
                continue
            logs.append(normalize_split_event_line(swap_side_identifier(text)))
    return {
        "turn": event.get("turn"),
        "after_turn": event.get("after_turn"),
        "request_state": event.get("request_state"),
        "agent_request_state": event.get("agent_request_state"),
        "opponent_request_state": event.get("opponent_request_state"),
        "agent_choice": event.get("agent_choice"),
        "opponent_choice": event.get("opponent_choice"),
        "before_prng_seed": event.get("before_prng_seed"),
        "after_prng_seed": event.get("after_prng_seed"),
        "ended": event.get("ended"),
        "log_tail": logs[-16:],
    }


def _first_trace_divergence(
    original: list[Mapping[str, Any]], mirrored: list[Mapping[str, Any]]
) -> dict[str, Any] | None:
    common = min(len(original), len(mirrored))
    for index in range(common):
        left = _canonical_trace_event(original[index])
        right = _canonical_trace_event(mirrored[index])
        if left == right:
            continue
        for kind, fields in (
            ("continuation_action", ("agent_choice", "opponent_choice")),
            ("prng", ("before_prng_seed", "after_prng_seed")),
            ("request_event", ("turn", "after_turn", "request_state", "agent_request_state", "opponent_request_state")),
            ("simulator_event", ("log_tail", "ended")),
        ):
            if any(left.get(field) != right.get(field) for field in fields):
                return {
                    "index": index,
                    "kind": kind,
                    "original": left,
                    "mirrored": right,
                }
    if len(original) != len(mirrored):
        return {
            "index": common,
            "kind": "trace_length",
            "original_length": len(original),
            "mirrored_length": len(mirrored),
            "original": _canonical_trace_event(original[common]) if common < len(original) else None,
            "mirrored": _canonical_trace_event(mirrored[common]) if common < len(mirrored) else None,
        }
    return None


def _choice_trace_equal(
    original: list[Mapping[str, Any]], mirrored: list[Mapping[str, Any]]
) -> bool:
    """Compare only continuation choices, independent of simulator logs/RNG.

    A side swap can legitimately change serialized event ordering, log labels,
    or the PRNG stream after the first divergent simulator event.  Those are
    still reported by ``_first_trace_divergence``; they must not make a
    continuation-choice parity metric read as zero when both policies selected
    the same choices.
    """

    if len(original) != len(mirrored):
        return False
    return all(
        (left.get("agent_choice"), left.get("opponent_choice"))
        == (right.get("agent_choice"), right.get("opponent_choice"))
        for left, right in zip(original, mirrored)
    )


def _outcome_payload(outcome) -> dict[str, Any]:
    return {
        "return_value": (
            float(outcome.return_value)
            if outcome.return_value is not None and outcome.terminal and not outcome.censored
            else None
        ),
        "terminal": bool(outcome.terminal),
        "censored": bool(outcome.censored),
        "terminal_status": outcome.terminal_status,
        "realized_horizon": int(outcome.horizon),
        # RolloutResult keeps the realized step count in ``horizon``.  The
        # configured cap is supplied by the caller and written on the pair;
        # do not infer it from a non-existent result attribute.
        "requested_horizon": None,
        "state_hash": outcome.final_state_hash,
        "prng_seed": outcome.prng_seed,
    }


def _sample_rows(samples: list[ForkSample], source_limit: int) -> tuple[list[ForkSample], list[Any]]:
    sources = select_sources(samples, source_limit)
    hashes = {source.source_state_hash for source in sources}
    rows: list[ForkSample] = []
    seen: set[tuple[Any, ...]] = set()
    for sample in samples:
        if sample.source_state_hash not in hashes or sample.candidate is None:
            continue
        key = (
            sample.source_state_hash,
            str(sample.opponent_policy_id),
            _candidate_key(sample),
            _json_key(sample.prng_seed),
        )
        if key in seen:
            continue
        seen.add(key)
        rows.append(sample)
    return rows, sources


def _distribution_summary(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str, str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        candidate = pair.get("candidate") or {}
        grouped[
            (
                str(pair.get("source_state_hash")),
                str(pair.get("opponent_policy_id")),
                str(candidate.get("choice")),
                int(candidate.get("slot0", -1)),
                int(candidate.get("slot1", -1)),
            )
        ].append(pair)
    groups = []
    mean_abs_delta = []
    censor_abs_delta = []
    for key, values in grouped.items():
        left = sorted(
            float(value["original"]["return_value"])
            for value in values
            if value["original"]["return_value"] is not None
        )
        right = sorted(
            float(value["mirrored"]["return_value"])
            for value in values
            if value["mirrored"]["return_value"] is not None
        )
        left_mean = sum(left) / len(left) if left else None
        right_mean = sum(right) / len(right) if right else None
        left_censor = sum(bool(value["original"]["censored"]) for value in values) / len(values)
        right_censor = sum(bool(value["mirrored"]["censored"]) for value in values) / len(values)
        if left_mean is not None and right_mean is not None:
            mean_abs_delta.append(abs(left_mean - right_mean))
        censor_abs_delta.append(abs(left_censor - right_censor))
        groups.append(
            {
                "source_state_hash": key[0],
                "opponent_policy_id": key[1],
                "candidate": {"slot0": key[3], "slot1": key[4], "choice": key[2]},
                "seed_count": len(values),
                "original_returns": left,
                "mirrored_returns": right,
                "original_mean_return": left_mean,
                "mirrored_mean_return": right_mean,
                "original_censor_rate": left_censor,
                "mirrored_censor_rate": right_censor,
            }
        )
    return {
        "action_groups": len(groups),
        "mean_absolute_seed_batch_mean_delta": sum(mean_abs_delta) / len(mean_abs_delta) if mean_abs_delta else None,
        "mean_absolute_censor_rate_delta": sum(censor_abs_delta) / len(censor_abs_delta) if censor_abs_delta else None,
        "groups": groups,
    }


def _policy_lineage(registry: PolicyRegistry) -> dict[str, dict[str, Any]]:
    """Expose checkpoint/decoder identities alongside the mirror report."""

    return {
        policy_id: {
            "kind": registry.resolve(policy_id).kind,
            "role": registry.resolve(policy_id).role,
            "checkpoint": (
                str(registry.resolve(policy_id).checkpoint)
                if registry.resolve(policy_id).checkpoint is not None
                else None
            ),
            "checkpoint_sha256": registry.resolve(policy_id).checkpoint_sha256,
            "decoder_contract": registry.resolve(policy_id).decoder_contract,
        }
        for policy_id in registry.policy_ids()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forks", type=Path, required=True)
    parser.add_argument("--typed-vocab", type=Path, required=True)
    parser.add_argument("--policy-registry", type=Path, required=True)
    parser.add_argument("--simulator-root", type=Path, default=Path("..") / "pokemon-showdown")
    parser.add_argument("--pin", type=Path, default=Path("config/simulator/pokemon_showdown.json"))
    parser.add_argument("--sample-count", type=int, default=24)
    parser.add_argument("--horizon", type=int, default=48)
    parser.add_argument("--wall-clock-cap", type=float, default=60.0)
    parser.add_argument("--policy-device", default="cpu")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.sample_count <= 0 or args.horizon <= 0 or args.wall_clock_cap <= 0:
        raise SystemExit("sample-count, horizon, and wall-clock-cap must be positive")
    for name in ("forks", "typed_vocab", "policy_registry", "pin"):
        path = Path(getattr(args, name)).resolve()
        if not path.is_file():
            raise SystemExit(f"required artifact not found: {path}")
        setattr(args, name, path)
    args.simulator_root = args.simulator_root.resolve()
    args.out_dir = args.out_dir.resolve()

    samples = load_jsonl(args.forks)
    pin = SimulatorPin.from_file(args.pin)
    assert_artifact_simulator_pin(samples, pin)
    registry = PolicyRegistry.from_file(args.policy_registry, root=ROOT, require_files=True)
    rows, sources = _sample_rows(samples, args.sample_count)
    contracts = [source.feature_contract for source in sources if source.feature_contract]
    feature_contract = dict(contracts[0]) if contracts else build_feature_contract(
        typed_vocab_path=args.typed_vocab,
        mechanics_encoding=True,
    )
    source_by_hash = {source.source_state_hash: source for source in sources}
    source_rows: dict[str, list[ForkSample]] = defaultdict(list)
    for row in rows:
        source_rows[row.source_state_hash].append(row)
    meta_db = MetaDatabase(live_fetch=False)
    adapter_cache: dict[str, Any] = {}
    code_hash = _code_hash()
    original_rows: list[ForkSample] = []
    mirrored_rows: list[ForkSample] = []
    pairs: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    packet_checks = 0
    packet_failures = 0
    continuation_matches = 0
    pair_count = 0
    with ShowdownBattleBridge(simulator_root=args.simulator_root) as bridge:
        backend = ShowdownForkBackend(bridge, wall_clock_cap_s=None)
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
                packet_checks += 1
                if _packet(source) != _packet(mirrored):
                    packet_failures += 1
                    failures.append({"source_state_hash": source.source_state_hash, "kind": "packet_mismatch"})
                for original in source_rows[source.source_state_hash]:
                    if original.candidate is None:
                        continue
                    mirror_sample = replace(
                        original,
                        source_state_hash=mirrored.source_state_hash,
                        source_state_id=mirrored.source_state_id,
                        source=mirrored,
                        policy_context=_mirror_mapping(
                            original.policy_context,
                            source_hash=source.source_state_hash,
                            agent_side=source.agent_side,
                        ),
                        team_provenance=mirrored.team_provenance,
                    )
                    policy_key = (
                        str(original.agent_policy_id or registry.target_policy_id),
                        str(original.opponent_policy_id),
                    )
                    # Instantiate callbacks separately for original and mirror
                    # so their token histories cannot cross-contaminate.
                    bridge.restore(source.snapshot)
                    original_callbacks = _callbacks(
                        bridge=bridge,
                        sample=original,
                        registry=registry,
                        typed_vocab=args.typed_vocab,
                        feature_contract=feature_contract,
                        meta_db=meta_db,
                        policy_device=args.policy_device,
                        adapter_cache=adapter_cache,
                    )
                    trace_original: list[dict[str, Any]] = []
                    original_outcome = backend.rollout(
                        original.candidate.choice,
                        agent_side=source.agent_side,
                        agent_policy=original_callbacks[0],
                        opponent_policy=original_callbacks[1],
                        horizon=args.horizon,
                        prng_seed=original.prng_seed,
                        wall_clock_cap_s=args.wall_clock_cap,
                        trace=trace_original,
                    )
                    bridge.restore(mirrored.snapshot)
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
                    trace_mirrored: list[dict[str, Any]] = []
                    mirrored_outcome = backend.rollout(
                        original.candidate.choice,
                        agent_side=mirrored.agent_side,
                        agent_policy=mirrored_callbacks[0],
                        opponent_policy=mirrored_callbacks[1],
                        horizon=args.horizon,
                        prng_seed=original.prng_seed,
                        wall_clock_cap_s=args.wall_clock_cap,
                        trace=trace_mirrored,
                    )
                    first_divergence = _first_trace_divergence(trace_original, trace_mirrored)
                    choice_trace_match = _choice_trace_equal(trace_original, trace_mirrored)
                    if choice_trace_match:
                        continuation_matches += 1
                    original_payload = _outcome_payload(original_outcome)
                    mirrored_payload = _outcome_payload(mirrored_outcome)
                    # ``horizon_requested`` is reported explicitly here even
                    # though RolloutResult retains the realized step count.
                    original_payload["requested_horizon"] = args.horizon
                    mirrored_payload["requested_horizon"] = args.horizon
                    pair = {
                        "source_state_hash": source.source_state_hash,
                        "mirrored_source_state_hash": mirrored.source_state_hash,
                        "source_state_id": source.source_state_id,
                        "opponent_policy_id": original.opponent_policy_id,
                        "agent_policy_id": original.agent_policy_id,
                        "candidate": original.candidate.to_dict(),
                        "prng_seed": original.prng_seed,
                        "horizon_requested": args.horizon,
                        "original": original_payload,
                        "mirrored": mirrored_payload,
                        "same_seed": True,
                        "exact_same_seed_match": (
                            original_payload["return_value"] == mirrored_payload["return_value"]
                            and original_payload["terminal"] == mirrored_payload["terminal"]
                            and original_payload["censored"] == mirrored_payload["censored"]
                            and original_payload["terminal_status"] == mirrored_payload["terminal_status"]
                        ),
                        "continuation_choice_match": choice_trace_match,
                        "continuation_trace_exact_match": first_divergence is None,
                        "first_divergence": first_divergence,
                        "trace_original": [_canonical_trace_event(event) for event in trace_original],
                        "trace_mirrored": [_canonical_trace_event(event) for event in trace_mirrored],
                    }
                    pairs.append(pair)
                    pair_count += 1
                    original_rows.append(
                        ForkSample(
                            source_state_hash=source.source_state_hash,
                            source_state_id=source.source_state_id,
                            action=original.candidate.to_dict(),
                            candidate=original.candidate,
                            return_value=original_payload["return_value"],
                            prng_seed=original.prng_seed,
                            opponent_policy_id=original.opponent_policy_id,
                            opponent_checkpoint=_binding_checkpoint(original_callbacks[3]),
                            agent_policy_id=original.agent_policy_id or registry.target_policy_id,
                            agent_checkpoint=_binding_checkpoint(original_callbacks[2]),
                            policy_context=original.policy_context,
                            team_provenance=source.team_provenance,
                            horizon=original_payload["realized_horizon"],
                            requested_horizon=args.horizon,
                            terminal=original_payload["terminal"],
                            censored=original_payload["censored"],
                            terminal_status=original_payload["terminal_status"],
                            state_hash=original_payload["state_hash"],
                            simulator_commit=pin.commit,
                            simulator_dist_sha256=pin.dist_sha256,
                            hp_difference=original_outcome.hp_difference,
                            wall_clock_seconds=original_outcome.wall_clock_seconds,
                            source=source,
                        )
                    )
                    mirrored_rows.append(
                        ForkSample(
                            source_state_hash=mirrored.source_state_hash,
                            source_state_id=mirrored.source_state_id,
                            action=original.candidate.to_dict(),
                            candidate=original.candidate,
                            return_value=mirrored_payload["return_value"],
                            prng_seed=original.prng_seed,
                            opponent_policy_id=original.opponent_policy_id,
                            opponent_checkpoint=_binding_checkpoint(mirrored_callbacks[3]),
                            agent_policy_id=original.agent_policy_id or registry.target_policy_id,
                            agent_checkpoint=_binding_checkpoint(mirrored_callbacks[2]),
                            policy_context=mirror_sample.policy_context,
                            team_provenance=mirrored.team_provenance,
                            horizon=mirrored_payload["realized_horizon"],
                            requested_horizon=args.horizon,
                            terminal=mirrored_payload["terminal"],
                            censored=mirrored_payload["censored"],
                            terminal_status=mirrored_payload["terminal_status"],
                            state_hash=mirrored_payload["state_hash"],
                            simulator_commit=pin.commit,
                            simulator_dist_sha256=pin.dist_sha256,
                            hp_difference=mirrored_outcome.hp_difference,
                            wall_clock_seconds=mirrored_outcome.wall_clock_seconds,
                            source=mirrored,
                        )
                    )
                if source_number % 4 == 0:
                    print(f"[mirror-fresh] {source_number}/{len(sources)} sources, {pair_count} pairs", flush=True)
            except Exception as exc:  # pragma: no cover - bridge failure path
                failures.append({"source_state_hash": source.source_state_hash, "kind": "exception", "error": repr(exc)})

    exact_matches = sum(bool(pair["exact_same_seed_match"]) for pair in pairs)
    choice_matches = sum(bool(pair["continuation_choice_match"]) for pair in pairs)
    distribution = _distribution_summary(pairs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    mirrored_forks = args.out_dir / "mirrored_forks.jsonl"
    mirrored_pairs = args.out_dir / "mirrored_pairs.jsonl"
    original_forks = args.out_dir / "original_forks.jsonl"
    write_jsonl(original_forks, original_rows)
    write_jsonl(mirrored_forks, mirrored_rows)
    mirrored_pairs.write_text(
        "".join(json.dumps(pair, ensure_ascii=False) + "\n" for pair in pairs),
        encoding="utf-8",
    )
    report = {
        "schema_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_forks": str(args.forks),
        "input_forks_sha256": hashlib.sha256(args.forks.read_bytes()).hexdigest(),
        "typed_vocab": str(args.typed_vocab),
        "typed_vocab_sha256": vocab_fingerprint(args.typed_vocab),
        "policy_registry": str(args.policy_registry),
        "policy_registry_sha256": registry.registry_sha256,
        "policy_lineage": _policy_lineage(registry),
        "target_policy_id": registry.target_policy_id,
        "simulator_pin": str(args.pin),
        "simulator_commit": pin.commit,
        "simulator_dist_sha256": pin.dist_sha256,
        "corrected_mirror_code_sha256": code_hash,
        "horizon_requested": args.horizon,
        "wall_clock_cap_s": args.wall_clock_cap,
        "source_states": len(sources),
        "packet_checks": packet_checks,
        "packet_failures": packet_failures,
        "rows_replayed_original": len(original_rows),
        "rows_replayed_mirrored": len(mirrored_rows),
        "paired_rows": len(pairs),
        "exact_same_seed_matches": exact_matches,
        "exact_same_seed_match_rate": exact_matches / len(pairs) if pairs else None,
        "continuation_choice_matches": choice_matches,
        "continuation_choice_match_rate": choice_matches / len(pairs) if pairs else None,
        "continuation_trace_exact_matches": sum(
            bool(pair.get("continuation_trace_exact_match")) for pair in pairs
        ),
        "continuation_trace_exact_match_rate": (
            sum(bool(pair.get("continuation_trace_exact_match")) for pair in pairs) / len(pairs)
            if pairs
            else None
        ),
        "first_divergence_counts": dict(sorted({kind: sum(1 for pair in pairs if (pair.get("first_divergence") or {}).get("kind") == kind) for kind in {str((pair.get("first_divergence") or {}).get("kind")) for pair in pairs if pair.get("first_divergence")}}.items())),
        "distributional_return_parity": distribution,
        "failures": failures,
        "outputs": {
            "original_forks": str(original_forks),
            "mirrored_forks": str(mirrored_forks),
            "pairs": str(mirrored_pairs),
        },
        "status": "completed" if not failures else "incomplete",
        "interpretation": (
            "Fresh side-swapped control. Exact same-seed parity and seed-batch return/censor distributions "
            "are reported separately; state hashes are not expected to match after side serialization. "
            "This is a diagnostic and never a reranking/live promotion gate."
        ),
    }
    report_path = args.out_dir / "mirrored_validation_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "source_states", "packet_checks", "packet_failures", "paired_rows", "exact_same_seed_matches", "exact_same_seed_match_rate", "continuation_choice_match_rate", "first_divergence_counts", "failures")}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
