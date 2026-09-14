#!/usr/bin/env python3
"""Replay a stratified sample of old terminal forks under the repaired path.

This is deliberately a *same-side* control.  It restores the exact source
snapshot, canonical candidate, continuation policies, and future PRNG vector
from an older artifact, then runs the rollout again with the current
side-neutral move-imputation/RNG code.  No old terminal labels are merged into
the new corpus.  The report records outcome, realized horizon, final-state
drift, and a compact step trace so the first available divergence can be
inspected.

Historical fork rows only stored their final state hash and outcome, not an
event-by-event trace.  Consequently ``first_divergent_event`` is the earliest
observable event in the *new* trace associated with a changed final tuple; it
is not pretending to reconstruct an unavailable historical trace.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.recensor_counterfactual_forks import _binding_checkpoint, _callbacks  # noqa: E402
from src.core.data.typed_vocab import vocab_fingerprint  # noqa: E402
from src.core.training.data_contract import build_feature_contract  # noqa: E402
from src.doubles.planning.meta_database import MetaDatabase  # noqa: E402
from src.doubles.rl.policy_registry import PolicyRegistry  # noqa: E402
from src.doubles.rl.recensor import is_censored, rollout_key  # noqa: E402
from src.doubles.rl.state_fork_collector import (  # noqa: E402
    ForkSample,
    ShowdownBattleBridge,
    ShowdownForkBackend,
    SimulatorPin,
    assert_artifact_simulator_pin,
    load_jsonl,
)


def _sha256_files(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda value: str(value)):
        digest.update(str(path).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _sample_terminal_rows(rows: list[ForkSample], *, count: int, seed: int) -> list[ForkSample]:
    """Select one deterministic, battle-spread sample per rollout key."""

    candidates: dict[str, ForkSample] = {}
    for row in rows:
        if is_censored(row) or row.source is None or row.candidate is None:
            continue
        key = str(rollout_key(row))
        candidates.setdefault(key, row)
    ordered = sorted(candidates.values(), key=lambda row: str(rollout_key(row)))
    if count <= 0 or count >= len(ordered):
        return ordered
    # Round-robin across policy/orientation/request buckets, then use a
    # seeded order within each bucket to avoid selecting one battle prefix.
    buckets: dict[tuple[str, str, str, bool, str], list[ForkSample]] = defaultdict(list)
    for row in ordered:
        source = row.source
        assert source is not None
        buckets[
            (
                str(row.opponent_policy_id),
                str(source.agent_side),
                str(source.request_type or "unknown"),
                any(bool(flag) for flag in source.force_switch or []),
                str(
                    (source.team_provenance or {}).get("agent_family_id")
                    or (source.team_provenance or {}).get("family_id")
                    or "unknown-family"
                ),
            )
        ].append(row)
    rng = random.Random(seed)
    for values in buckets.values():
        rng.shuffle(values)
    keys = sorted(buckets)
    selected: list[ForkSample] = []
    while len(selected) < count and keys:
        next_keys: list[tuple[str, str, str, bool]] = []
        for key in keys:
            values = buckets[key]
            if values and len(selected) < count:
                selected.append(values.pop())
            if values:
                next_keys.append(key)
        keys = next_keys
    return selected


def _same_tuple(row: ForkSample) -> tuple[Any, ...]:
    return (
        row.return_value,
        bool(row.terminal),
        bool(row.censored),
        row.terminal_status,
        int(row.horizon),
        row.state_hash,
    )


def _new_tuple(outcome) -> tuple[Any, ...]:
    value = (
        float(outcome.return_value)
        if outcome.return_value is not None and outcome.terminal and not outcome.censored
        else None
    )
    return (
        value,
        bool(outcome.terminal),
        bool(outcome.censored),
        outcome.terminal_status,
        int(outcome.horizon),
        str(outcome.final_state_hash),
    )


def _first_available_divergence(old: ForkSample, outcome, trace: list[dict[str, Any]]) -> dict[str, Any] | None:
    old_tuple = _same_tuple(old)
    new_tuple = _new_tuple(outcome)
    if old_tuple == new_tuple:
        return None
    # Historical rows do not contain intermediate requests/log events.  Keep
    # the first event that can be associated with the changed terminal tuple,
    # and explicitly label the comparison boundary.
    if trace:
        event = dict(trace[-1])
        event["comparison_kind"] = "first_available_final_tuple_difference"
        event["historical_trace_available"] = False
        return event
    return {
        "comparison_kind": "final_tuple_difference_without_trace",
        "historical_trace_available": False,
    }


def _trace_summary(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for event in trace:
        output.append(
            {
                key: event.get(key)
                for key in (
                    "step",
                    "turn",
                    "before_state_hash",
                    "after_state_hash",
                    "before_prng_seed",
                    "after_prng_seed",
                    "request_state",
                    "agent_request_state",
                    "opponent_request_state",
                    "agent_choice",
                    "opponent_choice",
                    "ended",
                )
            }
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forks", type=Path, required=True)
    parser.add_argument("--typed-vocab", type=Path, required=True)
    parser.add_argument("--policy-registry", type=Path, required=True)
    parser.add_argument("--simulator-root", type=Path, default=Path("..") / "pokemon-showdown")
    parser.add_argument("--pin", type=Path, default=Path("config/simulator/pokemon_showdown.json"))
    parser.add_argument("--sample-count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=48)
    parser.add_argument("--wall-clock-cap", type=float, default=60.0)
    parser.add_argument("--policy-device", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.sample_count <= 0 or args.horizon <= 0 or args.wall_clock_cap <= 0:
        raise SystemExit("sample-count, horizon, and wall-clock-cap must be positive")
    for name in ("forks", "typed_vocab", "policy_registry", "pin"):
        path = Path(getattr(args, name)).resolve()
        if not path.is_file():
            raise SystemExit(f"required artifact not found: {path}")
        setattr(args, name, path)
    args.simulator_root = args.simulator_root.resolve()
    args.out = args.out.resolve()

    rows = load_jsonl(args.forks)
    pin = SimulatorPin.from_file(args.pin)
    assert_artifact_simulator_pin(rows, pin)
    registry = PolicyRegistry.from_file(args.policy_registry, root=ROOT, require_files=True)
    contracts = [
        row.source.feature_contract
        for row in rows
        if row.source is not None and row.source.feature_contract
    ]
    feature_contract = dict(contracts[0]) if contracts else build_feature_contract(
        typed_vocab_path=args.typed_vocab,
        mechanics_encoding=True,
    )
    selected = _sample_terminal_rows(rows, count=args.sample_count, seed=args.seed)
    if not selected:
        raise SystemExit("no terminal rows with self-contained sources/candidates found")

    meta_db = MetaDatabase(live_fetch=False)
    code_files = [
        ROOT / "scripts" / "audit_counterfactual_same_side.py",
        ROOT / "scripts" / "run_counterfactual_pilot.py",
        ROOT / "scripts" / "recensor_counterfactual_forks.py",
        ROOT / "src" / "doubles" / "rl" / "state_fork_collector.py",
        ROOT / "src" / "doubles" / "data" / "meta_move_imputation.py",
    ]
    code_hash = _sha256_files([path for path in code_files if path.is_file()])
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    adapter_cache: dict[str, Any] = {}
    with ShowdownBattleBridge(simulator_root=args.simulator_root) as bridge:
        backend = ShowdownForkBackend(bridge, wall_clock_cap_s=None)
        for index, old in enumerate(selected, 1):
            source = old.source
            assert source is not None
            assert old.candidate is not None
            trace: list[dict[str, Any]] = []
            try:
                bridge.restore(source.snapshot)
                callback_key = (old.source_state_hash, old.agent_policy_id, old.opponent_policy_id)
                # The audit intentionally creates fresh callbacks for each
                # row.  This keeps the trace independent of selection order;
                # the collector also resets cached callbacks between siblings.
                agent_callback, opponent_callback, agent_binding, opponent_binding = _callbacks(
                    bridge=bridge,
                    sample=old,
                    registry=registry,
                    typed_vocab=args.typed_vocab,
                    feature_contract=feature_contract,
                    meta_db=meta_db,
                    policy_device=args.policy_device,
                    adapter_cache=adapter_cache,
                )
                del callback_key
                for callback in (agent_callback, opponent_callback):
                    reset = getattr(callback, "reset", None)
                    if callable(reset):
                        reset()
                outcome = backend.rollout(
                    old.candidate.choice,
                    agent_side=source.agent_side,
                    agent_policy=agent_callback,
                    opponent_policy=opponent_callback,
                    horizon=args.horizon,
                    prng_seed=old.prng_seed,
                    wall_clock_cap_s=args.wall_clock_cap,
                    trace=trace,
                )
                old_tuple = _same_tuple(old)
                new_tuple = _new_tuple(outcome)
                records.append(
                    {
                        "rollout_key": str(rollout_key(old)),
                        "source_state_hash": old.source_state_hash,
                        "source_state_id": old.source_state_id,
                        "agent_side": source.agent_side,
                        "request_type": source.request_type,
                        "force_switch": list(source.force_switch or []),
                        "opponent_policy_id": old.opponent_policy_id,
                        "agent_policy_id": old.agent_policy_id,
                        "candidate": old.candidate.to_dict(),
                        "prng_seed": old.prng_seed,
                        "old": {
                            "return_value": old.return_value,
                            "terminal": bool(old.terminal),
                            "censored": bool(old.censored),
                            "terminal_status": old.terminal_status,
                            "horizon": int(old.horizon),
                            "state_hash": old.state_hash,
                        },
                        "replayed": {
                            "return_value": new_tuple[0],
                            "terminal": new_tuple[1],
                            "censored": new_tuple[2],
                            "terminal_status": new_tuple[3],
                            "horizon": new_tuple[4],
                            "requested_horizon": args.horizon,
                            "state_hash": new_tuple[5],
                            "agent_checkpoint": _binding_checkpoint(agent_binding),
                            "opponent_checkpoint": _binding_checkpoint(opponent_binding),
                        },
                        "matches": {
                            "return": old.return_value == new_tuple[0],
                            "terminal": bool(old.terminal) == new_tuple[1],
                            "censored": bool(old.censored) == new_tuple[2],
                            "status": old.terminal_status == new_tuple[3],
                            "horizon": int(old.horizon) == new_tuple[4],
                            "final_state": old.state_hash == new_tuple[5],
                            "exact_tuple": old_tuple == new_tuple,
                        },
                        "first_divergent_event": _first_available_divergence(old, outcome, trace),
                        "trace": _trace_summary(trace),
                    }
                )
                if index % 10 == 0:
                    print(f"[same-side] {index}/{len(selected)}", flush=True)
            except Exception as exc:  # pragma: no cover - exercised by live bridge failures
                failures.append(
                    {
                        "rollout_key": str(rollout_key(old)),
                        "source_state_hash": old.source_state_hash,
                        "error": repr(exc),
                    }
                )

    exact = sum(bool(row["matches"]["exact_tuple"]) for row in records)
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_forks": str(args.forks),
        "input_forks_sha256": hashlib.sha256(args.forks.read_bytes()).hexdigest(),
        "simulator_root": str(args.simulator_root),
        "simulator_pin": str(args.pin),
        "typed_vocab": str(args.typed_vocab),
        "typed_vocab_sha256": vocab_fingerprint(args.typed_vocab),
        "policy_registry": str(args.policy_registry),
        "policy_registry_sha256": registry.registry_sha256,
        "corrected_collection_code_sha256": code_hash,
        "sample_count_requested": args.sample_count,
        "sample_count_selected": len(selected),
        "rows_replayed": len(records),
        "failures": failures,
        "horizon_requested": args.horizon,
        "wall_clock_cap_s": args.wall_clock_cap,
        "exact_tuple_matches": exact,
        "exact_tuple_match_rate": exact / len(records) if records else 0.0,
        "field_match_counts": {
            field: sum(bool(row["matches"][field]) for row in records)
            for field in ("return", "terminal", "censored", "status", "horizon", "final_state")
        },
        "records": records,
        "status": "completed" if not failures else "incomplete",
        "interpretation": (
            "Same-side replay drift control only.  Historical rows contain no event trace; "
            "first_divergent_event marks the first available event in the corrected trace "
            "when the final tuple differs.  Replayed labels are not merged with historical labels."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("rows_replayed", "failures", "exact_tuple_matches", "exact_tuple_match_rate", "field_match_counts", "status")}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
