#!/usr/bin/env python3
"""Recollect every counterfactual fork row through the repaired simulator path.

The older ``recensor_counterfactual_forks.py`` intentionally reran only
censored rows.  That is useful for extending a horizon, but it leaves
terminal labels tied to the code that produced the original artifact.  This
driver is the lineage reset: it replays *all* unique
``(source, policy, canonical action, Showdown choice, future seed)`` rows from
self-contained snapshots, uses one fixed requested horizon, and writes a
fresh artifact without merging any historical terminal labels.

The input artifact supplies only source snapshots/candidate surfaces and
policy provenance.  Every return, terminal flag, final hash, and censor flag
in the output comes from the current pinned simulator run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.recensor_counterfactual_forks import (  # noqa: E402
    _binding_checkpoint,
    _callbacks,
)
from src.core.data.typed_vocab import vocab_fingerprint  # noqa: E402
from src.core.training.data_contract import build_feature_contract, contract_fingerprint  # noqa: E402
from src.doubles.planning.meta_database import MetaDatabase  # noqa: E402
from src.doubles.rl.policy_registry import PolicyRegistry  # noqa: E402
from src.doubles.rl.recensor import is_censored, rollout_key  # noqa: E402
from src.doubles.rl.state_fork_collector import (  # noqa: E402
    ForkSample,
    ShowdownBattleBridge,
    ShowdownForkBackend,
    SimulatorPin,
    StateForkCollector,
    assert_artifact_simulator_pin,
    load_jsonl,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _code_hash() -> str:
    """Fingerprint the repaired continuation and collector implementation."""

    paths = [
        ROOT / "scripts" / "recollect_counterfactual_forks.py",
        ROOT / "scripts" / "recensor_counterfactual_forks.py",
        ROOT / "scripts" / "run_counterfactual_pilot.py",
        ROOT / "src" / "doubles" / "rl" / "state_fork_collector.py",
        ROOT / "src" / "doubles" / "data" / "meta_move_imputation.py",
        ROOT / "src" / "core" / "data" / "log_tracker.py",
        ROOT / "src" / "doubles" / "data" / "live_log_bridge.py",
    ]
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda value: str(value)):
        if not path.is_file():
            continue
        digest.update(str(path.relative_to(ROOT)).replace("\\", "/").encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _candidate_key(row: ForkSample) -> tuple[Any, ...]:
    if row.candidate is None:
        raise ValueError("fresh recollection requires canonical candidate records")
    return (
        row.source_state_hash,
        str(row.agent_policy_id or ""),
        str(row.opponent_policy_id),
        int(row.candidate.slot0),
        int(row.candidate.slot1),
        str(row.candidate.choice),
        json.dumps(row.prng_seed, sort_keys=True, separators=(",", ":")),
    )


def _label_summary(rows: list[ForkSample]) -> dict[str, Any]:
    status = Counter(str(row.terminal_status or "<none>") for row in rows)
    return {
        "rows": len(rows),
        "terminal_rows": sum(
            bool(row.terminal) and not bool(row.censored) and row.return_value is not None
            for row in rows
        ),
        "censored_rows": sum(is_censored(row) for row in rows),
        "terminal_status": dict(sorted(status.items())),
        "requested_horizons": dict(
            sorted(Counter(int(row.requested_horizon or row.horizon) for row in rows).items())
        ),
    }


def _policy_lineage(registry: PolicyRegistry) -> dict[str, dict[str, Any]]:
    """Return immutable checkpoint/decoder provenance for the collection report."""

    result: dict[str, dict[str, Any]] = {}
    for policy_id in registry.policy_ids():
        binding = registry.resolve(policy_id)
        result[str(policy_id)] = {
            "kind": str(binding.kind),
            "role": str(binding.role),
            "checkpoint": str(binding.checkpoint) if binding.checkpoint is not None else None,
            "checkpoint_sha256": str(binding.checkpoint_sha256) if binding.checkpoint_sha256 else None,
            "decoder_contract": str(binding.decoder_contract),
        }
    return result


def _row_comparison(old: ForkSample, fresh: ForkSample) -> dict[str, bool]:
    return {
        "return": old.return_value == fresh.return_value,
        "terminal": bool(old.terminal) == bool(fresh.terminal),
        "censored": bool(old.censored) == bool(fresh.censored),
        "status": old.terminal_status == fresh.terminal_status,
        "realized_horizon": int(old.horizon) == int(fresh.horizon),
        "final_state_hash": old.state_hash == fresh.state_hash,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forks", type=Path, required=True)
    parser.add_argument("--typed-vocab", type=Path, required=True)
    parser.add_argument("--policy-registry", type=Path, required=True)
    parser.add_argument("--simulator-root", type=Path, default=Path("..") / "pokemon-showdown")
    parser.add_argument("--pin", type=Path, default=Path("config/simulator/pokemon_showdown.json"))
    parser.add_argument("--horizon", type=int, default=48)
    parser.add_argument("--wall-clock-cap", type=float, default=60.0)
    parser.add_argument("--policy-device", default="cpu")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--offset", type=int, default=0, help="Skip this many sorted unique rows")
    parser.add_argument("--limit", type=int, default=0, help="Optional unique-row limit for smoke runs")
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args()
    if args.horizon <= 0 or args.wall_clock_cap <= 0:
        raise SystemExit("--horizon and --wall-clock-cap must be positive")
    if args.offset < 0 or args.limit < 0 or args.progress_every <= 0:
        raise SystemExit("--offset/--limit must be non-negative and --progress-every must be positive")
    for name in ("forks", "typed_vocab", "policy_registry", "pin"):
        path = Path(getattr(args, name)).resolve()
        if not path.is_file():
            raise SystemExit(f"required artifact not found: {path}")
        setattr(args, name, path)
    args.simulator_root = args.simulator_root.resolve()
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    old_rows = load_jsonl(args.forks)
    pin = SimulatorPin.from_file(args.pin)
    assert_artifact_simulator_pin(old_rows, pin)
    registry = PolicyRegistry.from_file(args.policy_registry, root=ROOT, require_files=True)
    contracts = [
        row.source.feature_contract
        for row in old_rows
        if row.source is not None and row.source.feature_contract
    ]
    feature_contract = dict(contracts[0]) if contracts else build_feature_contract(
        typed_vocab_path=args.typed_vocab,
        mechanics_encoding=True,
    )
    feature_hash = contract_fingerprint(feature_contract)
    if any(contract_fingerprint(contract) != feature_hash for contract in contracts):
        raise SystemExit("input artifact contains multiple feature contracts")

    # Keep the first row for a duplicate key but record the conflict.  The
    # fresh artifact is one row per exact requested rollout, never a merge of
    # old terminal and new censored labels.
    unique: dict[tuple[Any, ...], ForkSample] = {}
    duplicate_keys = 0
    duplicate_conflicts = 0
    for row in old_rows:
        if row.source is None or row.source.snapshot is None or row.candidate is None:
            raise SystemExit(
                "every input row must carry a self-contained source snapshot and canonical candidate"
            )
        key = _candidate_key(row)
        previous = unique.get(key)
        if previous is not None:
            duplicate_keys += 1
            if _row_comparison(previous, row) != {
                "return": True,
                "terminal": True,
                "censored": True,
                "status": True,
                "realized_horizon": True,
                "final_state_hash": True,
            }:
                duplicate_conflicts += 1
            continue
        unique[key] = row
    ordered = [unique[key] for key in sorted(unique, key=lambda value: repr(value))]
    total_unique_rows = len(ordered)
    ordered = ordered[args.offset :]
    if args.limit:
        ordered = ordered[: args.limit]
    if not ordered:
        raise SystemExit("input artifact contains no recollectable rows")

    code_hash = _code_hash()
    input_forks_sha256 = _sha256(args.forks)
    meta_db = MetaDatabase(live_fetch=False)
    callback_cache: dict[tuple[str, str, str], tuple[Any, Any, Any, Any]] = {}
    fresh_rows: list[ForkSample] = []
    failures: list[dict[str, Any]] = []
    old_by_key = {_candidate_key(row): row for row in ordered}
    with ShowdownBattleBridge(simulator_root=args.simulator_root) as bridge:
        backend = ShowdownForkBackend(bridge, wall_clock_cap_s=None)
        collector = StateForkCollector(
            backend,
            simulator_commit=pin.commit,
            simulator_dist_sha256=pin.dist_sha256,
        )
        for index, old in enumerate(ordered, 1):
            source = old.source
            assert source is not None
            assert old.candidate is not None
            callback_key = (
                old.source_state_hash,
                str(old.agent_policy_id or registry.target_policy_id),
                str(old.opponent_policy_id),
            )
            try:
                callbacks = callback_cache.get(callback_key)
                bridge.restore(source.snapshot)
                if callbacks is None:
                    callbacks = _callbacks(
                        bridge=bridge,
                        sample=old,
                        registry=registry,
                        typed_vocab=args.typed_vocab,
                        feature_contract=feature_contract,
                        meta_db=meta_db,
                        policy_device=args.policy_device,
                    )
                    callback_cache[callback_key] = callbacks
                agent_callback, opponent_callback, agent_binding, opponent_binding = callbacks
                context = dict(old.policy_context or {})
                context["recollection"] = {
                    "code_sha256": code_hash,
                    "requested_horizon": args.horizon,
                    "input_artifact_sha256": input_forks_sha256,
                    "feature_contract_sha256": feature_hash,
                }
                rows = collector.collect(
                    [old.candidate],
                    agent_side=source.agent_side,
                    opponent_policy_id=old.opponent_policy_id,
                    opponent_checkpoint=_binding_checkpoint(opponent_binding),
                    opponent_policy=opponent_callback,
                    agent_policy=agent_callback,
                    horizon=args.horizon,
                    requested_horizon=args.horizon,
                    prng_seeds=[old.prng_seed],
                    source_state_id=source.source_state_id,
                    source=source,
                    strict_candidates=True,
                    wall_clock_cap_s=args.wall_clock_cap,
                    agent_policy_id=old.agent_policy_id or registry.target_policy_id,
                    agent_checkpoint=_binding_checkpoint(agent_binding),
                    policy_context=context,
                )
                if len(rows) != 1:
                    raise RuntimeError(f"expected one fresh row, got {len(rows)}")
                fresh_rows.append(rows[0])
                if index % args.progress_every == 0 or index == len(ordered):
                    print(f"[recollect] {index}/{len(ordered)}", flush=True)
            except Exception as exc:  # pragma: no cover - bridge failure path
                failures.append(
                    {
                        "rollout_key": str(rollout_key(old)),
                        "source_state_hash": old.source_state_hash,
                        "error": repr(exc),
                    }
                )

    # Do not publish a nominally complete artifact if any rollout failed.
    # The partial file is still useful for diagnosing the exact failure set.
    fresh_by_key = {_candidate_key(row): row for row in fresh_rows}
    drift_counts = Counter()
    comparison_rows = []
    for key, old in old_by_key.items():
        fresh = fresh_by_key.get(key)
        if fresh is None:
            continue
        comparison = _row_comparison(old, fresh)
        drift_counts.update({name: int(value) for name, value in comparison.items()})
        comparison_rows.append(
            {
                "rollout_key": str(rollout_key(old)),
                "source_state_hash": old.source_state_hash,
                "old": {
                    "return_value": old.return_value,
                    "terminal": bool(old.terminal),
                    "censored": bool(old.censored),
                    "terminal_status": old.terminal_status,
                    "horizon": int(old.horizon),
                    "state_hash": old.state_hash,
                },
                "fresh": {
                    "return_value": fresh.return_value,
                    "terminal": bool(fresh.terminal),
                    "censored": bool(fresh.censored),
                    "terminal_status": fresh.terminal_status,
                    "horizon": int(fresh.horizon),
                    "requested_horizon": int(fresh.requested_horizon or args.horizon),
                    "state_hash": fresh.state_hash,
                },
                "matches": comparison,
            }
        )

    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_forks": str(args.forks),
        "input_forks_sha256": input_forks_sha256,
        "simulator_root": str(args.simulator_root),
        "simulator_pin": str(args.pin),
        "simulator_commit": pin.commit,
        "simulator_dist_sha256": pin.dist_sha256,
        "typed_vocab": str(args.typed_vocab),
        "typed_vocab_sha256": vocab_fingerprint(args.typed_vocab),
        "feature_contract_sha256": feature_hash,
        "policy_registry": str(args.policy_registry),
        "policy_registry_sha256": registry.registry_sha256,
        "policy_lineage": _policy_lineage(registry),
        "target_policy_id": registry.target_policy_id,
        "corrected_collection_code_sha256": code_hash,
        "requested_horizon": args.horizon,
        "wall_clock_cap_s": args.wall_clock_cap,
        "input_rows": len(old_rows),
        "input_unique_rows": len(unique),
        "offset": args.offset,
        "total_unique_rows": total_unique_rows,
        "rows_requested": len(ordered),
        "duplicate_rows_skipped": duplicate_keys,
        "duplicate_conflicts": duplicate_conflicts,
        "rows_written": len(fresh_rows),
        "failures": failures,
        "old_labels": _label_summary(ordered),
        "fresh_labels": _label_summary(fresh_rows),
        "label_drift_comparison": {
            "rows_compared": len(comparison_rows),
            "matches": dict(sorted(drift_counts.items())),
            "exact_tuple_matches": sum(
                all(row["matches"].values()) for row in comparison_rows
            ),
        },
        "terminal_rows_recollected": sum(
            bool(row.terminal) and not bool(row.censored) and row.return_value is not None
            for row in fresh_rows
        ),
        "historical_terminal_labels_preserved": 0,
        "status": "completed" if not failures and len(fresh_rows) == len(ordered) else "incomplete",
        "promotion": "disconnected_from_q_training_promotion_reranking_and_live_play",
        "comparison_sample": comparison_rows[: min(256, len(comparison_rows))],
    }

    partial_forks = args.out_dir / "forks.jsonl.partial"
    partial_sources = args.out_dir / "sources.jsonl.partial"
    with partial_forks.open("w", encoding="utf-8") as handle:
        for row in fresh_rows:
            handle.write(json.dumps(row.as_dict(), ensure_ascii=False) + "\n")
    source_by_hash: dict[str, Any] = {}
    for row in fresh_rows:
        if row.source is not None:
            source_by_hash.setdefault(row.source_state_hash, row.source)
    with partial_sources.open("w", encoding="utf-8") as handle:
        for source in source_by_hash.values():
            handle.write(json.dumps(source.to_dict(), ensure_ascii=False) + "\n")
    report_path = args.out_dir / "recollection_report.json"
    report["report"] = str(report_path)
    report["partial_forks"] = str(partial_forks)
    report["partial_sources"] = str(partial_sources)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if report["status"] == "completed":
        partial_forks.replace(args.out_dir / "forks.jsonl")
        partial_sources.replace(args.out_dir / "sources.jsonl")
        report["fork_artifact"] = str(args.out_dir / "forks.jsonl")
        report["source_artifact"] = str(args.out_dir / "sources.jsonl")
        report["fork_artifact_sha256"] = _sha256(args.out_dir / "forks.jsonl")
        report["source_artifact_sha256"] = _sha256(args.out_dir / "sources.jsonl")
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "input_rows", "rows_requested", "rows_written", "failures", "old_labels", "fresh_labels", "label_drift_comparison", "terminal_rows_recollected")}, indent=2))
    if report["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
