#!/usr/bin/env python3
"""Re-run only censored counterfactual rows at a longer horizon.

The input artifact is restored from each row's self-contained Showdown
snapshot.  Existing terminal rows are copied unchanged; no terminal rollout
is repeated.  Replacement rows retain the original canonical action and
future PRNG seed, so common-random-number pairing is preserved.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_counterfactual_pilot import (  # noqa: E402
    _CheckpointContinuationPolicy,
    _LegalDiverseContinuationPolicy,
    _LegalStyleContinuationPolicy,
    _SimulatorMaxDamageContinuationPolicy,
)
from src.core.data.typed_vocab import vocab_fingerprint  # noqa: E402
from src.core.training.data_contract import build_feature_contract  # noqa: E402
from src.doubles.planning.meta_database import MetaDatabase  # noqa: E402
from src.doubles.rl.policy_registry import PolicyRegistry  # noqa: E402
from src.doubles.rl.recensor import is_censored, merge_recensored_rows, rollout_key  # noqa: E402
from src.doubles.rl.state_fork_collector import (  # noqa: E402
    ShowdownBattleBridge,
    ShowdownForkBackend,
    SimulatorPin,
    StateForkCollector,
    assert_artifact_simulator_pin,
    load_jsonl,
    write_jsonl,
)


def _side_swap(side: str) -> str:
    return "p2" if side == "p1" else "p1"


def _binding_checkpoint(binding) -> str | None:
    return str(binding.checkpoint) if binding.checkpoint is not None else None


def _callbacks(
    *,
    bridge,
    sample,
    registry: PolicyRegistry,
    typed_vocab: Path,
    feature_contract: dict,
    meta_db: MetaDatabase,
    policy_device: str,
    adapter_cache: dict[str, Any] | None = None,
):
    source = sample.source
    assert source is not None
    agent_side = source.agent_side
    opponent_side = _side_swap(agent_side)
    agent_policy_id = sample.agent_policy_id or registry.target_policy_id
    agent_binding = registry.resolve(agent_policy_id)
    opponent_binding = registry.resolve(sample.opponent_policy_id)
    adapter_cache = adapter_cache if adapter_cache is not None else {}
    if agent_policy_id in adapter_cache:
        agent_adapter = adapter_cache[agent_policy_id]
    else:
        agent_adapter = registry.adapter(
            agent_policy_id,
            device=policy_device,
            expected_contract=feature_contract,
        )
        adapter_cache[agent_policy_id] = agent_adapter
    if sample.opponent_policy_id in adapter_cache:
        opponent_adapter = adapter_cache[sample.opponent_policy_id]
    else:
        opponent_adapter = registry.adapter(
            sample.opponent_policy_id,
            device=policy_device,
            expected_contract=feature_contract,
        )
        adapter_cache[sample.opponent_policy_id] = opponent_adapter
    if agent_adapter is None:
        raise RuntimeError(f"agent policy {agent_policy_id!r} is not checkpoint-backed")
    agent_callback = _CheckpointContinuationPolicy(
        bridge,
        side=agent_side,
        battle_id=source.battle_id or sample.source_state_hash,
        adapter=agent_adapter,
        typed_vocab=typed_vocab,
        feature_contract=feature_contract,
        meta_db=meta_db,
        fallback_style="first",
    )
    if opponent_binding.kind == "max_damage":
        opponent_callback = _SimulatorMaxDamageContinuationPolicy(
            bridge,
            side=opponent_side,
        )
    elif opponent_binding.decoder_contract == "builtin_legal_diverse_v1":
        opponent_callback = _LegalDiverseContinuationPolicy(
            bridge,
            side=opponent_side,
        )
    elif opponent_binding.decoder_contract in {
        "builtin_legal_style_v1",
        "builtin_random_legal_v1",
    }:
        style = {
            "builtin:legal-first-v1": "first",
            "builtin:legal-last-v1": "last",
            "builtin:legal-random-v1": "random",
        }.get(str(sample.opponent_policy_id), "first")
        opponent_callback = _LegalStyleContinuationPolicy(
            bridge,
            side=opponent_side,
            style=style,
        )
    elif opponent_adapter is not None:
        opponent_callback = _CheckpointContinuationPolicy(
            bridge,
            side=opponent_side,
            battle_id=source.battle_id or sample.source_state_hash,
            adapter=opponent_adapter,
            typed_vocab=typed_vocab,
            feature_contract=feature_contract,
            meta_db=meta_db,
            fallback_style="first",
        )
    else:
        raise RuntimeError(f"opponent policy {sample.opponent_policy_id!r} is not executable")
    return agent_callback, opponent_callback, agent_binding, opponent_binding


def _censor_stats(rows) -> dict[str, dict[str, float | int]]:
    buckets: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        buckets[str(row.opponent_policy_id)].append(int(is_censored(row)))
    return {
        key: {
            "rows": len(values),
            "censored": sum(values),
            "censor_rate": sum(values) / len(values) if values else 0.0,
        }
        for key, values in sorted(buckets.items())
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
    parser.add_argument("--limit", type=int, default=0, help="Optional maximum censored keys for a smoke run")
    parser.add_argument(
        "--opponent-policy-ids",
        nargs="+",
        default=None,
        help="Only recensor rows for these continuation policy IDs (default: every policy)",
    )
    parser.add_argument("--no-wall-clock-cap", action="store_true")
    args = parser.parse_args()
    for name in ("forks", "typed_vocab", "policy_registry", "pin"):
        value = Path(getattr(args, name)).resolve()
        if not value.is_file():
            raise SystemExit(f"required artifact not found: {value}")
        setattr(args, name, value)
    args.simulator_root = args.simulator_root.resolve()
    args.out_dir = args.out_dir.resolve()
    if args.horizon <= 0 or args.wall_clock_cap <= 0:
        raise SystemExit("--horizon and --wall-clock-cap must be positive")
    samples = load_jsonl(args.forks)
    pin = SimulatorPin.from_file(args.pin)
    assert_artifact_simulator_pin(samples, pin)
    registry = PolicyRegistry.from_file(args.policy_registry, root=ROOT, require_files=True)
    censored = []
    seen_keys = set()
    policy_filter = {str(value) for value in (args.opponent_policy_ids or ())}
    for sample in samples:
        if not is_censored(sample):
            continue
        if policy_filter and str(sample.opponent_policy_id) not in policy_filter:
            continue
        key = rollout_key(sample)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        censored.append(sample)
    if args.limit > 0:
        censored = censored[: args.limit]
    if not censored:
        raise SystemExit("no censored rows found")
    contracts = [sample.source.feature_contract for sample in samples if sample.source and sample.source.feature_contract]
    expected_contract = dict(contracts[0]) if contracts else build_feature_contract(
        typed_vocab_path=args.typed_vocab,
        mechanics_encoding=True,
    )
    feature_contract = expected_contract
    meta_db = MetaDatabase(live_fetch=False)
    replacements = []
    failures = []
    # Cache executable callbacks per source/policy pair.  Each callback reads
    # the current bridge snapshot, so it is safe to reuse between seed rows.
    callback_cache = {}
    # Reuse one checkpoint adapter per policy.  Rebuilding the V3a adapter for
    # every censored row repeatedly loads and hashes a large torch checkpoint
    # and can exhaust memory on a long recensor run.
    adapter_cache: dict[str, Any] = {}
    with ShowdownBattleBridge(simulator_root=args.simulator_root) as bridge:
        backend = ShowdownForkBackend(bridge, wall_clock_cap_s=None)
        collector = StateForkCollector(
            backend,
            simulator_commit=pin.commit,
            simulator_dist_sha256=pin.dist_sha256,
        )
        for index, sample in enumerate(censored, 1):
            source = sample.source
            if source is None or source.snapshot is None or sample.candidate is None:
                failures.append({"key": str(rollout_key(sample)), "error": "missing source snapshot/candidate"})
                continue
            try:
                bridge.restore(source.snapshot)
                cache_key = (sample.source_state_hash, sample.opponent_policy_id, sample.agent_policy_id)
                callbacks = callback_cache.get(cache_key)
                if callbacks is None:
                    callbacks = _callbacks(
                        bridge=bridge,
                        sample=sample,
                        registry=registry,
                        typed_vocab=args.typed_vocab,
                        feature_contract=feature_contract,
                        meta_db=meta_db,
                        policy_device=args.policy_device,
                        adapter_cache=adapter_cache,
                    )
                    callback_cache[cache_key] = callbacks
                agent_callback, opponent_callback, agent_binding, opponent_binding = callbacks
                rows = collector.collect(
                    [sample.candidate],
                    agent_side=source.agent_side,
                    opponent_policy_id=sample.opponent_policy_id,
                    opponent_checkpoint=_binding_checkpoint(opponent_binding),
                    opponent_policy=opponent_callback,
                    agent_policy=agent_callback,
                    horizon=args.horizon,
                    prng_seeds=[sample.prng_seed],
                    source_state_id=source.source_state_id,
                    source=source,
                    strict_candidates=True,
                    wall_clock_cap_s=None if args.no_wall_clock_cap else args.wall_clock_cap,
                    agent_policy_id=sample.agent_policy_id or registry.target_policy_id,
                    agent_checkpoint=_binding_checkpoint(agent_binding),
                    policy_context=sample.policy_context,
                )
                if len(rows) != 1:
                    raise RuntimeError(f"expected one replacement row, got {len(rows)}")
                replacements.append(rows[0])
                if index % 25 == 0:
                    print(f"[recensor] {index}/{len(censored)}", flush=True)
            except Exception as exc:
                failures.append({"key": str(rollout_key(sample)), "error": repr(exc)})
    merged, merge_counts = merge_recensored_rows(samples, replacements)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    forks_out = args.out_dir / "forks.jsonl"
    write_jsonl(forks_out, merged)
    sources = {}
    for row in merged:
        if row.source is not None:
            sources.setdefault(row.source_state_hash, row.source)
    sources_out = args.out_dir / "sources.jsonl"
    sources_out.write_text(
        "".join(json.dumps(source.to_dict(), ensure_ascii=False) + "\n" for source in sources.values()),
        encoding="utf-8",
    )
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_forks": str(args.forks),
        "output_forks": str(forks_out),
        "output_sources": str(sources_out),
        "typed_vocab": str(args.typed_vocab),
        "typed_vocab_sha256": vocab_fingerprint(args.typed_vocab),
        "policy_registry": str(args.policy_registry),
        "simulator_pin": str(args.pin),
        "horizon": args.horizon,
        "wall_clock_cap_s": None if args.no_wall_clock_cap else args.wall_clock_cap,
        "input_rows": len(samples),
        "input_censored_rows": sum(is_censored(row) for row in samples),
        "unique_censored_keys_requested": len(censored),
        "opponent_policy_filter": sorted(policy_filter) if policy_filter else None,
        "replacement_rows": len(replacements),
        "failures": failures,
        "merge": merge_counts,
        "censoring_after": _censor_stats(merged),
        "terminal_rows_recollected": 0,
        "status": "completed" if not failures else "incomplete",
        "promotion": "disconnected_from_q_training_promotion_reranking_and_live_play",
    }
    report_path = args.out_dir / "recensor_report.json"
    report["report"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
