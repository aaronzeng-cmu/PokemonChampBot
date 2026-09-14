#!/usr/bin/env python3
"""Compare frozen flat policies on paired unseen-team simulator states.

One fixed checkpoint policy generates the source trajectory and rollout-label
surface, with the same PPO and simulator-native MaxDamage continuation strata.
Every comparison policy then ranks that shared surface; source states cannot
change as a side effect of the policy being evaluated.  This is a small
selection gate, not a promotion command: it never mutates the registry target
automatically.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.training.data_contract import build_feature_contract  # noqa: E402
from src.doubles.rl.policy_registry import PolicyRegistry  # noqa: E402
from config.settings import AUTHORITATIVE_REGULATION  # noqa: E402


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not an object")
            rows.append(value)
    return rows


def _run(command: list[str], *, cwd: Path, dry_run: bool) -> None:
    print("[unseen-team-gate]", " ".join(command), flush=True)
    if dry_run:
        return
    result = subprocess.run(command, cwd=str(cwd), text=True, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(
            f"policy gate canary failed ({result.returncode}):\n"
            f"{result.stdout[-4000:]}\n{result.stderr[-4000:]}"
        )


def _pair(row: dict[str, Any]) -> tuple[int, int] | None:
    candidate = row.get("candidate") or row.get("action")
    if not isinstance(candidate, dict):
        return None
    try:
        return int(candidate["slot0"]), int(candidate["slot1"])
    except (KeyError, TypeError, ValueError):
        return None


def _terminal(row: dict[str, Any]) -> bool:
    return bool(row.get("terminal")) and not bool(row.get("censored")) and row.get("return_value") is not None


def _selected_pair(
    source: dict[str, Any],
    adapter,
    available_pairs: set[tuple[int, int]],
) -> tuple[int, int] | None:
    """Select the best policy action on one shared collected surface.

    The source battle must not change with the policy being compared.  The
    canary therefore collects one fixed candidate surface, then asks each
    checkpoint adapter to rank that same surface.  Returning the first ranked
    pair that is present in ``available_pairs`` makes the scope explicit and
    avoids silently evaluating an action that was never forked.
    """
    if not available_pairs:
        return None
    request_type = str(source.get("request_type") or "move")
    tokens = np.asarray(source.get("tokens"), dtype=np.int64)
    mask0 = np.asarray(source.get("mask_slot0"), dtype=bool)
    mask1 = np.asarray(source.get("mask_slot1"), dtype=bool)
    ranked = adapter.rank_joint_actions(
        tokens,
        mask0,
        mask1,
        # Ask for the full legal Cartesian upper bound so a comparator whose
        # preferred action is outside the shared top-K surface is still
        # evaluated on the best action that was actually forked.
        top_k=max(len(available_pairs), int(mask0.sum()) * int(mask1.sum()), 1),
        force_switch=(
            request_type == "switch"
            and any(bool(value) for value in source.get("force_switch") or [])
        ),
    )
    return next(
        (item.actions for item in ranked if item.actions in available_pairs),
        None,
    )


def _summarize_policy(
    *,
    policy_id: str,
    sources: list[dict[str, Any]],
    forks: list[dict[str, Any]],
    adapter,
) -> dict[str, Any]:
    source_by_hash = {
        str(source.get("source_state_hash")): source
        for source in sources
        if source.get("source_state_hash")
    }
    surface_by_source: dict[str, set[tuple[int, int]]] = defaultdict(set)
    for row in forks:
        source_hash = str(row.get("source_state_hash") or "")
        pair = _pair(row)
        if source_hash and pair is not None:
            surface_by_source[source_hash].add(pair)
    selected: dict[str, tuple[int, int]] = {}
    missing_selection: list[str] = []
    for source_hash, source in source_by_hash.items():
        try:
            pair = _selected_pair(
                source,
                adapter,
                surface_by_source.get(source_hash, set()),
            )
        except Exception as exc:  # pragma: no cover - surfaced in report
            raise RuntimeError(f"{policy_id} failed to decode source {source_hash}: {exc}") from exc
        if pair is None:
            missing_selection.append(source_hash)
        else:
            selected[source_hash] = pair

    by_state_opponent: dict[tuple[str, str], list[float]] = defaultdict(list)
    all_terminal = 0
    for row in forks:
        source_hash = str(row.get("source_state_hash") or "")
        pair = _pair(row)
        opponent = str(row.get("opponent_policy_id") or "")
        if source_hash not in selected or pair != selected[source_hash]:
            continue
        if _terminal(row):
            all_terminal += 1
            by_state_opponent[(source_hash, opponent)].append(float(row["return_value"]))

    state_values: dict[str, list[float]] = defaultdict(list)
    opponent_values: dict[str, list[float]] = defaultdict(list)
    selected_rows = 0
    for (source_hash, opponent), values in by_state_opponent.items():
        if not values:
            continue
        value = sum(values) / len(values)
        state_values[source_hash].append(value)
        opponent_values[opponent].append(value)
        selected_rows += len(values)

    state_means = {source_hash: sum(values) / len(values) for source_hash, values in state_values.items()}
    battle_values: dict[str, list[float]] = defaultdict(list)
    orientation_values: dict[str, list[float]] = defaultdict(list)
    for source_hash, value in state_means.items():
        source = source_by_hash[source_hash]
        battle_values[str(source.get("battle_id") or "")].append(value)
        orientation_values[str(source.get("agent_side") or "")].append(value)
    battle_means = [sum(values) / len(values) for values in battle_values.values() if values]
    orientation_means = {
        side: sum(values) / len(values)
        for side, values in orientation_values.items()
        if values
    }
    all_values = list(state_means.values())
    return {
        "policy_id": policy_id,
        "source_states": len(source_by_hash),
        "selected_action_states": len(selected),
        "missing_action_selection": len(missing_selection),
        "missing_selection_state_hashes": missing_selection[:20],
        "selected_terminal_rows": selected_rows,
        "selected_terminal_rate_over_sources": len(state_means) / len(source_by_hash) if source_by_hash else 0.0,
        "candidate_surface_states": len(surface_by_source),
        "candidate_surface_pairs": sum(len(value) for value in surface_by_source.values()),
        "state_weighted_mean_return": sum(all_values) / len(all_values) if all_values else None,
        "battle_macro_mean_return": sum(battle_means) / len(battle_means) if battle_means else None,
        "battle_count_with_selected_terminal": len(battle_means),
        "orientation_battle_state_means": orientation_means,
        "opponent_state_means": {
            opponent: sum(values) / len(values)
            for opponent, values in opponent_values.items()
            if values
        },
        "selected_terminal_rows_raw": all_terminal,
        "surface_scope": "selected action over one shared collected candidate surface; not the entire legal action space",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/counterfactual/unseen_team_gate_v1.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("models/experiments/counterfactual_unseen_team_gate_v1"))
    parser.add_argument("--simulator-root", type=Path, default=Path("..") / "pokemon-showdown")
    parser.add_argument("--pin", type=Path, default=Path("config/simulator/pokemon_showdown.json"))
    parser.add_argument("--typed-vocab", type=Path, default=Path("config/datasets/reg_mb_typed_vocab_v2.json"))
    parser.add_argument("--policy-registry", type=Path, default=Path("config/counterfactual/policy_registry_v1.json"))
    parser.add_argument("--seed-base", type=int, default=20260831)
    parser.add_argument("--policy-device", default="cpu")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise SystemExit("unseen-team gate config must be a JSON object")
    registry_path = (
        (ROOT / str(config["policy_registry"])) if config.get("policy_registry") else args.policy_registry
    ).resolve()
    registry = PolicyRegistry.from_file(registry_path, root=ROOT, require_files=True)
    policy_ids = tuple(str(value).strip() for value in config.get("policy_ids", []) if str(value).strip())
    if len(policy_ids) < 3:
        raise SystemExit("unseen-team gate requires recovered V3a, matched flat, and registry target policies")
    opponent_ids = tuple(str(value).strip() for value in config.get("opponent_policy_ids", []) if str(value).strip())
    if len(opponent_ids) != 2:
        raise SystemExit("unseen-team gate requires exactly two continuation policy IDs")
    target_id = str(config.get("target_policy_id") or registry.target_policy_id)
    source_policy_id = str(config.get("source_policy_id") or target_id).strip()
    for policy_id in (*policy_ids, *opponent_ids):
        binding = registry.resolve(policy_id)
        if policy_id in policy_ids and binding.kind not in {"bc", "ppo"}:
            raise SystemExit(f"agent comparison policy {policy_id!r} must be checkpoint-backed")
        if binding.kind == "max_damage" and binding.decoder_contract != "showdown_max_damage_v1":
            raise SystemExit(f"max-damage policy {policy_id!r} has an invalid decoder contract")
    source_binding = registry.resolve(source_policy_id)
    if source_binding.kind not in {"bc", "ppo"}:
        raise SystemExit("unseen-team source_policy_id must resolve to a checkpoint-backed policy")
    matchups = config.get("matchups")
    if not isinstance(matchups, list) or len(matchups) < 4:
        raise SystemExit("unseen-team gate requires at least four unseen-team matchups")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    horizon = int(config.get("horizon", 16))
    opponent_styles = tuple(str(value) for value in config.get("opponent_policy_styles", ["first", "base-power"]))
    if len(opponent_styles) != 2:
        raise SystemExit("unseen-team gate requires exactly two opponent policy styles")
    # Generate source states and rollout labels once with a fixed policy.
    # Running a separate canary per candidate policy lets the candidate's
    # continuation/PRNG interaction change the source trajectory, which makes
    # a policy comparison look paired while silently comparing different
    # states.  All comparator policies now rank the same shared surface.
    shared_config = dict(config)
    shared_config["agent_policy_id"] = source_policy_id
    shared_config["target_policy_id"] = target_id
    shared_config["source_policy_id"] = source_policy_id
    shared_config_path = out_dir / "config_shared_source.json"
    shared_config_path.write_text(json.dumps(shared_config, indent=2), encoding="utf-8")
    shared_dir = out_dir / "shared_source"
    command = [
        sys.executable,
        str(ROOT / "scripts/run_counterfactual_diversity_canary.py"),
        "--config", str(shared_config_path),
        "--out-dir", str(shared_dir),
        "--seed-base", str(args.seed_base),
        "--horizon", str(horizon),
        "--simulator-root", str(args.simulator_root.resolve()),
        "--pin", str(args.pin.resolve()),
        "--typed-vocab", str(args.typed_vocab.resolve()),
        "--policy-registry", str(registry_path),
    ]
    _run(command, cwd=ROOT, dry_run=args.dry_run)

    if args.dry_run:
        dry_report = {
            "schema_version": 1,
            "status": "planned",
            "config": str(config_path),
            "policy_ids": list(policy_ids),
            "opponent_policy_ids": list(opponent_ids),
            "source_policy_id": source_policy_id,
            "matchups": len(matchups),
            "orientations": ["p1", "p2"],
            "horizon": horizon,
            "registry_sha256": registry.registry_sha256,
        }
        path = out_dir / "unseen_team_gate_report.json"
        path.write_text(json.dumps(dry_report, indent=2), encoding="utf-8")
        print(json.dumps({"report": str(path), "status": "planned"}, indent=2))
        return

    shared_report_path = shared_dir / "diversity_canary_report.json"
    shared_source_path = shared_dir / "canary_sources.jsonl"
    shared_fork_path = shared_dir / "canary_forks.jsonl"
    if not shared_report_path.is_file():
        raise RuntimeError(f"missing shared policy canary report: {shared_report_path}")
    if not shared_source_path.is_file() or not shared_fork_path.is_file():
        raise RuntimeError("shared canary did not write both source and fork artifacts")
    shared_report = json.loads(shared_report_path.read_text(encoding="utf-8"))
    shared_sources = _read_jsonl(shared_source_path)
    shared_forks = _read_jsonl(shared_fork_path)
    reports: dict[str, dict[str, Any]] = {
        policy_id: {
            "report": str(shared_report_path),
            "source_artifact": str(shared_source_path),
            "fork_artifact": str(shared_fork_path),
            "canary_status": shared_report.get("status"),
            "policy_label_status": shared_report.get("policy_label_status"),
            "policy_label_gaps": shared_report.get("policy_label_gaps", []),
            "sources": shared_sources,
            "forks": shared_forks,
            "canary_blocking_gaps": shared_report.get("blocking_gaps", []),
        }
        for policy_id in policy_ids
    }

    feature_contract = build_feature_contract(
        typed_vocab_path=args.typed_vocab.resolve(),
        mechanics_encoding=True,
    )
    adapters = {
        policy_id: registry.adapter(
            policy_id,
            device=args.policy_device,
            expected_contract=feature_contract,
        )
        for policy_id in policy_ids
    }
    source_hash_sets = {
        policy_id: {
            str(source.get("source_state_hash"))
            for source in payload["sources"]
            if source.get("source_state_hash")
        }
        for policy_id, payload in reports.items()
    }
    baseline_hashes = source_hash_sets[policy_ids[0]]
    source_pairing = {
        policy_id: {
            "source_states": len(source_hashes),
            "matches_baseline": source_hashes == baseline_hashes,
            "missing_vs_baseline": len(baseline_hashes - source_hashes),
            "extra_vs_baseline": len(source_hashes - baseline_hashes),
        }
        for policy_id, source_hashes in source_hash_sets.items()
    }
    summaries = {
        policy_id: _summarize_policy(
            policy_id=policy_id,
            sources=reports[policy_id]["sources"],
            forks=reports[policy_id]["forks"],
            adapter=adapters[policy_id],
        )
        for policy_id in policy_ids
    }
    target_macro = summaries[target_id].get("battle_macro_mean_return")
    comparisons = {}
    for policy_id, summary in summaries.items():
        macro = summary.get("battle_macro_mean_return")
        comparisons[policy_id] = {
            "battle_macro_delta_vs_registry_target": (
                macro - target_macro
                if macro is not None and target_macro is not None
                else None
            ),
            "state_weighted_delta_vs_registry_target": (
                summary.get("state_weighted_mean_return") - summaries[target_id].get("state_weighted_mean_return")
                if summary.get("state_weighted_mean_return") is not None
                and summaries[target_id].get("state_weighted_mean_return") is not None
                else None
            ),
        }

    structural_pass = all(
        payload["canary_status"] == "passed" and not payload["policy_label_gaps"]
        for payload in reports.values()
    )
    paired_pass = all(item["matches_baseline"] for item in source_pairing.values())
    candidate_order = sorted(
        (
            (summary.get("battle_macro_mean_return") if summary.get("battle_macro_mean_return") is not None else float("-inf"), policy_id)
            for policy_id, summary in summaries.items()
        ),
        reverse=True,
    )
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "promotion_status": "candidate_only_no_registry_mutation",
        "config": str(config_path),
        "authoritative_regulation": config.get("authoritative_regulation", AUTHORITATIVE_REGULATION),
        "registry": str(registry_path),
        "registry_sha256": registry.registry_sha256,
        "registry_target_policy_id": target_id,
        "source_policy_id": source_policy_id,
        "source_policy": source_binding.to_dict(),
        "shared_source_artifact": str(shared_source_path),
        "shared_fork_artifact": str(shared_fork_path),
        "shared_canary_report": str(shared_report_path),
        "policy_ids": list(policy_ids),
        "opponent_policy_ids": list(opponent_ids),
        "opponent_policy_contracts": {
            policy_id: registry.resolve(policy_id).decoder_contract for policy_id in opponent_ids
        },
        "horizon": horizon,
        "source_pairing": source_pairing,
        "source_pairing_pass": paired_pass,
        "structural_canary_pass": structural_pass,
        "structural_canary_gaps": {
            policy_id: payload.get("canary_blocking_gaps", [])
            for policy_id, payload in reports.items()
            if payload.get("canary_blocking_gaps")
        },
        "summaries": summaries,
        "comparisons_vs_registry_target": comparisons,
        "battle_macro_order": [policy_id for _value, policy_id in candidate_order],
        "freeze_recommendation": {
            "selected_policy_id": candidate_order[0][1] if candidate_order else None,
            "selection_rule": "highest battle-macro mean over paired unseen-team source states; treat as provisional until repeated seeds",
            "stable": False,
            "reason": "small gate has no policy-level repeated seeds; do not mutate registry target automatically",
        },
        "gate": {
            "paired_source_states": paired_pass,
            "both_orientations_required": True,
            "opponent_strata": list(opponent_ids),
            "surface_scope": "each policy ranks the same shared collected candidate surface; not the entire legal action space",
        },
        "policy_runs": {
            policy_id: {
                key: value
                for key, value in payload.items()
                if key not in {"sources", "forks"}
            }
            for policy_id, payload in reports.items()
        },
    }
    report_path = out_dir / "unseen_team_gate_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(report_path), "status": report["status"], "promotion_status": report["promotion_status"]}, indent=2))


if __name__ == "__main__":
    main()
