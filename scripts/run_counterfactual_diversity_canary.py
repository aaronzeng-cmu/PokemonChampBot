#!/usr/bin/env python3
"""Run a small, orientation-balanced counterfactual diversity canary.

This orchestrator deliberately runs the existing pinned-simulator pilot once
per matchup and agent orientation, then merges the self-contained artifacts.
It fails closed on duplicate states/battles and reports which requested strata
were actually observed.  A canary is not promoted merely because it completes:
forced switches, endgame states, and independent matchup coverage are explicit
gates in the report.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.rl.policy_registry import PolicyRegistry  # noqa: E402
from config.settings import AUTHORITATIVE_REGULATION  # noqa: E402
from src.doubles.rl.counterfactual_strata import (  # noqa: E402
    snapshot_strata as _snapshot_strata,
)


def _run(command: list[str], *, cwd: Path, dry_run: bool) -> None:
    print("[canary]", " ".join(command), flush=True)
    if dry_run:
        return
    result = subprocess.run(
        command,
        cwd=str(cwd),
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "diversity canary pilot failed with exit code "
            f"{result.returncode}:\n{result.stdout[-4000:]}\n{result.stderr[-4000:]}"
        )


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


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _candidate_counts(forks: list[dict[str, Any]]) -> dict[str, int]:
    grouped: dict[str, set[tuple[int, int]]] = defaultdict(set)
    for row in forks:
        source_hash = str(row.get("source_state_hash") or "")
        candidate = row.get("candidate") or row.get("action") or {}
        if not isinstance(candidate, dict):
            continue
        left = candidate.get("slot0", candidate.get("action_slot0"))
        right = candidate.get("slot1", candidate.get("action_slot1"))
        if left is None or right is None:
            continue
        grouped[source_hash].add((int(left), int(right)))
    return {key: len(value) for key, value in grouped.items()}


def _validate_config(config: dict[str, Any]) -> list[dict[str, Any]]:
    matchups = config.get("matchups")
    if not isinstance(matchups, list) or len(matchups) < 4:
        raise SystemExit("diversity canary requires at least four configured matchups")
    ids: set[str] = set()
    required = {"id", "p1_team", "p2_team"}
    for matchup in matchups:
        if not isinstance(matchup, dict) or not required <= set(matchup):
            raise SystemExit("each matchup must contain id, p1_team, and p2_team")
        identifier = str(matchup["id"]).strip()
        if not identifier or identifier in ids:
            raise SystemExit(f"duplicate/empty matchup id: {identifier!r}")
        ids.add(identifier)
        for field in ("p1_team", "p2_team"):
            path = (ROOT / str(matchup[field])).resolve()
            if not path.is_file():
                raise SystemExit(f"configured team not found: {path}")
    return matchups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/counterfactual/diversity_canary_v1.json"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("models/experiments/counterfactual_diversity_canary_v1"))
    parser.add_argument("--simulator-root", type=Path, default=Path("..") / "pokemon-showdown")
    parser.add_argument("--pin", type=Path, default=Path("config/simulator/pokemon_showdown.json"))
    parser.add_argument("--typed-vocab", type=Path, default=Path("config/datasets/reg_mb_typed_vocab_v2.json"))
    parser.add_argument(
        "--policy-registry",
        type=Path,
        default=Path("config/counterfactual/policy_registry_v1.json"),
        help="MC-authoritative registry used to bind target and continuation policies",
    )
    parser.add_argument("--seed-base", type=int, default=20260829)
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="Override the configured rollout horizon for a matched-horizon canary",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise SystemExit("canary config must be a JSON object")
    matchups = _validate_config(config)
    registry_path = (
        (ROOT / str(config["policy_registry"]))
        if config.get("policy_registry")
        else args.policy_registry
    ).resolve()
    registry = PolicyRegistry.from_file(registry_path, root=ROOT, require_files=True)
    target_policy_id = str(config.get("target_policy_id") or registry.target_policy_id)
    try:
        target_binding = registry.resolve(target_policy_id)
    except KeyError as exc:
        raise SystemExit(str(exc)) from exc
    if target_binding.kind not in {"bc", "ppo"}:
        raise SystemExit("canary target_policy_id must resolve to a checkpoint-backed policy")
    agent_policy_id = str(
        config.get("agent_policy_id") or f"builtin:legal-{config.get('agent_policy_style', 'first')}-v1"
    )
    try:
        agent_binding = registry.resolve(agent_policy_id)
    except KeyError as exc:
        raise SystemExit(str(exc)) from exc
    battles_each = int(config.get("battles_per_orientation", 2))
    states_each = int(config.get("states_per_battle", 4))
    actions = int(config.get("actions", 6))
    future_seeds = int(config.get("future_seeds", 4))
    horizon = int(args.horizon if args.horizon is not None else config.get("horizon", 8))
    if horizon <= 0:
        raise SystemExit("canary horizon must be positive")
    wall_clock_cap = float(config.get("wall_clock_cap", 30.0))
    opponent_styles = tuple(str(value) for value in config.get("opponent_policy_styles", ["first", "last"]))
    configured_opponent_ids = tuple(
        str(value).strip()
        for value in config.get("opponent_policy_ids", [])
        if str(value).strip()
    )
    generation_styles = tuple(str(value) for value in config.get("generation_policy_styles", ["first", "first"]))
    team_orders = tuple(
        str(value).strip() for value in config.get("team_orders", ["1234", "1256", "1356", "3456"])
        if str(value).strip()
    )
    agent_style = str(config.get("agent_policy_style", "first"))
    if battles_each <= 0 or states_each <= 0 or actions <= 0 or future_seeds <= 0:
        raise SystemExit("canary counts must be positive")
    if len(opponent_styles) != 2 or len(generation_styles) != 2:
        raise SystemExit("canary currently expects two opponent and two generation styles")
    opponent_policy_ids = configured_opponent_ids or tuple(
        f"builtin:legal-{style}-v1" for style in opponent_styles
    )
    if len(opponent_policy_ids) != 2:
        raise SystemExit("canary expects exactly two opponent policy IDs")
    try:
        opponent_bindings = tuple(registry.resolve(policy_id) for policy_id in opponent_policy_ids)
    except KeyError as exc:
        raise SystemExit(str(exc)) from exc
    if not team_orders:
        raise SystemExit("canary requires at least one team preview order")
    if any(
        len(order) != 4
        or len(set(order)) != 4
        or any(char not in "123456" for char in order)
        for order in team_orders
    ):
        raise SystemExit("canary team_orders must contain four distinct roster positions from 1-6")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_reports: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    fork_rows: list[dict[str, Any]] = []
    run_index = 0
    for matchup in matchups:
        for agent_side in ("p1", "p2"):
            run_id = f"{matchup['id']}_{agent_side}"
            run_dir = out_dir / "runs" / run_id
            command = [
                sys.executable,
                str(ROOT / "scripts/run_counterfactual_pilot.py"),
                "--execute",
                "--battles",
                str(battles_each),
                "--states-per-battle",
                str(states_each),
                "--actions",
                str(actions),
                "--future-seeds",
                str(future_seeds),
                "--opponent-policies",
                "2",
                "--opponent-policy-styles",
                ",".join(opponent_styles),
                "--generation-policy-styles",
                ",".join(generation_styles),
                "--team-orders",
                ",".join(team_orders),
                "--agent-policy-style",
                agent_style,
                "--agent-side",
                agent_side,
                "--p1-team",
                str((ROOT / str(matchup["p1_team"])).resolve()),
                "--p2-team",
                str((ROOT / str(matchup["p2_team"])).resolve()),
                "--battle-id-prefix",
                f"canary_{matchup['id']}_{agent_side}",
                "--horizon",
                str(horizon),
                "--wall-clock-cap",
                str(wall_clock_cap),
                "--out-dir",
                str(run_dir),
                "--simulator-root",
                str(args.simulator_root.resolve()),
                "--pin",
                str(args.pin.resolve()),
                "--typed-vocab",
                str(args.typed_vocab.resolve()),
                "--seed-base",
                str(args.seed_base + run_index * 1000),
                "--agent-policy-id",
                agent_policy_id,
                "--policy-registry",
                str(registry_path),
                "--target-policy-id",
                target_policy_id,
            ]
            if configured_opponent_ids:
                command.extend(["--opponent-policy-ids", ",".join(opponent_policy_ids)])
            _run(command, cwd=ROOT, dry_run=args.dry_run)
            if not args.dry_run:
                report_path = run_dir / "pilot_report.json"
                report = json.loads(report_path.read_text(encoding="utf-8"))
                report["matchup_id"] = matchup["id"]
                report["agent_side"] = agent_side
                report["p1_provenance"] = matchup.get("p1_provenance")
                report["p2_provenance"] = matchup.get("p2_provenance")
                run_reports.append(report)
                source_rows.extend(_read_jsonl(run_dir / "pilot_sources.jsonl"))
                fork_rows.extend(_read_jsonl(run_dir / "pilot_forks.jsonl"))
            run_index += 1

    if args.dry_run:
        report = {
            "schema_version": 1,
            "status": "planned",
            "config": str(config_path),
            "policy_registry": str(registry_path),
            "policy_registry_sha256": registry.registry_sha256,
            "target_policy_id": target_policy_id,
            "agent_policy_id": agent_policy_id,
            "opponent_policy_ids": list(opponent_policy_ids),
            "matchups": len(matchups),
            "orientations": ["p1", "p2"],
            "runs": len(matchups) * 2,
        }
    else:
        battle_ids = [str(row.get("battle_id") or "") for row in source_rows]
        source_hashes = [str(row.get("source_state_hash") or "") for row in source_rows]
        source_state_ids = [str(row.get("source_state_id") or "") for row in source_rows]
        duplicate_states = sorted(key for key, count in Counter(source_hashes).items() if key and count > 1)
        duplicate_source_ids = sorted(
            key for key, count in Counter(source_state_ids).items() if key and count > 1
        )
        if duplicate_states or duplicate_source_ids:
            raise RuntimeError(
                "canary merge found duplicate source-state IDs: "
                f"hashes={duplicate_states[:3]}, ids={duplicate_source_ids[:3]}"
            )
        _write_jsonl(out_dir / "canary_sources.jsonl", source_rows)
        _write_jsonl(out_dir / "canary_forks.jsonl", fork_rows)
        counts = _candidate_counts(fork_rows)
        strata_counts: Counter[str] = Counter()
        orientation_counts: Counter[str] = Counter()
        request_counts: Counter[str] = Counter()
        matchup_ids: set[str] = set()
        for source in source_rows:
            orientation = str(source.get("agent_side") or "")
            orientation_counts[orientation] += 1
            request_counts[str(source.get("request_type") or "unknown")] += 1
            strata_counts.update(_snapshot_strata(source))
            battle_id = str(source.get("battle_id") or "")
            if battle_id.startswith("canary_"):
                parts = battle_id.split("_")
                if len(parts) >= 3:
                    matchup_ids.add("_".join(parts[1:-2]))
        terminal_rows = sum(
            bool(row.get("terminal")) and not bool(row.get("censored")) and row.get("return_value") is not None
            for row in fork_rows
        )
        context_rows = sum(isinstance(row.get("policy_context"), dict) for row in fork_rows)
        effective_agent_ids = sorted({
            str(row.get("agent_policy_id"))
            for row in fork_rows
            if row.get("agent_policy_id")
        })
        effective_opponent_ids = sorted({
            str(row.get("opponent_policy_id"))
            for row in fork_rows
            if row.get("opponent_policy_id")
        })
        censored_rows = len(fork_rows) - terminal_rows
        battle_count = len(set(battle_ids))
        required_strata = {
            "ordinary",
            "single_forced_switch",
            "double_forced_switch",
            "voluntary_switch_eligible",
            "pivot_history",
            "endgame",
        }
        missing_strata = sorted(required_strata - set(strata_counts))
        status = "passed"
        blocking_gaps: list[str] = []
        if not 16 <= battle_count <= 24:
            blocking_gaps.append(f"battle_count={battle_count} (required 16-24)")
        if len(matchup_ids) < 4:
            blocking_gaps.append(f"matchups={len(matchup_ids)} (required >=4)")
        if not {"p1", "p2"} <= set(orientation_counts):
            blocking_gaps.append("both agent orientations were not observed")
        if missing_strata:
            blocking_gaps.append("missing strata: " + ", ".join(missing_strata))
        if blocking_gaps:
            status = "incomplete"
        report = {
            "schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "blocking_gaps": blocking_gaps,
            "config": str(config_path),
            "authoritative_regulation": config.get("authoritative_regulation", AUTHORITATIVE_REGULATION),
            "matchup_count": len(matchup_ids),
            "matchup_ids": sorted(matchup_ids),
            "battle_count": battle_count,
            "source_state_count": len(source_rows),
            "fork_row_count": len(fork_rows),
            "policy_context_rows": context_rows,
            "policy_context_coverage": context_rows / len(fork_rows) if fork_rows else 0.0,
            "effective_agent_policy_ids": effective_agent_ids,
            "effective_opponent_policy_ids": effective_opponent_ids,
            "terminal_rows": terminal_rows,
            "censored_rows": censored_rows,
            "censoring_rate": censored_rows / len(fork_rows) if fork_rows else 0.0,
            "orientation_counts": dict(sorted(orientation_counts.items())),
            "request_state_counts": dict(sorted(request_counts.items())),
            "strata_counts": dict(sorted(strata_counts.items())),
            "candidate_count_min": min(counts.values()) if counts else 0,
            "candidate_count_max": max(counts.values()) if counts else 0,
            "candidate_count_mean": sum(counts.values()) / len(counts) if counts else 0.0,
            "opponent_policy_styles": list(opponent_styles),
            "opponent_policy_ids": list(opponent_policy_ids),
            "generation_policy_styles": list(generation_styles),
            "team_orders": list(team_orders),
            "agent_policy_style": agent_style,
            "policy_registry": str(registry_path),
            "policy_registry_sha256": registry.registry_sha256,
            "target_policy_id": target_policy_id,
            "target_policy": target_binding.to_dict(),
            "agent_policy_id": agent_policy_id,
            "agent_policy": agent_binding.to_dict(),
            "opponent_policies": [binding.to_dict() for binding in opponent_bindings],
            "policy_label_status": (
                "frozen_target_callback_enabled"
                if agent_binding.kind in {"bc", "ppo"}
                else "heuristic_agent_callback_target_not_executed"
            ),
            "policy_label_gaps": [
                *([] if agent_binding.kind in {"bc", "ppo"} else [
                    "effective_agent_policy_is_builtin_heuristic_not_frozen_target",
                ]),
                *([] if all(binding.kind in {"bc", "ppo", "max_damage"} for binding in opponent_bindings) else [
                    "one_or_more_opponent_policies_are_builtin_heuristics",
                ]),
                *([] if any(binding.kind == "max_damage" for binding in opponent_bindings) else [
                    "actual_max_damage_policy_not_used",
                ]),
            ],
            "surface_scope": "collected_candidate_surface_only_not_entire_legal_action_space",
            "run_reports": run_reports,
            "source_artifact": str(out_dir / "canary_sources.jsonl"),
            "fork_artifact": str(out_dir / "canary_forks.jsonl"),
        }
    report_path = out_dir / "diversity_canary_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(report_path), "status": report["status"]}, indent=2))


if __name__ == "__main__":
    main()
