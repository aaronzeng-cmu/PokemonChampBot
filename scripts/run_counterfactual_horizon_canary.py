#!/usr/bin/env python3
"""Run matched 8/16-turn counterfactual label-coverage canaries.

The diversity canary answers whether the simulator can expose the desired
state strata.  This wrapper answers the next question: do those states and
candidate actions receive enough terminal outcomes to support within-state
ranking?  Each horizon is run from the same configuration and seed schedule;
coverage is aggregated by source state and canonical action, never by raw
rollout row.
"""

from __future__ import annotations

import argparse
import json
import hashlib
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.rl.state_fork_collector import CounterfactualCandidate  # noqa: E402
from src.doubles.rl.counterfactual_strata import (  # noqa: E402
    COVERAGE_STRATA,
    snapshot_strata as _snapshot_strata,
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


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _action_pair(row: dict[str, Any]) -> tuple[int, int] | None:
    value = row.get("candidate") or row.get("action")
    if not isinstance(value, dict):
        return None
    try:
        candidate = CounterfactualCandidate.from_dict(value)
    except (TypeError, ValueError):
        return None
    return candidate.action_pair


def _terminal(row: dict[str, Any]) -> bool:
    return bool(row.get("terminal")) and not bool(row.get("censored")) and row.get("return_value") is not None


def _coverage(
    sources: Iterable[dict[str, Any]],
    forks: Iterable[dict[str, Any]],
    *,
    minimums: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Summarize terminal/rankability coverage with optional slice floors.

    The rankability percentage alone is unstable for rare tactical slices: a
    single additional state can flip a small denominator.  Callers may bind
    minimum source-state counts for forced-switch, double-forced-switch and
    endgame slices in the canary config.  A missing minimum preserves the
    original percentage-only behavior for older synthetic/unit fixtures.
    """
    minimums = {
        str(key): max(0, int(value))
        for key, value in (minimums or {}).items()
    }
    source_rows = list(sources)
    fork_rows = list(forks)
    sources_by_hash = {
        str(row.get("source_state_hash")): row
        for row in source_rows
        if row.get("source_state_hash")
    }
    groups: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in fork_rows:
        source_hash = str(row.get("source_state_hash") or "")
        pair = _action_pair(row)
        if source_hash and pair is not None:
            groups[(source_hash, pair[0], pair[1])].append(row)

    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (source_hash, _slot0, _slot1), rows in groups.items():
        terminal_rows = [row for row in rows if _terminal(row)]
        returns = [float(row["return_value"]) for row in terminal_rows]
        by_source[source_hash].append(
            {
                "terminal": bool(returns),
                "return_mean": sum(returns) / len(returns) if returns else None,
                "row_count": len(rows),
                "terminal_count": len(terminal_rows),
            }
        )

    rankable_sources: set[str] = set()
    for source_hash, action_groups in by_source.items():
        values = [float(group["return_mean"]) for group in action_groups if group["return_mean"] is not None]
        if len(values) >= 2 and max(values) - min(values) > 1e-12:
            rankable_sources.add(source_hash)

    terminal_groups = sum(
        group["terminal"]
        for groups_for_source in by_source.values()
        for group in groups_for_source
    )
    action_group_count = len(groups)
    source_count = len(sources_by_hash)

    def slice_result(name: str, predicate, *, minimum: int = 0) -> dict[str, Any]:
        selected = {
            source_hash
            for source_hash, source in sources_by_hash.items()
            if predicate(source)
        }
        rankable = len(selected & rankable_sources)
        minimum = max(0, int(minimum))
        sample_minimum_met = len(selected) >= minimum if minimum else True
        return {
            "source_states": len(selected),
            "rankable_source_states": rankable,
            "rankability_rate": rankable / len(selected) if selected else None,
            "minimum_required": minimum,
            "sample_minimum_met": sample_minimum_met,
            "gate": bool(selected) and sample_minimum_met and rankable / len(selected) >= 0.70,
            "slice": name,
        }

    orientation_slices = {
        side: slice_result(side, lambda source, side=side: source.get("agent_side") == side)
        for side in ("p1", "p2")
    }
    request_slices = {
        request_type: slice_result(
            request_type,
            lambda source, request_type=request_type: (
                source.get("request_type") == request_type
                and (request_type != "switch" or any(bool(value) for value in source.get("force_switch") or []))
            ),
        )
        for request_type in ("move", "switch")
    }
    forced_slice = slice_result(
        "forced_switch",
        # Showdown's side-local request type is ``switch`` for both a
        # voluntary replacement request and a faint-driven forced request.
        # Only the explicit forceSwitch flags identify the latter; counting
        # every switch request would make the forced-switch coverage gate
        # appear to pass on ordinary voluntary switches.
        lambda source: any(bool(value) for value in source.get("force_switch") or []),
        minimum=minimums.get("forced_switch_source_states", 0),
    )
    strata_slices: dict[str, dict[str, Any]] = {}
    stratum_minimums = {
        stratum: minimums.get(f"{stratum}_source_states", 0)
        for stratum in COVERAGE_STRATA
    }
    for stratum in COVERAGE_STRATA:
        strata_slices[stratum] = slice_result(
            stratum,
            lambda source, stratum=stratum: stratum in _snapshot_strata(source),
            minimum=stratum_minimums.get(stratum, 0),
        )

    seed_sets_by_source: dict[str, list[frozenset[tuple[str, tuple[int, ...]]]]] = defaultdict(list)
    has_seed_evidence = False
    for (source_hash, _slot0, _slot1), rows in groups.items():
        signatures: set[tuple[str, tuple[int, ...]]] = set()
        for row in rows:
            raw_seed = row.get("prng_seed")
            if isinstance(raw_seed, list):
                has_seed_evidence = True
                signatures.add(
                    (
                        str(row.get("opponent_policy_id") or ""),
                        tuple(int(value) for value in raw_seed),
                    )
                )
        seed_sets_by_source[source_hash].append(frozenset(signatures))
    crn_source_results = {
        source_hash: bool(seed_sets) and bool(seed_sets[0]) and len(set(seed_sets)) == 1
        for source_hash, seed_sets in seed_sets_by_source.items()
        if len(seed_sets) >= 2
    }
    crn_pass = (
        all(crn_source_results.values()) and bool(crn_source_results)
        if has_seed_evidence
        else True
    )
    terminal_seed_minimum = minimums.get("terminal_seeds_per_action", 0)
    terminal_repeat_pass = all(
        sum(_terminal(row) for row in rows) >= terminal_seed_minimum
        for rows in groups.values()
    ) if terminal_seed_minimum else True

    gated_strata = [
        stratum for stratum in COVERAGE_STRATA
        if stratum_minimums.get(stratum, 0) > 0
    ]
    gates = {
        "terminal_action_group_rate": terminal_groups / action_group_count if action_group_count else 0.0,
        "source_rankability_rate": len(rankable_sources) / source_count if source_count else 0.0,
        "terminal_action_group_rate_pass": bool(action_group_count) and terminal_groups / action_group_count >= 0.90,
        "source_rankability_rate_pass": bool(source_count) and len(rankable_sources) / source_count >= 0.80,
        "orientation_slice_pass": all(item["gate"] for item in orientation_slices.values()),
        "move_forced_slice_pass": all(item["gate"] for item in (*request_slices.values(), forced_slice)),
        "minimum_sample_counts_pass": all(
            strata_slices[stratum]["sample_minimum_met"]
            for stratum in gated_strata
        ) and forced_slice["sample_minimum_met"],
        "minimum_strata_gate_pass": all(
            strata_slices[stratum]["gate"]
            for stratum in gated_strata
        ),
        "common_random_numbers_pass": crn_pass,
        "terminal_seed_repeats_pass": terminal_repeat_pass,
    }
    gates["all_coverage_gates_pass"] = all(bool(value) for key, value in gates.items() if key.endswith("_pass"))
    return {
        "source_states": source_count,
        "fork_rows": len(fork_rows),
        "action_groups": action_group_count,
        "terminal_action_groups": terminal_groups,
        "no_terminal_action_groups": action_group_count - terminal_groups,
        "rankable_source_states": len(rankable_sources),
        "censored_rows": sum(not _terminal(row) for row in fork_rows),
        "censoring_rate": sum(not _terminal(row) for row in fork_rows) / len(fork_rows) if fork_rows else 0.0,
        "gates": gates,
        "orientation_slices": orientation_slices,
        "request_slices": request_slices,
        "forced_switch_slice": forced_slice,
        "strata_slices": strata_slices,
        "minimum_sample_requirements": minimums,
        "common_random_numbers": {
            "seed_evidence_present": has_seed_evidence,
            "comparable_source_states": len(crn_source_results),
            "matched_source_states": sum(crn_source_results.values()),
            "mismatched_source_states": sorted(
                source_hash for source_hash, matched in crn_source_results.items() if not matched
            ),
        },
    }


def _run(command: list[str], *, cwd: Path, dry_run: bool) -> None:
    print("[horizon-canary]", " ".join(command), flush=True)
    if dry_run:
        return
    result = subprocess.run(command, cwd=str(cwd), text=True, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(
            f"diversity canary horizon run failed ({result.returncode}):\n"
            f"{result.stdout[-4000:]}\n{result.stderr[-4000:]}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/counterfactual/diversity_canary_v1.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("models/experiments/counterfactual_horizon_canary_v1"))
    parser.add_argument("--horizons", default="8,16", help="Comma-separated matched rollout horizons")
    parser.add_argument("--seed-base", type=int, default=20260829)
    parser.add_argument("--simulator-root", type=Path, default=Path("..") / "pokemon-showdown")
    parser.add_argument("--pin", type=Path, default=Path("config/simulator/pokemon_showdown.json"))
    parser.add_argument("--typed-vocab", type=Path, default=Path("config/datasets/reg_mb_typed_vocab_v2.json"))
    parser.add_argument("--policy-registry", type=Path, default=Path("config/counterfactual/policy_registry_v1.json"))
    parser.add_argument(
        "--min-forced-states",
        type=int,
        default=None,
        help="Override the minimum forced-switch source states required by the coverage gate",
    )
    parser.add_argument(
        "--min-double-forced-states",
        type=int,
        default=None,
        help="Override the minimum double-forced-switch source states required by the coverage gate",
    )
    parser.add_argument(
        "--min-endgame-states",
        type=int,
        default=None,
        help="Override the minimum endgame source states required by the coverage gate",
    )
    parser.add_argument(
        "--battles-per-orientation",
        type=int,
        default=None,
        help="Override the diversity-canary battle count per orientation",
    )
    parser.add_argument(
        "--states-per-battle",
        type=int,
        default=None,
        help="Override the number of source states sampled per battle",
    )
    parser.add_argument(
        "--agent-policy-id",
        default=None,
        help="Override the checkpoint/registry policy used to generate source states",
    )
    parser.add_argument(
        "--opponent-policy-ids",
        default=None,
        help="Override the two comma-separated continuation policy IDs",
    )
    parser.add_argument(
        "--generation-policy-styles",
        default=None,
        help="Override the two comma-separated source-generation styles",
    )
    parser.add_argument(
        "--team-orders",
        default=None,
        help="Override comma-separated four-slot team-preview orders",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    horizons = tuple(int(value.strip()) for value in str(args.horizons).split(",") if value.strip())
    if not horizons or any(value <= 0 for value in horizons) or len(set(horizons)) != len(horizons):
        raise SystemExit("--horizons must contain distinct positive integers")
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    horizon_results: dict[str, Any] = {}
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise SystemExit("horizon canary config must be a JSON object")
    raw_minimums = config.get("coverage_minimums", {})
    if raw_minimums is None:
        raw_minimums = {}
    if not isinstance(raw_minimums, dict):
        raise SystemExit("config coverage_minimums must be an object")
    minimums = {
        str(key): int(value)
        for key, value in raw_minimums.items()
        if value is not None
    }
    overrides = {
        "forced_switch_source_states": args.min_forced_states,
        "double_forced_switch_source_states": args.min_double_forced_states,
        "endgame_source_states": args.min_endgame_states,
    }
    for key, value in overrides.items():
        if value is not None:
            minimums[key] = int(value)
    if any(value < 0 for value in minimums.values()):
        raise SystemExit("coverage minimum sample counts must be non-negative")
    if args.battles_per_orientation is not None and args.battles_per_orientation <= 0:
        raise SystemExit("--battles-per-orientation must be positive")
    if args.states_per_battle is not None and args.states_per_battle <= 0:
        raise SystemExit("--states-per-battle must be positive")
    for index, horizon in enumerate(horizons):
        run_dir = out_dir / f"horizon_{horizon}"
        effective_config = dict(config)
        if args.battles_per_orientation is not None:
            effective_config["battles_per_orientation"] = int(args.battles_per_orientation)
        if args.states_per_battle is not None:
            effective_config["states_per_battle"] = int(args.states_per_battle)
        if args.agent_policy_id:
            effective_config["agent_policy_id"] = str(args.agent_policy_id).strip()
        if args.opponent_policy_ids:
            effective_config["opponent_policy_ids"] = [
                value.strip()
                for value in str(args.opponent_policy_ids).split(",")
                if value.strip()
            ]
        if args.generation_policy_styles:
            effective_config["generation_policy_styles"] = [
                value.strip()
                for value in str(args.generation_policy_styles).split(",")
                if value.strip()
            ]
        if args.team_orders:
            effective_config["team_orders"] = [
                value.strip()
                for value in str(args.team_orders).split(",")
                if value.strip()
            ]
        effective_config_path = out_dir / f"config_horizon_{horizon}.json"
        effective_config_path.write_text(json.dumps(effective_config, indent=2), encoding="utf-8")
        command = [
            sys.executable,
            str(ROOT / "scripts/run_counterfactual_diversity_canary.py"),
            "--config", str(effective_config_path),
            "--out-dir", str(run_dir),
            "--horizon", str(horizon),
            "--seed-base", str(args.seed_base + index * 100_000),
            "--simulator-root", str(args.simulator_root.resolve()),
            "--pin", str(args.pin.resolve()),
            "--typed-vocab", str(args.typed_vocab.resolve()),
            "--policy-registry", str(args.policy_registry.resolve()),
        ]
        _run(command, cwd=ROOT, dry_run=args.dry_run)
        if args.dry_run:
            horizon_results[str(horizon)] = {"status": "planned", "out_dir": str(run_dir)}
            continue
        report_path = run_dir / "diversity_canary_report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        source_path = run_dir / "canary_sources.jsonl"
        fork_path = run_dir / "canary_forks.jsonl"
        coverage = _coverage(
            _read_jsonl(source_path),
            _read_jsonl(fork_path),
            minimums=minimums,
        )
        horizon_results[str(horizon)] = {
            "status": report.get("status"),
            "report": str(report_path),
            "effective_config": str(effective_config_path),
            "coverage": coverage,
            "policy_label_status": report.get("policy_label_status"),
            "policy_label_gaps": report.get("policy_label_gaps", []),
        }

    if args.dry_run:
        status = "planned"
        promotion_status = "not_evaluated"
    else:
        status = "passed" if all(
            result["coverage"]["gates"]["all_coverage_gates_pass"]
            for result in horizon_results.values()
        ) else "incomplete"
        label_gaps = sorted({
            gap
            for result in horizon_results.values()
            for gap in result.get("policy_label_gaps", [])
        })
        promotion_status = "blocked_policy_labels" if label_gaps else (
            "coverage_passed" if status == "passed" else "coverage_incomplete"
        )
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "promotion_status": promotion_status,
        "config": str(config_path),
        "horizons": list(horizons),
        "policy_registry": str(args.policy_registry.resolve()),
        "policy_registry_sha256": _sha256(args.policy_registry.resolve()),
        "coverage_definition": {
            "terminal_action_group_rate": ">=0.90",
            "source_rankability_rate": ">=0.80",
            "orientation_and_move_forced_slice_rankability": ">=0.70",
            "action_group_key": "source_state_hash + canonical slot0/slot1",
            "censored_policy": "retain censored; exclude from terminal labels",
            "minimum_sample_requirements": minimums,
        },
        "results": horizon_results,
    }
    report_path = out_dir / "horizon_canary_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(report_path), "status": status, "promotion_status": promotion_status}, indent=2))


if __name__ == "__main__":
    main()
