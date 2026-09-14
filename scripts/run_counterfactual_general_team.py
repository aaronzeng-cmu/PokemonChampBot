#!/usr/bin/env python3
"""Collect scheduler-bound general-team counterfactual-Q data.

This driver is the general-team successor to the older fixed-matchup pilot.
It materializes a family-balanced Regulation MC schedule, assigns the learner
roster to p1/p2 according to that schedule, and invokes the real Showdown
state-fork pilot for each assignment.  Every source and fork row is augmented
with the scheduler's team/family lineage; no policy registry entry supplies a
fixed team.

The default invocation is intentionally a small screen.  Use ``--battles``
and ``--states-per-battle`` to scale the same immutable schedule after the
screen passes.  ``--execute`` is required to launch the pinned local
simulator; without it only the schedule and a dry-run report are written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.rl.policy_registry import PolicyRegistry  # noqa: E402
from src.doubles.rl.counterfactual_strata import snapshot_strata  # noqa: E402
from src.doubles.rl.team_scheduler import (  # noqa: E402
    load_team_schedule,
    materialize_team_schedule,
    save_team_schedule,
)
from src.doubles.teams.team_corpus import load_team_corpus  # noqa: E402
from config.settings import AUTHORITATIVE_REGULATION  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} must contain an object")
            rows.append(value)
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def _source_phase(source: dict[str, Any]) -> str:
    snapshot = source.get("snapshot") if isinstance(source, dict) else None
    turn = 0
    if isinstance(snapshot, dict):
        try:
            turn = int(snapshot.get("turn") or 0)
        except (TypeError, ValueError):
            turn = 0
    if turn <= 2:
        return "early"
    if turn <= 8:
        return "middle"
    return "late"


def _assignment_provenance(
    assignment: dict[str, Any],
    *,
    agent_side: str,
    target_policy_id: str,
    registry_sha256: str | None,
    corpus_manifest_sha256: str,
) -> dict[str, Any]:
    """Return immutable role-neutral plus agent-perspective row lineage."""

    learner = dict(assignment["learner"])
    opponent = dict(assignment["opponent"])
    return {
        "schedule_seed": int(assignment["schedule_seed"]),
        "episode_index": int(assignment["episode_index"]),
        "rollout_seed": int(assignment["rollout_seed"]),
        "orientation_pair_id": assignment.get("orientation_pair_id"),
        "orientation": str(assignment["orientation"]),
        "candidate_challenges": bool(assignment["candidate_challenges"]),
        "agent_side": agent_side,
        "opponent_side": "p2" if agent_side == "p1" else "p1",
        "agent_policy_id": target_policy_id,
        "opponent_policy_ids": [target_policy_id, "opponent:max-damage-v1"],
        "policy_registry_sha256": registry_sha256,
        "corpus_manifest_sha256": corpus_manifest_sha256,
        "learner": learner,
        "opponent": opponent,
        "agent_team": dict(learner),
        "agent_family_id": learner.get("family_id"),
        "opponent_team": dict(opponent),
        "opponent_family_id": opponent.get("family_id"),
    }


def _augment_rows(
    sources: list[dict[str, Any]],
    forks: list[dict[str, Any]],
    *,
    assignment: dict[str, Any],
    agent_side: str,
    target_policy_id: str,
    registry_sha256: str | None,
    corpus_manifest_sha256: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    provenance = _assignment_provenance(
        assignment,
        agent_side=agent_side,
        target_policy_id=target_policy_id,
        registry_sha256=registry_sha256,
        corpus_manifest_sha256=corpus_manifest_sha256,
    )
    source_by_hash: dict[str, dict[str, Any]] = {}
    augmented_sources: list[dict[str, Any]] = []
    for source in sources:
        source_hash = str(source.get("source_state_hash") or "")
        if not source_hash:
            raise ValueError("pilot source row has no source_state_hash")
        if source_hash in source_by_hash:
            raise ValueError(f"duplicate source state in one schedule assignment: {source_hash}")
        enriched = dict(source)
        enriched["team_provenance"] = provenance
        enriched["schedule_assignment"] = assignment
        enriched["source_split"] = str(assignment["learner"].get("split"))
        coverage = set(snapshot_strata(enriched))
        coverage.add(f"phase_{_source_phase(enriched)}")
        enriched["coverage_strata"] = sorted(coverage)
        source_by_hash[source_hash] = enriched
        augmented_sources.append(enriched)

    augmented_forks: list[dict[str, Any]] = []
    for fork in forks:
        source_hash = str(fork.get("source_state_hash") or "")
        if source_hash not in source_by_hash:
            raise ValueError(
                f"fork row references a source not emitted by this pilot: {source_hash}"
            )
        enriched = dict(fork)
        # Replace the nested source as well as the top-level provenance.  The
        # validated ForkSample loader preserves both fields for later Q work.
        enriched["source"] = source_by_hash[source_hash]
        enriched["team_provenance"] = provenance
        context = dict(enriched.get("policy_context") or {})
        teams = dict(context.get("teams") or {})
        agent_team = dict(provenance["agent_team"])
        opponent_team = dict(provenance["opponent_team"])
        # Keep the role names expected by build_policy_context, while adding
        # scheduler IDs/families/split to each row.
        teams["agent"] = {**dict(teams.get("agent") or {}), **agent_team}
        teams["opponent"] = {**dict(teams.get("opponent") or {}), **opponent_team}
        context["teams"] = teams
        context["team_provenance"] = provenance
        context["orientation"] = provenance["orientation"]
        enriched["policy_context"] = context
        enriched["schedule_assignment"] = assignment
        enriched["source_split"] = str(assignment["learner"].get("split"))
        augmented_forks.append(enriched)
    return augmented_sources, augmented_forks


def _run_pilot(
    *,
    assignment: dict[str, Any],
    args: argparse.Namespace,
    registry_path: Path,
    target_policy_id: str,
    run_dir: Path,
    registry_sha256: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    learner_path = Path(str(assignment["learner"]["file"])).resolve()
    opponent_path = Path(str(assignment["opponent"]["file"])).resolve()
    if not learner_path.is_file() or not opponent_path.is_file():
        raise FileNotFoundError(
            f"schedule assignment team files are missing: {learner_path}, {opponent_path}"
        )
    if bool(assignment["candidate_challenges"]):
        p1_team, p2_team, agent_side = learner_path, opponent_path, "p1"
    else:
        p1_team, p2_team, agent_side = opponent_path, learner_path, "p2"
    pilot_dir = run_dir / "pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    sources_path = pilot_dir / "pilot_sources.jsonl"
    forks_path = pilot_dir / "pilot_forks.jsonl"
    if bool(getattr(args, "resume", False)) and sources_path.is_file() and forks_path.is_file():
        print(f"[general-q] reusing completed episode {assignment['episode_index']}", flush=True)
        return _augment_rows(
            _read_jsonl(sources_path),
            _read_jsonl(forks_path),
            assignment=assignment,
            agent_side=agent_side,
            target_policy_id=target_policy_id,
            registry_sha256=registry_sha256,
            corpus_manifest_sha256=args.corpus_manifest_sha256,
        )
    command = [
        sys.executable,
        str(ROOT / "scripts" / "run_counterfactual_pilot.py"),
        "--execute",
        "--battles",
        "1",
        "--states-per-battle",
        str(args.states_per_battle),
        "--actions",
        str(args.actions),
        "--future-seeds",
        str(args.future_seeds),
        "--adaptive-future-seeds",
        str(args.adaptive_future_seeds),
        "--tie-tolerance",
        str(args.tie_tolerance),
        "--opponent-policies",
        "2",
        "--horizon",
        str(args.horizon),
        "--censored-horizon",
        str(args.censored_horizon),
        "--max-state-requests",
        str(args.max_state_requests),
        "--phase-quotas",
        str(args.phase_quotas),
        "--strata-quotas",
        str(args.strata_quotas),
        "--wall-clock-cap",
        str(args.wall_clock_cap),
        "--simulator-root",
        str(args.simulator_root.resolve()),
        "--pin",
        str(args.pin.resolve()),
        "--p1-team",
        str(p1_team),
        "--p2-team",
        str(p2_team),
        "--agent-side",
        agent_side,
        "--typed-vocab",
        str(args.typed_vocab.resolve()),
        "--battle-id-prefix",
        f"{args.battle_id_prefix}_{int(assignment['episode_index']):04d}",
        "--seed-base",
        str(int(assignment["rollout_seed"])),
        "--agent-policy-id",
        target_policy_id,
        "--target-policy-id",
        target_policy_id,
        "--agent-policy-style",
        "first",
        "--opponent-policy-styles",
        "first,max-damage",
        "--opponent-policy-ids",
        f"{target_policy_id},opponent:max-damage-v1",
        "--generation-policy-styles",
        "first,first",
        "--generation-policy-ids",
        f"{target_policy_id},{target_policy_id}",
        "--team-orders",
        args.team_orders,
        "--policy-registry",
        str(registry_path),
        "--policy-device",
        args.policy_device,
        "--out-dir",
        str(pilot_dir),
    ]
    command_text = " ".join(f'"{item}"' if " " in item else item for item in command)
    (run_dir / "command.txt").write_text(command_text + "\n", encoding="utf-8")
    print(f"[general-q] episode {assignment['episode_index']}: {command_text}", flush=True)
    result = subprocess.run(
        command,
        cwd=str(ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    (run_dir / "stdout.log").write_text(result.stdout or "", encoding="utf-8")
    (run_dir / "stderr.log").write_text(result.stderr or "", encoding="utf-8")
    if result.returncode:
        raise RuntimeError(
            f"counterfactual pilot failed for episode {assignment['episode_index']} "
            f"({result.returncode}); see {run_dir / 'stdout.log'} and {run_dir / 'stderr.log'}\n"
            f"{(result.stdout or '')[-2000:]}\n{(result.stderr or '')[-2000:]}"
        )
    if not sources_path.is_file() or not forks_path.is_file():
        raise RuntimeError(f"pilot completed without source/fork artifacts in {pilot_dir}")
    return _augment_rows(
        _read_jsonl(sources_path),
        _read_jsonl(forks_path),
        assignment=assignment,
        agent_side=agent_side,
        target_policy_id=target_policy_id,
        registry_sha256=registry_sha256,
        corpus_manifest_sha256=args.corpus_manifest_sha256,
    )


def _summary(
    *,
    schedule: dict[str, Any],
    sources: list[dict[str, Any]],
    forks: list[dict[str, Any]],
    args: argparse.Namespace,
    registry: PolicyRegistry,
    registry_path: Path,
    status: str,
) -> dict[str, Any]:
    orientations = Counter(str(row.get("agent_side") or "") for row in sources)
    families = Counter(
        str((row.get("team_provenance") or {}).get("agent_family_id") or "")
        for row in sources
    )
    teams = Counter(
        str((row.get("team_provenance") or {}).get("agent_team", {}).get("team_id") or "")
        for row in sources
    )
    opponents = Counter(str(row.get("opponent_policy_id") or "") for row in forks)
    strata = Counter(
        str(label)
        for row in sources
        for label in (row.get("coverage_strata") or snapshot_strata(row))
    )
    terminal = sum(
        bool(row.get("terminal"))
        and not bool(row.get("censored"))
        and row.get("return_value") is not None
        for row in forks
    )
    censored = sum(bool(row.get("censored")) or not bool(row.get("terminal")) for row in forks)
    source_battles = sorted(
        {str(row.get("battle_id") or row.get("trajectory_id") or "") for row in sources}
    )

    def _bucket(values: dict[str, list[int]]) -> dict[str, dict[str, float | int]]:
        return {
            key: {
                "rows": len(flags),
                "censored": int(sum(flags)),
                "censor_rate": float(sum(flags) / len(flags)) if flags else 0.0,
            }
            for key, flags in sorted(values.items())
        }

    source_by_hash = {
        str(row.get("source_state_hash")): row for row in sources
    }
    censor_by_action: dict[str, list[int]] = {}
    censor_by_opponent: dict[str, list[int]] = {}
    censor_by_stratum: dict[str, list[int]] = {}
    effective_groups: dict[tuple[str, str, str], list[int]] = {}
    for row in forks:
        flag = int(bool(row.get("censored")) or not bool(row.get("terminal")) or row.get("return_value") is None)
        candidate = row.get("candidate") or row.get("action") or {}
        if isinstance(candidate, dict):
            action_key = f"{candidate.get('slot0', candidate.get('action_slot0'))}:{candidate.get('slot1', candidate.get('action_slot1'))}"
        else:
            action_key = str(candidate)
        censor_by_action.setdefault(action_key, []).append(flag)
        censor_by_opponent.setdefault(str(row.get("opponent_policy_id") or ""), []).append(flag)
        source = source_by_hash.get(str(row.get("source_state_hash"))) or {}
        for label in source.get("coverage_strata") or snapshot_strata(source) or {"unknown"}:
            censor_by_stratum.setdefault(str(label), []).append(flag)
        effective_groups.setdefault(
            (
                str(row.get("source_state_hash") or ""),
                str(row.get("opponent_policy_id") or ""),
                action_key,
            ),
            [],
        ).append(flag)
    effective_censored_groups = [flags for flags in effective_groups.values() if all(flags)]
    # Pilot reports retain simulator-rejected candidate diagnostics.  Surface
    # them in the scheduler-level artifact so a resumed collection cannot
    # silently hide a reduced candidate surface.
    candidate_rejections: list[dict[str, Any]] = []
    runs_dir = args.out_dir.resolve() / "runs"
    if runs_dir.is_dir():
        for report_path in sorted(runs_dir.glob("episode_*/pilot/pilot_report.json")):
            try:
                pilot_report = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            for rejection in pilot_report.get("candidate_rejections") or []:
                if isinstance(rejection, dict):
                    candidate_rejections.append(
                        {"episode": report_path.parent.parent.name, **rejection}
                    )
    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "collection_mode": "general_team_scheduler_bound",
        "authoritative_regulation": AUTHORITATIVE_REGULATION,
        "corpus_manifest": str(args.corpus_manifest.resolve()),
        "corpus_manifest_sha256": args.corpus_manifest_sha256,
        "split": args.split,
        "holdout_sealed": args.split != "holdout",
        "holdout_consumed": args.split == "holdout",
        "schedule": str((args.out_dir.resolve() / "team_schedule.json")),
        "schedule_sha256": schedule.get("sha256"),
        "matched_orientations": bool(schedule.get("matched_orientations", False)),
        "scheduled_battles": int(schedule.get("battles", 0)),
        "states_written": len(sources),
        "rows_written": len(forks),
        "source_battles": len([value for value in source_battles if value]),
        "orientation_source_counts": dict(sorted(orientations.items())),
        "agent_family_source_counts": dict(sorted(families.items())),
        "agent_team_source_counts": dict(sorted(teams.items())),
        "opponent_policy_row_counts": dict(sorted(opponents.items())),
        "coverage_strata_source_counts": dict(sorted(strata.items())),
        "terminal_rows": terminal,
        "censored_rows": censored,
        "terminal_rate": float(terminal / len(forks)) if forks else 0.0,
        "censoring_by_action": _bucket(censor_by_action),
        "censoring_by_opponent_policy": _bucket(censor_by_opponent),
        "censoring_by_stratum": _bucket(censor_by_stratum),
        "effective_action_group_censoring": {
            "groups": len(effective_groups),
            "censored_groups": len(effective_censored_groups),
            "censor_rate": (
                float(len(effective_censored_groups) / len(effective_groups))
                if effective_groups
                else 0.0
            ),
            "definition": "no terminal return at base or extended horizon",
        },
        "candidate_rejection_count": len(candidate_rejections),
        "candidate_rejections": candidate_rejections,
        "horizon_turns": args.horizon,
        "censored_horizon_turns": args.censored_horizon,
        "max_state_requests_per_battle": args.max_state_requests,
        "phase_quotas": args.phase_quotas,
        "strata_quotas": args.strata_quotas,
        "common_future_seeds_per_action": args.future_seeds,
        "adaptive_future_seeds_per_tied_action": args.adaptive_future_seeds,
        "candidate_surface": {
            "ordinary": "recovered_v3a_top_k_plus_damaging_exploratory_candidate_plus_simulator_native_max_damage",
            "forced_switch": "all_legal_joint_candidates_plus_simulator_native_max_damage_if_missing",
        },
        "target_policy_id": registry.target_policy_id,
        "target_policy": registry.target.to_dict(),
        "policy_registry": str(registry_path),
        "policy_registry_sha256": registry.registry_sha256,
        "row_provenance": "scheduler_assignment_plus_policy_context_on_every_source_and_fork",
        "opponent_strata": [registry.resolve(registry.target_policy_id).policy_id, "opponent:max-damage-v1"],
        "source_artifact": str(args.out_dir.resolve() / "sources.jsonl"),
        "fork_artifact": str(args.out_dir.resolve() / "forks.jsonl"),
        "simulator_pin": str(args.pin.resolve()),
        "simulator_root": str(args.simulator_root.resolve()),
        "status_note": (
            "Terminal win/loss is the authoritative Q ranking label.  Shaped or HP diagnostics "
            "are retained only on individual fork rows and are not used for promotion."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-manifest", type=Path, default=Path("teams/reg_mb_general_v2/manifest.json"))
    parser.add_argument("--policy-registry", type=Path, default=Path("config/counterfactual/policy_registry_v2.json"))
    parser.add_argument("--typed-vocab", type=Path, default=Path("config/datasets/reg_mb_typed_vocab_v2.json"))
    parser.add_argument("--simulator-root", type=Path, default=Path("..") / "pokemon-showdown")
    parser.add_argument("--pin", type=Path, default=Path("config/simulator/pokemon_showdown.json"))
    parser.add_argument(
        "--split",
        choices=("train", "validation", "holdout"),
        default="train",
        help="holdout requires the explicit --consume-sealed-holdout acknowledgement",
    )
    parser.add_argument(
        "--consume-sealed-holdout",
        action="store_true",
        help="explicitly authorize the one-time sealed holdout collection",
    )
    parser.add_argument("--battles", type=int, default=4)
    parser.add_argument("--states-per-battle", type=int, default=6)
    parser.add_argument("--actions", type=int, default=6)
    parser.add_argument("--future-seeds", type=int, default=4)
    parser.add_argument(
        "--adaptive-future-seeds",
        type=int,
        default=4,
        help="Additional common-random seed vectors for tied source/action surfaces",
    )
    parser.add_argument("--tie-tolerance", type=float, default=0.05)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--censored-horizon", type=int, default=32)
    parser.add_argument(
        "--max-state-requests",
        type=int,
        default=64,
        help="Actionable/wait requests to inspect per battle while applying quotas",
    )
    parser.add_argument(
        "--phase-quotas",
        default="",
        help="Optional per-battle early/middle/late quotas",
    )
    parser.add_argument(
        "--strata-quotas",
        default="",
        help="Optional per-battle forced/pivot/endgame/low-HP/choice-lock quotas",
    )
    parser.add_argument(
        "--family-pool-size",
        type=int,
        default=None,
        help=(
            "Restrict the deterministic schedule to this many roster families; useful for "
            "a confirmation that repeats each family in both orientations"
        ),
    )
    parser.add_argument(
        "--matched-orientations",
        action="store_true",
        help="materialize consecutive p1/p2 assignments with the exact same team matchup",
    )
    parser.add_argument("--require-family-both-orientations", action="store_true", help="fail unless every scheduled learner family appears in both orientations")
    parser.add_argument("--wall-clock-cap", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=20260831)
    parser.add_argument("--battle-id-prefix", default="general_q_v1")
    parser.add_argument("--team-orders", default="1234,1256,1356,3456")
    parser.add_argument("--policy-device", default="cpu")
    parser.add_argument("--out-dir", type=Path, default=Path("models/experiments/counterfactual_general_team_q_v1"))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true", help="reuse completed per-episode pilot artifacts in the output directory")
    args = parser.parse_args()

    for name in ("battles", "states_per_battle", "actions", "future_seeds", "horizon"):
        if int(getattr(args, name)) <= 0:
            raise SystemExit(f"--{name.replace('_', '-')} must be positive")
    if args.adaptive_future_seeds < 0 or args.tie_tolerance < 0:
        raise SystemExit("adaptive seed count and tie tolerance must be non-negative")
    if args.censored_horizon < 0 or (
        args.censored_horizon and args.censored_horizon < args.horizon
    ):
        raise SystemExit("--censored-horizon must be 0 or at least --horizon")
    if args.max_state_requests < 0:
        raise SystemExit("--max-state-requests must be non-negative")
    if args.family_pool_size is not None and args.family_pool_size <= 0:
        raise SystemExit("--family-pool-size must be positive when provided")
    if args.split == "holdout" and not args.consume_sealed_holdout:
        raise SystemExit(
            "holdout collection is fail-closed; pass --consume-sealed-holdout explicitly"
        )
    if args.split != "holdout" and args.consume_sealed_holdout:
        raise SystemExit("--consume-sealed-holdout is valid only with --split holdout")
    if args.split == "holdout" and not args.matched_orientations:
        raise SystemExit("sealed holdout collection requires --matched-orientations")
    if args.split == "holdout" and not args.require_family_both_orientations:
        raise SystemExit(
            "sealed holdout collection requires --require-family-both-orientations"
        )
    args.corpus_manifest = args.corpus_manifest.resolve()
    args.policy_registry = args.policy_registry.resolve()
    args.typed_vocab = args.typed_vocab.resolve()
    args.simulator_root = args.simulator_root.resolve()
    args.pin = args.pin.resolve()
    args.out_dir = args.out_dir.resolve()
    if not args.corpus_manifest.is_file():
        raise SystemExit(f"team corpus manifest not found: {args.corpus_manifest}")
    if not args.policy_registry.is_file():
        raise SystemExit(f"policy registry not found: {args.policy_registry}")
    if not args.typed_vocab.is_file():
        raise SystemExit(f"typed vocabulary not found: {args.typed_vocab}")
    corpus = load_team_corpus(
        args.corpus_manifest,
        require_nonempty=True,
        require_showdown_verified=True,
    )
    registry = PolicyRegistry.from_file(args.policy_registry, root=ROOT, require_files=True)
    if registry.team_binding_mode != "scheduler_bound":
        raise SystemExit("general-team collection requires a scheduler_bound policy registry")
    target_policy_id = registry.target_policy_id
    target = registry.target
    if target_policy_id != "bc_v3a_typed_recovered" or target.checkpoint is None:
        raise SystemExit(
            "general-team collection is bound to recovered typed V3a; "
            f"registry target is {target_policy_id!r}"
        )
    if target.team_path is not None:
        raise SystemExit("scheduler-bound target must not carry a fixed team path")
    args.corpus_manifest_sha256 = _sha256(args.corpus_manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if (
        args.split == "holdout"
        and (args.out_dir / "collection_report.json").is_file()
        and not args.resume
    ):
        raise SystemExit(
            "sealed holdout output already has a collection report; use --resume only to recover an interrupted run"
        )
    schedule = materialize_team_schedule(
        corpus,
        split=args.split,
        battles=args.battles,
        seed=args.seed,
        avoid_same_family=True,
        family_pool_size=args.family_pool_size,
        matched_orientations=args.matched_orientations,
    )
    schedule_path = args.out_dir / "team_schedule.json"
    save_team_schedule(schedule, schedule_path)
    schedule = load_team_schedule(schedule_path, corpus, split=args.split)
    if args.require_family_both_orientations:
        missing_orientation = [
            family
            for family, counts in (schedule.get("learner_family_orientation_counts") or {}).items()
            if not counts.get("candidate_challenges") or not counts.get("opponent_challenges")
        ]
        if missing_orientation:
            raise SystemExit(
                "schedule does not cover both orientations for every learner family: "
                f"{missing_orientation[:8]}"
            )
    registry_sha256 = registry.registry_sha256
    (args.out_dir / "collection_config.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "target_policy_id": target_policy_id,
                "policy_registry": str(args.policy_registry),
                "policy_registry_sha256": registry_sha256,
                "corpus_manifest": str(args.corpus_manifest),
                "corpus_manifest_sha256": args.corpus_manifest_sha256,
                "split": args.split,
                "schedule_sha256": schedule["sha256"],
                "battles": args.battles,
                "states_per_battle": args.states_per_battle,
                "actions": args.actions,
                "future_seeds": args.future_seeds,
                "adaptive_future_seeds": args.adaptive_future_seeds,
                "tie_tolerance": args.tie_tolerance,
                "horizon": args.horizon,
                "censored_horizon": args.censored_horizon,
                "max_state_requests": args.max_state_requests,
                "phase_quotas": args.phase_quotas,
                "strata_quotas": args.strata_quotas,
                "family_pool_size": args.family_pool_size,
                "matched_orientations": args.matched_orientations,
                "require_family_both_orientations": args.require_family_both_orientations,
                "terminal_label": "terminal_win_rate_authoritative",
                "shaped_label": "diagnostic_only",
                "holdout_sealed": args.split != "holdout",
                "holdout_consumed": args.split == "holdout",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if not args.execute:
        report = _summary(
            schedule=schedule,
            sources=[],
            forks=[],
            args=args,
            registry=registry,
            registry_path=args.policy_registry,
            status="dry_run",
        )
        report_path = args.out_dir / "collection_report.json"
        report["report"] = str(report_path)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return

    all_sources: list[dict[str, Any]] = []
    all_forks: list[dict[str, Any]] = []
    seen_sources: set[str] = set()
    for assignment in schedule["assignments"]:
        episode = int(assignment["episode_index"])
        run_dir = args.out_dir / "runs" / f"episode_{episode:04d}"
        sources, forks = _run_pilot(
            assignment=assignment,
            args=args,
            registry_path=args.policy_registry,
            target_policy_id=target_policy_id,
            run_dir=run_dir,
            registry_sha256=registry_sha256,
        )
        for source in sources:
            source_hash = str(source["source_state_hash"])
            if source_hash in seen_sources:
                raise RuntimeError(f"source-state hash collision across scheduled battles: {source_hash}")
            seen_sources.add(source_hash)
        all_sources.extend(sources)
        all_forks.extend(forks)
        print(
            f"[general-q] episode {episode} complete: "
            f"{len(sources)} source states, {len(forks)} fork rows",
            flush=True,
        )
    sources_path = args.out_dir / "sources.jsonl"
    forks_path = args.out_dir / "forks.jsonl"
    _write_jsonl(sources_path, all_sources)
    _write_jsonl(forks_path, all_forks)
    report = _summary(
        schedule=schedule,
        sources=all_sources,
        forks=all_forks,
        args=args,
        registry=registry,
        registry_path=args.policy_registry,
        status="completed",
    )
    report_path = args.out_dir / "collection_report.json"
    report["report"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
