#!/usr/bin/env python3
"""Run a validation-only Showdown battle canary for the marginal selector.

The selector was measured on one-step transition data.  This runner tests the
next contract boundary: untouched recovered V3a versus V3a with the
learner-action-only marginal selector inserted *inside* a real simulator
battle.  Both arms use the same materialized team/opponent schedule, but each
battle is still a separate Showdown trajectory; the report therefore treats
the comparison as schedule-paired evidence, not exact RNG pairing.

No CV taps, PPO updates, holdout rows, or recursive search are involved.
Forced and voluntary switches remain on V3a, and every selector failure falls
back to the exact V3a action while retaining an audit trace.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import socket
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cv_bridge.bc_policy import BCPolicy  # noqa: E402
from src.cv_bridge.marginal_shadow import MarginalShadowAdapter  # noqa: E402
from config.settings import BATTLE_FORMAT  # noqa: E402
from src.doubles.players.transformer_player import TransformerPlayer  # noqa: E402
from src.doubles.rl.clean_vgc_env import _close_player_connections  # noqa: E402
from src.doubles.rl.marginal_override_forks import override_event_id  # noqa: E402
from src.doubles.rl.league_opponents import fresh_account_configuration  # noqa: E402
from src.doubles.teams.team_corpus import load_team_corpus  # noqa: E402
from scripts.evaluate_general_team_baseline import (  # noqa: E402
    _build_opponent,
    _configure_preview,
    _points,
    _run_battle,
    _schedule_coverage,
)
from src.doubles.rl.team_scheduler import (  # noqa: E402
    load_team_schedule,
    materialize_team_schedule,
    save_team_schedule,
)


DEFAULT_V3A = ROOT / "models/experiments/bc_reg_mb_policy_v3a_pos_w1_5_typed_recovered.pt"
DEFAULT_LOCK = ROOT / "models/experiments/deployable_marginal_selector_v1/candidate_lock.json"
DEFAULT_CONTROLLER = ROOT / "models/experiments/deployable_marginal_selector_v1/marginal_shadow_controller_v1.json"
DEFAULT_CORPUS = ROOT / "teams/reg_mb_general_v2/manifest.json"
DEFAULT_VOCAB = ROOT / "config/datasets/reg_mb_typed_vocab_v2.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve(value: Path | str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _server_available(host: str, port: int, *, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=float(timeout)):
            return True
    except OSError:
        return False


def _score(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    selected = list(rows)
    points = sum(float(row.get("points", _points(str(row.get("outcome"))))) for row in selected)
    return {
        "battles": len(selected),
        "wins": sum(row.get("outcome") == "win" for row in selected),
        "losses": sum(row.get("outcome") == "loss" for row in selected),
        "draws": sum(row.get("outcome") == "draw" for row in selected),
        "score": points / len(selected) if selected else None,
    }


def _group_score(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        value = row.get(key)
        if value is not None:
            grouped[str(value)].append(row)
    return {name: _score(values) for name, values in sorted(grouped.items())}


def _family_macro(rows: list[dict[str, Any]]) -> float | None:
    grouped = _group_score(rows, "learner_family_id")
    values = [float(row["score"]) for row in grouped.values() if row.get("score") is not None]
    return sum(values) / len(values) if values else None


def _adapter_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    traces = [
        trace
        for row in rows
        for decision in row.get("trace_actions") or []
        for trace in [decision.get("shadow_adapter")]
        if isinstance(trace, dict)
    ]
    latencies = [float(trace.get("elapsed_ms")) for trace in traces if trace.get("elapsed_ms") is not None]
    reasons: dict[str, int] = defaultdict(int)
    for trace in traces:
        reasons[str(trace.get("reason") or "unknown")] += 1
    ordinary_decisions = sum(
        str(trace.get("reason") or "") != "excluded_forced_switch" for trace in traces
    )
    overrides = sum(bool(trace.get("changed")) for trace in traces)
    ungated = sum(bool(trace.get("ungated_changed")) for trace in traces)
    ungated_rejections: dict[str, int] = defaultdict(int)
    for trace in traces:
        if bool(trace.get("ungated_changed")) and not bool(trace.get("changed")):
            ungated_rejections[str(trace.get("reason") or "unknown")] += 1
    return {
        "decisions_observed": len(traces),
        "overrides": overrides,
        "ungated_suggestions": ungated,
        "ungated_suggestion_rate": ungated / max(1, ordinary_decisions),
        "ungated_accepted": sum(
            bool(trace.get("ungated_changed")) and bool(trace.get("changed"))
            for trace in traces
        ),
        "ungated_rejected": sum(
            bool(trace.get("ungated_changed")) and not bool(trace.get("changed"))
            for trace in traces
        ),
        "ungated_rejection_reasons": dict(sorted(ungated_rejections.items())),
        "ordinary_decisions": ordinary_decisions,
        "ordinary_override_rate": overrides / max(1, ordinary_decisions),
        "fallbacks": sum(not bool(trace.get("activated")) for trace in traces),
        "fallback_reasons": dict(sorted(reasons.items())),
        "latency_ms": {
            "mean": sum(latencies) / len(latencies) if latencies else None,
            "p95": sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)] if latencies else None,
            "max": max(latencies) if latencies else None,
        },
    }


def _reliability(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "timeouts": sum(bool(row.get("timed_out")) for row in rows),
        "same_turn_limit_hits": sum(bool(row.get("same_turn_limit_hit")) for row in rows),
        "turn_limit_hits": sum(bool(row.get("turn_limit_hit")) for row in rows),
        "battle_creation_failures": sum(not bool(row.get("battle_created")) for row in rows),
    }


def _summarize_arm(arm: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    substantive = [row for row in rows if row.get("opponent_policy_id") != "random"]
    random_rows = [row for row in rows if row.get("opponent_policy_id") == "random"]
    with_override = [row for row in rows if bool(row.get("had_override"))]
    unchanged = [row for row in rows if not bool(row.get("had_override"))]
    return {
        "arm": arm,
        "overall": _score(rows),
        "substantive_opponents": _score(substantive),
        "random_guardrail": _score(random_rows),
        "family_macro": _family_macro(rows),
        "by_family": _group_score(rows, "learner_family_id"),
        "by_opponent_policy": _group_score(rows, "opponent_policy_id"),
        "by_orientation": _group_score(rows, "orientation"),
        "reliability": _reliability(rows),
        "selector": _adapter_metrics(rows) if arm == "v3a_marginal" else None,
        "outcome_attribution": {
            "rows_with_override": len(with_override),
            "rows_without_override": len(unchanged),
            "battles_with_override": len(
                {str(row.get("battle_tag") or row.get("schedule_index")) for row in with_override}
            ),
            "battles_without_override": len(
                {str(row.get("battle_tag") or row.get("schedule_index")) for row in unchanged}
            ),
            "with_override": _score(with_override),
            "without_override": _score(unchanged),
        },
    }


def _override_metadata(trace_actions: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Extract causal selector attribution from a battle inference trace."""

    traces = [
        decision.get("shadow_adapter")
        for decision in (trace_actions or [])
        if isinstance(decision, dict)
        and isinstance(decision.get("shadow_adapter"), dict)
    ]
    overrides = [trace for trace in traces if bool(trace.get("changed"))]
    ungated = [trace for trace in traces if bool(trace.get("ungated_changed"))]
    return {
        "override_count": len(overrides),
        "had_override": bool(overrides),
        "override_decisions": overrides,
        "ungated_suggestion_count": len(ungated),
        "had_ungated_suggestion": bool(ungated),
        "ungated_decisions": ungated,
    }


def _override_event_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten actual selector overrides for causal follow-up collection.

    The websocket-backed battle runner exposes model packets but not a
    Showdown ``Battle.toJSON`` snapshot.  These records therefore act as a
    provenance queue for a later state-fork collector and explicitly mark
    ``common_seed_fork_ready`` false rather than pretending that a packet is a
    simulator-restorable state.
    """

    def _choice_payload(value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        if text.lower().startswith("/choose "):
            text = text[len("/choose ") :].strip()
        return text or None

    def _normalized_candidates(value: Any) -> list[dict[str, Any]]:
        """Copy candidate diagnostics with fork-ready choice payloads.

        Older traces may contain poke-env's ``/choose ...`` command while the
        state-fork bridge accepts the payload after that prefix.  Keep the
        queued event artifact self-contained and canonical regardless of
        which trace writer produced it.  Unknown/non-object diagnostics are
        retained only when they can be represented safely as mappings.
        """

        if not isinstance(value, list):
            return []
        result: list[dict[str, Any]] = []
        for item in value:
            if not isinstance(item, Mapping):
                continue
            candidate = dict(item)
            if "showdown_choice" in candidate:
                candidate["showdown_choice"] = _choice_payload(
                    candidate.get("showdown_choice")
                )
            elif "choice" in candidate:
                # Some historical traces used ``choice`` for the exact
                # command; preserve the field while normalizing it.
                candidate["choice"] = _choice_payload(candidate.get("choice"))
            result.append(candidate)
        return result

    output: list[dict[str, Any]] = []
    for row in rows:
        if row.get("arm") != "v3a_marginal":
            continue
        for decision_index, action_row in enumerate(row.get("trace_actions") or []):
            trace = action_row.get("shadow_adapter") if isinstance(action_row, dict) else None
            if not isinstance(trace, dict) or not bool(trace.get("changed")):
                continue
            event = {
                "schema_version": 1,
                "source": {
                    "schedule_index": row.get("schedule_index"),
                    "battle_tag": row.get("battle_tag"),
                    "trace_decision_index": decision_index,
                    "request_fingerprint": action_row.get("fingerprint"),
                    "orientation": row.get("orientation"),
                    "orientation_pair_id": row.get("orientation_pair_id"),
                    "learner_team_id": row.get("learner_team_id"),
                    "learner_family_id": row.get("learner_family_id"),
                    "opponent_team_id": row.get("opponent_team_id"),
                    "opponent_family_id": row.get("opponent_family_id"),
                    "rollout_seed": row.get("rollout_seed"),
                },
                "baseline": trace.get("baseline"),
                "selected": trace.get("selected"),
                "ungated_selected": trace.get("ungated_selected"),
                "baseline_showdown_choice": _choice_payload(
                    trace.get("baseline_showdown_choice")
                ),
                "selected_showdown_choice": _choice_payload(
                    trace.get("selected_showdown_choice")
                ),
                "ungated_showdown_choice": _choice_payload(
                    trace.get("ungated_showdown_choice")
                ),
                "choice_record": {
                    "slot0": int((trace.get("selected") or [0, 0])[0]),
                    "slot1": int((trace.get("selected") or [0, 0])[1]),
                    "choice": _choice_payload(trace.get("selected_showdown_choice")),
                },
                "marginal_gain": trace.get("marginal_gain"),
                "v3a_policy_margin": trace.get("v3a_policy_margin"),
                "tactical_reasons": trace.get("tactical_reasons") or [],
                "candidates": _normalized_candidates(trace.get("candidates")),
                "common_seed_fork_ready": False,
                "common_seed_fork_status": "requires_showdown_toJSON_snapshot",
                "common_seed_fork_future_seeds": [],
                "raw_snapshot_required": True,
                "raw_snapshot_format": "showdown_Battle.toJSON_v1",
            }
            event["event_id"] = override_event_id(event)
            output.append(event)
    return output


def _paired_arm_comparison(
    baseline: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
    *,
    left_label: str = "v3a",
    right_label: str = "v3a_marginal",
) -> dict[str, Any]:
    """Compare schedule-aligned rows and retain which rows actually changed.

    The two arms are separate Showdown battles, so this is schedule-paired
    evidence rather than exact RNG pairing.  ``right_minus_left`` is always
    in score space (positive means the right arm won more points), which keeps
    the promotion direction explicit.
    """

    left = {
        (str(row.get("schedule_index")), str(row.get("opponent_policy_id"))): row
        for row in baseline
    }
    right = {
        (str(row.get("schedule_index")), str(row.get("opponent_policy_id"))): row
        for row in candidate
    }
    deltas: list[dict[str, Any]] = []
    for key in sorted(set(left) & set(right)):
        before = left[key]
        after = right[key]
        deltas.append(
            {
                "schedule_index": key[0],
                "opponent_policy_id": key[1],
                "learner_family_id": after.get("learner_family_id"),
                "orientation": after.get("orientation"),
                "right_points_minus_left": float(after.get("points", 0.0)) - float(before.get("points", 0.0)),
                "candidate_points_minus_v3a": float(after.get("points", 0.0)) - float(before.get("points", 0.0)),
                "left_outcome": before.get("outcome"),
                "right_outcome": after.get("outcome"),
                "v3a_outcome": before.get("outcome"),
                "candidate_outcome": after.get("outcome"),
                "right_had_override": bool(after.get("had_override")),
                "right_override_count": int(after.get("override_count", 0) or 0),
            }
        )
    values = [row["right_points_minus_left"] for row in deltas]

    def bootstrap(rows: list[dict[str, Any]], *, seed: int) -> dict[str, Any]:
        grouped: dict[str, list[float]] = defaultdict(list)
        for row in rows:
            grouped[str(row.get("learner_family_id") or "unknown")].append(
                float(row["right_points_minus_left"])
            )
        family_values = {
            family: sum(items) / len(items) for family, items in grouped.items()
        }
        families = sorted(family_values)
        point = sum(family_values.values()) / len(family_values) if family_values else None
        rng = random.Random(int(seed))
        draws = [
            sum(family_values[rng.choice(families)] for _ in families) / len(families)
            for _ in range(2000)
        ] if families else []
        return {
            "unit": "learner_family_id",
            "clusters": len(families),
            "point": point,
            "ci95": {
                "lower": float(np.quantile(draws, 0.025)) if draws else None,
                "upper": float(np.quantile(draws, 0.975)) if draws else None,
            },
            "replicates": 2000,
        }

    substantive = [
        row for row in deltas if str(row.get("opponent_policy_id")) != "random"
    ]
    override_rows = [row for row in substantive if bool(row.get("right_had_override"))]
    unchanged_rows = [row for row in substantive if not bool(row.get("right_had_override"))]
    return {
        "left_arm": left_label,
        "right_arm": right_label,
        "score_direction": "right_minus_left; positive means right arm improved score",
        "definition": "same materialized schedule/opponent strata; separate Showdown battles, so this is schedule-paired rather than exact RNG-paired",
        "matched_rows": len(deltas),
        "state_weighted_delta": sum(values) / len(values) if values else None,
        "family_macro_delta": bootstrap(deltas, seed=20260912)["point"],
        "family_bootstrap": bootstrap(deltas, seed=20260912),
        "substantive_opponents": {
            "rows": len(substantive),
            "state_weighted_delta": (
                sum(float(row["right_points_minus_left"]) for row in substantive)
                / len(substantive)
                if substantive
                else None
            ),
            "family_bootstrap": bootstrap(substantive, seed=20260913),
            "outcome_attribution": {
                "with_override": {
                    "rows": len(override_rows),
                    "mean_delta": (
                        sum(float(row["right_points_minus_left"]) for row in override_rows)
                        / len(override_rows)
                        if override_rows else None
                    ),
                    "regressions": sum(
                        float(row["right_points_minus_left"]) < 0 for row in override_rows
                    ),
                },
                "without_override": {
                    "rows": len(unchanged_rows),
                    "mean_delta": (
                        sum(float(row["right_points_minus_left"]) for row in unchanged_rows)
                        / len(unchanged_rows)
                        if unchanged_rows else None
                    ),
                },
            },
        },
        "by_opponent_policy": {
            policy: {
                "rows": len(items),
                "delta": sum(float(item["right_points_minus_left"]) for item in items) / len(items),
            }
            for policy in sorted({str(row["opponent_policy_id"]) for row in deltas})
            for items in [[row for row in deltas if str(row["opponent_policy_id"]) == policy]]
        },
        "by_orientation": {
            orientation: {
                "rows": len(items),
                "delta": sum(float(item["right_points_minus_left"]) for item in items) / len(items),
            }
            for orientation in sorted({str(row["orientation"]) for row in deltas})
            for items in [[row for row in deltas if str(row["orientation"]) == orientation]]
        },
        "rows": deltas,
    }


def _paired_schedule_comparison(
    baseline: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
) -> dict[str, Any]:
    """Backward-compatible V3a-versus-selector comparison."""

    return _paired_arm_comparison(
        baseline,
        candidate,
        left_label="v3a",
        right_label="v3a_marginal",
    )


def _build_candidate(
    *,
    arm: str,
    checkpoint: Path,
    adapter: MarginalShadowAdapter | None,
    rerank_policy: BCPolicy | None,
    team: str,
    device: str,
    max_turns: int,
    max_same_turn_decisions: int,
) -> TransformerPlayer:
    return TransformerPlayer(
        model_path=checkpoint,
        device=device,
        battle_format=BATTLE_FORMAT,
        team=team,
        max_concurrent_battles=1,
        start_listening=True,
        account_configuration=fresh_account_configuration(f"MarginalCanary-{arm}"),
        max_battle_turns=max_turns,
        max_same_turn_decisions=max_same_turn_decisions,
        log_illegal_top1=False,
        trace_inference=True,
        capture_input_packets=False,
        capture_battle_log=True,
        action_reranker=adapter,
        rerank_policy=rerank_policy,
    )


async def _run_arm(
    *,
    arm: str,
    schedule: dict[str, Any],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    first = schedule["assignments"][0]
    initial_team = _resolve(first["learner"]["file"]).read_text(encoding="utf-8").strip()
    adapter: MarginalShadowAdapter | None = None
    rerank_policy: BCPolicy | None = None
    if arm == "v3a_marginal":
        adapter = MarginalShadowAdapter(
            args.lock,
            device=args.device,
            top_k=args.top_k,
            max_elapsed_ms=args.max_elapsed_ms,
            controller_path=args.controller,
        )
        rerank_policy = BCPolicy(args.v3a, device=args.device)
    candidate: TransformerPlayer | None = None
    opponent = None
    rows: list[dict[str, Any]] = []
    try:
        candidate = _build_candidate(
            arm=arm,
            checkpoint=args.v3a,
            adapter=adapter,
            rerank_policy=rerank_policy,
            team=initial_team,
            device=args.device,
            max_turns=args.max_turns,
            max_same_turn_decisions=args.max_same_turn_decisions,
        )
        for opponent_policy_id in args.opponents:
            opponent_initial = _resolve(first["opponent"]["file"]).read_text(encoding="utf-8").strip()
            opponent = _build_opponent(
                opponent_policy_id,
                v3a_checkpoint=args.v3a,
                team=opponent_initial,
                device=args.opponent_device,
                max_turns=args.max_turns,
                max_same_turn_decisions=args.max_same_turn_decisions,
            )
            try:
                for index, assignment in enumerate(schedule["assignments"]):
                    result = await _run_battle(
                        candidate,
                        opponent,
                        assignment,
                        preview_seed=int(assignment["rollout_seed"]),
                        preview_mode=args.preview_mode,
                        preview_model=args.preview_model,
                        max_seconds=args.max_seconds,
                    )
                    learner = assignment["learner"]
                    opponent_team = assignment["opponent"]
                    opponent_kind = {
                        "v3a": "bc",
                        "max_damage": "max_damage",
                        "random": "random",
                    }.get(opponent_policy_id, opponent_policy_id)
                    trace_actions = result.get("trace_actions") or []
                    row = {
                        "arm": arm,
                        "candidate_id": arm,
                        "opponent_policy_id": opponent_policy_id,
                        "opponent_policy_kind": opponent_kind,
                        "schedule_index": index,
                        "orientation": assignment["orientation"],
                        "orientation_pair_id": assignment.get("orientation_pair_id"),
                        "rollout_seed": assignment["rollout_seed"],
                        "learner_team_id": learner["team_id"],
                        "learner_family_id": learner["family_id"],
                        "opponent_team_id": opponent_team["team_id"],
                        "opponent_family_id": opponent_team["family_id"],
                        "matchup": f"{learner['team_id']}__vs__{opponent_team['team_id']}",
                        "assignment": assignment,
                        **result,
                        **_override_metadata(trace_actions),
                    }
                    rows.append(row)
                    print(
                        f"[{arm}/{opponent_policy_id}] {index + 1}/{len(schedule['assignments'])} "
                        f"{row['outcome']} {row['learner_team_id']} vs {row['opponent_team_id']} "
                        f"({row['orientation']})",
                        flush=True,
                    )
            finally:
                await asyncio.to_thread(_close_player_connections, [opponent] if opponent else [])
                opponent = None
    finally:
        await asyncio.to_thread(_close_player_connections, [candidate] if candidate else [])
        if rerank_policy is not None:
            del rerank_policy
        if adapter is not None:
            del adapter
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--battles", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260912)
    parser.add_argument("--schedule", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "models/experiments/marginal_simulator_canary_v1")
    parser.add_argument("--v3a", type=Path, default=DEFAULT_V3A)
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--controller", type=Path, default=DEFAULT_CONTROLLER)
    parser.add_argument("--typed-vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument(
        "--arms",
        default="v3a,v3a_aa,v3a_marginal",
        help="Comma-separated learner arms. v3a_aa is an independent V3a A/A control.",
    )
    parser.add_argument("--opponents", default="v3a,max_damage,random")
    parser.add_argument("--preview-mode", choices=("coverage", "model"), default="coverage")
    parser.add_argument("--preview-model", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--max-elapsed-ms", type=float, default=150.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--opponent-device", default="cpu")
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--max-same-turn-decisions", type=int, default=20)
    parser.add_argument("--max-seconds", type=float, default=90.0)
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=8000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.corpus = _resolve(args.corpus)
    args.out_dir = _resolve(args.out_dir)
    args.v3a = _resolve(args.v3a)
    args.lock = _resolve(args.lock)
    args.controller = _resolve(args.controller)
    args.typed_vocab = _resolve(args.typed_vocab)
    args.preview_model = _resolve(args.preview_model) if args.preview_model is not None else None
    args.opponents = tuple(part.strip() for part in args.opponents.split(",") if part.strip())
    args.arms = tuple(part.strip() for part in args.arms.split(",") if part.strip())
    allowed_arms = {"v3a", "v3a_aa", "v3a_marginal"}
    if "v3a" not in args.arms or any(arm not in allowed_arms for arm in args.arms):
        parser.error("--arms must include v3a and may contain v3a_aa and/or v3a_marginal")
    if len(set(args.arms)) != len(args.arms):
        parser.error("--arms must not contain duplicates")
    if not args.opponents or any(policy not in {"v3a", "max_damage", "random"} for policy in args.opponents):
        parser.error("--opponents must contain v3a, max_damage, and/or random")
    if args.battles <= 0 or args.top_k <= 0 or args.max_elapsed_ms <= 0 or args.max_turns <= 0 or args.max_same_turn_decisions <= 0 or args.max_seconds <= 0:
        parser.error("battle and selector limits must be positive")
    if not args.v3a.is_file():
        parser.error(f"V3a checkpoint not found: {args.v3a}")
    if not args.lock.is_file():
        parser.error(f"candidate lock not found: {args.lock}")
    if not args.controller.is_file():
        parser.error(f"marginal shadow controller not found: {args.controller}")
    if not args.typed_vocab.is_file():
        parser.error(f"typed vocabulary not found: {args.typed_vocab}")
    os.environ["POKEMON_TYPED_VOCAB"] = str(args.typed_vocab)
    os.environ["POKEMON_MECHANICS_ENCODING"] = "1"
    corpus = load_team_corpus(args.corpus, require_nonempty=True, require_showdown_verified=True)
    if args.schedule is not None:
        schedule_path = _resolve(args.schedule)
        schedule = load_team_schedule(schedule_path, corpus, split=args.split)
    else:
        schedule = materialize_team_schedule(
            corpus,
            split=args.split,
            battles=args.battles,
            seed=args.seed,
            avoid_same_family=True,
            matched_orientations=True,
        )
        schedule_path = args.out_dir / "schedule.json"
        save_team_schedule(schedule, schedule_path)
    if args.preview_mode == "model" and (args.preview_model is None or not args.preview_model.is_file()):
        parser.error("--preview-mode model requires --preview-model")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "schema_version": 1,
        "artifact_kind": "marginal_simulator_battle_canary",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "planned" if args.dry_run else "running",
        "split": args.split,
        "corpus": str(args.corpus),
        "corpus_manifest_sha256": _sha256(args.corpus),
        "schedule": str(schedule_path),
        "schedule_sha256": schedule.get("sha256"),
        "schedule_coverage": _schedule_coverage(schedule),
        "v3a": {"path": str(args.v3a), "sha256": _sha256(args.v3a), "policy_id": "bc_v3a_typed_recovered"},
        "selector_lock": {"path": str(args.lock), "sha256": _sha256(args.lock)},
        "controller": {"path": str(args.controller), "sha256": _sha256(args.controller)},
        "typed_vocab": {"path": str(args.typed_vocab), "sha256": _sha256(args.typed_vocab)},
        "arms": list(args.arms),
        "opponents": list(args.opponents),
        "candidate_surface": "recovered_v3a_top_k_only; ordinary move requests only; forced/voluntary switches baseline-only",
        "live_taps": False,
        "holdout_used": False,
        "limits": {
            "top_k": args.top_k,
            "max_elapsed_ms": args.max_elapsed_ms,
            "max_turns": args.max_turns,
            "max_same_turn_decisions": args.max_same_turn_decisions,
            "max_seconds": args.max_seconds,
        },
    }
    if not args.dry_run:
        if not _server_available(args.server_host, args.server_port):
            report["status"] = "blocked_server_unavailable"
            report["blocker"] = {"host": args.server_host, "port": args.server_port}
        else:
            arm_rows: dict[str, list[dict[str, Any]]] = {}
            for arm in args.arms:
                arm_rows[arm] = asyncio.run(_run_arm(arm=arm, schedule=schedule, args=args))
            baseline_rows = arm_rows["v3a"]
            marginal_rows = arm_rows.get("v3a_marginal", [])
            aa_rows = arm_rows.get("v3a_aa", [])
            report["status"] = "completed"
            report["arms_summary"] = {
                arm: _summarize_arm(arm, rows) for arm, rows in arm_rows.items()
            }
            if marginal_rows:
                paired = _paired_schedule_comparison(baseline_rows, marginal_rows)
                report["paired_schedule_comparison"] = paired
            if aa_rows:
                report["aa_comparison"] = _paired_arm_comparison(
                    baseline_rows,
                    aa_rows,
                    left_label="v3a",
                    right_label="v3a_aa",
                )
            selector_metrics = report["arms_summary"].get("v3a_marginal", {}).get("selector") or {}
            comparison = report.get("paired_schedule_comparison") or {}
            substantive_bootstrap = (
                comparison.get("substantive_opponents", {}).get("family_bootstrap", {})
            )
            selected_summary = report["arms_summary"].get("v3a_marginal") or report["arms_summary"]["v3a"]
            reliability = selected_summary["reliability"]
            report["promotion_gates"] = {
                # Score deltas are candidate-minus-V3a, so improvement is
                # positive.  The old upper-below-zero gate had the sign
                # reversed and could reject an improving controller.
                "substantive_family_bootstrap_lower_above_zero": bool(
                    substantive_bootstrap.get("ci95", {}).get("lower") is not None
                    and substantive_bootstrap["ci95"]["lower"] > 0
                ),
                "override_rate_at_most_10_percent": bool(
                    selector_metrics.get("ordinary_override_rate") is not None
                    and selector_metrics["ordinary_override_rate"] <= 0.10
                ) if marginal_rows else None,
                "reliability_clean": all(
                    int(reliability.get(key, 0)) == 0
                    for key in (
                        "timeouts",
                        "same_turn_limit_hits",
                        "turn_limit_hits",
                        "battle_creation_failures",
                    )
                ),
                "score_direction": "positive candidate-minus-V3a score is an improvement",
                "status": "diagnostic_only; no automatic promotion",
            }
            report["rows"] = [row for rows in arm_rows.values() for row in rows]
            override_events = _override_event_rows(marginal_rows)
            override_event_path = args.out_dir / "override_events.jsonl"
            with override_event_path.open("w", encoding="utf-8") as handle:
                for event in override_events:
                    handle.write(json.dumps(event, default=str) + "\n")
            report["override_event_artifact"] = {
                "path": str(override_event_path),
                "rows": len(override_events),
                "common_seed_fork_ready": False,
                "status": (
                    "queued_for_snapshot_backed_forks"
                    if override_events
                    else "no_actual_overrides"
                ),
                "note": (
                    "The websocket canary exposes model packets but not a raw "
                    "Showdown Battle.toJSON snapshot; do not treat these rows "
                    "as completed common-seed forks."
                ),
                "fork_collector": (
                    "scripts/collect_marginal_override_forks.py"
                    if override_events
                    else None
                ),
                "raw_snapshot_format": (
                    "showdown_Battle.toJSON_v1" if override_events else None
                ),
            }
            report["promotion"] = {
                "status": "diagnostic_only",
                "message": "Battle-level outcomes are a validation canary; no live promotion or holdout decision is changed.",
            }
    out_path = args.out_dir / "marginal_simulator_canary_report.json"
    out_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out_path), "status": report["status"], "schedule": str(schedule_path)}, indent=2))
    return 0 if report["status"] in {"planned", "completed"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
