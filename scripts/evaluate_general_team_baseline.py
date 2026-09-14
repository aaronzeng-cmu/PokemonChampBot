#!/usr/bin/env python3
"""Evaluate V3a and its zero-update PPO initializer on a general-team schedule.

This is deliberately a no-learning diagnostic.  The materialized schedule owns
both rosters, orientation, and rollout seed; it is written before any battle is
started so the two candidate arms can be replayed against the same team surface.
Showdown still owns its internal battle RNG, so the report distinguishes schedule
pairing from exact dynamic trajectory pairing and never calls parent win rate a
promotion result.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import socket
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poke_env.concurrency import handle_threaded_coroutines  # noqa: E402
from poke_env.player.player import Player  # noqa: E402

from config.settings import BATTLE_FORMAT, PREVIEW_MODEL_PATH  # noqa: E402
from src.doubles.players.max_damage_player import MaxDamagePlayer  # noqa: E402
from src.doubles.players.preview_orchestrator import (  # noqa: E402
    CoveragePreviewOrchestrator,
    PreviewOrchestrator,
)
from src.doubles.rl.robust_statistics import interquartile_mean  # noqa: E402
from src.doubles.players.rl_replay_player import RLReplayPlayer  # noqa: E402
from src.doubles.players.transformer_player import TransformerPlayer  # noqa: E402
from src.doubles.players.vgc_random_player import VGCRandomPlayer  # noqa: E402
from src.doubles.rl.clean_vgc_env import _close_player_connections  # noqa: E402
from src.doubles.rl.league_opponents import fresh_account_configuration  # noqa: E402
from src.doubles.rl.ppo_compat import load_maskable_ppo  # noqa: E402
from src.doubles.rl.team_scheduler import (  # noqa: E402
    load_team_schedule,
    materialize_team_schedule,
    save_team_schedule,
)
from src.doubles.rl.validation_probe import (  # noqa: E402
    evaluate_zero_update_parity,
    load_validation_probes,
)
from src.doubles.teams.team_corpus import load_team_corpus  # noqa: E402


DEFAULT_CORPUS = ROOT / "teams/reg_mb_general_v2/manifest.json"
DEFAULT_V3A = ROOT / "models/experiments/bc_reg_mb_policy_v3a_pos_w1_5_typed_recovered.pt"
DEFAULT_PPO_INIT = (
    ROOT
    / "models/experiments/population_self_play_fixed_v3a_critic_v2_terminal_10240_live_v2"
    / "fixed_v3a_critic_v2_terminal/seed_20260830/candidate_init.zip"
)
DEFAULT_VOCAB = ROOT / "config/datasets/reg_mb_typed_vocab_v2.json"
DEFAULT_PROBE_MANIFEST = ROOT / "data/measurements/reg_mb_typed_v3/manifest.json"
DEFAULT_PROBE_REPORT = ROOT / "data/measurements/reg_mb_typed_v3/reports/v3a_validation_probes.json"
DEFAULT_PROBE_RAW_LOGS = ROOT / "data/raw_logs/reg_mb"
DEFAULT_PROBE_SOURCE = "reg_mb_typed_v3"
DEFAULT_PRODUCTION_PREVIEW = Path(PREVIEW_MODEL_PATH)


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
    """Return whether the configured local Showdown WebSocket port is open."""

    try:
        with socket.create_connection((host, int(port)), timeout=float(timeout)):
            return True
    except OSError:
        return False


def _points(outcome: str) -> float:
    return 1.0 if outcome == "win" else 0.0 if outcome == "loss" else 0.5


def _score(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    selected = list(rows)
    points = sum(float(row.get("points", _points(str(row.get("outcome"))))) for row in selected)
    return {
        "games": len(selected),
        "wins": sum(row.get("outcome") == "win" for row in selected),
        "losses": sum(row.get("outcome") == "loss" for row in selected),
        "draws": sum(row.get("outcome") == "draw" for row in selected),
        "score": points / len(selected) if selected else None,
    }


def _group_score(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        value = row.get(key)
        if value is not None:
            groups[str(value)].append(row)
    return {group: _score(group_rows) for group, group_rows in sorted(groups.items())}


def _schedule_coverage(schedule: dict[str, Any]) -> dict[str, Any]:
    """Summarize the roster/orientation surface represented by a schedule.

    A battle count alone is an easy way to accidentally under-sample a general
    team corpus.  Keep this summary in every report so a result can be rejected
    before any model score is interpreted.  The helper intentionally accepts a
    hand-authored/short smoke schedule as well as the full 84-assignment
    validation schedule.
    """

    assignments = list(schedule.get("assignments") or [])
    family_orientation: dict[str, Counter[str]] = defaultdict(Counter)
    learner_families: Counter[str] = Counter()
    opponent_families: Counter[str] = Counter()
    orientations: Counter[str] = Counter()
    for assignment in assignments:
        learner = assignment.get("learner") or {}
        opponent = assignment.get("opponent") or {}
        learner_family = learner.get("family_id")
        opponent_family = opponent.get("family_id")
        orientation = assignment.get("orientation")
        if learner_family is not None:
            learner_families[str(learner_family)] += 1
            if orientation in {"candidate_challenges", "opponent_challenges"}:
                family_orientation[str(learner_family)][str(orientation)] += 1
        if opponent_family is not None:
            opponent_families[str(opponent_family)] += 1
        if orientation in {"candidate_challenges", "opponent_challenges"}:
            orientations[str(orientation)] += 1
    both = sorted(
        family
        for family, counts in family_orientation.items()
        if counts["candidate_challenges"] > 0
        and counts["opponent_challenges"] > 0
    )
    orientation_rows = {
        family: {
            "candidate_challenges": counts["candidate_challenges"],
            "opponent_challenges": counts["opponent_challenges"],
            "difference": abs(
                counts["candidate_challenges"]
                - counts["opponent_challenges"]
            ),
        }
        for family, counts in sorted(family_orientation.items())
    }
    return {
        "assignments": len(assignments),
        "learner_families": len(learner_families),
        "opponent_families": len(opponent_families),
        "learner_family_count_range": {
            "min": min(learner_families.values(), default=0),
            "max": max(learner_families.values(), default=0),
        },
        "opponent_family_count_range": {
            "min": min(opponent_families.values(), default=0),
            "max": max(opponent_families.values(), default=0),
        },
        "orientation_counts": {
            "candidate_challenges": orientations["candidate_challenges"],
            "opponent_challenges": orientations["opponent_challenges"],
        },
        "families_seen_both_orientations": len(both),
        "families_seen_both_orientation_ids": both,
        "learner_family_orientation": orientation_rows,
        "max_family_orientation_difference": max(
            (row["difference"] for row in orientation_rows.values()),
            default=0,
        ),
        "complete_validation_surface": bool(
            len(assignments) >= 84
            and len(learner_families) >= 42
            and len(opponent_families) >= 42
            and min(learner_families.values(), default=0) >= 2
            and min(opponent_families.values(), default=0) >= 2
            and len(both) >= 42
        ),
    }


def _quantile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * max(0.0, min(1.0, float(quantile)))
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _family_bootstrap_comparison(
    rows: list[dict[str, Any]],
    *,
    candidate_id: str = "ppo_initializer",
    reference_id: str = "v3a",
    seed: int = 0,
    samples: int = 2000,
) -> dict[str, Any]:
    """Compare two arms with family-macro point estimates and family bootstrap.

    Each validation family contributes one mean score after pooling its paired
    schedule assignments.  Bootstrap resamples families, not individual battle
    rows, so large families and repeated policy strata cannot dominate the
    uncertainty estimate.
    """

    if samples <= 0:
        raise ValueError("bootstrap samples must be positive")
    by_policy_family: dict[str, dict[str, list[float]]] = {
        candidate_id: defaultdict(list),
        reference_id: defaultdict(list),
    }
    for row in rows:
        policy = str(row.get("candidate_id"))
        if policy not in by_policy_family:
            continue
        family = row.get("learner_family_id")
        if family is None:
            continue
        outcome = row.get("outcome")
        points = row.get("points")
        if points is None:
            points = _points(str(outcome))
        by_policy_family[policy][str(family)].append(float(points))
    families = sorted(
        set(by_policy_family[candidate_id]) & set(by_policy_family[reference_id])
    )
    candidate_scores = {
        family: sum(by_policy_family[candidate_id][family])
        / len(by_policy_family[candidate_id][family])
        for family in families
    }
    reference_scores = {
        family: sum(by_policy_family[reference_id][family])
        / len(by_policy_family[reference_id][family])
        for family in families
    }
    deltas = [candidate_scores[family] - reference_scores[family] for family in families]
    observed = sum(deltas) / len(deltas) if deltas else None
    rng = random.Random(int(seed))
    bootstrap: list[float] = []
    if families:
        for _ in range(int(samples)):
            bootstrap.append(
                sum(rng.choice(deltas) for _ in families) / len(families)
            )
    return {
        "candidate_id": candidate_id,
        "reference_id": reference_id,
        "families": len(families),
        "paired_family_ids": families,
        "candidate_family_macro_score": (
            sum(candidate_scores.values()) / len(candidate_scores)
            if candidate_scores
            else None
        ),
        "reference_family_macro_score": (
            sum(reference_scores.values()) / len(reference_scores)
            if reference_scores
            else None
        ),
        "delta_candidate_minus_reference": observed,
        "candidate_family_iqm": interquartile_mean(list(candidate_scores.values())),
        "reference_family_iqm": interquartile_mean(list(reference_scores.values())),
        "delta_family_iqm": (
            interquartile_mean(list(candidate_scores.values()))
            - interquartile_mean(list(reference_scores.values()))
            if candidate_scores and reference_scores
            else None
        ),
        "probability_of_improvement": (
            sum(
                1.0 if delta > 0.0 else 0.5 if delta == 0.0 else 0.0
                for delta in deltas
            )
            / len(deltas)
            if deltas
            else None
        ),
        "bootstrap_probability_delta_gt_zero": (
            sum(delta > 0.0 for delta in bootstrap) / len(bootstrap)
            if bootstrap
            else None
        ),
        "bootstrap_samples": int(samples),
        "bootstrap_unit": "learner_family_id",
        "bootstrap_ci95": {
            "lower": _quantile(bootstrap, 0.025),
            "upper": _quantile(bootstrap, 0.975),
        },
    }


def _macro_score(grouped: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Summarize a per-group score as an unweighted macro average.

    The detailed per-group rows remain available for diagnosis, while this
    explicit value prevents a report consumer from accidentally interpreting a
    team-weighted aggregate as the requested team/family/matchup macro.
    """

    scores = [
        float(row["score"])
        for row in grouped.values()
        if row.get("score") is not None
    ]
    return {
        "groups": len(scores),
        "score": sum(scores) / len(scores) if scores else None,
    }


def _worst_decile(rows: list[dict[str, Any]], *, key: str = "learner_team_id") -> dict[str, Any]:
    grouped = _group_score(rows, key)
    values = [row for row in grouped.values() if row.get("score") is not None]
    if not values:
        return {"groups": 0, "score": None, "group_ids": []}
    count = max(1, math.ceil(len(values) * 0.10))
    ordered = sorted(
        ((group_id, row) for group_id, row in grouped.items()),
        key=lambda item: (float(item[1].get("score") or 0.0), item[0]),
    )
    selected = ordered[:count]
    selected_rows = [row for group_id, _ in selected for row in rows if row.get(key) == group_id]
    return {
        "groups": len(selected),
        "group_ids": [group_id for group_id, _ in selected],
        **_score(selected_rows),
    }


def _request_fingerprint(decision: dict[str, Any]) -> str:
    """Fingerprint the observed state, excluding model-specific logits."""

    payload = {
        "turn": decision.get("turn"),
        "force_switch": decision.get("force_switch"),
        "active": decision.get("state_text"),
        "server_request": decision.get("server_request"),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()[:20]


def _trace_actions(trace: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not trace:
        return []
    actions: list[dict[str, Any]] = []
    for decision in trace.get("decisions") or []:
        try:
            action = [
                int(decision["slot0"]["picked"]["index"]),
                int(decision["slot1"]["picked"]["index"]),
            ]
        except (KeyError, TypeError, ValueError):
            continue
        row = {"fingerprint": _request_fingerprint(decision), "action": action}
        packet = decision.get("packet")
        if isinstance(packet, dict):
            # Keep the exact packet alongside the action.  It is intentionally
            # copied rather than retaining references into a live player trace.
            row["packet"] = json.loads(json.dumps(packet))
        shadow = decision.get("shadow_adapter")
        if isinstance(shadow, dict):
            # Preserve the complete selector trace for the simulator canary:
            # candidate scores, margin, latency, and the explicit fallback
            # reason are all needed to audit whether a battle-level change was
            # actually caused by the marginal adapter.
            row["shadow_adapter"] = json.loads(json.dumps(shadow))
        actions.append(row)
    return actions


def _packet_parity_report(
    records: list[dict[str, Any]],
    model: Any,
) -> dict[str, Any]:
    """Run PPO inference on packets captured from V3a-driven battles.

    Separate Showdown battles are not dynamically paired: simulator RNG can
    make their states diverge even when the schedule is identical.  Packet
    parity instead evaluates both policies on exactly the same observation and
    masks captured from the BC arm, which is the relevant execution-contract
    check for a zero-update PPO initializer.
    """

    packets: list[dict[str, Any]] = []
    for row in records:
        if row.get("candidate_id") != "v3a":
            continue
        for action_row in row.get("trace_actions") or []:
            packet = action_row.get("packet")
            if isinstance(packet, dict):
                packets.append(
                    {
                        "schedule_index": row.get("schedule_index"),
                        "opponent_policy_id": row.get("opponent_policy_id"),
                        "learner_team_id": row.get("learner_team_id"),
                        "action": list(action_row.get("action") or []),
                        "packet": packet,
                    }
                )
    mismatches: list[dict[str, Any]] = []
    invalid_packets = 0
    for index, row in enumerate(packets):
        packet = row["packet"]
        try:
            observation = np.asarray(packet["observation"], dtype=np.float32)
            mask = np.asarray(packet["mask"], dtype=bool)
            expected = tuple(int(value) for value in row["action"][:2])
            predicted, _ = model.predict(
                observation,
                deterministic=True,
                action_masks=mask,
            )
            actual = tuple(int(value) for value in np.asarray(predicted).reshape(-1)[:2])
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            invalid_packets += 1
            mismatches.append({"packet_index": index, "error": str(exc)})
            continue
        if expected != actual:
            mismatches.append(
                {
                    "packet_index": index,
                    "schedule_index": row["schedule_index"],
                    "opponent_policy_id": row["opponent_policy_id"],
                    "learner_team_id": row["learner_team_id"],
                    "expected": list(expected),
                    "predicted": list(actual),
                }
            )
    return {
        "definition": "PPO is evaluated offline on exact observation/mask packets captured from V3a-driven battles; this replaces cross-battle trajectory matching.",
        "packet_count": len(packets),
        "invalid_packet_count": invalid_packets,
        "exact_matches": len(packets) - len(mismatches),
        "mismatch_count": len(mismatches),
        "action_match_rate": (
            (len(packets) - len(mismatches)) / len(packets) if packets else None
        ),
        "passed": bool(packets) and not mismatches,
        "mismatches": mismatches[:100],
    }


def _configure_preview(
    player: Player,
    *,
    seed: int,
    mode: str,
    model_path: Path | None,
) -> None:
    if mode == "coverage":
        preview: CoveragePreviewOrchestrator | PreviewOrchestrator = (
            CoveragePreviewOrchestrator(seed=int(seed))
        )
    elif mode == "model":
        if model_path is None or not model_path.is_file():
            raise FileNotFoundError(
                f"production preview model is unavailable: {model_path}"
            )
        preview = PreviewOrchestrator(
            model_path=model_path,
            device="cpu",
            random_seed=int(seed),
        )
    else:
        raise ValueError(f"unsupported preview mode: {mode}")
    if hasattr(player, "preview"):
        player.preview = preview
    else:
        player.teampreview = preview.teampreview  # type: ignore[method-assign]


def _build_checkpoint_player(
    *,
    kind: str,
    checkpoint: Path,
    team: str,
    device: str,
    max_turns: int,
    max_same_turn_decisions: int,
    trace: bool,
) -> Player:
    common = {
        "battle_format": BATTLE_FORMAT,
        "team": team,
        "max_concurrent_battles": 1,
        "start_listening": True,
        "max_battle_turns": max_turns,
        "max_same_turn_decisions": max_same_turn_decisions,
        "account_configuration": fresh_account_configuration("Baseline"),
    }
    if kind == "bc":
        return TransformerPlayer(
            model_path=checkpoint,
            device=device,
            log_illegal_top1=False,
            trace_inference=trace,
            capture_input_packets=trace,
            capture_battle_log=True,
            **common,
        )
    if kind == "ppo":
        model = load_maskable_ppo(checkpoint, device=device)
        return RLReplayPlayer(
            rl_model=model,
            deterministic=True,
            device=device,
            trace_inference=trace,
            capture_input_packets=trace,
            capture_rl_decisions=True,
            capture_battle_log=True,
            **common,
        )
    raise ValueError(f"unsupported checkpoint kind: {kind}")


def _build_opponent(
    policy_id: str,
    *,
    v3a_checkpoint: Path,
    team: str,
    device: str,
    max_turns: int,
    max_same_turn_decisions: int,
) -> Player:
    if policy_id == "v3a":
        return _build_checkpoint_player(
            kind="bc",
            checkpoint=v3a_checkpoint,
            team=team,
            device=device,
            max_turns=max_turns,
            max_same_turn_decisions=max_same_turn_decisions,
            trace=False,
        )
    common = {
        "battle_format": BATTLE_FORMAT,
        "team": team,
        "max_concurrent_battles": 1,
        "start_listening": True,
        "account_configuration": fresh_account_configuration("BaselineOpp"),
    }
    # The heuristic Player subclasses intentionally expose only the standard
    # poke-env constructor.  Turn/same-turn guards belong to the candidate
    # TransformerPlayer; passing those RL-player-only kwargs here prevents the
    # MaxDamage/random strata from being constructed at all.
    if policy_id == "max_damage":
        return MaxDamagePlayer(random_seed=0, **common)
    if policy_id == "random":
        return VGCRandomPlayer(random_seed=0, **common)
    raise ValueError(f"unsupported opponent policy: {policy_id}")


def _reset_policy_rng(player: Player, *, seed: int) -> None:
    """Reset heuristic-policy randomness for one scheduled battle.

    Showdown's simulator RNG is still owned by the server, but random and
    MaxDamage continuation choices now use the schedule's rollout seed rather
    than an uncontrolled process-global sequence.  This keeps policy-side
    randomness paired across candidate arms and makes a saved schedule useful
    for replay diagnostics.
    """

    if hasattr(player, "_rng"):
        player._rng = random.Random(int(seed))  # type: ignore[attr-defined]


async def _run_battle(
    candidate: Player,
    opponent: Player,
    assignment: dict[str, Any],
    *,
    preview_seed: int,
    preview_mode: str,
    preview_model: Path | None,
    max_seconds: float,
) -> dict[str, Any]:
    learner_team = Path(assignment["learner"]["file"]).read_text(encoding="utf-8").strip()
    opponent_team = Path(assignment["opponent"]["file"]).read_text(encoding="utf-8").strip()
    candidate.update_team(learner_team)
    opponent.update_team(opponent_team)
    _reset_policy_rng(opponent, seed=preview_seed)
    candidate.reset_battles()
    opponent.reset_battles()
    _configure_preview(
        candidate,
        seed=preview_seed,
        mode=preview_mode,
        model_path=preview_model,
    )
    _configure_preview(
        opponent,
        seed=preview_seed,
        mode=preview_mode,
        model_path=preview_model,
    )
    candidate_challenges = assignment["orientation"] == "candidate_challenges"
    challenger, challenged = (
        (candidate, opponent) if candidate_challenges else (opponent, candidate)
    )
    task = asyncio.create_task(challenger.battle_against(challenged, n_battles=1))
    timed_out = False
    try:
        await asyncio.wait_for(asyncio.shield(task), timeout=max_seconds)
    except TimeoutError:
        timed_out = True
        active = [battle for battle in candidate.battles.values() if not battle.finished]
        if active:
            for battle in active:
                await handle_threaded_coroutines(
                    candidate.ps_client.send_message("/forfeit", battle.battle_tag),
                    candidate.ps_client.loop,
                )
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=10.0)
            except TimeoutError:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        else:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    battle = list(candidate.battles.values())[-1] if candidate.battles else None
    outcome = (
        "loss"
        if timed_out
        else "win"
        if battle is not None and battle.won
        else "loss"
        if battle is not None and battle.lost
        else "draw"
    )
    battle_tag = getattr(battle, "battle_tag", None)
    trace = candidate.drain_inference_trace(battle_tag) if battle_tag and hasattr(candidate, "drain_inference_trace") else None
    rl_rows = candidate.pop_rl_decisions(battle_tag) if battle_tag and hasattr(candidate, "pop_rl_decisions") else []
    same_turn = candidate.pop_same_turn_limit_hit(battle_tag) if battle_tag and hasattr(candidate, "pop_same_turn_limit_hit") else False
    turn_limit = candidate.pop_turn_limit_hit(battle_tag) if battle_tag and hasattr(candidate, "pop_turn_limit_hit") else False
    candidate_preview = getattr(candidate, "preview", None)
    opponent_preview = getattr(opponent, "preview", None)
    return {
        "outcome": outcome,
        "points": _points(outcome),
        "battle_tag": battle_tag,
        "battle_turn": int(getattr(battle, "turn", 0) or 0),
        # The schedule seed is applied to the policy/preview adapters before
        # this battle starts.  Showdown's server RNG is deliberately not
        # claimed as controlled by the normal poke-env challenge protocol.
        "rollout_seed_applied": int(preview_seed),
        "seed_control": {
            "policy_rng": True,
            "preview_rng": True,
            "showdown_rng": False,
            "mode": f"policy_{preview_mode}_preview_only",
        },
        "timed_out": timed_out,
        "same_turn_limit_hit": bool(same_turn),
        "turn_limit_hit": bool(turn_limit),
        "trace_actions": _trace_actions(trace),
        "rl_decisions": len(rl_rows),
        "battle_created": battle is not None,
        "candidate_preview": (
            candidate_preview.diagnostics()
            if hasattr(candidate_preview, "diagnostics")
            else {"mode": preview_mode, "calls": None, "fallbacks": 0}
        ),
        "opponent_preview": (
            opponent_preview.diagnostics()
            if hasattr(opponent_preview, "diagnostics")
            else {"mode": preview_mode, "calls": None, "fallbacks": 0}
        ),
    }


def _parity_report(
    records: list[dict[str, Any]],
    *,
    ppo_candidate_id: str = "ppo_initializer",
) -> dict[str, Any]:
    by_key: dict[tuple[str, str, str], dict[str, list[dict[str, Any]]]] = defaultdict(dict)
    for row in records:
        if not row.get("trace_actions"):
            continue
        key = (str(row.get("schedule_index")), str(row.get("opponent_policy_id")), str(row.get("learner_team_id")))
        by_key[key][str(row["candidate_id"])] = list(row["trace_actions"])
    comparisons: list[dict[str, Any]] = []
    matched = changed = 0
    for key, arms in sorted(by_key.items()):
        left = arms.get("v3a", [])
        right = arms.get(ppo_candidate_id, [])
        right_by_fp = {row["fingerprint"]: row["action"] for row in right}
        local_matched = local_changed = 0
        for row in left:
            if row["fingerprint"] not in right_by_fp:
                continue
            local_matched += 1
            local_changed += int(row["action"] != right_by_fp[row["fingerprint"]])
        matched += local_matched
        changed += local_changed
        comparisons.append({
            "schedule_index": key[0],
            "opponent_policy_id": key[1],
            "learner_team_id": key[2],
            "v3a_decisions": len(left),
            "ppo_decisions": len(right),
            "matched_states": local_matched,
            "changed_actions": local_changed,
        })
    return {
        "definition": "actions are compared only when complete observed request fingerprints match; separate battles do not prove dynamic parity",
        "comparisons": comparisons,
        "matched_states": matched,
        "changed_actions": changed,
        "action_match_rate": (1.0 - changed / matched) if matched else None,
    }


def _with_policy_provenance(
    assignment: dict[str, Any],
    *,
    candidate_id: str,
    candidate_kind: str,
    opponent_policy_id: str,
    opponent_policy_kind: str,
) -> dict[str, Any]:
    """Copy a neutral team assignment and bind both policies to this rollout."""

    bound = json.loads(json.dumps(assignment))
    learner = bound.setdefault("learner", {})
    learner["policy_id"] = candidate_id
    learner["policy_kind"] = candidate_kind
    bound["learner_policy_id"] = candidate_id
    bound["learner_policy_kind"] = candidate_kind
    opponent = bound.setdefault("opponent", {})
    opponent["policy_id"] = opponent_policy_id
    opponent["policy_kind"] = opponent_policy_kind
    bound["opponent_policy_id"] = opponent_policy_id
    bound["opponent_policy_kind"] = opponent_policy_kind
    return bound


def _summarize(candidate_id: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    substantive = [row for row in rows if row.get("opponent_policy_id") != "random"]
    random_rows = [row for row in rows if row.get("opponent_policy_id") == "random"]
    reliability = {
        "battles": len(rows),
        "timeouts": sum(bool(row.get("timed_out")) for row in rows),
        "same_turn_limit_hits": sum(bool(row.get("same_turn_limit_hit")) for row in rows),
        "turn_limit_hits": sum(bool(row.get("turn_limit_hit")) for row in rows),
        "battle_creation_failures": sum(not bool(row.get("battle_created")) for row in rows),
        "preview_fallbacks": sum(
            int((row.get("candidate_preview") or {}).get("fallbacks") or 0)
            for row in rows
        ),
        "turn_limit_or_timeout_failures": sum(
            bool(row.get("timed_out")) or bool(row.get("turn_limit_hit"))
            for row in rows
        ),
    }
    team_macro = _group_score(rows, "learner_team_id")
    family_macro = _group_score(rows, "learner_family_id")
    matchup_macro = _group_score(rows, "matchup")
    return {
        "candidate_id": candidate_id,
        "overall": _score(rows),
        # Keep detailed breakdowns under stable names and expose the actual
        # unweighted macro estimates explicitly for promotion/evaluation code.
        "team_macro": team_macro,
        "family_macro": family_macro,
        "matchup_macro": matchup_macro,
        "team_macro_score": _macro_score(team_macro),
        "family_macro_score": _macro_score(family_macro),
        "matchup_macro_score": _macro_score(matchup_macro),
        "worst_decile_team": _worst_decile(rows),
        "substantive_opponents": _score(substantive),
        "random_guardrail": _score(random_rows),
        "by_orientation": _group_score(rows, "orientation"),
        "by_opponent_policy": _group_score(rows, "opponent_policy_id"),
        "reliability": reliability,
    }


async def _evaluate(
    args: argparse.Namespace,
    schedule: dict[str, Any],
    probes: list[Any] | None = None,
) -> dict[str, Any]:
    os.environ["POKEMON_TYPED_VOCAB"] = str(args.typed_vocab)
    os.environ["POKEMON_MECHANICS_ENCODING"] = "1"
    records: list[dict[str, Any]] = []
    initializer_parity: dict[str, Any] | None = None
    initializer_model: Any | None = None
    ppo_candidate_id = str(args.ppo_candidate_id)
    for candidate_id, kind, checkpoint in (
        ("v3a", "bc", args.v3a),
        (ppo_candidate_id, "ppo", args.ppo_initializer),
    ):
        for opponent_policy_id in args.opponents:
            candidate: Player | None = None
            opponent: Player | None = None
            try:
                # Candidate and opponent are recreated per policy stratum to keep
                # account/client state and model traces independent.
                first_assignment = schedule["assignments"][0]
                learner_team = Path(first_assignment["learner"]["file"]).read_text(encoding="utf-8").strip()
                opponent_team = Path(first_assignment["opponent"]["file"]).read_text(encoding="utf-8").strip()
                candidate = _build_checkpoint_player(
                    kind=kind,
                    checkpoint=args.v3a if kind == "bc" else args.ppo_initializer,
                    team=learner_team,
                    device=args.device,
                    max_turns=args.max_turns,
                    max_same_turn_decisions=args.max_same_turn_decisions,
                    trace=True,
                )
                if candidate_id == ppo_candidate_id:
                    initializer_model = getattr(candidate, "_rl_model", None)
                if candidate_id == ppo_candidate_id and probes and initializer_parity is None:
                    ppo_model = getattr(candidate, "_rl_model", None)
                    if ppo_model is not None:
                        initializer_parity = evaluate_zero_update_parity(
                            ppo_model,
                            probes,
                            bc_model_path=args.v3a,
                            device=args.device,
                        )
                opponent = _build_opponent(
                    opponent_policy_id,
                    v3a_checkpoint=args.v3a,
                    team=opponent_team,
                    device=args.opponent_device,
                    max_turns=args.max_turns,
                    max_same_turn_decisions=args.max_same_turn_decisions,
                )
                for index, assignment in enumerate(schedule["assignments"]):
                    result = await _run_battle(
                        candidate,
                        opponent,
                        assignment,
                        preview_seed=int(assignment["rollout_seed"]),
                        preview_mode=args.preview_mode,
                        preview_model=args.production_preview_model,
                        max_seconds=args.max_seconds,
                    )
                    learner = assignment["learner"]
                    opponent_team_row = assignment["opponent"]
                    opponent_kind = (
                        "bc"
                        if opponent_policy_id == "v3a"
                        else "max_damage"
                        if opponent_policy_id == "max_damage"
                        else "random"
                    )
                    row = {
                        "candidate_id": candidate_id,
                        "opponent_policy_id": opponent_policy_id,
                        "schedule_index": index,
                        "orientation": assignment["orientation"],
                        "learner_team_id": learner["team_id"],
                        "learner_family_id": learner["family_id"],
                        "opponent_team_id": opponent_team_row["team_id"],
                        "opponent_family_id": opponent_team_row["family_id"],
                        "matchup": f"{learner['team_id']}__vs__{opponent_team_row['team_id']}",
                        "rollout_seed": assignment["rollout_seed"],
                        "learner_policy_kind": kind,
                        "opponent_policy_kind": opponent_kind,
                        "assignment": _with_policy_provenance(
                            assignment,
                            candidate_id=candidate_id,
                            candidate_kind=kind,
                            opponent_policy_id=opponent_policy_id,
                            opponent_policy_kind=opponent_kind,
                        ),
                        **result,
                    }
                    records.append(row)
                    print(
                        f"[{candidate_id}/{opponent_policy_id}] {index + 1}/{len(schedule['assignments'])} "
                        f"{row['outcome']} {row['learner_team_id']} vs {row['opponent_team_id']} "
                        f"({row['orientation']})",
                        flush=True,
                    )
            finally:
                # ``_evaluate`` owns an asyncio loop.  The shared cleanup
                # helper is intentionally synchronous (it calls
                # ``asyncio.run``), so run it in a worker thread rather than
                # trying to nest a second event loop here.  Without this
                # boundary the first completed policy stratum raises after
                # its battles and the baseline report is never written.
                await asyncio.to_thread(
                    _close_player_connections,
                    [
                        player
                        for player in (candidate, opponent)
                        if player is not None
                    ],
                )
    summaries = {
        candidate_id: _summarize(
            candidate_id,
            [row for row in records if row["candidate_id"] == candidate_id],
        )
        for candidate_id in ("v3a", ppo_candidate_id)
    }
    family_bootstrap = _family_bootstrap_comparison(
        records,
        candidate_id=ppo_candidate_id,
        reference_id="v3a",
        seed=int(args.seed),
        samples=int(args.bootstrap_samples),
    )
    candidate_reliability = summaries[ppo_candidate_id]["reliability"]
    interval = family_bootstrap.get("bootstrap_ci95") or {}
    lower = interval.get("lower")
    bootstrap_probability = family_bootstrap.get(
        "bootstrap_probability_delta_gt_zero"
    )
    preview_contract = bool(
        args.preview_mode == "model"
        and args.production_preview_model is not None
        and args.production_preview_model.is_file()
    )
    coverage = _schedule_coverage(schedule)
    end_to_end_gates = {
        "production_preview_bound": preview_contract,
        "unseen_team_surface_complete": bool(coverage["complete_validation_surface"]),
        "positive_family_delta_lower_bound": (
            lower is not None
            and float(lower) > float(args.minimum_family_delta_lower)
        ),
        "probability_of_improvement": (
            bootstrap_probability is not None
            and float(bootstrap_probability)
            >= float(args.minimum_probability_of_improvement)
        ),
        "no_reliability_failures": all(
            int(candidate_reliability.get(key) or 0) == 0
            for key in (
                "timeouts",
                "same_turn_limit_hits",
                "turn_limit_hits",
                "battle_creation_failures",
                "preview_fallbacks",
            )
        ),
    }
    return {
        "status": "completed",
        "records": records,
        "summaries": summaries,
        "trajectory_parity": _parity_report(
            records, ppo_candidate_id=ppo_candidate_id
        ),
        "packet_parity": (
            _packet_parity_report(records, initializer_model)
            if initializer_model is not None
            else {
                "definition": "PPO packet parity unavailable because the initializer model was not constructed",
                "packet_count": 0,
                "invalid_packet_count": 0,
                "exact_matches": 0,
                "mismatch_count": 0,
                "action_match_rate": None,
                "passed": False,
                "mismatches": [],
            }
        ),
        "family_bootstrap": family_bootstrap,
        "end_to_end_gate": {
            "definition": (
                "complete candidate policy plus bound production preview on the "
                "frozen unseen-family validation schedule"
            ),
            "candidate_id": ppo_candidate_id,
            "reference_id": "v3a",
            "preview_mode": args.preview_mode,
            "preview_model": (
                str(args.production_preview_model)
                if args.production_preview_model is not None
                else None
            ),
            "preview_model_sha256": (
                _sha256(args.production_preview_model)
                if args.production_preview_model is not None
                and args.production_preview_model.is_file()
                else None
            ),
            "thresholds": {
                "minimum_family_delta_lower": float(
                    args.minimum_family_delta_lower
                ),
                "minimum_probability_of_improvement": float(
                    args.minimum_probability_of_improvement
                ),
            },
            "gates": end_to_end_gates,
            "pass": all(end_to_end_gates.values()),
        },
        "initializer_probe_parity": initializer_parity,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--split", choices=("train", "validation", "holdout"), default="validation")
    parser.add_argument(
        "--battles",
        type=int,
        default=84,
        help="Scheduled validation battles (84 covers all 42 families in both roles)",
    )
    parser.add_argument("--seed", type=int, default=20260830)
    parser.add_argument("--schedule", type=Path, default=None)
    parser.add_argument(
        "--matched-orientations",
        action="store_true",
        help="generate consecutive p1/p2 battles with the identical team matchup",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "models/experiments/general_team_baseline_v1/baseline.json")
    parser.add_argument("--v3a", type=Path, default=DEFAULT_V3A)
    parser.add_argument(
        "--ppo-initializer",
        "--ppo-candidate",
        dest="ppo_initializer",
        type=Path,
        default=DEFAULT_PPO_INIT,
        help="PPO checkpoint to compare with V3a (legacy initializer name retained as an alias)",
    )
    parser.add_argument(
        "--ppo-candidate-id",
        default="ppo_initializer",
        help="Report label for --ppo-initializer (use a candidate ID for final PPO gates)",
    )
    parser.add_argument(
        "--preview-mode",
        choices=("coverage", "model"),
        default="coverage",
        help="Coverage is a battle-policy diagnostic; model binds the production preview stack",
    )
    parser.add_argument(
        "--production-preview-model",
        type=Path,
        default=DEFAULT_PRODUCTION_PREVIEW,
        help="Exact preview checkpoint used when --preview-mode model",
    )
    parser.add_argument("--typed-vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--probe-manifest", type=Path, default=DEFAULT_PROBE_MANIFEST)
    parser.add_argument("--probe-report", type=Path, default=DEFAULT_PROBE_REPORT)
    parser.add_argument("--probe-raw-logs", type=Path, default=DEFAULT_PROBE_RAW_LOGS)
    parser.add_argument("--probe-source", default=DEFAULT_PROBE_SOURCE)
    parser.add_argument("--probe-count", type=int, default=24)
    parser.add_argument(
        "--skip-probe-parity",
        action="store_true",
        help="Skip the fixed MB initializer parity diagnostic (not recommended)",
    )
    parser.add_argument("--opponents", default="v3a,max_damage,random")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--opponent-device", default="cpu")
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--max-same-turn-decisions", type=int, default=20)
    parser.add_argument("--max-seconds", type=float, default=60.0)
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=8000)
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=2000,
        help="Family-bootstrap replicates for paired baseline comparisons",
    )
    parser.add_argument("--minimum-family-delta-lower", type=float, default=0.0)
    parser.add_argument(
        "--minimum-probability-of-improvement",
        type=float,
        default=0.5,
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.corpus = _resolve(args.corpus)
    args.out = _resolve(args.out)
    args.v3a = _resolve(args.v3a)
    args.ppo_initializer = _resolve(args.ppo_initializer)
    args.production_preview_model = (
        _resolve(args.production_preview_model)
        if args.production_preview_model is not None
        else None
    )
    args.typed_vocab = _resolve(args.typed_vocab)
    args.probe_manifest = _resolve(args.probe_manifest)
    args.probe_report = _resolve(args.probe_report)
    args.probe_raw_logs = _resolve(args.probe_raw_logs)
    args.opponents = tuple(part.strip() for part in args.opponents.split(",") if part.strip())
    if not args.opponents or any(policy not in {"v3a", "max_damage", "random"} for policy in args.opponents):
        parser.error("--opponents must contain v3a, max_damage, and/or random")
    if (
        args.battles <= 0
        or args.max_turns <= 0
        or args.max_same_turn_decisions <= 0
        or args.max_seconds <= 0
        or args.bootstrap_samples <= 0
        or args.server_port <= 0
    ):
        parser.error("battle and timeout limits must be positive")
    if not 0.0 <= args.minimum_probability_of_improvement <= 1.0:
        parser.error("--minimum-probability-of-improvement must be in [0, 1]")
    if args.ppo_candidate_id == "v3a":
        parser.error("--ppo-candidate-id must not be 'v3a'")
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
            matched_orientations=args.matched_orientations,
        )
        schedule_path = args.out.with_name(args.out.stem + "_schedule.json")
        save_team_schedule(schedule, schedule_path)
    for path in (args.v3a, args.typed_vocab):
        if not path.is_file():
            parser.error(f"required file not found: {path}")
    if not args.ppo_initializer.is_file():
        parser.error(f"PPO initializer not found: {args.ppo_initializer}")
    if args.preview_mode == "model" and (
        args.production_preview_model is None
        or not args.production_preview_model.is_file()
    ):
        parser.error(
            "production preview model not found: "
            f"{args.production_preview_model}"
        )
    probes = None
    if not args.skip_probe_parity:
        if args.probe_count <= 0:
            parser.error("--probe-count must be positive")
        try:
            probes = load_validation_probes(
                report_path=args.probe_report,
                measurement_manifest=args.probe_manifest,
                raw_logs=args.probe_raw_logs,
                source_name=args.probe_source,
                count=args.probe_count,
            )
        except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
            parser.error(f"initializer parity probes unavailable: {exc}")
    output: dict[str, Any] = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "planned" if args.dry_run else "running",
        "corpus": str(args.corpus),
        "corpus_manifest_sha256": _sha256(args.corpus),
        "corpus_summary": corpus.summary(),
        "split": args.split,
        "schedule": str(schedule_path),
        "schedule_sha256": schedule.get("sha256"),
        "schedule_coverage": _schedule_coverage(schedule),
        "v3a": {"path": str(args.v3a), "sha256": _sha256(args.v3a)},
        "ppo_initializer": {"path": str(args.ppo_initializer), "sha256": _sha256(args.ppo_initializer)},
        "ppo_candidate_id": str(args.ppo_candidate_id),
        "preview": {
            "mode": args.preview_mode,
            "model": (
                str(args.production_preview_model)
                if args.production_preview_model is not None
                else None
            ),
            "model_sha256": (
                _sha256(args.production_preview_model)
                if args.production_preview_model is not None
                and args.production_preview_model.is_file()
                else None
            ),
            "production_bound": args.preview_mode == "model",
        },
        "typed_vocab": {"path": str(args.typed_vocab), "sha256": _sha256(args.typed_vocab)},
        "opponents": list(args.opponents),
        "battles": args.battles,
        "measurement_scope": "candidate-team/family/matchup macro over the materialized validation candidate surface; random is a separate diagnostic",
        "bootstrap": {
            "samples": int(args.bootstrap_samples),
            "unit": "learner_family_id",
            "note": "Point estimates and intervals are both family-macro; the candidate surface is the materialized schedule, not the entire legal action space.",
        },
        "initializer_probe_parity": {
            "enabled": probes is not None,
            "manifest": str(args.probe_manifest),
            "report": str(args.probe_report),
            "raw_logs": str(args.probe_raw_logs),
            "source": args.probe_source,
            "count": len(probes) if probes is not None else 0,
            "note": "Fixed MB probes establish static BC/PPO parity; dynamic trajectory parity is reported separately and requires matching request fingerprints.",
        },
    }
    if not args.dry_run:
        if not _server_available(args.server_host, args.server_port):
            output["status"] = "blocked_server_unavailable"
            output["blocker"] = {
                "host": args.server_host,
                "port": args.server_port,
                "message": "Start the pinned local Showdown server before running dynamic baseline battles.",
            }
        else:
            output.update(asyncio.run(_evaluate(args, schedule, probes)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "status": output["status"], "schedule": str(schedule_path)}, indent=2))
    return 0 if output["status"] in {"planned", "completed"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
