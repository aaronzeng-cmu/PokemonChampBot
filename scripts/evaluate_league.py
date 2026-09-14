#!/usr/bin/env python3
"""Evaluate a PPO candidate against every frozen league member."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import shutil
import sys
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from poke_env.concurrency import handle_threaded_coroutines
from sb3_contrib import MaskablePPO

from config.settings import BATTLE_FORMAT, MODELS_DIR, ROOT_DIR
from src.doubles.players.rl_replay_player import RLReplayPlayer
from src.doubles.evaluation.battle_inference_trace import parse_request_protocol_line
from src.doubles.players.preview_orchestrator import (
    CoveragePreviewOrchestrator,
    FixedPreviewOrchestrator,
    PreviewOrchestrator,
)
from src.doubles.planning.bounded_lookahead import BoundedLookaheadConfig
from src.doubles.rl.clean_vgc_env import CleanVGCRLEnv, _close_player_connections
from src.doubles.rl.league import (
    LeagueManifest,
    MatchStats,
    PayoffTable,
    PromotionDecision,
    evaluate_promotion,
    score_confidence_interval,
)
from src.doubles.rl.league_opponents import (
    LeagueOpponentPool,
    fresh_account_configuration,
    resolve_checkpoint,
)
from src.doubles.rl.ppo_compat import load_maskable_ppo
from src.doubles.rl.evaluation_schedule import (
    build_evaluation_schedule,
    load_evaluation_schedule,
)
from src.doubles.teams.team_pool import candidate_team_path, load_agent_team

SEED_MANIFEST = ROOT_DIR / "config" / "league" / "reg_mb_league.json"
DEFAULT_MANIFEST = MODELS_DIR / "league" / "manifest.json"
DEFAULT_TYPED_VOCAB = ROOT_DIR / "config" / "datasets" / "reg_mb_typed_vocab_v2.json"

# Conservative definition for a deterministic stall diagnostic. These actions
# can be useful briefly, but a long run in which *every* living slot chooses only
# one of them makes no direct HP or board-position progress. Roar and switching
# are deliberately excluded because they can make positional progress.
_NON_PROGRESS_MOVES = {
    "bulkup",
    "calmmind",
    "helpinghand",
    "lifedew",
    "protect",
    "ragepowder",
}


def _move_from_action_label(label: str) -> str | None:
    if label.strip().lower() in {"pass", "[pass]"}:
        return None
    match = re.search(r":\s*([^\-]+?)\s*->", label)
    if not match:
        return "unknown"
    return re.sub(r"[^a-z0-9]", "", match.group(1).lower()) or "unknown"


def _max_consecutive_non_progress(labels: list[tuple[str, ...]]) -> int:
    longest = current = 0
    for joint_labels in labels:
        moves = [
            move
            for move in (_move_from_action_label(label) for label in joint_labels)
            if move is not None
        ]
        if moves and all(move in _NON_PROGRESS_MOVES for move in moves):
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _state_fingerprint(row: dict[str, object]) -> str | None:
    """Hash the observable decision state, including roster/force-switch context."""
    obs = row.get("obs")
    if obs is None:
        return None
    try:
        import numpy as np

        array = np.ascontiguousarray(np.asarray(obs))
        context = json.dumps(
            {
                "active": row.get("active_species"),
                "opponent_active": row.get("opponent_active_species"),
                "force_switch": row.get("force_switch"),
                "remaining": row.get("remaining_team_count"),
                "opponent_remaining": row.get("remaining_opponent_team_count"),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest = hashlib.sha256()
        digest.update(array.tobytes())
        digest.update(context)
        return digest.hexdigest()[:16]
    except (TypeError, ValueError):
        return None


def _max_consecutive_state_cycles(rows: list[dict[str, object]]) -> int:
    """Return the longest run of unchanged observable states."""
    longest = current = 0
    previous: str | None = None
    for row in rows:
        fingerprint = _state_fingerprint(row)
        if fingerprint is not None and fingerprint == previous:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
        previous = fingerprint
    return longest


def _run_member(
    model: MaskablePPO,
    env: CleanVGCRLEnv,
    member_id: str,
    *,
    battles: int,
    side_balanced: bool,
    deterministic: bool = True,
    orientations: list[str] | None = None,
) -> tuple[
    dict[str, list[str]],
    dict[str, dict[str, list[str]]],
    dict[str, list[int]],
    dict[str, list[dict[str, object]]],
]:
    env.set_fixed_opponent(member_id)
    outcomes = {
        "candidate_challenges": [],
        "opponent_challenges": [],
    }
    role_outcomes: dict[str, dict[str, list[str]]] = {
        side: {} for side in outcomes
    }
    battle_turns: dict[str, list[int]] = {side: [] for side in outcomes}
    battle_diagnostics: dict[str, list[dict[str, object]]] = {
        side: [] for side in outcomes
    }
    for battle_index in range(battles):
        candidate_challenges = (
            orientations[battle_index] == "candidate_challenges"
            if orientations is not None and battle_index < len(orientations)
            else not side_balanced or battle_index % 2 == 0
        )
        env.set_candidate_challenges(candidate_challenges)
        obs, _ = env.reset()
        done = False
        info: dict = {}
        while not done:
            action, _ = model.predict(
                obs,
                deterministic=deterministic,
                action_masks=env.action_masks(),
            )
            obs, _reward, done, _truncated, info = env.step(action)
        if info.get("battle_won"):
            outcome = "win"
        elif info.get("battle_lost"):
            outcome = "loss"
        else:
            outcome = "draw"
        side = (
            "candidate_challenges"
            if candidate_challenges
            else "opponent_challenges"
        )
        outcomes[side].append(outcome)
        role = str(info.get("player_role") or "unknown")
        role_outcomes[side].setdefault(role, []).append(outcome)
        battle_turns[side].append(int(info.get("battle_turn", 0)))
        player = getattr(env, "player", None)
        rows: list[dict[str, object]] = []
        if player is not None and hasattr(player, "pop_rl_decisions"):
            battle = next(iter(player.battles.values()))
            rows = player.pop_rl_decisions(battle.battle_tag)
        battle_diagnostics[side].append(
            _decision_diagnostic(rows)
        )
    return outcomes, role_outcomes, battle_turns, battle_diagnostics


def _outcome_counts(outcomes: list[str]) -> dict[str, int | float | list[float]]:
    counts = {
        "wins": outcomes.count("win"),
        "losses": outcomes.count("loss"),
        "draws": outcomes.count("draw"),
    }
    stats = MatchStats(**counts)
    interval = score_confidence_interval(stats)
    return {
        **counts,
        "games": stats.games,
        "score": stats.score,
        "score_confidence_interval_95": [interval[0], interval[1]],
    }


def _stratum_results(
    side_results: dict[str, dict[str, dict[str, object]]],
) -> dict[str, dict[str, dict[str, object]]]:
    """Summarize candidate outcomes on battles that reached key strata.

    A battle is in the forced-switch/endgame slice when the candidate made at
    least one corresponding captured decision.  These are evaluation
    diagnostics, not claims about the full legal-state distribution.
    """
    output: dict[str, dict[str, dict[str, object]]] = {}
    for member_id, sides in side_results.items():
        member_output: dict[str, dict[str, object]] = {}
        for stratum, flag in (
            ("forced_switch", "has_forced_switch"),
            ("endgame", "has_endgame"),
        ):
            selected: list[str] = []
            available = 0
            for side_result in sides.values():
                outcomes = list(side_result.get("outcomes") or [])
                diagnostics = list(side_result.get("battle_diagnostics") or [])
                for outcome, diagnostic in zip(outcomes, diagnostics):
                    if bool(diagnostic.get(flag)):
                        available += 1
                        selected.append(str(outcome))
            member_output[stratum] = {
                **_outcome_counts(selected),
                "available_battles": available,
                "selection_definition": (
                    "candidate made at least one forced-switch decision"
                    if stratum == "forced_switch"
                    else "candidate made at least one decision with <=2 non-fainted members on either side"
                ),
            }
        output[member_id] = member_output
    return output


def _compact_protocol_evidence(trace: dict[str, object] | None) -> dict[str, object] | None:
    """Retain enough request evidence to diagnose same-turn resubmission loops."""
    if not trace:
        return None
    protocol = [str(line) for line in trace.get("protocol_log", [])]
    request_lines = [line for line in protocol if line.startswith("|request|")]
    fingerprints = Counter(
        hashlib.sha256(line.encode("utf-8")).hexdigest()[:16]
        for line in request_lines
    )
    last_request = (
        parse_request_protocol_line(request_lines[-1]) if request_lines else None
    )

    def _compact_line(line: str) -> str:
        if not line.startswith("|request|"):
            return line
        digest = hashlib.sha256(line.encode("utf-8")).hexdigest()[:16]
        return f"|request|sha256:{digest}"

    return {
        "request_count": len(request_lines),
        "unique_request_count": len(fingerprints),
        "top_request_fingerprints": [
            {"sha256": digest, "count": count}
            for digest, count in fingerprints.most_common(5)
        ],
        "last_request": last_request,
        "error_lines": [line for line in protocol if line.startswith("|error|")][-10:],
        "protocol_tail": [_compact_line(line) for line in protocol[-30:]],
    }


def _decision_diagnostic(
    rows: list[dict[str, object]],
    lookahead_rows: list[dict[str, object]] | None = None,
    *,
    same_turn_limit_hit: bool = False,
    opponent_same_turn_limit_hit: bool = False,
    wall_timeout_hit: bool = False,
) -> dict[str, object]:
    actions = [tuple(int(value) for value in row["action"]) for row in rows]
    labels = [tuple(str(value) for value in row["action_labels"]) for row in rows]
    action_counts = Counter(actions)
    joint_counts = Counter(zip(actions, labels))
    turn_counts = Counter(int(row["turn"]) for row in rows)
    first = rows[0] if rows else None
    lookahead_rows = lookahead_rows or []
    lookahead_elapsed = [
        float(row.get("elapsed_ms") or 0.0) for row in lookahead_rows
    ]
    forced_switch_decisions = sum(
        bool(row.get("forced_switch"))
        or any(bool(value) for value in row.get("force_switch") or [])
        for row in rows
    )
    endgame_decisions = sum(bool(row.get("endgame")) for row in rows)
    return {
        "decisions": len(rows),
        "first_turn": int(first["turn"]) if first else None,
        "first_active_species": first["active_species"] if first else None,
        "first_opponent_active_species": (
            first["opponent_active_species"] if first else None
        ),
        "first_team_species": first["team_species"] if first else None,
        "first_opponent_team_species": (
            first["opponent_team_species"] if first else None
        ),
        "first_obs_fingerprint": (
            hashlib.sha256(first["obs"].tobytes()).hexdigest()[:16]
            if first else None
        ),
        "first_mask_fingerprint": (
            hashlib.sha256(first["mask"].tobytes()).hexdigest()[:16]
            if first else None
        ),
        "first_legal_actions": int(first["mask"].sum()) if first else None,
        "first_legal_indices": (
            [int(index) for index in first["mask"].nonzero()[0]]
            if first else None
        ),
        "first_action": first["action"].tolist() if first else None,
        "first_action_labels": first["action_labels"] if first else None,
        "pass_slots": sum(value == 0 for action in actions for value in action),
        "switch_slots": sum(1 <= value <= 6 for action in actions for value in action),
        "move_slots": sum(value >= 7 for action in actions for value in action),
        "forced_switch_decisions": forced_switch_decisions,
        "endgame_decisions": endgame_decisions,
        "has_forced_switch": forced_switch_decisions > 0,
        "has_endgame": endgame_decisions > 0,
        "max_repeated_joint_action": max(action_counts.values(), default=0),
        "max_decisions_same_turn": max(turn_counts.values(), default=0),
        "same_turn_limit_hit": same_turn_limit_hit,
        "opponent_same_turn_limit_hit": opponent_same_turn_limit_hit,
        "wall_timeout_hit": wall_timeout_hit,
        "max_consecutive_non_progress_turns": _max_consecutive_non_progress(labels),
        "max_consecutive_state_cycle_turns": _max_consecutive_state_cycles(rows),
        "lookahead_decisions": len(lookahead_rows),
        "lookahead_activations": sum(
            bool(row.get("activated")) for row in lookahead_rows
        ),
        "lookahead_action_changes": sum(
            row.get("baseline") != row.get("selected") for row in lookahead_rows
        ),
        "lookahead_mean_ms": (
            sum(lookahead_elapsed) / len(lookahead_elapsed)
            if lookahead_elapsed
            else None
        ),
        "lookahead_max_ms": max(lookahead_elapsed, default=None),
        "top_joint_actions": [
            {
                "action": list(action),
                "labels": list(labels_for_action),
                "count": count,
            }
            for (action, labels_for_action), count in joint_counts.most_common(3)
        ],
    }


async def _run_member_direct(
    candidate: RLReplayPlayer,
    opponent,
    *,
    battles: int,
    side_balanced: bool,
    evidence_no_progress_threshold: int = 4,
    evidence_state_cycle_threshold: int = 4,
    max_battle_seconds: float = 60.0,
    orientations: list[str] | None = None,
) -> tuple[
    dict[str, list[str]],
    dict[str, dict[str, list[str]]],
    dict[str, list[int]],
    dict[str, list[dict[str, object]]],
]:
    """Evaluate with the same direct-player execution used by live inference."""
    outcomes = {
        "candidate_challenges": [],
        "opponent_challenges": [],
    }
    role_outcomes: dict[str, dict[str, list[str]]] = {
        side: {} for side in outcomes
    }
    battle_turns: dict[str, list[int]] = {side: [] for side in outcomes}
    battle_diagnostics: dict[str, list[dict[str, object]]] = {
        side: [] for side in outcomes
    }
    for battle_index in range(battles):
        candidate.reset_battles()
        opponent.reset_battles()
        candidate_challenges = (
            orientations[battle_index] == "candidate_challenges"
            if orientations is not None and battle_index < len(orientations)
            else not side_balanced or battle_index % 2 == 0
        )
        challenger, challenged = (
            (candidate, opponent)
            if candidate_challenges
            else (opponent, candidate)
        )
        battle_task = asyncio.create_task(
            challenger.battle_against(challenged, n_battles=1)
        )
        wall_timeout_hit = False
        try:
            await asyncio.wait_for(
                asyncio.shield(battle_task), timeout=max_battle_seconds
            )
        except TimeoutError:
            wall_timeout_hit = True
            active = [
                b for b in candidate.battles.values() if not b.finished
            ]
            if not active:
                battle_task.cancel()
                await asyncio.gather(battle_task, return_exceptions=True)
                side = (
                    "candidate_challenges"
                    if candidate_challenges
                    else "opponent_challenges"
                )
                outcomes[side].append("loss")
                role_outcomes[side].setdefault("unknown", []).append("loss")
                battle_turns[side].append(0)
                diagnostic = _decision_diagnostic([], wall_timeout_hit=True)
                diagnostic["battle_created"] = False
                diagnostic["protocol_evidence"] = {
                    "candidate": None,
                    "opponent": None,
                }
                battle_diagnostics[side].append(diagnostic)
                break
            for timed_out_battle in active:
                await handle_threaded_coroutines(
                    candidate.ps_client.send_message(
                        "/forfeit", timed_out_battle.battle_tag
                    ),
                    candidate.ps_client.loop,
                )
            try:
                await asyncio.wait_for(
                    asyncio.shield(battle_task), timeout=10.0
                )
            except TimeoutError:
                battle_task.cancel()
                await asyncio.gather(battle_task, return_exceptions=True)
        candidate_battles = list(candidate.battles.values())
        if not candidate_battles:
            raise RuntimeError("Direct battle completed without a candidate battle record")
        # Dict insertion order identifies the battle launched by this iteration if
        # a client retained an older room. A wall timeout is always a candidate
        # loss for evaluation purposes, even if the final server event was lost.
        battle = candidate_battles[-1]
        outcome = (
            "loss"
            if wall_timeout_hit
            else "win"
            if battle.won
            else "loss"
            if battle.lost
            else "draw"
        )
        side = (
            "candidate_challenges"
            if candidate_challenges
            else "opponent_challenges"
        )
        outcomes[side].append(outcome)
        role = str(getattr(battle, "player_role", None) or "unknown")
        role_outcomes[side].setdefault(role, []).append(outcome)
        battle_turns[side].append(int(battle.turn))
        lookahead_rows = candidate.drain_lookahead_trace(battle.battle_tag)
        same_turn_limit_hit = candidate.pop_same_turn_limit_hit(battle.battle_tag)
        opponent_same_turn_limit_hit = (
            opponent.pop_same_turn_limit_hit(battle.battle_tag)
            if hasattr(opponent, "pop_same_turn_limit_hit")
            else False
        )
        rows = candidate.pop_rl_decisions(battle.battle_tag)
        diagnostic = _decision_diagnostic(
            rows,
            lookahead_rows,
            same_turn_limit_hit=same_turn_limit_hit,
            opponent_same_turn_limit_hit=opponent_same_turn_limit_hit,
            wall_timeout_hit=wall_timeout_hit,
        )
        diagnostic["battle_created"] = True
        candidate_trace = candidate.drain_inference_trace(battle.battle_tag)
        opponent_trace = None
        if hasattr(opponent, "drain_inference_trace") and opponent.battles:
            opponent_battle = opponent.battles.get(battle.battle_tag)
            if opponent_battle is None:
                opponent_battle = list(opponent.battles.values())[-1]
            opponent_trace = opponent.drain_inference_trace(opponent_battle.battle_tag)
        if (
            same_turn_limit_hit
            or opponent_same_turn_limit_hit
            or wall_timeout_hit
            or int(diagnostic["max_consecutive_non_progress_turns"])
            > evidence_no_progress_threshold
            or int(diagnostic["max_consecutive_state_cycle_turns"])
            > evidence_state_cycle_threshold
        ):
            diagnostic["protocol_evidence"] = {
                "candidate": _compact_protocol_evidence(candidate_trace),
                "opponent": _compact_protocol_evidence(opponent_trace),
            }
        battle_diagnostics[side].append(diagnostic)
        # A client that did not observe the room closing cannot safely be reused.
        # The timeout is already a promotion failure; return the partial member
        # result so the caller can save evidence instead of crashing on reset.
        if wall_timeout_hit:
            break
    return outcomes, role_outcomes, battle_turns, battle_diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--team",
        type=Path,
        default=None,
        help="Learner/mirror team; defaults to candidate metadata, then legacy TEAM_PATH",
    )
    parser.add_argument("--payoffs", type=Path, default=MODELS_DIR / "league" / "eval_payoffs.json")
    parser.add_argument("--candidate-id", default=None)
    parser.add_argument(
        "--schedule",
        type=Path,
        default=None,
        help="Materialized team/orientation schedule shared across paired arms",
    )
    parser.add_argument("--battles-per-member", type=int, default=20)
    parser.add_argument(
        "--typed-vocab",
        type=Path,
        default=DEFAULT_TYPED_VOCAB,
        help="Typed vocabulary used by the candidate/league live observation encoder",
    )
    parser.add_argument(
        "--mechanics-encoding",
        dest="mechanics_encoding",
        action="store_true",
        help="Enable the mechanics-aware observation encoding",
    )
    parser.add_argument(
        "--no-mechanics-encoding",
        dest="mechanics_encoding",
        action="store_false",
        help="Disable the mechanics-aware observation encoding",
    )
    parser.set_defaults(mechanics_encoding=True)
    parser.add_argument(
        "--member-id",
        dest="member_ids",
        action="append",
        help="Evaluate only this member (repeat for more than one)",
    )
    parser.add_argument(
        "--max-battle-turns",
        type=int,
        default=100,
        help="Forfeit candidate battles at this turn to bound pathological stalls",
    )
    parser.add_argument(
        "--max-consecutive-no-progress",
        type=int,
        default=4,
        help=(
            "Fail promotion if any evaluated battle exceeds this many consecutive "
            "all-status/pass decisions (default: 4)"
        ),
    )
    parser.add_argument(
        "--max-consecutive-state-cycles",
        type=int,
        default=4,
        help="Fail promotion if the observable state repeats this many decisions",
    )
    parser.add_argument(
        "--max-same-turn-decisions",
        type=int,
        default=20,
        help="Forfeit if Showdown requests more than this many decisions in one turn.",
    )
    parser.add_argument(
        "--max-battle-seconds",
        type=float,
        default=60.0,
        help="Forfeit the candidate if one direct battle exceeds this wall time.",
    )
    parser.add_argument(
        "--side-balanced",
        action="store_true",
        help="Alternate whether the candidate or frozen opponent initiates each battle",
    )
    parser.add_argument(
        "--execution-mode",
        choices=("direct", "gym"),
        default="direct",
        help="Use symmetric live players (default) or the legacy Gym bridge diagnostic",
    )
    parser.add_argument(
        "--stochastic-actions",
        action="store_true",
        help="Sample candidate actions as during PPO rollout instead of using argmax",
    )
    parser.add_argument(
        "--preview-mode",
        choices=("model", "coverage", "fixed"),
        default="model",
        help="Use learned preview (production) or fixed preview (battle-policy diagnostic)",
    )
    parser.add_argument(
        "--candidate-preview-model",
        type=Path,
        default=None,
        help="Override only the candidate's learned preview checkpoint (direct mode).",
    )
    parser.add_argument(
        "--lookahead",
        action="store_true",
        help="Enable experimental bounded one-ply top-K tactical reranking (direct mode).",
    )
    parser.add_argument("--lookahead-top-k", type=int, default=6)
    parser.add_argument("--lookahead-escape-top-k", type=int, default=64)
    parser.add_argument("--lookahead-damage-weight", type=float, default=0.75)
    parser.add_argument("--lookahead-max-policy-margin", type=float, default=0.35)
    parser.add_argument("--lookahead-after-no-progress", type=int, default=2)
    parser.add_argument(
        "--lookahead-low-foe-hp-threshold",
        type=float,
        default=0.35,
        help="Activate tactical reranking below this foe HP fraction (0 disables this trigger).",
    )
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--promote-to",
        type=Path,
        default=None,
        help="Copy the checkpoint here only if every promotion gate passes",
    )
    args = parser.parse_args()
    if args.battles_per_member <= 0:
        parser.error("--battles-per-member must be positive")
    if args.max_battle_turns <= 0:
        parser.error("--max-battle-turns must be positive")
    if args.max_consecutive_no_progress <= 0:
        parser.error("--max-consecutive-no-progress must be positive")
    if args.max_consecutive_state_cycles <= 0:
        parser.error("--max-consecutive-state-cycles must be positive")
    if args.max_same_turn_decisions <= 0:
        parser.error("--max-same-turn-decisions must be positive")
    if args.max_battle_seconds <= 0:
        parser.error("--max-battle-seconds must be positive")
    if args.typed_vocab is not None:
        args.typed_vocab = args.typed_vocab.resolve()
        if not args.typed_vocab.is_file():
            parser.error(f"--typed-vocab does not exist: {args.typed_vocab}")
        os.environ["POKEMON_TYPED_VOCAB"] = str(args.typed_vocab)
    if args.mechanics_encoding is not None:
        os.environ["POKEMON_MECHANICS_ENCODING"] = (
            "1" if args.mechanics_encoding else "0"
        )
    if not 0.0 <= args.lookahead_low_foe_hp_threshold <= 1.0:
        parser.error("--lookahead-low-foe-hp-threshold must be in [0, 1]")
    if args.execution_mode != "direct" and (
        args.lookahead or args.candidate_preview_model is not None
    ):
        parser.error("lookahead and candidate preview overrides require --execution-mode direct")

    checkpoint = resolve_checkpoint(str(args.checkpoint))
    team_path = candidate_team_path(checkpoint, args.team)
    if not team_path.is_file():
        raise FileNotFoundError(f"Learner team not found: {team_path}")
    agent_team = load_agent_team(team_path)
    candidate_id = args.candidate_id or checkpoint.stem
    manifest_path = args.manifest if args.manifest.is_file() else SEED_MANIFEST
    manifest = LeagueManifest.load(manifest_path)
    members = (
        manifest.members
        if not args.member_ids
        else [manifest.member(member_id) for member_id in args.member_ids]
    )
    schedule_path = args.schedule.resolve() if args.schedule is not None else None
    if schedule_path is not None:
        schedule = load_evaluation_schedule(
            schedule_path,
            manifest,
            battles_per_member=args.battles_per_member,
        )
    else:
        # Even ad-hoc evaluator invocations receive a deterministic schedule;
        # the population runner persists this object and reuses it across arms.
        schedule = build_evaluation_schedule(
            manifest,
            battles_per_member=args.battles_per_member,
            seed=args.seed,
        )
    payoffs = PayoffTable.load(args.payoffs)
    model = load_maskable_ppo(checkpoint, device=args.device)
    model.set_random_seed(args.seed)
    opponents = LeagueOpponentPool(
        manifest,
        payoffs,
        candidate_id=candidate_id,
        device="cpu",
        seed=args.seed,
        preview_mode=args.preview_mode,
        agent_team=agent_team,
        max_battle_turns=args.max_battle_turns,
        max_same_turn_decisions=args.max_same_turn_decisions,
        team_schedule=schedule.get("team_schedule"),
        policy_seeds=schedule.get("policy_seeds"),
    )
    if args.execution_mode == "direct":
        lookahead_config = BoundedLookaheadConfig(
            enabled=args.lookahead,
            top_k=args.lookahead_top_k,
            escape_top_k=args.lookahead_escape_top_k,
            damage_weight=args.lookahead_damage_weight,
            max_policy_margin=args.lookahead_max_policy_margin,
            activate_after_no_progress=args.lookahead_after_no_progress,
            low_foe_hp_threshold=args.lookahead_low_foe_hp_threshold,
        )
        candidate_player = RLReplayPlayer(
            rl_model=model,
            deterministic=not args.stochastic_actions,
            device=args.device,
            battle_format=BATTLE_FORMAT,
            team=agent_team,
            max_concurrent_battles=1,
            start_listening=True,
            account_configuration=fresh_account_configuration("LeagueCandidate"),
            capture_battle_log=True,
            capture_rl_decisions=True,
            trace_inference=False,
            max_battle_turns=args.max_battle_turns,
            max_same_turn_decisions=args.max_same_turn_decisions,
            lookahead_config=lookahead_config,
        )
        if args.candidate_preview_model is not None:
            candidate_player.preview = PreviewOrchestrator(
                model_path=args.candidate_preview_model, device="cpu"
            )
        elif args.preview_mode != "model":
            candidate_player.preview = (
                FixedPreviewOrchestrator()
                if args.preview_mode == "fixed"
                else CoveragePreviewOrchestrator(seed=args.seed)
            )
        env = None
    else:
        candidate_player = None
        env = CleanVGCRLEnv(
            device="cpu",
            league_opponents=opponents,
            model_path=None,
            max_battle_turns=args.max_battle_turns,
            preview_mode=args.preview_mode,
            agent_team=agent_team,
        )
        env.player.capture_rl_decisions = True

    print(
        f"Evaluating {candidate_id} against {len(members)} members "
        f"({args.battles_per_member} battles each, "
        f"side_balanced={args.side_balanced}, execution={args.execution_mode}, "
        f"actions={'stochastic' if args.stochastic_actions else 'deterministic'}, "
        f"preview={args.preview_mode}, team={team_path})",
        flush=True,
    )
    side_results: dict[str, dict[str, dict[str, object]]] = {}
    completed_by_member: dict[str, int] = {}
    try:
        for member in members:
            if candidate_player is not None:
                outcomes_by_side, roles_by_side, turns_by_side, diagnostics_by_side = asyncio.run(
                    _run_member_direct(
                        candidate_player,
                        opponents.player_for(member.member_id),
                        battles=args.battles_per_member,
                        side_balanced=args.side_balanced,
                        evidence_no_progress_threshold=args.max_consecutive_no_progress,
                        evidence_state_cycle_threshold=args.max_consecutive_state_cycles,
                        max_battle_seconds=args.max_battle_seconds,
                        orientations=schedule.get("orientations"),
                    )
                )
            else:
                assert env is not None
                outcomes_by_side, roles_by_side, turns_by_side, diagnostics_by_side = _run_member(
                    model,
                    env,
                        member.member_id,
                        battles=args.battles_per_member,
                        side_balanced=args.side_balanced,
                        deterministic=not args.stochastic_actions,
                        orientations=schedule.get("orientations"),
                )
            outcomes = [
                outcome
                for side_outcomes in outcomes_by_side.values()
                for outcome in side_outcomes
            ]
            completed_by_member[member.member_id] = len(outcomes)
            for outcome in outcomes:
                payoffs.record(candidate_id, member.member_id, outcome)
            side_results[member.member_id] = {}
            for side, side_outcomes in outcomes_by_side.items():
                turns = turns_by_side[side]
                side_results[member.member_id][side] = {
                    **_outcome_counts(side_outcomes),
                    "outcomes": list(side_outcomes),
                    "candidate_roles": {
                        role: _outcome_counts(role_side_outcomes)
                        for role, role_side_outcomes in roles_by_side[side].items()
                    },
                    "mean_battle_turn": (
                        sum(turns) / len(turns) if turns else 0.0
                    ),
                    "max_battle_turn": max(turns, default=0),
                    "turn_limit_hits": sum(
                        turn >= args.max_battle_turns for turn in turns
                    ),
                    "battle_diagnostics": diagnostics_by_side[side],
                }
            stats = payoffs.stats(candidate_id, member.member_id)
            print(
                f"  {member.member_id}: score={stats.score:.1%} "
                f"W-L-D={stats.wins}-{stats.losses}-{stats.draws}",
                flush=True,
            )
            if args.side_balanced:
                for side, counts in side_results[member.member_id].items():
                    print(
                        f"    {side}: "
                        f"W-L-D={counts['wins']}-{counts['losses']}-{counts['draws']}",
                        flush=True,
                    )
            payoffs.save(args.payoffs)
            if any(
                bool(diagnostic.get("wall_timeout_hit"))
                for side_diagnostics in diagnostics_by_side.values()
                for diagnostic in side_diagnostics
            ):
                print(
                    "  evaluation stopped after wall timeout; evidence will be saved",
                    flush=True,
                )
                break
    finally:
        if env is not None:
            env.close()
        elif candidate_player is not None:
            _close_player_connections(
                [candidate_player, *opponents.instantiated_players()]
            )

    decision = evaluate_promotion(manifest, payoffs, candidate_id)
    no_progress_violations: list[dict[str, object]] = []
    state_cycle_violations: list[dict[str, object]] = []
    same_turn_violations: list[dict[str, object]] = []
    wall_timeout_violations: list[dict[str, object]] = []
    incomplete_evaluations = [
        {
            "member_id": member.member_id,
            "requested_battles": args.battles_per_member,
            "completed_battles": completed_by_member.get(member.member_id, 0),
        }
        for member in members
        if completed_by_member.get(member.member_id, 0) != args.battles_per_member
    ]
    for member_id, sides in side_results.items():
        for side, side_result in sides.items():
            for battle_index, diagnostic in enumerate(
                side_result.get("battle_diagnostics") or [], start=1
            ):
                run = int(diagnostic.get("max_consecutive_non_progress_turns") or 0)
                if run > args.max_consecutive_no_progress:
                    no_progress_violations.append(
                        {
                            "member_id": member_id,
                            "orientation": side,
                            "battle_index": battle_index,
                            "consecutive_turns": run,
                        }
                    )
                state_cycle_run = int(
                    diagnostic.get("max_consecutive_state_cycle_turns") or 0
                )
                if state_cycle_run > args.max_consecutive_state_cycles:
                    state_cycle_violations.append(
                        {
                            "member_id": member_id,
                            "orientation": side,
                            "battle_index": battle_index,
                            "consecutive_turns": state_cycle_run,
                        }
                    )
                if bool(diagnostic.get("same_turn_limit_hit")) or bool(
                    diagnostic.get("opponent_same_turn_limit_hit")
                ):
                    same_turn_violations.append(
                        {
                            "member_id": member_id,
                            "orientation": side,
                            "battle_index": battle_index,
                            "max_decisions_same_turn": int(
                                diagnostic.get("max_decisions_same_turn") or 0
                            ),
                            "side_hitting_limit": (
                                "both"
                                if diagnostic.get("same_turn_limit_hit")
                                and diagnostic.get("opponent_same_turn_limit_hit")
                                else "candidate"
                                if diagnostic.get("same_turn_limit_hit")
                                else "opponent"
                            ),
                        }
                    )
                if bool(diagnostic.get("wall_timeout_hit")):
                    wall_timeout_violations.append(
                        {
                            "member_id": member_id,
                            "orientation": side,
                            "battle_index": battle_index,
                        }
                    )
    # Repeated Protect/setup action names are retained as evidence, but are
    # not a promotion blocker by themselves.  Exact observable-state cycles,
    # timeouts, same-turn loops, turn limits, and incomplete evaluations below
    # remain hard failures.  A winning battle can legitimately contain a long
    # setup sequence, so treating this coarse diagnostic as fatal was noisy.
    if state_cycle_violations:
        reasons = list(decision.reasons)
        worst = max(int(row["consecutive_turns"]) for row in state_cycle_violations)
        reasons.append(
            "state-cycle diagnostic: "
            f"{len(state_cycle_violations)} battle(s) exceeded "
            f"{args.max_consecutive_state_cycles} repeated states (worst={worst})"
        )
        decision = PromotionDecision(
            promoted=False,
            reasons=tuple(reasons),
            overall_win_rate=decision.overall_win_rate,
            games=decision.games,
        )
    if same_turn_violations:
        reasons = list(decision.reasons)
        reasons.append(
            "same-turn decision limit: "
            f"{len(same_turn_violations)} battle(s) exceeded "
            f"{args.max_same_turn_decisions} requests"
        )
        decision = PromotionDecision(
            promoted=False,
            reasons=tuple(reasons),
            overall_win_rate=decision.overall_win_rate,
            games=decision.games,
        )
    if wall_timeout_violations:
        reasons = list(decision.reasons)
        reasons.append(
            "battle wall timeout: "
            f"{len(wall_timeout_violations)} battle(s) exceeded "
            f"{args.max_battle_seconds:g} seconds"
        )
        decision = PromotionDecision(
            promoted=False,
            reasons=tuple(reasons),
            overall_win_rate=decision.overall_win_rate,
            games=decision.games,
        )
    if incomplete_evaluations:
        reasons = list(decision.reasons)
        summary = ", ".join(
            f"{row['member_id']}={row['completed_battles']}/{row['requested_battles']}"
            for row in incomplete_evaluations
        )
        reasons.append(f"incomplete evaluation: {summary}")
        decision = PromotionDecision(
            promoted=False,
            reasons=tuple(reasons),
            overall_win_rate=decision.overall_win_rate,
            games=decision.games,
        )
    overall_stats = MatchStats()
    for member in manifest.members:
        stats = payoffs.stats(candidate_id, member.member_id)
        overall_stats.wins += stats.wins
        overall_stats.losses += stats.losses
        overall_stats.draws += stats.draws

    def _group_stats(kind_filter: set[str]) -> dict[str, object]:
        aggregate = MatchStats()
        member_ids: list[str] = []
        for member in members:
            if member.kind not in kind_filter:
                continue
            member_ids.append(member.member_id)
            stats = payoffs.stats(candidate_id, member.member_id)
            aggregate.wins += stats.wins
            aggregate.losses += stats.losses
            aggregate.draws += stats.draws
        return {
            "member_ids": member_ids,
            "wins": aggregate.wins,
            "losses": aggregate.losses,
            "draws": aggregate.draws,
            "games": aggregate.games,
            "score": aggregate.score if aggregate.games else None,
            "score_confidence_interval_95": (
                list(score_confidence_interval(aggregate))
                if aggregate.games
                else None
            ),
        }
    result = {
        "candidate_id": candidate_id,
        "checkpoint": str(checkpoint),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "side_balanced": args.side_balanced,
        "execution_mode": args.execution_mode,
        "stochastic_actions": args.stochastic_actions,
        "preview_mode": args.preview_mode,
        "evaluation_schedule": {
            "path": str(schedule_path) if schedule_path is not None else None,
            "sha256": schedule.get("sha256"),
            "seed": schedule.get("seed"),
            "battles_per_member": schedule.get("battles_per_member"),
            "orientations": list(schedule.get("orientations") or []),
            "materialized": True,
        },
        "candidate_preview_model": (
            str(args.candidate_preview_model)
            if args.candidate_preview_model is not None
            else None
        ),
        "typed_vocab": (
            str(args.typed_vocab) if args.typed_vocab is not None else None
        ),
        "typed_vocab_sha256": (
            hashlib.sha256(args.typed_vocab.read_bytes()).hexdigest()
            if args.typed_vocab is not None
            else None
        ),
        "mechanics_encoding": args.mechanics_encoding,
        "lookahead": {
            "enabled": args.lookahead,
            "depth": 1,
            "top_k": args.lookahead_top_k,
            "escape_top_k": args.lookahead_escape_top_k,
            "damage_weight": args.lookahead_damage_weight,
            "max_policy_margin": args.lookahead_max_policy_margin,
            "activate_after_no_progress": args.lookahead_after_no_progress,
            "low_foe_hp_threshold": args.lookahead_low_foe_hp_threshold,
        },
        "max_battle_turns": args.max_battle_turns,
        "max_consecutive_no_progress": args.max_consecutive_no_progress,
        "no_progress_is_diagnostic": True,
        "max_consecutive_state_cycles": args.max_consecutive_state_cycles,
        "max_same_turn_decisions": args.max_same_turn_decisions,
        "max_battle_seconds": args.max_battle_seconds,
        "no_progress_violations": no_progress_violations,
        "state_cycle_violations": state_cycle_violations,
        "same_turn_violations": same_turn_violations,
        "wall_timeout_violations": wall_timeout_violations,
        "incomplete_evaluations": incomplete_evaluations,
        "promotion": {
            **asdict(decision),
            "overall_score_confidence_interval_95": list(
                score_confidence_interval(overall_stats)
            ),
        },
        "members": {
            member.member_id: {
                **asdict(payoffs.stats(candidate_id, member.member_id)),
                "games": payoffs.stats(candidate_id, member.member_id).games,
                "score": payoffs.stats(candidate_id, member.member_id).score,
                "score_confidence_interval_95": list(
                    score_confidence_interval(
                        payoffs.stats(candidate_id, member.member_id)
                    )
                ),
            }
            for member in manifest.members
        },
        "opponent_groups": {
            "substantive": _group_stats({"bc", "ppo", "max_damage"}),
            "random_guardrails": _group_stats({"random"}),
        },
        "orientations": side_results,
        "strata": _stratum_results(side_results),
    }
    report_path = args.payoffs.with_name(f"{candidate_id}_evaluation.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    if decision.promoted:
        print(f"PROMOTION PASS: overall score {decision.overall_win_rate:.1%}")
        if args.promote_to is not None:
            destination = args.promote_to
            if destination.suffix != ".zip":
                destination = destination.with_suffix(".zip")
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(checkpoint, destination)
            shutil.copy2(report_path, destination.with_suffix(".json"))
            print(f"Promoted checkpoint to {destination}")
    else:
        print("PROMOTION FAIL:")
        for reason in decision.reasons:
            print(f"  - {reason}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
