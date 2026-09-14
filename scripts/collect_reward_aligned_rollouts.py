#!/usr/bin/env python3
"""Collect family-balanced validation trajectories with exact RL rewards.

The actor is loaded from a zero-update PPO initializer whose action head is
identical to recovered V3a.  The environment captures every transition's
reward, discount, termination flags, roster provenance, and (optionally) the
observation/mask packet.  Validation families are never used for training;
this artifact is strictly for held-out critic diagnostics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import BATTLE_FORMAT  # noqa: E402
from src.doubles.rl.clean_vgc_env import CleanVGCRLEnv  # noqa: E402
from src.doubles.rl.league import LeagueManifest, PayoffTable  # noqa: E402
from src.doubles.rl.league_opponents import LeagueOpponentPool  # noqa: E402
from src.doubles.rl.ppo_compat import load_maskable_ppo  # noqa: E402
from src.doubles.rl.team_scheduler import FamilyBalancedTeamScheduler  # noqa: E402
from src.doubles.rl.transition_dataset import (  # noqa: E402
    discounted_return_to_go,
    json_safe_transition,
)
from src.doubles.teams.team_corpus import load_team_corpus  # noqa: E402


DEFAULT_CORPUS = ROOT / "teams/reg_mb_general_v2/manifest.json"
DEFAULT_LEAGUE = ROOT / "config/league/reg_mb_population_self_play_v1.json"
DEFAULT_CHECKPOINT = ROOT / "models/experiments/general_team_critic_only_v1/candidate_init.zip"
DEFAULT_VOCAB = ROOT / "config/datasets/reg_mb_typed_vocab_v2.json"
DEFAULT_OUT = ROOT / "models/experiments/general_team_reward_aligned_v1/validation_rollouts.json"


def _resolve(value: Path | str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _server_available(host: str, port: int, *, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=float(timeout)):
            return True
    except OSError:
        return False


def _points(info: dict[str, Any]) -> float:
    if info.get("battle_won"):
        return 1.0
    if info.get("battle_lost"):
        return 0.0
    return 0.5


def _annotate_returns(transitions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rewards = [float(row["reward"]) for row in transitions]
    discounts = [float(row["discount"]) for row in transitions]
    terminated = [bool(row["terminated"]) for row in transitions]
    truncated = [bool(row["truncated"]) for row in transitions]
    returns = discounted_return_to_go(
        rewards,
        discounts,
        terminated=terminated,
        truncated=truncated,
    )
    for row, value in zip(transitions, returns, strict=True):
        row["return_to_go"] = float(value)
    return transitions


def _dry_run(args: argparse.Namespace, corpus: Any, league: LeagueManifest) -> dict[str, Any]:
    scheduler = FamilyBalancedTeamScheduler(
        corpus,
        split=args.split,
        seed=args.seed,
        avoid_same_family=True,
    )
    assignments = [scheduler.next_assignment() for _ in range(args.battles)]
    return {
        "schema_version": 1,
        "status": "planned",
        "battles_per_policy": args.battles,
        "opponent_policy_ids": list(args.opponent_ids),
        "assignments_per_policy": len(assignments),
        "families_per_policy": len({a.learner.family_id for a in assignments}),
        "orientation_counts_per_policy": scheduler.orientation_counts,
        "learner_family_orientation_counts_per_policy": scheduler.family_orientation_counts,
        "league_member_kinds": {member.member_id: member.kind for member in league.members},
        "reward_label": "exact environment transition reward and per-transition discount; return_to_go is computed backward",
        "note": "Dry-run validates schedule construction but does not create a Showdown-backed environment.",
    }


def collect(args: argparse.Namespace, corpus: Any, league: LeagueManifest) -> dict[str, Any]:
    scheduler = FamilyBalancedTeamScheduler(
        corpus,
        split=args.split,
        seed=args.seed,
        avoid_same_family=True,
    )
    first = scheduler.next_assignment()
    scheduler.reset()
    pool = LeagueOpponentPool(
        league,
        PayoffTable(),
        candidate_id="reward_aligned_collector",
        battle_format=BATTLE_FORMAT,
        device=args.opponent_device,
        seed=args.seed,
        agent_team=first.learner_team,
        preview_mode=args.preview_mode,
        max_battle_turns=args.max_turns,
        max_same_turn_decisions=args.max_same_turn_decisions,
    )
    model = load_maskable_ppo(args.checkpoint, device=args.device)
    env = CleanVGCRLEnv(
        battle_format=BATTLE_FORMAT,
        device=args.device,
        league_opponents=pool,
        fixed_opponent_id=args.opponent_ids[0],
        model_path=args.v3a_model,
        max_battle_turns=args.max_turns,
        max_same_turn_decisions=args.max_same_turn_decisions,
        preview_mode=args.preview_mode,
        agent_team=first.learner_team,
        reward_mode=args.reward_mode,
        reward_gamma=args.reward_gamma,
        cycle_penalty=args.cycle_penalty,
        cycle_window=args.cycle_window,
        timeout_penalty=args.timeout_penalty,
        capture_transitions=True,
        capture_transition_observations=True,
        team_scheduler=scheduler,
        learner_policy_id=args.learner_policy_id,
        learner_policy_kind="ppo_initializer",
    )
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    policy_counts: Counter[str] = Counter()
    model.policy.set_training_mode(False)
    try:
        for policy_id in args.opponent_ids:
            env.set_fixed_opponent(policy_id)
            for local_index in range(args.battles):
                schedule_index = len(rows)
                try:
                    obs, reset_info = env.reset()
                    mask = np.asarray(env.action_masks(), dtype=bool)
                    done = False
                    decisions = 0
                    final_info: dict[str, Any] = dict(reset_info)
                    while not done and decisions < args.max_decisions:
                        action, _ = model.predict(
                            np.asarray(obs, dtype=np.float32),
                            deterministic=True,
                            action_masks=mask,
                        )
                        obs, _reward, terminated, truncated, final_info = env.step(action)
                        decisions += 1
                        done = bool(terminated or truncated)
                        mask = np.asarray(env.action_masks(), dtype=bool)
                    censored = not done
                    transitions = env.pop_episode_transitions()
                    if censored:
                        # Keep the exact observed rewards, but do not create a
                        # synthetic terminal label for an incomplete trajectory.
                        errors.append(
                            f"episode {schedule_index}: decision cap reached ({args.max_decisions})"
                        )
                    else:
                        _annotate_returns(transitions)
                    info = dict(final_info)
                    assignment = info.get("team_assignment") or reset_info.get("team_assignment")
                    rows.append(
                        {
                            "schedule_index": schedule_index,
                            "policy_id": policy_id,
                            "local_index": local_index,
                            "decisions": decisions,
                            "done": done,
                            "censored": censored,
                            "outcome": (
                                "win"
                                if info.get("battle_won")
                                else "loss"
                                if info.get("battle_lost")
                                else "draw"
                            ),
                            "points": _points(info),
                            "team_assignment": assignment,
                            "reward_contract": info.get("reward_contract"),
                            "reward_contract_hash": info.get("reward_contract_hash"),
                            "transition_contract_hash": info.get("transition_contract_hash"),
                            "rollout_seed": info.get("rollout_seed"),
                            "rollout_seed_applied": info.get("rollout_seed_applied"),
                            "seed_control": info.get("seed_control"),
                            "terminated": bool(info.get("terminated", done and not censored)),
                            "truncated": bool(info.get("truncated", censored)),
                            "transition_count": len(transitions),
                            "transitions": json_safe_transition(transitions),
                        }
                    )
                    policy_counts[policy_id] += 1
                    print(
                        f"[{policy_id}] {local_index + 1}/{args.battles} "
                        f"{rows[-1]['outcome']} ({rows[-1]['decisions']} decisions)",
                        flush=True,
                    )
                except Exception as exc:  # pragma: no cover - live server failure path
                    errors.append(f"episode {schedule_index}: {type(exc).__name__}: {exc}")
                    rows.append(
                        {
                            "schedule_index": schedule_index,
                            "policy_id": policy_id,
                            "local_index": local_index,
                            "status": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
    finally:
        env.close()
    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed" if not errors else "completed_with_errors",
        "corpus": str(args.corpus),
        "corpus_manifest_sha256": _sha256(args.corpus),
        "league": str(args.league),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": _sha256(args.checkpoint),
        "v3a_model": str(args.v3a_model),
        "v3a_model_sha256": _sha256(args.v3a_model),
        "split": args.split,
        "seed": args.seed,
        "battles_per_policy": args.battles,
        "opponent_policy_ids": list(args.opponent_ids),
        "policy_counts": dict(policy_counts),
        "schedule_orientation_counts": scheduler.orientation_counts,
        "schedule_learner_family_orientation_counts": scheduler.family_orientation_counts,
        "reward_contract": rows[0].get("reward_contract") if rows else None,
        "reward_contract_hash": rows[0].get("reward_contract_hash") if rows else None,
        "transition_contract_hash": rows[0].get("transition_contract_hash") if rows else None,
        "reward_label": "exact CleanVGCRLEnv transition reward; return_to_go = reward + discount * next return",
        "primary_opponents_exclude_random": True,
        "errors": errors,
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--league", type=Path, default=DEFAULT_LEAGUE)
    parser.add_argument("--split", choices=("train", "validation", "holdout"), default="validation")
    parser.add_argument(
        "--battles",
        type=int,
        default=84,
        help="Assignments per substantive opponent policy (84 covers all validation families twice)",
    )
    parser.add_argument("--seed", type=int, default=20260830)
    parser.add_argument(
        "--opponent-ids",
        default="bc_v3a_parent,max_damage_pool",
        help="Comma-separated substantive league member IDs; random is rejected",
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--v3a-model", type=Path, default=ROOT / "models/experiments/bc_reg_mb_policy_v3a_pos_w1_5_typed_recovered.pt")
    parser.add_argument("--typed-vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--opponent-device", default="cpu")
    parser.add_argument("--preview-mode", choices=("coverage", "fixed", "model"), default="coverage")
    parser.add_argument("--reward-mode", choices=("legacy_dense", "terminal_potential"), default="legacy_dense")
    parser.add_argument("--reward-gamma", type=float, default=0.99)
    parser.add_argument("--cycle-penalty", type=float, default=0.0)
    parser.add_argument("--cycle-window", type=int, default=4)
    parser.add_argument("--timeout-penalty", type=float, default=0.0)
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--max-same-turn-decisions", type=int, default=20)
    parser.add_argument("--max-decisions", type=int, default=512)
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=8000)
    parser.add_argument("--learner-policy-id", default="v3a_frozen_actor")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.corpus = _resolve(args.corpus)
    args.league = _resolve(args.league)
    args.checkpoint = _resolve(args.checkpoint)
    args.v3a_model = _resolve(args.v3a_model)
    args.typed_vocab = _resolve(args.typed_vocab)
    args.out = _resolve(args.out)
    args.opponent_ids = tuple(part.strip() for part in args.opponent_ids.split(",") if part.strip())
    if not args.opponent_ids or "random_pool_guardrail" in args.opponent_ids:
        parser.error("--opponent-ids must contain substantive policies and exclude random_pool_guardrail")
    if args.battles <= 0 or args.max_turns <= 0 or args.max_same_turn_decisions <= 0 or args.max_decisions <= 0:
        parser.error("battle and decision limits must be positive")
    if not 0.0 < args.reward_gamma <= 1.0:
        parser.error("--reward-gamma must be in (0, 1]")
    if args.cycle_penalty < 0 or args.timeout_penalty > 0:
        parser.error("cycle penalty must be non-negative and timeout penalty non-positive")
    if not args.corpus.is_file() or not args.league.is_file() or not args.checkpoint.is_file() or not args.v3a_model.is_file() or not args.typed_vocab.is_file():
        parser.error("corpus, league, checkpoints, and typed vocabulary must exist")
    import os

    os.environ["POKEMON_TYPED_VOCAB"] = str(args.typed_vocab)
    os.environ["POKEMON_MECHANICS_ENCODING"] = "1"
    corpus = load_team_corpus(args.corpus, require_nonempty=True, require_showdown_verified=True)
    league = LeagueManifest.load(args.league)
    for policy_id in args.opponent_ids:
        member = league.member(policy_id)
        if member.kind not in {"bc", "max_damage", "ppo"} or member.kind == "random":
            parser.error(f"opponent {policy_id!r} is not a substantive policy")
    if args.dry_run:
        result = _dry_run(args, corpus, league)
    else:
        if not _server_available(args.server_host, args.server_port):
            parser.error("local Showdown server is unavailable; start the pinned server before collection")
        result = collect(args, corpus, league)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "status": result["status"], "errors": len(result.get("errors", []))}, indent=2))
    return 0 if result["status"] in {"planned", "completed"} else 2


if __name__ == "__main__":
    raise SystemExit(main())

