#!/usr/bin/env python3
"""Run a small, no-update general-team bridge canary.

The canary exercises the real ``CleanVGCRLEnv`` reset/step path with a frozen
PPO initializer.  Its purpose is plumbing, not a strength estimate: both
rosters are replaced on every reset, policy/orientation provenance is checked,
and action packets are validated before any optimizer is involved.

The normal poke-env challenge protocol does not expose a Showdown simulator
seed.  Reports therefore bind the scheduled rollout seed to policy/preview RNG
only and explicitly mark server RNG as uncontrolled.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import BATTLE_FORMAT  # noqa: E402
from src.doubles.battle.move_order import canonical_force_switch_mask  # noqa: E402
from src.doubles.data.action_space_spec import ACTION_SIZE  # noqa: E402
from src.doubles.rl.clean_vgc_env import CleanVGCRLEnv  # noqa: E402
from src.doubles.rl.league import LeagueManifest, PayoffTable  # noqa: E402
from src.doubles.rl.league_opponents import LeagueOpponentPool  # noqa: E402
from src.doubles.rl.ppo_compat import load_maskable_ppo  # noqa: E402
from src.doubles.rl.team_scheduler import (  # noqa: E402
    FamilyBalancedTeamScheduler,
)
from src.doubles.teams.team_corpus import load_team_corpus  # noqa: E402


DEFAULT_CORPUS = ROOT / "teams/reg_mb_general_v2/manifest.json"
DEFAULT_LEAGUE = ROOT / "config/league/reg_mb_population_self_play_v1.json"
DEFAULT_CHECKPOINT = ROOT / (
    "models/experiments/population_self_play_fixed_v3a_critic_v2_terminal_10240_live_v2/"
    "fixed_v3a_critic_v2_terminal/seed_20260830/candidate_init.zip"
)
DEFAULT_OUT = ROOT / "models/experiments/general_team_bridge_canary_v1/canary.json"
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


def _packed_team(player: Any) -> str | None:
    builder = getattr(player, "_team", None)
    value = getattr(builder, "packed_team", None)
    return str(value) if value else None


def _expected_packed(team_text: str) -> str:
    from poke_env.teambuilder import Teambuilder

    return Teambuilder.join_team(Teambuilder.parse_showdown_team(team_text))


def _latest_battle(player: Any) -> Any | None:
    battles = getattr(player, "battles", {})
    return list(battles.values())[-1] if battles else None


def _dry_plan(args: argparse.Namespace, corpus: Any, league: LeagueManifest) -> dict[str, Any]:
    scheduler = FamilyBalancedTeamScheduler(
        corpus,
        split=args.split,
        seed=args.seed,
        avoid_same_family=True,
    )
    assignments = [scheduler.next_assignment() for _ in range(args.battles)]
    return {
        "status": "planned",
        "battles": args.battles,
        "split": args.split,
        "families": len({row.learner.family_id for row in assignments}),
        "orientation_counts": scheduler.orientation_counts,
        "learner_family_orientation_counts": scheduler.family_orientation_counts,
        "opponent_policy_ids": list(args.opponents),
        "league_member_kinds": {
            member.member_id: member.kind for member in league.members
        },
        "seed_control": {
            "policy_rng": True,
            "preview_rng": True,
            "showdown_rng": False,
            "mode": "policy_preview_only",
        },
        "note": "Dry-run builds the same scheduler plan but does not create a Showdown-backed CleanVGCRLEnv.",
    }


def _validate_team_binding(env: CleanVGCRLEnv, assignment: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    learner_text = Path(assignment["learner"]["file"]).read_text(encoding="utf-8").strip()
    opponent_text = Path(assignment["opponent"]["file"]).read_text(encoding="utf-8").strip()
    expected_learner = _expected_packed(learner_text)
    expected_opponent = _expected_packed(opponent_text)
    if _packed_team(env.player) != expected_learner:
        errors.append("learner update_team roster mismatch")
    if env.opponent is not None and _packed_team(env.opponent) != expected_opponent:
        errors.append("opponent update_team roster mismatch")
    return errors


def _validate_packet(env: CleanVGCRLEnv, obs: np.ndarray, mask: np.ndarray) -> list[str]:
    errors: list[str] = []
    if tuple(obs.shape) != tuple(env.observation_space.shape):
        errors.append(f"observation shape {tuple(obs.shape)} != {env.observation_space.shape}")
    if tuple(mask.shape) != (ACTION_SIZE * 2,):
        errors.append(f"action mask shape {tuple(mask.shape)} is not a two-slot mask")
    if mask.dtype != bool:
        errors.append("action mask is not boolean")
    battle = _latest_battle(env.player)
    if battle is not None and any(getattr(battle, "force_switch", []) or []):
        for pos in range(2):
            expected = canonical_force_switch_mask(battle, pos)
            actual = mask[pos * ACTION_SIZE : (pos + 1) * ACTION_SIZE]
            if not np.array_equal(expected.astype(bool), actual.astype(bool)):
                errors.append(f"force-switch mask mismatch at slot {pos}")
    return errors


def _run(args: argparse.Namespace, corpus: Any, league: LeagueManifest) -> dict[str, Any]:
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
        candidate_id="bridge_canary",
        battle_format=BATTLE_FORMAT,
        device=args.opponent_device,
        seed=args.seed,
        agent_team=first.learner_team,
        preview_mode=args.preview_mode,
        max_battle_turns=args.max_turns,
        max_same_turn_decisions=args.max_same_turn_decisions,
    )
    ppo_model = load_maskable_ppo(args.checkpoint, device=args.device)
    env = CleanVGCRLEnv(
        battle_format=BATTLE_FORMAT,
        device=args.device,
        league_opponents=pool,
        fixed_opponent_id=args.opponents[0],
        model_path=args.v3a_model,
        max_battle_turns=args.max_turns,
        max_same_turn_decisions=args.max_same_turn_decisions,
        preview_mode=args.preview_mode,
        agent_team=first.learner_team,
        reward_mode="legacy_dense",
        team_scheduler=scheduler,
        learner_policy_id="ppo_initializer",
        learner_policy_kind="ppo",
    )
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    policy_counts: Counter[str] = Counter()
    previous_learner: str | None = None
    previous_opponent: str | None = None
    try:
        for index in range(args.battles):
            policy_id = args.opponents[index % len(args.opponents)]
            env.set_fixed_opponent(policy_id)
            try:
                obs, info = env.reset()
                assignment = info.get("team_assignment")
                if not isinstance(assignment, dict):
                    errors.append(f"battle {index}: missing team_assignment provenance")
                    assignment = {}
                binding_errors = _validate_team_binding(env, assignment) if assignment else [
                    "missing assignment prevented roster validation"
                ]
                errors.extend(f"battle {index}: {error}" for error in binding_errors)
                learner_packed = _packed_team(env.player)
                opponent_packed = _packed_team(env.opponent)
                if previous_learner is not None and learner_packed == previous_learner:
                    # A repeated family/team is legal, but the scheduler should
                    # still be able to prove the second update call.  Record it
                    # as a diagnostic rather than falsely claiming a change.
                    repeated_learner = True
                else:
                    repeated_learner = False
                if previous_opponent is not None and opponent_packed == previous_opponent:
                    repeated_opponent = True
                else:
                    repeated_opponent = False
                previous_learner, previous_opponent = learner_packed, opponent_packed
                mask = np.asarray(env.action_masks(), dtype=bool)
                errors.extend(
                    f"battle {index}: {error}"
                    for error in _validate_packet(env, np.asarray(obs), mask)
                )
                decisions = 0
                done = False
                final_info: dict[str, Any] = {}
                while not done and decisions < args.max_decisions:
                    action, _ = ppo_model.predict(
                        np.asarray(obs, dtype=np.float32),
                        deterministic=True,
                        action_masks=mask,
                    )
                    obs, _reward, done, _truncated, final_info = env.step(action)
                    decisions += 1
                    mask = np.asarray(env.action_masks(), dtype=bool)
                    if not done:
                        errors.extend(
                            f"battle {index}: {error}"
                            for error in _validate_packet(env, np.asarray(obs), mask)
                        )
                cap_hit = not done
                if cap_hit:
                    errors.append(f"battle {index}: decision cap reached")
                terminal = dict(final_info or info)
                policy_counts[policy_id] += 1
                rows.append(
                    {
                        "schedule_index": index,
                        "opponent_policy_id": policy_id,
                        "decisions": decisions,
                        "done": bool(done),
                        "decision_cap_hit": cap_hit,
                        "repeated_learner_roster": repeated_learner,
                        "repeated_opponent_roster": repeated_opponent,
                        "learner_team_id": assignment.get("learner", {}).get("team_id"),
                        "opponent_team_id": assignment.get("opponent", {}).get("team_id"),
                        "learner_family_id": assignment.get("learner", {}).get("family_id"),
                        "opponent_family_id": assignment.get("opponent", {}).get("family_id"),
                        "orientation": assignment.get("orientation"),
                        "rollout_seed": assignment.get("rollout_seed"),
                        "rollout_seed_applied": terminal.get("rollout_seed_applied", info.get("rollout_seed_applied")),
                        "seed_control": terminal.get("seed_control", info.get("seed_control")),
                        "timeout": bool(terminal.get("timeout", False)),
                        "turn_limit_hit": bool(terminal.get("turn_limit_hit", False)),
                        "same_turn_limit_hit": bool(terminal.get("same_turn_limit_hit", False)),
                    }
                )
            except Exception as exc:  # noqa: BLE001 - report each reset failure
                errors.append(f"battle {index}: {type(exc).__name__}: {exc}")
    finally:
        env.close()
    return {
        "status": "completed" if not errors else "completed_with_errors",
        "battles_requested": args.battles,
        "battles_completed": len(rows),
        "policy_counts": dict(sorted(policy_counts.items())),
        "rows": rows,
        "errors": errors,
        "seed_control": {
            "policy_rng": True,
            "preview_rng": True,
            "showdown_rng": False,
            "mode": "policy_preview_only",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--split", choices=("train", "validation", "holdout"), default="validation")
    parser.add_argument("--league", type=Path, default=DEFAULT_LEAGUE)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--v3a-model", type=Path, default=ROOT / "models/experiments/bc_reg_mb_policy_v3a_pos_w1_5_typed_recovered.pt")
    parser.add_argument("--typed-vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--opponents", default="bc_v3a_parent,max_damage_pool,random_pool_guardrail")
    parser.add_argument("--battles", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260830)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--opponent-device", default="cpu")
    parser.add_argument("--preview-mode", choices=("coverage", "fixed", "model"), default="coverage")
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--max-same-turn-decisions", type=int, default=20)
    parser.add_argument("--max-decisions", type=int, default=512)
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=8000)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.corpus = _resolve(args.corpus)
    args.league = _resolve(args.league)
    args.checkpoint = _resolve(args.checkpoint)
    args.v3a_model = _resolve(args.v3a_model)
    args.typed_vocab = _resolve(args.typed_vocab)
    args.out = _resolve(args.out)
    args.opponents = tuple(part.strip() for part in args.opponents.split(",") if part.strip())
    if (
        args.battles <= 0
        or args.max_turns <= 0
        or args.max_same_turn_decisions <= 0
        or args.max_decisions <= 0
        or args.server_port <= 0
    ):
        parser.error("battle and decision limits must be positive")
    if not args.opponents:
        parser.error("--opponents must not be empty")
    corpus = load_team_corpus(args.corpus, require_nonempty=True, require_showdown_verified=True)
    league = LeagueManifest.load(args.league)
    for policy_id in args.opponents:
        league.member(policy_id)
    if args.dry_run:
        output = _dry_plan(args, corpus, league)
    elif not _server_available(args.server_host, args.server_port):
        output = {
            "status": "blocked_server_unavailable",
            "battles_requested": args.battles,
            "battles_completed": 0,
            "errors": [
                f"local Showdown server is not listening on {args.server_host}:{args.server_port}"
            ],
            "seed_control": {
                "policy_rng": True,
                "preview_rng": True,
                "showdown_rng": False,
                "mode": "policy_preview_only",
            },
        }
    else:
        for path in (args.checkpoint, args.v3a_model, args.typed_vocab):
            if not path.is_file():
                parser.error(f"required file not found: {path}")
        import os

        os.environ["POKEMON_TYPED_VOCAB"] = str(args.typed_vocab)
        os.environ["POKEMON_MECHANICS_ENCODING"] = "1"
        output = _run(args, corpus, league)
    output = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "corpus": str(args.corpus),
        "corpus_manifest_sha256": _sha256(args.corpus),
        "league": str(args.league),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": _sha256(args.checkpoint) if args.checkpoint.is_file() else None,
        **output,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "status": output["status"]}, indent=2))
    return 0 if output["status"] in {"planned", "completed"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
