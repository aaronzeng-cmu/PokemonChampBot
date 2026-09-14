#!/usr/bin/env python3
"""Compare CleanVGCRLEnv and direct RL actions at identical mirror decisions."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.doubles.players.preview_orchestrator import CoveragePreviewOrchestrator
from src.doubles.rl.clean_vgc_env import CleanVGCRLEnv
from src.doubles.rl.league import LeagueManifest, PayoffTable
from src.doubles.rl.league_opponents import LeagueOpponentPool, resolve_checkpoint
from src.doubles.rl.ppo_compat import load_maskable_ppo
from src.doubles.teams.team_pool import candidate_team_path, load_agent_team


class _FixedPreview:
    slots = (1, 2, 3, 4)

    def teampreview(self, battle) -> str:
        team = list(battle.team.values())
        for slot in self.slots:
            team[slot - 1]._selected_in_teampreview = True
        return "/team " + "".join(str(slot) for slot in self.slots)


class _RecordingPreview:
    def __init__(self, inner) -> None:
        self.inner = inner
        self.records: dict[str, dict[str, object]] = {}

    def teampreview(self, battle) -> str:
        command = self.inner.teampreview(battle)
        self.records[battle.battle_tag] = {
            "command": command,
            "team": [pokemon.species for pokemon in battle.team.values()],
            "opponent_team": [
                pokemon.species for pokemon in battle.opponent_team.values()
            ],
        }
        return command

    def pop(self, battle_tag: str) -> dict[str, object] | None:
        return self.records.pop(battle_tag, None)


def _fingerprint(value: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--member-id", required=True)
    parser.add_argument(
        "--team",
        type=Path,
        help="Learner/mirror team; defaults to candidate metadata, then legacy TEAM_PATH",
    )
    parser.add_argument("--battles", type=int, default=40)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--preview-mode",
        choices=("fixed", "coverage", "model"),
        default="fixed",
    )
    args = parser.parse_args()
    if args.battles <= 0 or args.battles % 2:
        parser.error("--battles must be a positive even number")

    checkpoint = resolve_checkpoint(str(args.checkpoint))
    team_path = candidate_team_path(checkpoint, args.team)
    if not team_path.is_file():
        raise FileNotFoundError(f"Learner team not found: {team_path}")
    agent_team = load_agent_team(team_path)
    model = load_maskable_ppo(checkpoint, device="cpu")
    shadow_model = load_maskable_ppo(checkpoint, device="cpu")
    manifest = LeagueManifest.load(args.manifest)
    if manifest.member(args.member_id).kind != "ppo":
        parser.error("--member-id must identify a PPO member with decision capture")
    payoffs = PayoffTable()
    opponents = LeagueOpponentPool(
        manifest,
        payoffs,
        candidate_id="clean_direct_parity",
        device="cpu",
        seed=20260829,
        agent_team=agent_team,
    )
    opponent = opponents.player_for(args.member_id)
    opponent.capture_rl_decisions = True
    opponent_preview = _RecordingPreview(
        _FixedPreview()
        if args.preview_mode == "fixed"
        else CoveragePreviewOrchestrator()
        if args.preview_mode == "coverage"
        else opponent.preview
    )
    opponent.preview = opponent_preview
    env = CleanVGCRLEnv(
        device="cpu",
        league_opponents=opponents,
        fixed_opponent_id=args.member_id,
        max_battle_turns=100,
        agent_team=agent_team,
    )
    env.player.capture_rl_decisions = True
    candidate_preview = _RecordingPreview(
        _FixedPreview()
        if args.preview_mode == "fixed"
        else CoveragePreviewOrchestrator()
        if args.preview_mode == "coverage"
        else env.player.preview
    )
    env.player.preview = candidate_preview

    records: list[dict[str, object]] = []
    policy_checks = 0
    policy_mismatches: list[dict[str, object]] = []
    try:
        for battle_index in range(args.battles):
            candidate_challenges = battle_index % 2 == 0
            env.set_candidate_challenges(candidate_challenges)
            obs, _ = env.reset()
            done = False
            info: dict = {}
            while not done:
                action, _ = model.predict(
                    obs,
                    deterministic=True,
                    action_masks=env.action_masks(),
                )
                shadow_action, _ = shadow_model.predict(
                    obs,
                    deterministic=True,
                    action_masks=env.action_masks(),
                )
                policy_checks += 1
                if not np.array_equal(action, shadow_action):
                    policy_mismatches.append(
                        {
                            "battle_index": battle_index,
                            "decision_index": policy_checks,
                            "model_action": np.asarray(action).reshape(2).tolist(),
                            "shadow_action": np.asarray(shadow_action).reshape(2).tolist(),
                            "obs": _fingerprint(obs),
                            "mask": _fingerprint(env.action_masks()),
                        }
                    )
                obs, _reward, done, _truncated, info = env.step(action)

            battle = next(iter(env.player.battles.values()))
            tag = battle.battle_tag
            gym_rows = env.player.pop_rl_decisions(tag)
            direct_rows = opponent.pop_rl_decisions(tag)
            gym_first = gym_rows[0] if gym_rows else None
            direct_first = direct_rows[0] if direct_rows else None
            paired = gym_first is not None and direct_first is not None
            records.append(
                {
                    "battle_index": battle_index,
                    "candidate_challenges": candidate_challenges,
                    "candidate_role": info.get("player_role"),
                    "outcome": (
                        "win" if info.get("battle_won") else
                        "loss" if info.get("battle_lost") else "draw"
                    ),
                    "gym_decisions": len(gym_rows),
                    "direct_decisions": len(direct_rows),
                    "candidate_preview": candidate_preview.pop(tag),
                    "opponent_preview": opponent_preview.pop(tag),
                    "first": (
                        {
                            "gym_turn": gym_first["turn"],
                            "direct_turn": direct_first["turn"],
                            "gym_actives": gym_first["active_species"],
                            "direct_actives": direct_first["active_species"],
                            "gym_obs": _fingerprint(gym_first["obs"]),
                            "direct_obs": _fingerprint(direct_first["obs"]),
                            "obs_equal": bool(np.array_equal(
                                gym_first["obs"], direct_first["obs"]
                            )),
                            "mask_equal": bool(np.array_equal(
                                gym_first["mask"], direct_first["mask"]
                            )),
                            "gym_action": gym_first["action"].tolist(),
                            "direct_action": direct_first["action"].tolist(),
                            "action_equal": bool(np.array_equal(
                                gym_first["action"], direct_first["action"]
                            )),
                        }
                        if paired else None
                    ),
                }
            )
    finally:
        env.close()

    paired = [row["first"] for row in records if row["first"] is not None]
    summary = {
        "battles": len(records),
        "paired_first_decisions": len(paired),
        "first_obs_equal": sum(bool(row["obs_equal"]) for row in paired),
        "first_mask_equal": sum(bool(row["mask_equal"]) for row in paired),
        "first_action_equal": sum(bool(row["action_equal"]) for row in paired),
        "candidate_wins": sum(row["outcome"] == "win" for row in records),
        "candidate_losses": sum(row["outcome"] == "loss" for row in records),
        "same_packet_policy_checks": policy_checks,
        "same_packet_action_matches": policy_checks - len(policy_mismatches),
        "same_packet_action_mismatches": len(policy_mismatches),
    }
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(checkpoint),
        "team": str(team_path.resolve()),
        "member_id": args.member_id,
        "preview_mode": args.preview_mode,
        "summary": summary,
        "policy_mismatches": policy_mismatches,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
