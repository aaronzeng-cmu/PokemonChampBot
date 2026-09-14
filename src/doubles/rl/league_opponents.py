"""poke-env player factory for immutable league members."""

from __future__ import annotations

import re
import secrets
import hashlib
import random
from pathlib import Path
from collections.abc import Collection
from typing import Any, Mapping

from poke_env.player.player import Player
from poke_env.ps_client.account_configuration import AccountConfiguration
from config.settings import BATTLE_FORMAT, ROOT_DIR
from src.doubles.players.max_damage_player import MaxDamagePlayer
from src.doubles.players.preview_orchestrator import (
    CoveragePreviewOrchestrator,
    FixedPreviewOrchestrator,
    PreviewOrchestrator,
)
from src.doubles.players.rl_replay_player import RLReplayPlayer
from src.doubles.players.transformer_player import TransformerPlayer
from src.doubles.players.vgc_random_player import VGCRandomPlayer
from src.doubles.rl.league import LeagueManifest, LeagueMember, LeagueSampler, PayoffTable
from src.doubles.rl.ppo_compat import load_maskable_ppo
from src.doubles.teams.team_pool import (
    ScheduledTeambuilder,
    load_agent_team,
    load_opponent_team_builder,
)


def fresh_account_configuration(key: str) -> AccountConfiguration:
    """Create a process-unique guest name without depending on seeded RNG state."""
    suffix = secrets.token_hex(3)
    base = key[: 18 - len(suffix) - 1]
    return AccountConfiguration(f"{base} {suffix}", None)


def resolve_checkpoint(path: str, *, root: Path = ROOT_DIR) -> Path:
    checkpoint = Path(path)
    if not checkpoint.is_absolute():
        checkpoint = root / checkpoint
    if checkpoint.is_file():
        return checkpoint
    if checkpoint.suffix != ".zip" and checkpoint.with_suffix(".zip").is_file():
        return checkpoint.with_suffix(".zip")
    raise FileNotFoundError(f"League checkpoint not found: {checkpoint}")


class LeagueOpponentPool:
    """Samples members and lazily creates one reusable poke-env player per member."""

    def __init__(
        self,
        manifest: LeagueManifest,
        payoffs: PayoffTable,
        *,
        candidate_id: str,
        battle_format: str = BATTLE_FORMAT,
        device: str = "cpu",
        seed: int | None = None,
        root: Path = ROOT_DIR,
        preview_mode: str = "model",
        agent_team: str | None = None,
        max_battle_turns: int | None = None,
        max_same_turn_decisions: int | None = None,
        team_schedule: Mapping[str, list[str]] | None = None,
        policy_seeds: Mapping[str, int] | None = None,
        balance_policy_kinds: bool = False,
        allowed_policy_kinds: Collection[str] | None = None,
    ) -> None:
        self.manifest = manifest
        self.payoffs = payoffs
        self.candidate_id = candidate_id
        self.battle_format = battle_format
        self.device = device
        self.root = root
        self.agent_team = agent_team if agent_team is not None else load_agent_team()
        if preview_mode not in {"model", "fixed", "coverage"}:
            raise ValueError("preview_mode must be 'model', 'fixed', or 'coverage'")
        self.preview_mode = preview_mode
        self.max_battle_turns = max_battle_turns
        if self.max_battle_turns is not None and int(self.max_battle_turns) <= 0:
            raise ValueError("max_battle_turns must be positive or None")
        self.max_same_turn_decisions = max_same_turn_decisions
        self.seed = 0 if seed is None else int(seed)
        self.team_schedule = {
            str(member_id): list(teams)
            for member_id, teams in (team_schedule or {}).items()
        }
        self.policy_seeds = {
            str(member_id): int(member_seed)
            for member_id, member_seed in (policy_seeds or {}).items()
        }
        self.balance_policy_kinds = bool(balance_policy_kinds)
        self.allowed_policy_kinds = (
            None
            if allowed_policy_kinds is None
            else tuple(sorted({str(kind).strip() for kind in allowed_policy_kinds if str(kind).strip()}))
        )
        self.sampler = LeagueSampler(
            manifest,
            payoffs,
            candidate_id=candidate_id,
            seed=seed,
            allowed_policy_kinds=self.allowed_policy_kinds,
        )
        self._players: dict[str, Player] = {}

    def select(self) -> tuple[str, Player]:
        member = (
            self.sampler.sample_balanced_by_kind()
            if self.balance_policy_kinds
            else self.sampler.sample()
        )
        return member.member_id, self.player_for(member.member_id)

    @property
    def policy_kind_counts(self) -> dict[str, int]:
        """Expose balanced policy-kind exposure for rollout metadata."""

        return self.sampler.kind_counts

    def fixed(self, member_id: str) -> tuple[str, Player]:
        self.manifest.member(member_id)
        return member_id, self.player_for(member_id)

    def instantiated_players(self) -> tuple[Player, ...]:
        """Return the reusable players whose Showdown clients were started."""
        return tuple(self._players.values())

    def player_for(self, member_id: str) -> Player:
        if member_id not in self._players:
            self._players[member_id] = self._build(self.manifest.member(member_id))
        return self._players[member_id]

    def _build(self, member: LeagueMember) -> Player:
        member_seed = self.policy_seeds.get(member.member_id)
        if member_seed is None:
            digest = hashlib.sha256(
                f"{self.seed}:{member.member_id}".encode("utf-8")
            ).digest()
            member_seed = int.from_bytes(digest[:8], "big") % (2**32)
        team: Any
        if member.team_mode == "mirror":
            team = self.agent_team
        elif member.member_id in self.team_schedule:
            team = ScheduledTeambuilder(self.team_schedule[member.member_id])
        else:
            team = load_opponent_team_builder(
                use_pool=True,
                use_curriculum=False,
                rng=random.Random(member_seed),
            )

        safe_id = re.sub(r"[^A-Za-z0-9]", "", member.member_id)[:10] or "Opponent"
        common = {
            "battle_format": self.battle_format,
            "team": team,
            "max_concurrent_battles": 1,
            "start_listening": True,
            "account_configuration": fresh_account_configuration(f"Lg{safe_id}"),
        }
        if member.kind == "max_damage":
            player = MaxDamagePlayer(random_seed=member_seed, **common)
        elif member.kind == "random":
            player = VGCRandomPlayer(random_seed=member_seed, **common)
        else:
            assert member.checkpoint is not None
            checkpoint = resolve_checkpoint(member.checkpoint, root=self.root)
            if member.kind == "bc":
                player = TransformerPlayer(
                    model_path=checkpoint,
                    device=self.device,
                    log_illegal_top1=False,
                    trace_inference=False,
                    capture_battle_log=True,
                    max_battle_turns=self.max_battle_turns,
                    max_same_turn_decisions=self.max_same_turn_decisions,
                    **common,
                )
            elif member.kind == "ppo":
                # Historical PPO members may predate the temporal feature
                # extractor.  Use the compatibility loader so the immutable
                # population remains evaluable after architecture upgrades.
                model = load_maskable_ppo(checkpoint, device=self.device)
                player = RLReplayPlayer(
                    rl_model=model,
                    # Keep the bridge's contract check/encoder aligned with
                    # the BC trunk embedded in this immutable PPO artifact.
                    model_path=getattr(model.policy, "_bc_model_path", None),
                    device=self.device,
                    capture_battle_log=True,
                    max_battle_turns=self.max_battle_turns,
                    max_same_turn_decisions=self.max_same_turn_decisions,
                    **common,
                )
            else:
                raise ValueError(f"Unsupported league member kind: {member.kind}")

        if self.preview_mode != "model":
            fixed_preview = (
                FixedPreviewOrchestrator()
                if self.preview_mode == "fixed"
                else CoveragePreviewOrchestrator(seed=member_seed)
            )
            if hasattr(player, "preview"):
                player.preview = fixed_preview
            else:
                # Keep the orchestrator reachable so CleanVGCRLEnv can apply
                # the scheduled rollout seed on every reset, even for
                # heuristic players whose preview is a bound method.
                player._preview_orchestrator = fixed_preview
                player.teampreview = fixed_preview.teampreview
        elif hasattr(player, "preview"):
            # Learned preview is deterministic for a fixed roster matchup; its
            # random fallback still receives a member-local seed.
            player.preview = PreviewOrchestrator(
                device=self.device,
                random_seed=member_seed,
            )
        return player
