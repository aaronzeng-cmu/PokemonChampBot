#!/usr/bin/env python3
"""Train doubles MaskablePPO against a persistent Regulation MC league."""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from filelock import FileLock, Timeout
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.monitor import Monitor

from config.settings import BATTLE_FORMAT, LOGS_DIR, MODELS_DIR, ROOT_DIR
from src.core.data.state_tokenizer import N_FIELDS, STACKED_N_TOKENS
from src.doubles.data.action_space_spec import ACTION_SIZE
from src.doubles.rl.clean_vgc_env import CleanVGCRLEnv
from src.doubles.rl.custom_policy import VGCBehaviorMaskablePolicy, init_bc_actor_weights
from src.doubles.rl.league import (
    LeagueManifest,
    LeagueMember,
    PayoffTable,
    metric_member_label,
)
from src.doubles.rl.league_opponents import LeagueOpponentPool, resolve_checkpoint
from src.doubles.rl.ppo_compat import StabilizedMaskablePPO, load_maskable_ppo
from src.doubles.rl.validation_probe import (
    ValidationProbe,
    evaluate_validation_probes,
    evaluate_zero_update_parity,
    load_validation_probes,
    write_validation_probe_report,
)
from src.doubles.teams.team_corpus import load_team_corpus
from src.doubles.rl.team_scheduler import FamilyBalancedTeamScheduler
from src.doubles.rl.transition_dataset import (
    discounted_return_to_go,
    json_safe_transition,
)

SEED_MANIFEST = ROOT_DIR / "config" / "league" / "reg_mb_league.json"
DEFAULT_MANIFEST = MODELS_DIR / "league" / "manifest.json"
DEFAULT_BC = (
    MODELS_DIR
    / "experiments"
    / "bc_reg_mb_policy_v3a_pos_w1_5_typed_recovered.pt"
)
DEFAULT_MEASUREMENT = (
    ROOT_DIR / "data" / "measurements" / "reg_mb_typed_v3" / "manifest.json"
)
DEFAULT_PROBE_REPORT = (
    ROOT_DIR
    / "data"
    / "measurements"
    / "reg_mb_typed_v3"
    / "reports"
    / "v3a_validation_probes.json"
)
DEFAULT_PROBE_SOURCE = "reg_mb_typed_v3"
DEFAULT_RAW_LOGS = ROOT_DIR / "data" / "raw_logs" / "reg_mb"
DEFAULT_TYPED_VOCAB = ROOT_DIR / "config" / "datasets" / "reg_mb_typed_vocab_v2.json"
DEFAULT_AGENT_TEAM = ROOT_DIR / "teams" / "champions_live_team.txt"


def _logger_scalar_snapshot(logger: object | None) -> dict[str, object]:
    """Return JSON-safe metrics still buffered by SB3's logger.

    ``OnPolicyAlgorithm.learn`` dumps rollout metrics before calling
    ``train()``.  A short diagnostic that ends after one rollout therefore
    never flushes the train metrics to TensorBoard.  Capture the buffered
    values in the artifact before the final explicit dump so explained
    variance and value loss remain inspectable for one-rollout critic runs.
    """

    values = getattr(logger, "name_to_value", {}) if logger is not None else {}
    snapshot: dict[str, object] = {}
    for name, value in dict(values or {}).items():
        if not str(name).startswith("train/"):
            continue
        try:
            value = value.item()
        except AttributeError:
            pass
        if isinstance(value, (str, int, float, bool)) or value is None:
            snapshot[str(name)] = value
        else:
            snapshot[str(name)] = str(value)
    return snapshot


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class LeagueResultCallback(BaseCallback):
    def __init__(
        self,
        payoffs: PayoffTable,
        *,
        candidate_id: str,
        payoff_path: Path,
        save_every_episodes: int = 10,
        rollout_metadata_path: Path | None = None,
        transition_metadata_path: Path | None = None,
    ) -> None:
        super().__init__()
        self.payoffs = payoffs
        self.candidate_id = candidate_id
        self.payoff_path = payoff_path
        self.save_every_episodes = save_every_episodes
        self.rollout_metadata_path = rollout_metadata_path
        self.transition_metadata_path = transition_metadata_path
        self.episodes = 0
        self.role_games = {"p1": 0, "p2": 0}
        self.role_points = {"p1": 0.0, "p2": 0.0}

    def _on_step(self) -> bool:
        infos = self.locals.get("infos") or []
        dones = self.locals.get("dones") or []
        for done, info in zip(dones, infos):
            if not done or not isinstance(info, dict):
                continue
            opponent_id = info.get("opponent_id")
            if not opponent_id:
                continue
            if info.get("battle_won"):
                outcome = "win"
                points = 1.0
            elif info.get("battle_lost"):
                outcome = "loss"
                points = 0.0
            else:
                outcome = "draw"
                points = 0.5
            self.payoffs.record(self.candidate_id, str(opponent_id), outcome)
            stats = self.payoffs.stats(self.candidate_id, str(opponent_id))
            self.episodes += 1
            role = "p1" if info.get("candidate_challenges", True) else "p2"
            self.role_games[role] += 1
            self.role_points[role] += points
            transition_records = info.get("transition_records")
            if self.transition_metadata_path is not None and transition_records is not None:
                # Persist the same backward return-to-go target used by the
                # standalone validation collector.  SB3 computes an internal
                # rollout return as well, but storing this explicit target
                # makes the artifact independently auditable and keeps reward
                # alignment visible outside the trainer.
                transition_records = list(transition_records)
                returns = discounted_return_to_go(
                    [float(row["reward"]) for row in transition_records],
                    [float(row["discount"]) for row in transition_records],
                    terminated=[bool(row["terminated"]) for row in transition_records],
                    truncated=[bool(row["truncated"]) for row in transition_records],
                )
                for row, return_to_go in zip(
                    transition_records, returns, strict=True
                ):
                    row["return_to_go"] = float(return_to_go)
                self.transition_metadata_path.parent.mkdir(parents=True, exist_ok=True)
                transition_payload = {
                    "schema_version": 1,
                    "candidate_id": self.candidate_id,
                    "opponent_id": str(opponent_id),
                    "outcome": outcome,
                    "points": points,
                    "reward_contract": info.get("reward_contract"),
                    "reward_contract_hash": info.get("reward_contract_hash"),
                    "transition_contract_hash": info.get("transition_contract_hash"),
                    "team_assignment": info.get("team_assignment"),
                    "rollout_seed": info.get("rollout_seed"),
                    "rollout_seed_applied": info.get("rollout_seed_applied"),
                    "seed_control": info.get("seed_control"),
                    "transitions": json_safe_transition(transition_records),
                }
                with self.transition_metadata_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(transition_payload, separators=(",", ":")) + "\n")
            if self.rollout_metadata_path is not None:
                self.rollout_metadata_path.parent.mkdir(parents=True, exist_ok=True)
                record = {
                    "candidate_id": self.candidate_id,
                    "outcome": outcome,
                    "points": points,
                    "opponent_id": str(opponent_id),
                    "opponent_policy_kind": info.get("opponent_policy_kind"),
                    "candidate_challenges": bool(info.get("candidate_challenges", True)),
                    "learner_policy_id": info.get("learner_policy_id", self.candidate_id),
                    "learner_policy_kind": info.get("learner_policy_kind", "ppo"),
                    "timeout": bool(info.get("timeout")),
                    "turn_limit_hit": bool(info.get("turn_limit_hit")),
                    "same_turn_limit_hit": bool(info.get("same_turn_limit_hit")),
                    "rollout_seed": info.get("rollout_seed"),
                    "rollout_seed_applied": info.get("rollout_seed_applied"),
                    "seed_control": info.get("seed_control"),
                    "timesteps": int(self.num_timesteps),
                    "team_assignment": info.get("team_assignment"),
                }
                with self.rollout_metadata_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, separators=(",", ":")) + "\n")
            metric_id = metric_member_label(str(opponent_id))
            self.logger.record(f"league/{metric_id}_score", stats.score)
            self.logger.record(f"league/{metric_id}_games", stats.games)
            self.logger.record(f"league_role/{role}_games", self.role_games[role])
            self.logger.record(
                f"league_role/{role}_score",
                self.role_points[role] / self.role_games[role],
            )
            if self.episodes % self.save_every_episodes == 0:
                self.payoffs.save(self.payoff_path)
        return True

    def _on_training_end(self) -> None:
        self.payoffs.save(self.payoff_path)


class FrozenSnapshotCallback(BaseCallback):
    """Save immutable learner snapshots and add them to the active league."""

    def __init__(
        self,
        manifest: LeagueManifest,
        *,
        manifest_path: Path,
        snapshot_dir: Path,
        save_freq: int,
        candidate_id: str,
    ) -> None:
        super().__init__()
        self.manifest = manifest
        self.manifest_path = manifest_path
        self.snapshot_dir = snapshot_dir
        self.save_freq = save_freq
        self.candidate_id = candidate_id
        self._last_saved = -1

    def _on_step(self) -> bool:
        if self.save_freq <= 0 or self.num_timesteps <= 0:
            return True
        if self.num_timesteps % self.save_freq or self.num_timesteps == self._last_saved:
            return True
        self._last_saved = self.num_timesteps
        safe_candidate = "".join(
            char if char.isalnum() or char in "_-" else "_"
            for char in self.candidate_id
        )
        member_id = f"{safe_candidate}_steps_{self.num_timesteps}"
        if any(member.member_id == member_id for member in self.manifest.members):
            return True
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = self.snapshot_dir / member_id
        self.model.save(str(checkpoint))
        zip_path = checkpoint.with_suffix(".zip")
        try:
            stored_path = zip_path.relative_to(ROOT_DIR).as_posix()
        except ValueError:
            stored_path = str(zip_path)
        self.manifest.members.append(
            LeagueMember(
                member_id=member_id,
                kind="ppo",
                role="historical",
                checkpoint=stored_path,
                team_mode="mirror",
                weight=1.0,
            )
        )
        self.manifest.save(self.manifest_path)
        print(f"[League] froze {member_id} and added it to the population", flush=True)
        return True


class ValidationProbeCallback(BaseCallback):
    """Publish fixed, human-readable MB validation decisions each rollout."""

    def __init__(
        self,
        probes: list[ValidationProbe],
        *,
        candidate_id: str,
        output_dir: Path,
        best_save_path: Path | None = None,
        anchor_kl_budget: float | None = None,
    ) -> None:
        super().__init__()
        self.probes = probes
        self.candidate_id = candidate_id
        self.output_dir = output_dir
        self.best_save_path = best_save_path
        self.anchor_kl_budget = anchor_kl_budget
        self.run_start_actions: list[tuple[int, int]] | None = None
        self._last_step = -1
        self.best_step: int | None = None
        self.best_metrics: dict[str, float | None] | None = None
        self.best_path: Path | None = None

    def _maybe_save_best(self, report: dict[str, object]) -> None:
        if self.best_save_path is None:
            return
        anchor_kl = float(getattr(self.model, "_last_anchor_kl", 0.0) or 0.0)
        if self.anchor_kl_budget is not None and anchor_kl > self.anchor_kl_budget:
            return
        metrics = report.get("metrics") or {}
        if not isinstance(metrics, dict):
            return
        joint = metrics.get("joint_top1")
        slot = metrics.get("slot_top1")
        quality = (
            float(joint) if joint is not None else float("-inf"),
            float(slot) if slot is not None else float("-inf"),
            -anchor_kl,
        )
        previous_quality = getattr(self, "_best_quality", None)
        if previous_quality is not None and quality <= previous_quality:
            return
        self.best_save_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(self.best_save_path))
        self._best_quality = quality
        self.best_step = int(self.num_timesteps)
        self.best_path = self.best_save_path.with_suffix(".zip")
        self.best_metrics = {
            "joint_top1": None if joint is None else float(joint),
            "slot_top1": None if slot is None else float(slot),
            "anchor_kl": anchor_kl,
        }

    def _report(self, *, establish_reference: bool = False) -> None:
        report = evaluate_validation_probes(
            self.model,
            self.probes,
            step=self.num_timesteps,
            candidate_id=self.candidate_id,
            run_start_actions=self.run_start_actions,
        )
        if establish_reference:
            self.run_start_actions = [
                tuple(example["candidate_actions"])
                for example in report["examples"]
            ]
            report = evaluate_validation_probes(
                self.model,
                self.probes,
                step=self.num_timesteps,
                candidate_id=self.candidate_id,
                run_start_actions=self.run_start_actions,
            )
        write_validation_probe_report(report, self.output_dir)
        metrics = report["metrics"]
        for name, value in metrics.items():
            if value is not None:
                self.logger.record(f"validation_probe/{name}", float(value))
        self._maybe_save_best(report)
        self._last_step = int(self.num_timesteps)

    def _on_training_start(self) -> None:
        self._report(establish_reference=True)

    def _on_rollout_start(self) -> None:
        # This runs after the previous rollout's PPO update, so the report at
        # step N reflects the newly updated policy rather than its pre-update state.
        if self.num_timesteps != self._last_step:
            self._report()

    def _on_step(self) -> bool:
        return True

    def _on_training_end(self) -> None:
        if self.num_timesteps != self._last_step:
            self._report()


def _build_model(args: argparse.Namespace, env: Monitor) -> MaskablePPO:
    if args.resume is not None:
        checkpoint = resolve_checkpoint(str(args.resume))
        model = load_maskable_ppo(checkpoint, device=args.device)
        if abs(float(getattr(model, "gamma", 0.99)) - float(args.reward_gamma)) > 1e-9:
            raise ValueError(
                "resumed PPO gamma does not match the reward transition contract: "
                f"model={getattr(model, 'gamma', None)!r}, reward={args.reward_gamma!r}"
            )
        model.set_env(env)
        if args.critic_only:
            if not isinstance(model, StabilizedMaskablePPO):
                raise RuntimeError(
                    "--critic-only requires the stabilized PPO checkpoint class"
                )
            model.set_critic_only(True)
        print(f"Resumed {checkpoint} at {model.num_timesteps:,} steps", flush=True)
        return model
    ppo_class = (
        StabilizedMaskablePPO
        if args.critic_warmup_updates > 0
        or args.actor_lr_scale < 1.0
        or args.critic_lr_scale != 1.0
        or args.critic_extra_epochs > 0
        or args.anchor_kl_coef > 0
        or args.anchor_kl_budget is not None
        or args.critic_only
        else MaskablePPO
    )
    ppo_kwargs: dict[str, object] = {}
    if ppo_class is StabilizedMaskablePPO:
        ppo_kwargs.update(
            {
                "anchor_model_path": str(args.bc_model),
                "anchor_kl_coef": args.anchor_kl_coef,
                "anchor_kl_budget": args.anchor_kl_budget,
                "anchor_kl_adapt_rate": args.anchor_kl_adapt_rate,
                "critic_warmup_updates": args.critic_warmup_updates,
                "actor_lr_scale": args.actor_lr_scale,
                "critic_lr_scale": args.critic_lr_scale,
                "critic_extra_epochs": args.critic_extra_epochs,
                "critic_only": args.critic_only,
            }
        )
    model = ppo_class(
        VGCBehaviorMaskablePolicy,
        env,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        ent_coef=args.ent_coef,
        # Keep SB3's return-to-go recursion identical to the transition
        # contract emitted by CleanVGCRLEnv.
        gamma=args.reward_gamma,
        clip_range=args.clip_range,
        target_kl=args.target_kl,
        seed=args.seed,
        device=args.device,
        tensorboard_log=str(args.tensorboard_log),
        policy_kwargs={
            "bc_model_path": str(args.bc_model),
            "net_arch": {"pi": [], "vf": [64, 64]},
            "activation_fn": torch.nn.Tanh,
            "ortho_init": False,
        },
        verbose=1,
        **ppo_kwargs,
    )
    init_bc_actor_weights(model.policy, args.bc_model)
    if args.critic_only:
        if not isinstance(model, StabilizedMaskablePPO):
            raise RuntimeError("--critic-only failed to select stabilized PPO")
        model.set_critic_only(True)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--seed-manifest", type=Path, default=SEED_MANIFEST)
    parser.add_argument("--payoffs", type=Path, default=MODELS_DIR / "league" / "payoffs.json")
    parser.add_argument("--candidate-id", default="candidate_v2b_ppo")
    parser.add_argument(
        "--arm-label",
        default=None,
        help="Optional experiment arm label recorded in candidate metadata",
    )
    parser.add_argument(
        "--fixed-opponent-id",
        default=None,
        help=(
            "Train against this immutable league member instead of sampling. "
            "Omit for the manifest sampler (PFSP by default)."
        ),
    )
    parser.add_argument("--bc-model", type=Path, default=DEFAULT_BC)
    parser.add_argument(
        "--typed-vocab",
        type=Path,
        default=DEFAULT_TYPED_VOCAB,
        help="Typed vocabulary used by the BC checkpoint's live observation encoder",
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
        "--team",
        type=Path,
        default=DEFAULT_AGENT_TEAM,
        help="Fixed learner/mirror Showdown team (defaults to Champions live roster)",
    )
    parser.add_argument(
        "--team-corpus",
        type=Path,
        default=None,
        help=(
            "Manifest for a symmetric general-team corpus. When supplied, each "
            "episode samples learner and opponent teams independently."
        ),
    )
    parser.add_argument(
        "--team-split",
        choices=("train", "validation", "holdout"),
        default="train",
        help="Team-corpus split used by the symmetric scheduler (default: train)",
    )
    parser.add_argument(
        "--allow-same-family",
        action="store_true",
        help="Allow same-family learner/opponent mirrors in the team scheduler",
    )
    parser.add_argument(
        "--balance-opponent-policy-types",
        action="store_true",
        help=(
            "Balance opponent policy kinds (BC/PPO/heuristic/random) across "
            "episodes while retaining PFSP weighting within each kind"
        ),
    )
    parser.add_argument(
        "--opponent-policy-kinds",
        default=None,
        help=(
            "Optional comma-separated policy-kind filter (bc, ppo, max_damage, "
            "random). Filtering happens before PFSP/balanced sampling."
        ),
    )
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--save-path", type=Path, default=MODELS_DIR / "league" / "candidate_latest")
    parser.add_argument(
        "--rollout-metadata",
        type=Path,
        default=None,
        help="JSONL path for per-episode team/policy/seed/orientation provenance",
    )
    parser.add_argument(
        "--transition-metadata",
        type=Path,
        default=None,
        help=(
            "JSONL path for exact reward/discount/termination transitions; "
            "enables transition capture in CleanVGCRLEnv"
        ),
    )
    parser.add_argument(
        "--initial-save-path",
        type=Path,
        default=None,
        help="Optional path for the zero-update PPO initializer (defaults beside --save-path)",
    )
    parser.add_argument("--snapshot-dir", type=Path, default=MODELS_DIR / "league" / "snapshots")
    parser.add_argument("--snapshot-freq", type=int, default=100_000)
    parser.add_argument(
        "--max-battle-turns",
        type=int,
        default=100,
        help="Forfeit pathological training battles at this turn (0 disables)",
    )
    parser.add_argument(
        "--max-same-turn-decisions",
        type=int,
        default=20,
        help="Forfeit a training battle after this many same-turn requests",
    )
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--n-steps", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--ent-coef", type=float, default=0.001)
    parser.add_argument("--clip-range", type=float, default=0.1)
    parser.add_argument(
        "--target-kl",
        type=float,
        default=0.03,
        help="Stop a PPO epoch early when the conditioned policy drifts too far",
    )
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tensorboard-log", type=Path, default=LOGS_DIR / "league_ppo")
    parser.add_argument("--n-epochs", type=int, default=2)
    parser.add_argument(
        "--critic-warmup-updates",
        type=int,
        default=0,
        help="Freeze actor parameters for this many PPO rollout updates",
    )
    parser.add_argument(
        "--actor-lr-scale",
        type=float,
        default=1.0,
        help="Relative actor learning rate for stabilized PPO (1 keeps the global rate)",
    )
    parser.add_argument(
        "--anchor-kl-coef",
        type=float,
        default=0.0,
        help="Optional KL penalty to the frozen BC actor",
    )
    parser.add_argument(
        "--anchor-kl-budget",
        type=float,
        default=None,
        help="Optional per-rollout anchor KL budget used by adaptive regularization",
    )
    parser.add_argument(
        "--anchor-kl-adapt-rate",
        type=float,
        default=0.0,
        help="Multiplicative coefficient adjustment when the anchor budget is crossed",
    )
    parser.add_argument(
        "--critic-lr-scale",
        type=float,
        default=1.0,
        help="Relative critic learning rate for stabilized PPO",
    )
    parser.add_argument(
        "--critic-extra-epochs",
        type=int,
        default=0,
        help="Additional value-only passes over each rollout",
    )
    parser.add_argument(
        "--critic-only",
        action="store_true",
        help=(
            "Freeze the BC encoder and actor and train only the PPO value head; "
            "use this diagnostic before unfreezing actor updates"
        ),
    )
    parser.add_argument(
        "--best-save-path",
        type=Path,
        default=None,
        help="Optional checkpoint path for the best validation-probe policy",
    )
    parser.add_argument(
        "--restore-best-validation",
        action="store_true",
        help="Restore the best validation-probe checkpoint before final save",
    )
    parser.add_argument(
        "--reward-mode",
        choices=("legacy_dense", "terminal_potential"),
        default="legacy_dense",
    )
    parser.add_argument("--reward-gamma", type=float, default=0.99)
    parser.add_argument("--cycle-penalty", type=float, default=0.0)
    parser.add_argument("--cycle-window", type=int, default=4)
    parser.add_argument("--timeout-penalty", type=float, default=0.0)
    parser.add_argument("--probe-count", type=int, default=12)
    parser.add_argument("--probe-dir", type=Path, default=MODELS_DIR / "league" / "probes")
    parser.add_argument(
        "--probe-manifest",
        "--measurement-manifest",
        dest="probe_manifest",
        type=Path,
        default=DEFAULT_MEASUREMENT,
        help="Measurement manifest containing the authoritative probe source",
    )
    parser.add_argument("--probe-source", default=DEFAULT_PROBE_SOURCE)
    parser.add_argument(
        "--probe-report",
        type=Path,
        default=DEFAULT_PROBE_REPORT,
        help="Inspection-only validation probe report",
    )
    parser.add_argument(
        "--probe-raw-logs",
        "--raw-logs",
        dest="probe_raw_logs",
        type=Path,
        default=DEFAULT_RAW_LOGS,
        help="Raw replay logs used to reconstruct fixed probe views",
    )
    parser.add_argument("--disable-validation-probes", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the manifest/checkpoints and print the resolved setup without starting Showdown",
    )
    parser.add_argument(
        "--preview-mode",
        choices=("coverage", "fixed", "model"),
        default="coverage",
        help="Use model-independent roster coverage to isolate PPO battle learning",
    )
    args = parser.parse_args()
    if args.opponent_policy_kinds is None:
        args.opponent_policy_kinds = None
    else:
        args.opponent_policy_kinds = tuple(
            kind.strip() for kind in args.opponent_policy_kinds.split(",") if kind.strip()
        )
        if not args.opponent_policy_kinds:
            parser.error("--opponent-policy-kinds must contain at least one kind")
    if args.target_kl <= 0:
        parser.error("--target-kl must be positive")
    if args.n_epochs <= 0:
        parser.error("--n-epochs must be positive")
    if args.critic_warmup_updates < 0:
        parser.error("--critic-warmup-updates must be non-negative")
    if not 0.0 < args.actor_lr_scale <= 1.0:
        parser.error("--actor-lr-scale must be in (0, 1]")
    if args.anchor_kl_coef < 0:
        parser.error("--anchor-kl-coef must be non-negative")
    if args.anchor_kl_budget is not None and args.anchor_kl_budget <= 0:
        parser.error("--anchor-kl-budget must be positive")
    if args.anchor_kl_adapt_rate < 0:
        parser.error("--anchor-kl-adapt-rate must be non-negative")
    if args.critic_lr_scale <= 0:
        parser.error("--critic-lr-scale must be positive")
    if args.critic_extra_epochs < 0:
        parser.error("--critic-extra-epochs must be non-negative")
    if not 0.0 < args.reward_gamma <= 1.0:
        parser.error("--reward-gamma must be in (0, 1]")
    if args.cycle_penalty < 0:
        parser.error("--cycle-penalty must be non-negative")
    if args.cycle_window <= 0:
        parser.error("--cycle-window must be positive")
    if args.max_battle_turns < 0:
        parser.error("--max-battle-turns must be non-negative")
    if args.max_same_turn_decisions <= 0:
        parser.error("--max-same-turn-decisions must be positive")
    if args.typed_vocab is not None:
        args.typed_vocab = args.typed_vocab.resolve()
        if not args.typed_vocab.is_file():
            parser.error(f"--typed-vocab does not exist: {args.typed_vocab}")
        os.environ["POKEMON_TYPED_VOCAB"] = str(args.typed_vocab)
    if args.transition_metadata is not None:
        args.transition_metadata = args.transition_metadata.resolve()
    if args.mechanics_encoding is not None:
        os.environ["POKEMON_MECHANICS_ENCODING"] = (
            "1" if args.mechanics_encoding else "0"
        )

    # Probe availability is a preflight contract, not a best-effort callback.
    # A stale/missing report must stop the run before a Showdown environment is
    # created, otherwise the promised BC-drift gate can silently disappear.
    probes: list[ValidationProbe] | None = None
    if not args.disable_validation_probes and args.probe_count > 0:
        args.probe_manifest = args.probe_manifest.resolve()
        args.probe_report = args.probe_report.resolve()
        args.probe_raw_logs = args.probe_raw_logs.resolve()
        try:
            probes = load_validation_probes(
                report_path=args.probe_report,
                measurement_manifest=args.probe_manifest,
                raw_logs=args.probe_raw_logs,
                source_name=args.probe_source,
                count=args.probe_count,
            )
        except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
            raise SystemExit(
                "Validation probes unavailable; refusing to start league training: "
                f"{exc}. Generate a typed report or explicitly pass "
                "--disable-validation-probes for an unguarded diagnostic."
            ) from exc

    team_corpus = None
    team_scheduler = None
    resolved_team_path = args.team.resolve()
    if args.team_corpus is not None:
        args.team_corpus = args.team_corpus.resolve()
        if not args.team_corpus.is_file():
            parser.error(f"--team-corpus does not exist: {args.team_corpus}")
        team_corpus = load_team_corpus(
            args.team_corpus,
            require_nonempty=True,
            require_showdown_verified=True,
        )
        train_entries = team_corpus.entries_for_split(
            args.team_split, require_showdown_verified=True
        )
        # A fixed bootstrap team is only needed to construct poke-env players;
        # every reset immediately replaces both players with the scheduler's
        # independently sampled rosters.
        resolved_team_path = train_entries[0].path.resolve()
        team_scheduler = FamilyBalancedTeamScheduler(
            team_corpus,
            split=args.team_split,
            seed=args.seed,
            avoid_same_family=not args.allow_same_family,
        )
        if args.rollout_metadata is None:
            args.rollout_metadata = args.save_path.with_suffix(".rollouts.jsonl")

    args.payoffs.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    lock_paths = sorted(
        {
            args.payoffs.with_name(f"{args.payoffs.name}.training.lock"),
            args.manifest.with_name(f"{args.manifest.name}.training.lock"),
        },
        key=str,
    )
    run_locks: list[FileLock] = []
    try:
        for lock_path in lock_paths:
            lock = FileLock(str(lock_path))
            lock.acquire(timeout=0)
            run_locks.append(lock)
    except Timeout as exc:
        for lock in reversed(run_locks):
            lock.release()
        raise SystemExit(
            f"Another league trainer already holds {lock_path}. "
            "Do not share manifest/payoff paths between concurrent runs."
        ) from exc

    def _release_run_locks() -> None:
        while run_locks:
            run_locks.pop().release()

    atexit.register(_release_run_locks)

    if args.manifest.is_file():
        manifest = LeagueManifest.load(args.manifest)
    else:
        manifest = LeagueManifest.load(args.seed_manifest)
        if not args.dry_run:
            manifest.save(args.manifest)
            print(f"Initialized runtime manifest at {args.manifest}", flush=True)
    if not args.bc_model.is_file():
        raise FileNotFoundError(f"BC model not found: {args.bc_model}")
    if not resolved_team_path.is_file():
        raise FileNotFoundError(f"Learner team not found: {resolved_team_path}")
    agent_team = resolved_team_path.read_text(encoding="utf-8").strip()
    for member in manifest.members:
        if member.checkpoint:
            resolve_checkpoint(member.checkpoint)
    if args.fixed_opponent_id is not None:
        manifest.member(args.fixed_opponent_id)
        if (
            args.opponent_policy_kinds is not None
            and manifest.member(args.fixed_opponent_id).kind
            not in args.opponent_policy_kinds
        ):
            parser.error(
                "--fixed-opponent-id is excluded by --opponent-policy-kinds"
            )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "planned",
                    "candidate_id": args.candidate_id,
                    "arm_label": args.arm_label,
                    "fixed_opponent_id": args.fixed_opponent_id,
                    "sampler": manifest.sampler,
                    "population": [member.member_id for member in manifest.members],
                    "bc_model": str(args.bc_model.resolve()),
                    "typed_vocab": (
                        str(args.typed_vocab)
                        if args.typed_vocab is not None
                        else None
                    ),
                    "mechanics_encoding": args.mechanics_encoding,
                    "team": str(resolved_team_path),
                    "team_corpus": (
                        str(args.team_corpus.resolve())
                        if args.team_corpus is not None
                        else None
                    ),
                    "team_split": args.team_split if team_corpus is not None else None,
                    "team_scheduler": team_scheduler is not None,
                    "balance_opponent_policy_types": args.balance_opponent_policy_types,
                    "opponent_policy_kinds": args.opponent_policy_kinds,
                    "rollout_metadata": (
                        str(args.rollout_metadata.resolve())
                        if args.rollout_metadata is not None
                        else None
                    ),
                    "transition_metadata": (
                        str(args.transition_metadata)
                        if args.transition_metadata is not None
                        else None
                    ),
                    "transition_capture": args.transition_metadata is not None,
                    "timesteps": args.timesteps,
                    "seed": args.seed,
                    "max_battle_turns": args.max_battle_turns,
                    "max_same_turn_decisions": args.max_same_turn_decisions,
                    "probe_manifest": str(args.probe_manifest.resolve()),
                    "probe_source": args.probe_source,
                    "probe_report": str(args.probe_report.resolve()),
                    "probe_raw_logs": str(args.probe_raw_logs.resolve()),
                    "probe_count": len(probes) if probes is not None else 0,
                    "reward_mode": args.reward_mode,
                    "reward_gamma": args.reward_gamma,
                    "cycle_penalty": args.cycle_penalty,
                    "cycle_window": args.cycle_window,
                    "timeout_penalty": args.timeout_penalty,
                    "critic_lr_scale": args.critic_lr_scale,
                    "critic_extra_epochs": args.critic_extra_epochs,
                    "critic_only": args.critic_only,
                    "anchor_kl_budget": args.anchor_kl_budget,
                    "anchor_kl_adapt_rate": args.anchor_kl_adapt_rate,
                    "restore_best_validation": args.restore_best_validation,
                },
                indent=2,
            ),
            flush=True,
        )
        return

    payoffs = PayoffTable.load(args.payoffs)
    opponents = LeagueOpponentPool(
        manifest,
        payoffs,
        candidate_id=args.candidate_id,
        device="cpu",
        seed=args.seed,
        preview_mode=args.preview_mode,
        agent_team=agent_team,
        max_battle_turns=args.max_battle_turns or None,
        max_same_turn_decisions=args.max_same_turn_decisions,
        balance_policy_kinds=args.balance_opponent_policy_types,
        allowed_policy_kinds=args.opponent_policy_kinds,
    )
    raw_env = CleanVGCRLEnv(
        device="cpu",
        league_opponents=opponents,
        model_path=args.bc_model,
        fixed_opponent_id=args.fixed_opponent_id,
        alternate_candidate_challenger=True,
        max_battle_turns=args.max_battle_turns or None,
        max_same_turn_decisions=args.max_same_turn_decisions,
        preview_mode=args.preview_mode,
        agent_team=agent_team,
        reward_mode=args.reward_mode,
        reward_gamma=args.reward_gamma,
        cycle_penalty=args.cycle_penalty,
        cycle_window=args.cycle_window,
        timeout_penalty=args.timeout_penalty,
        capture_transitions=args.transition_metadata is not None,
        team_scheduler=team_scheduler,
        learner_policy_id=args.candidate_id,
        learner_policy_kind="ppo",
        balance_opponent_policy_types=args.balance_opponent_policy_types,
    )
    env = Monitor(ActionMasker(raw_env, lambda inner: inner.action_masks()))
    model = _build_model(args, env)

    # Save and score the exact zero-update initializer before PPO touches a
    # rollout.  This is an independent proof that the fresh PPO bridge starts
    # as the selected V3a actor and gives later drift reports a fixed anchor.
    initial_path = args.initial_save_path
    if initial_path is None:
        initial_path = args.save_path.with_name(args.save_path.name + "_init")
    initial_path.parent.mkdir(parents=True, exist_ok=True)
    initializer_parity: dict[str, object] | None = None
    try:
        model.save(str(initial_path))
        if probes is not None and args.resume is None:
            initializer_parity = evaluate_zero_update_parity(
                model,
                probes,
                bc_model_path=args.bc_model,
                device=args.device,
            )
            parity_path = initial_path.with_suffix(".parity.json")
            parity_path.write_text(
                json.dumps(initializer_parity, indent=2) + "\n", encoding="utf-8"
            )
            if not bool(initializer_parity.get("passed")):
                raise RuntimeError(
                    "zero-update PPO initializer does not exactly match the BC "
                    f"policy ({initializer_parity.get('mismatch_count')} mismatches); "
                    f"see {parity_path}"
                )
        elif args.resume is not None:
            initializer_parity = {
                "passed": None,
                "skipped": "resume checkpoint is not a fresh BC initializer",
            }
    except Exception:
        env.close()
        _release_run_locks()
        raise

    args.tensorboard_log.mkdir(parents=True, exist_ok=True)
    args.save_path.parent.mkdir(parents=True, exist_ok=True)
    callback_items: list[BaseCallback] = [
        LeagueResultCallback(
            payoffs,
            candidate_id=args.candidate_id,
            payoff_path=args.payoffs,
            rollout_metadata_path=args.rollout_metadata,
            transition_metadata_path=args.transition_metadata,
        ),
        FrozenSnapshotCallback(
            manifest,
            manifest_path=args.manifest,
            snapshot_dir=args.snapshot_dir,
            save_freq=args.snapshot_freq,
            candidate_id=args.candidate_id,
        ),
    ]
    probe_callback: ValidationProbeCallback | None = None
    if probes is not None:
        safe_candidate = "".join(
            char if char.isalnum() or char in "_-" else "_"
            for char in args.candidate_id
        )
        best_save_path = args.best_save_path
        if best_save_path is None and args.restore_best_validation:
            best_save_path = args.save_path.with_name(args.save_path.name + "_best")
        probe_callback = ValidationProbeCallback(
            probes,
            candidate_id=args.candidate_id,
            output_dir=args.probe_dir / safe_candidate,
            best_save_path=best_save_path,
            anchor_kl_budget=args.anchor_kl_budget,
        )
        callback_items.append(probe_callback)
        print(
            f"Validation probes: {len(probes)} fixed MB rows -> "
            f"{args.probe_dir / safe_candidate / 'latest.json'}",
            flush=True,
        )
    callbacks = CallbackList(callback_items)

    print(
        f"League {manifest.league_id}: {len(manifest.members)} frozen opponents, "
        f"sampler={manifest.sampler}, candidate={args.candidate_id}, "
        f"candidate_roles=alternating p1/p2, preview={args.preview_mode}",
        flush=True,
    )
    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=callbacks,
            reset_num_timesteps=args.resume is None,
            progress_bar=False,
        )
    except KeyboardInterrupt:
        print("\n[Interrupt] saving candidate and payoff table", flush=True)
    finally:
        restored_best_validation = False
        if (
            args.restore_best_validation
            and probe_callback is not None
            and probe_callback.best_path is not None
            and probe_callback.best_path.is_file()
        ):
            # Restore policy weights only so the live environment, counters,
            # and payoff accounting remain attached to this run.
            best_model = load_maskable_ppo(probe_callback.best_path, device=args.device)
            model.policy.load_state_dict(best_model.policy.state_dict())
            del best_model
            restored_best_validation = True
        model.save(str(args.save_path))
        payoffs.save(args.payoffs)
        logger = getattr(model, "_logger", None)
        metadata = {
            "candidate_id": args.candidate_id,
            "arm_label": args.arm_label,
            "timesteps": int(model.num_timesteps),
            "manifest": str(args.manifest),
            "training_sampler": manifest.sampler,
            "fixed_opponent_id": args.fixed_opponent_id,
            "initialization_mode": (
                "resume" if args.resume is not None else "fresh_ppo_from_bc"
            ),
            "initial_bc_model": str(args.bc_model.resolve()),
            "initial_bc_model_sha256": _sha256(args.bc_model),
            "population_member_ids": [member.member_id for member in manifest.members],
            "hyperparameters": {
                "timesteps_requested": int(args.timesteps),
                "learning_rate": float(args.learning_rate),
                "n_steps": int(args.n_steps),
                "batch_size": int(args.batch_size),
                "ent_coef": float(args.ent_coef),
                "clip_range": float(args.clip_range),
                "target_kl": float(args.target_kl),
                "gamma": float(args.reward_gamma),
                "n_epochs": int(args.n_epochs),
                "critic_warmup_updates": int(args.critic_warmup_updates),
                "actor_lr_scale": float(args.actor_lr_scale),
                "anchor_kl_coef": float(args.anchor_kl_coef),
                "anchor_kl_budget": args.anchor_kl_budget,
                "anchor_kl_adapt_rate": float(args.anchor_kl_adapt_rate),
                "critic_lr_scale": float(args.critic_lr_scale),
                "critic_extra_epochs": int(args.critic_extra_epochs),
                "critic_only": bool(args.critic_only),
                "restore_best_validation": bool(args.restore_best_validation),
                "reward_mode": args.reward_mode,
                "reward_gamma": float(args.reward_gamma),
                "cycle_penalty": float(args.cycle_penalty),
                "cycle_window": int(args.cycle_window),
                "timeout_penalty": float(args.timeout_penalty),
                "snapshot_freq": int(args.snapshot_freq),
                "max_battle_turns": int(args.max_battle_turns),
                "max_same_turn_decisions": int(args.max_same_turn_decisions),
                "balance_opponent_policy_types": bool(args.balance_opponent_policy_types),
                "opponent_policy_kinds": args.opponent_policy_kinds,
            },
            "initializer": {
                "path": str(initial_path),
                "parity": initializer_parity,
            },
            "validation_probes": {
                "enabled": probes is not None,
                "manifest": str(args.probe_manifest.resolve()),
                "source": args.probe_source,
                "report": str(args.probe_report.resolve()),
                "raw_logs": str(args.probe_raw_logs.resolve()),
                "count": len(probes) if probes is not None else 0,
            },
            "behavior_contract": {
                "battle_format": BATTLE_FORMAT,
                "team": str(resolved_team_path),
                "team_sha256": _sha256(resolved_team_path),
                "team_assignment_mode": (
                    "symmetric_family_balanced" if team_scheduler is not None else "fixed"
                ),
                "team_corpus": (
                    str(args.team_corpus.resolve()) if args.team_corpus is not None else None
                ),
                "team_corpus_sha256": (
                    _sha256(args.team_corpus) if args.team_corpus is not None else None
                ),
                "team_split": args.team_split if team_scheduler is not None else None,
                "avoid_same_family": (
                    not args.allow_same_family if team_scheduler is not None else None
                ),
                "bc_seed": str(args.bc_model),
                "bc_seed_sha256": _sha256(args.bc_model),
                "observation_shape": [STACKED_N_TOKENS, N_FIELDS],
                "action_shape": [ACTION_SIZE, ACTION_SIZE],
                "protocol_log_observation": True,
                "rollout_selection": "stochastic_autoregressive_sample",
                "deterministic_selection": "normalized_autoregressive_joint_map",
                "typed_vocab": (
                    str(args.typed_vocab) if args.typed_vocab is not None else None
                ),
                "typed_vocab_sha256": (
                    _sha256(args.typed_vocab)
                    if args.typed_vocab is not None
                    else None
                ),
                "mechanics_encoding": args.mechanics_encoding,
            },
            "candidate_role_schedule": (
                "family_balanced_global_alternating"
                if team_scheduler is not None
                else "alternating_challenger"
            ),
            "rollout_seed_contract": {
                "policy_rng": True,
                "preview_rng": True,
                "showdown_rng": False,
                "mode": "policy_preview_only",
                "note": "poke-env's normal challenge protocol does not transmit a server simulator seed",
            },
            "preview_mode": args.preview_mode,
            "rollout_metadata": (
                str(args.rollout_metadata.resolve())
                if args.rollout_metadata is not None
                else None
            ),
            "transition_metadata": (
                str(args.transition_metadata.resolve())
                if args.transition_metadata is not None
                else None
            ),
            "transition_capture": args.transition_metadata is not None,
            "reward_contract": dict(getattr(raw_env, "reward_contract", {})),
            "reward_contract_hash": getattr(raw_env, "reward_contract_hash", None),
            "transition_contract_hash": getattr(raw_env, "transition_contract_hash", None),
            "team_scheduler": (
                {
                    "enabled": True,
                    "split": args.team_split,
                    "seed": args.seed,
                    "avoid_same_family": not args.allow_same_family,
                    "family_counts": team_scheduler.family_counts,
                    "team_counts": team_scheduler.team_counts,
                    "balance_opponent_policy_types": bool(args.balance_opponent_policy_types),
                    "opponent_policy_kinds": args.opponent_policy_kinds,
                    "policy_kind_counts": opponents.policy_kind_counts,
                }
                if team_scheduler is not None
                else {"enabled": False}
            ),
            "best_validation": {
                "path": (
                    str(probe_callback.best_path)
                    if probe_callback is not None and probe_callback.best_path is not None
                    else None
                ),
                "step": probe_callback.best_step if probe_callback is not None else None,
                "metrics": probe_callback.best_metrics if probe_callback is not None else None,
                "restored": restored_best_validation,
            },
            "training_metrics": _logger_scalar_snapshot(logger),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        args.save_path.with_suffix(".json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        # Do not leave the run locked if a background logger or environment
        # resource stalls during interpreter shutdown.
        _release_run_locks()
        atexit.unregister(_release_run_locks)
        if logger is not None:
            # Short runs often finish immediately after ``train()``.  SB3
            # normally flushes before that call, so explicitly dump once more
            # to persist the final value/critic diagnostics to TensorBoard.
            logger.dump(step=int(model.num_timesteps))
            logger.close()
        env.close()
    print(f"Saved candidate to {args.save_path}.zip", flush=True)


if __name__ == "__main__":
    main()
