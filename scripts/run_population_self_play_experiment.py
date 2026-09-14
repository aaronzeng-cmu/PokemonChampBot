#!/usr/bin/env python3
"""Run a compute-matched Regulation MC population self-play experiment.

The runner keeps training and evaluation artifacts isolated per arm/seed.  The
learner is always a fresh PPO actor initialized from recovered V3a; the fixed
arm pins the opponent to V3a, while the PFSP arm samples the same frozen
population and adds immutable learner snapshots during training.  Evaluation
always uses the static seed manifest and a separate payoff file, so training
payoffs and newly created snapshots cannot leak into the holdout league.

Use ``--dry-run`` to validate paths and print the exact commands without
starting Showdown or a long GPU job.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.rl.league import LeagueManifest  # noqa: E402
from src.doubles.rl.league_opponents import resolve_checkpoint  # noqa: E402
from src.doubles.rl.evaluation_schedule import (  # noqa: E402
    build_evaluation_schedule,
    load_evaluation_schedule,
    save_evaluation_schedule,
)
from src.doubles.rl.robust_statistics import (  # noqa: E402
    PairedScore,
    paired_bootstrap_summary,
)
from src.doubles.rl.validation_probe import load_validation_probes  # noqa: E402
from src.doubles.teams.team_corpus import load_team_corpus  # noqa: E402
from config.settings import AUTHORITATIVE_REGULATION, is_authoritative_regulation  # noqa: E402


DEFAULT_CONFIG = ROOT / "config" / "league" / "population_self_play_v1.json"
DEFAULT_OUT = ROOT / "models" / "experiments" / "population_self_play_v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve(value: str | Path, *, root: Path = ROOT) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _safe_id(value: str) -> str:
    return "".join(char if char.isalnum() or char in "_-" else "_" for char in value)


def _load_config(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"experiment config must be an object: {path}")
    if int(payload.get("schema_version", 1)) != 1:
        raise ValueError("unsupported population self-play experiment schema")
    if not is_authoritative_regulation(
        payload.get("authoritative_regulation", AUTHORITATIVE_REGULATION)
    ):
        raise ValueError(
            f"population self-play is Regulation {AUTHORITATIVE_REGULATION}-authoritative"
        )
    return payload


def _validate_simulator_pin(config: dict[str, Any], *, root: Path = ROOT) -> dict[str, Any]:
    """Validate the generated Showdown build before any league run starts."""
    pin_path = _resolve(config["simulator_pin"], root=root)
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    checkout = _resolve(pin["checkout_relative_to_repo"], root=root)
    dist_path = checkout / "dist" / "sim" / "index.js"
    if not dist_path.is_file():
        raise FileNotFoundError(f"pinned simulator build not found: {dist_path}")
    actual_dist_sha256 = _sha256(dist_path)
    expected_dist_sha256 = str(pin.get("dist_sha256") or "").lower()
    if expected_dist_sha256 and actual_dist_sha256 != expected_dist_sha256:
        raise ValueError(
            f"simulator dist hash mismatch: expected {expected_dist_sha256}, got {actual_dist_sha256}"
        )
    return {
        "pin_path": pin_path,
        "pin_sha256": _sha256(pin_path),
        "repository": pin.get("repository"),
        "commit": pin.get("commit"),
        "package_version": pin.get("package_version"),
        "dist_path": dist_path,
        "dist_sha256": actual_dist_sha256,
    }


def _csv_ints(value: str | None) -> tuple[int, ...] | None:
    if value is None:
        return None
    result = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not result:
        raise ValueError("seed list must contain at least one integer")
    if len(set(result)) != len(result):
        raise ValueError("seed list must not contain duplicates")
    return result


def _validate_config(config: dict[str, Any], *, root: Path = ROOT) -> dict[str, Any]:
    simulator = _validate_simulator_pin(config, root=root)
    manifest_path = _resolve(config["population_manifest"], root=root)
    manifest = LeagueManifest.load(manifest_path)
    required_ids = {
        "bc_v3a_parent",
        "bc_matched_flat",
        "ppo_v6_historical",
        "bc_v3a_pool_exploiter",
        "bc_matched_pool_exploiter",
        "max_damage_pool",
        "random_pool_guardrail",
        "random_mirror_guardrail",
    }
    member_ids = {member.member_id for member in manifest.members}
    missing = sorted(required_ids - member_ids)
    if missing:
        raise ValueError(f"population manifest is missing required members: {missing}")
    parent = manifest.member("bc_v3a_parent")
    if parent.role != "parent" or parent.kind != "bc":
        raise ValueError("bc_v3a_parent must be the sole BC parent")
    for member in manifest.members:
        if member.checkpoint:
            resolve_checkpoint(member.checkpoint, root=root)

    init_checkpoint = _resolve(config["initial_bc_model"], root=root)
    if not init_checkpoint.is_file():
        raise FileNotFoundError(f"initial V3a checkpoint not found: {init_checkpoint}")
    typed_vocab_value = config.get("typed_vocab")
    typed_vocab = (
        _resolve(str(typed_vocab_value), root=root)
        if typed_vocab_value is not None
        else None
    )
    if typed_vocab is not None and not typed_vocab.is_file():
        raise FileNotFoundError(f"typed vocabulary not found: {typed_vocab}")
    mechanics_encoding = config.get("mechanics_encoding")
    if mechanics_encoding is not None and not isinstance(mechanics_encoding, bool):
        raise ValueError("mechanics_encoding must be boolean when supplied")
    if typed_vocab is not None and mechanics_encoding is None:
        raise ValueError(
            "typed_vocab requires an explicit mechanics_encoding setting"
        )
    probe_manifest = _resolve(
        config.get(
            "probe_manifest",
            "data/measurements/reg_mb_typed_v3/manifest.json",
        ),
        root=root,
    )
    probe_report = _resolve(
        config.get(
            "probe_report",
            "data/measurements/reg_mb_typed_v3/reports/v3a_validation_probes.json",
        ),
        root=root,
    )
    probe_raw_logs = _resolve(
        config.get("probe_raw_logs", "data/raw_logs/reg_mb"), root=root
    )
    if not probe_manifest.is_file():
        raise FileNotFoundError(f"validation probe manifest not found: {probe_manifest}")
    if not probe_report.is_file():
        raise FileNotFoundError(f"validation probe report not found: {probe_report}")
    if not probe_raw_logs.is_dir():
        raise FileNotFoundError(f"validation probe raw logs not found: {probe_raw_logs}")
    probe_source = str(config.get("probe_source", "reg_mb_typed_v3"))
    probe_count = int(config.get("probe_count", 24))
    if probe_count <= 0:
        raise ValueError("probe_count must be positive")
    # Validate the report's lineage and raw-log reconstruction before emitting
    # any training command.  train_league repeats this check in its own
    # process, but catching it here makes ``--dry-run`` truthful as well.
    load_validation_probes(
        report_path=probe_report,
        measurement_manifest=probe_manifest,
        raw_logs=probe_raw_logs,
        source_name=probe_source,
        count=probe_count,
    )
    team_corpus_value = config.get("training_team_corpus", config.get("team_corpus"))
    team_corpus_path: Path | None = None
    team_corpus = None
    team_split = str(config.get("training_team_split", config.get("team_split", "train")))
    allow_same_family_value = config.get("allow_same_family", False)
    if not isinstance(allow_same_family_value, bool):
        raise ValueError("allow_same_family must be boolean when supplied")
    allow_same_family = allow_same_family_value
    balance_policy_value = config.get(
        "balance_opponent_policy_types", team_corpus_value is not None
    )
    if not isinstance(balance_policy_value, bool):
        raise ValueError("balance_opponent_policy_types must be boolean when supplied")
    balance_opponent_policy_types = balance_policy_value
    if team_corpus_value is not None:
        team_corpus_path = _resolve(str(team_corpus_value), root=root)
        team_corpus = load_team_corpus(
            team_corpus_path,
            require_nonempty=True,
            require_showdown_verified=True,
        )
        entries = team_corpus.entries_for_split(team_split, require_showdown_verified=True)
        if not entries:
            raise ValueError(f"training team corpus split is empty: {team_split}")
        # The trainer uses this only as a bootstrap teambuilder.  The scheduler
        # replaces it on every reset with independent learner/opponent teams.
        team_path = entries[0].path
    else:
        if "learner_team" not in config:
            raise ValueError("experiment config needs learner_team or training_team_corpus")
        team_path = _resolve(config["learner_team"], root=root)
        if not team_path.is_file():
            raise FileNotFoundError(f"learner team not found: {team_path}")
    deployment_target = str(config.get("deployment_target", "")).strip().casefold()
    if deployment_target == "champions_live" and team_corpus_path is not None:
        raise ValueError(
            "champions_live experiments require the explicit dated deployment roster; "
            "use a non-live deployment_target for symmetric team-corpus runs"
        )
    if deployment_target == "champions_live" and team_corpus_path is None:
        live_team = (root / "teams" / "champions_live_team.txt").resolve()
        if _sha256(team_path) != _sha256(live_team):
            raise ValueError(
                "champions_live population experiments must use the exact "
                f"deployment roster {live_team}, got {team_path}"
            )

    arms = config.get("arms")
    if not isinstance(arms, list) or not arms:
        raise ValueError("experiment config needs at least one arm")
    arm_ids: set[str] = set()
    for arm in arms:
        if not isinstance(arm, dict):
            raise ValueError("each self-play arm must be an object")
        arm_id = str(arm.get("arm_id", "")).strip()
        if not arm_id or arm_id in arm_ids:
            raise ValueError(f"invalid or duplicate arm_id: {arm_id!r}")
        arm_ids.add(arm_id)
        sampler = str(arm.get("sampler", "")).casefold()
        if sampler not in {"fixed", "pfsp"}:
            raise ValueError(f"unsupported arm sampler: {sampler!r}")
        fixed_id = arm.get("fixed_opponent_id")
        if sampler == "fixed":
            if not fixed_id:
                raise ValueError(f"fixed arm {arm_id!r} needs fixed_opponent_id")
            fixed_member = manifest.member(str(fixed_id))
            if fixed_member.kind not in {"bc", "ppo", "max_damage"}:
                raise ValueError(
                    f"fixed arm {arm_id!r} must use a substantive opponent, got {fixed_member.kind}"
                )
        elif fixed_id is not None:
            raise ValueError(f"PFSP arm {arm_id!r} cannot pin fixed_opponent_id")

    seeds = tuple(int(seed) for seed in config.get("seeds", []))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("experiment config needs unique seeds")
    timesteps = int(config.get("timesteps", 0))
    if timesteps <= 0:
        raise ValueError("timesteps must be positive")
    ppo = config.get("ppo")
    if not isinstance(ppo, dict):
        raise ValueError("experiment config needs a ppo object")
    for key in ("learning_rate", "n_steps", "batch_size", "ent_coef", "clip_range", "target_kl"):
        if key not in ppo:
            raise ValueError(f"ppo config is missing {key!r}")
    if int(ppo["n_steps"]) <= 0 or int(ppo["batch_size"]) <= 0:
        raise ValueError("ppo n_steps and batch_size must be positive")
    if float(ppo.get("critic_lr_scale", 1.0)) <= 0:
        raise ValueError("ppo critic_lr_scale must be positive")
    if int(ppo.get("critic_extra_epochs", 0)) < 0:
        raise ValueError("ppo critic_extra_epochs must be non-negative")
    if not isinstance(ppo.get("critic_only", False), bool):
        raise ValueError("ppo critic_only must be boolean when supplied")
    if ppo.get("anchor_kl_budget") is not None and float(ppo["anchor_kl_budget"]) <= 0:
        raise ValueError("ppo anchor_kl_budget must be positive")
    if float(ppo.get("anchor_kl_adapt_rate", 0.0)) < 0:
        raise ValueError("ppo anchor_kl_adapt_rate must be non-negative")
    if timesteps % int(ppo["n_steps"]) != 0:
        raise ValueError("timesteps must be divisible by ppo.n_steps for update matching")
    snapshots = config.get("snapshots", {})
    if int(snapshots.get("frequency", 0)) <= 0:
        raise ValueError("snapshots.frequency must be positive")
    evaluation = config.get("evaluation", {})
    if int(evaluation.get("battles_per_member", 0)) <= 0:
        raise ValueError("evaluation.battles_per_member must be positive")
    reward = config.get("reward") or {}
    if str(reward.get("mode", "legacy_dense")) not in {
        "legacy_dense",
        "terminal_potential",
    }:
        raise ValueError("reward.mode must be legacy_dense or terminal_potential")
    reward_gamma = float(reward.get("gamma", 0.99))
    if not 0.0 < reward_gamma <= 1.0:
        raise ValueError("reward.gamma must be in (0, 1]")
    cycle_penalty = float(reward.get("cycle_penalty", 0.0))
    if cycle_penalty < 0:
        raise ValueError("reward.cycle_penalty must be non-negative")
    if int(reward.get("cycle_window", 4)) <= 0:
        raise ValueError("reward.cycle_window must be positive")
    return {
        "manifest_path": manifest_path,
        "manifest": manifest,
        "init_checkpoint": init_checkpoint,
        "typed_vocab": typed_vocab,
        "mechanics_encoding": mechanics_encoding,
        "probe_manifest": probe_manifest,
        "probe_report": probe_report,
        "probe_raw_logs": probe_raw_logs,
        "probe_source": probe_source,
        "probe_count": probe_count,
        "team_path": team_path,
        "team_corpus_path": team_corpus_path,
        "team_corpus": team_corpus,
        "team_split": team_split,
        "allow_same_family": allow_same_family,
        "balance_opponent_policy_types": balance_opponent_policy_types,
        "deployment_target": deployment_target or None,
        "arms": arms,
        "seeds": seeds,
        "timesteps": timesteps,
        "ppo": ppo,
        "snapshots": snapshots,
        "evaluation": evaluation,
        "reward": reward,
        "simulator": simulator,
    }


def _training_command(
    *,
    resolved: dict[str, Any],
    arm: dict[str, Any],
    seed: int,
    run_dir: Path,
    device: str,
) -> list[str]:
    ppo = resolved["ppo"]
    evaluation = resolved["evaluation"]
    manifest_path: Path = resolved["manifest_path"]
    init_checkpoint: Path = resolved["init_checkpoint"]
    team_path: Path = resolved["team_path"]
    arm_id = str(arm["arm_id"])
    candidate_id = f"population_{_safe_id(arm_id)}_s{seed}"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "train_league.py"),
        "--seed-manifest",
        str(manifest_path),
        "--manifest",
        str(run_dir / "training_manifest.json"),
        "--payoffs",
        str(run_dir / "training_payoffs.json"),
        "--candidate-id",
        candidate_id,
        "--arm-label",
        arm_id,
        "--bc-model",
        str(init_checkpoint),
        "--team",
        str(team_path),
        "--timesteps",
        str(resolved["timesteps"]),
        "--snapshot-freq",
        str(int(resolved["snapshots"]["frequency"])),
        "--learning-rate",
        str(float(ppo["learning_rate"])),
        "--n-steps",
        str(int(ppo["n_steps"])),
        "--batch-size",
        str(int(ppo["batch_size"])),
        "--ent-coef",
        str(float(ppo["ent_coef"])),
        "--clip-range",
        str(float(ppo["clip_range"])),
        "--target-kl",
        str(float(ppo["target_kl"])),
        "--n-epochs",
        str(int(ppo.get("n_epochs", 2))),
        "--critic-warmup-updates",
        str(int(ppo.get("critic_warmup_updates", 0))),
        "--actor-lr-scale",
        str(float(ppo.get("actor_lr_scale", 1.0))),
        "--critic-lr-scale",
        str(float(ppo.get("critic_lr_scale", 1.0))),
        "--critic-extra-epochs",
        str(int(ppo.get("critic_extra_epochs", 0))),
        "--anchor-kl-coef",
        str(float(ppo.get("anchor_kl_coef", 0.0))),
        "--seed",
        str(seed),
        "--device",
        device,
        "--max-battle-turns",
        str(int(evaluation.get("max_battle_turns", 100))),
        "--max-same-turn-decisions",
        str(int(evaluation.get("max_same_turn_decisions", 20))),
        "--preview-mode",
        str(evaluation.get("preview_mode", "coverage")),
        "--snapshot-dir",
        str(run_dir / "snapshots"),
        "--rollout-metadata",
        str(run_dir / "rollouts.jsonl"),
        "--probe-dir",
        str(run_dir / "probes"),
        "--probe-manifest",
        str(resolved["probe_manifest"]),
        "--probe-source",
        str(resolved["probe_source"]),
        "--probe-report",
        str(resolved["probe_report"]),
        "--probe-raw-logs",
        str(resolved["probe_raw_logs"]),
        "--probe-count",
        str(int(resolved["probe_count"])),
        "--tensorboard-log",
        str(run_dir / "tensorboard"),
        "--save-path",
        str(run_dir / "candidate"),
    ]
    if bool(ppo.get("critic_only", False)):
        command.append("--critic-only")
    if ppo.get("anchor_kl_budget") is not None:
        command.extend(["--anchor-kl-budget", str(float(ppo["anchor_kl_budget"]))])
    command.extend(
        [
            "--anchor-kl-adapt-rate",
            str(float(ppo.get("anchor_kl_adapt_rate", 0.0))),
            "--best-save-path",
            str(run_dir / "candidate_best"),
        ]
    )
    if bool(ppo.get("restore_best_validation", False)):
        command.append("--restore-best-validation")
    reward = resolved.get("reward") or {}
    command.extend(
        [
            "--reward-mode",
            str(reward.get("mode", "legacy_dense")),
            "--reward-gamma",
            str(float(reward.get("gamma", 0.99))),
            "--cycle-penalty",
            str(float(reward.get("cycle_penalty", 0.0))),
            "--cycle-window",
            str(int(reward.get("cycle_window", 4))),
            "--timeout-penalty",
            str(float(reward.get("timeout_penalty", 0.0))),
        ]
    )
    typed_vocab: Path | None = resolved["typed_vocab"]
    if typed_vocab is not None:
        command.extend(["--typed-vocab", str(typed_vocab)])
    mechanics_encoding = resolved["mechanics_encoding"]
    if mechanics_encoding is not None:
        command.append(
            "--mechanics-encoding" if mechanics_encoding else "--no-mechanics-encoding"
        )
    fixed_id = arm.get("fixed_opponent_id")
    if fixed_id:
        command.extend(["--fixed-opponent-id", str(fixed_id)])
    if resolved.get("team_corpus_path") is not None:
        command.extend(
            [
                "--team-corpus",
                str(resolved["team_corpus_path"]),
                "--team-split",
                str(resolved["team_split"]),
            ]
        )
        if bool(resolved.get("allow_same_family")):
            command.append("--allow-same-family")
    if bool(resolved.get("balance_opponent_policy_types")):
        command.append("--balance-opponent-policy-types")
    return command


def _evaluation_command(
    *,
    resolved: dict[str, Any],
    seed: int,
    arm: dict[str, Any],
    run_dir: Path,
    device: str,
    schedule_path: Path | None = None,
    checkpoint_name: str = "candidate.zip",
    holdout_suffix: str = "holdout",
    payoffs_name: str = "holdout_payoffs.json",
) -> tuple[list[str], str, Path]:
    evaluation = resolved["evaluation"]
    candidate_id = f"population_{_safe_id(str(arm['arm_id']))}_s{seed}"
    holdout_id = f"{candidate_id}_{_safe_id(holdout_suffix)}"
    candidate = run_dir / checkpoint_name
    holdout_payoffs = run_dir / payoffs_name
    command = [
        sys.executable,
        str(ROOT / "scripts" / "evaluate_league.py"),
        str(candidate),
        "--manifest",
        str(resolved["manifest_path"]),
        "--team",
        str(resolved["team_path"]),
        "--payoffs",
        str(holdout_payoffs),
        "--candidate-id",
        holdout_id,
        "--battles-per-member",
        str(int(evaluation["battles_per_member"])),
        "--side-balanced",
        "--preview-mode",
        str(evaluation.get("preview_mode", "coverage")),
        "--max-battle-turns",
        str(int(evaluation.get("max_battle_turns", 100))),
        "--max-same-turn-decisions",
        str(int(evaluation.get("max_same_turn_decisions", 20))),
        "--max-battle-seconds",
        str(float(evaluation.get("max_battle_seconds", 60.0))),
        "--max-consecutive-state-cycles",
        str(int(evaluation.get("max_consecutive_state_cycles", 4))),
        "--device",
        device,
    ]
    if schedule_path is not None:
        command.extend(["--schedule", str(schedule_path)])
    typed_vocab: Path | None = resolved["typed_vocab"]
    if typed_vocab is not None:
        command.extend(["--typed-vocab", str(typed_vocab)])
    mechanics_encoding = resolved["mechanics_encoding"]
    if mechanics_encoding is not None:
        command.append(
            "--mechanics-encoding" if mechanics_encoding else "--no-mechanics-encoding"
        )
    report_path = holdout_payoffs.with_name(f"{holdout_id}_evaluation.json")
    return command, holdout_id, report_path


def _outcome_point(value: object) -> float:
    outcome = str(value).strip().lower()
    if outcome == "win":
        return 1.0
    if outcome == "draw":
        return 0.5
    if outcome == "loss":
        return 0.0
    raise ValueError(f"unsupported evaluation outcome: {value!r}")


def paired_initializer_comparison(
    candidate_report: dict[str, Any],
    initializer_report: dict[str, Any],
    *,
    seed: int,
    bootstrap_replicates: int = 2000,
    minimum_delta_lower: float = 0.0,
    minimum_probability: float = 0.5,
) -> dict[str, Any]:
    """Compare a trained candidate with its zero-update initializer.

    Both reports must use the same materialized evaluation schedule.  Outcome
    positions are schedule-matched by opponent, orientation, and battle index.
    Poke-env's ordinary challenge protocol cannot set Showdown's server RNG, so
    the report states that limitation instead of claiming RNG-paired battles.
    """

    candidate_schedule = candidate_report.get("evaluation_schedule") or {}
    initializer_schedule = initializer_report.get("evaluation_schedule") or {}
    candidate_sha = candidate_schedule.get("sha256")
    initializer_sha = initializer_schedule.get("sha256")
    schedule_match = bool(candidate_sha) and candidate_sha == initializer_sha
    rows: list[PairedScore] = []
    shape_errors: list[str] = []
    if schedule_match:
        candidate_orientations = candidate_report.get("orientations") or {}
        initializer_orientations = initializer_report.get("orientations") or {}
        for member_id in sorted(set(candidate_orientations) | set(initializer_orientations)):
            candidate_sides = candidate_orientations.get(member_id) or {}
            initializer_sides = initializer_orientations.get(member_id) or {}
            for side in ("candidate_challenges", "opponent_challenges"):
                candidate_outcomes = list((candidate_sides.get(side) or {}).get("outcomes") or [])
                initializer_outcomes = list((initializer_sides.get(side) or {}).get("outcomes") or [])
                if len(candidate_outcomes) != len(initializer_outcomes):
                    shape_errors.append(
                        f"{member_id}/{side}: {len(candidate_outcomes)} != {len(initializer_outcomes)}"
                    )
                    continue
                rows.extend(
                    PairedScore(
                        candidate=_outcome_point(candidate_outcome),
                        reference=_outcome_point(initializer_outcome),
                        stratum=f"{member_id}:{side}",
                    )
                    for candidate_outcome, initializer_outcome in zip(
                        candidate_outcomes, initializer_outcomes, strict=True
                    )
                )
    summary = paired_bootstrap_summary(
        rows,
        seed=int(seed),
        replicates=int(bootstrap_replicates),
    )
    interval = summary.get("bootstrap_ci95") or {}
    lower = interval.get("lower")
    probability = summary.get("bootstrap_probability_delta_gt_zero")
    gates = {
        "same_materialized_schedule": schedule_match,
        "complete_schedule_pairing": not shape_errors and bool(rows),
        "positive_delta_lower_bound": (
            lower is not None and float(lower) > float(minimum_delta_lower)
        ),
        "probability_of_improvement": (
            probability is not None and float(probability) >= float(minimum_probability)
        ),
    }
    return {
        "definition": (
            "candidate minus zero-update initializer; paired by materialized "
            "opponent/orientation/battle position and stratified by opponent/orientation"
        ),
        "candidate_schedule_sha256": candidate_sha,
        "initializer_schedule_sha256": initializer_sha,
        "policy_preview_rng_paired": schedule_match,
        "showdown_server_rng_paired": False,
        "showdown_rng_note": (
            "poke-env ordinary challenge battles do not transmit a Showdown simulator seed"
        ),
        "shape_errors": shape_errors,
        "statistics": summary,
        "thresholds": {
            "minimum_delta_lower": float(minimum_delta_lower),
            "minimum_bootstrap_probability_delta_gt_zero": float(minimum_probability),
        },
        "gates": gates,
        "pass": all(gates.values()),
    }


def _run(command: list[str], *, cwd: Path, dry_run: bool, log_path: Path | None = None) -> None:
    print("[population-self-play]", " ".join(command), flush=True)
    if dry_run:
        return

    # Stream the child output instead of buffering it until the command exits.
    # Training can spend several minutes in a battle or cleanup path, and a
    # buffered ``subprocess.run(capture_output=True)`` made a live process look
    # indistinguishable from a crashed one.  Keep the same combined stdout /
    # stderr log on disk while also flushing each line to the launcher console.
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)

    tail: list[str] = []
    log_handle = log_path.open("w", encoding="utf-8") if log_path is not None else None
    process: subprocess.Popen[str] | None = None
    try:
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            # Python children otherwise block-buffer stdout when it is piped,
            # defeating the live-progress guarantee on Windows and POSIX.
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            if log_handle is not None:
                log_handle.write(line)
                log_handle.flush()
            tail.append(line)
            if len(tail) > 200:
                del tail[:-200]
        returncode = process.wait()
    finally:
        if log_handle is not None:
            log_handle.close()

    if returncode:
        output_tail = "".join(tail)[-4000:]
        raise RuntimeError(
            f"command failed ({returncode}): {' '.join(command)}\n{output_tail}"
        )


def _score_from_counts(payload: dict[str, Any] | None) -> float | None:
    if not payload:
        return None
    score = payload.get("score")
    return None if score is None else float(score)


def _ci_lower(payload: dict[str, Any] | None) -> float | None:
    if not payload:
        return None
    interval = payload.get("score_confidence_interval_95")
    if not isinstance(interval, (list, tuple)) or not interval or interval[0] is None:
        return None
    return float(interval[0])


def _is_retryable_zero_step_artifact(candidate_path: Path) -> bool:
    """Recognize a checkpoint saved by a failed pre-rollout startup.

    ``train_league.py`` deliberately saves a diagnostic checkpoint in its
    cleanup path.  If model construction/reset fails before the first PPO
    transition, that artifact is safe to replace on an automatic retry; a
    partially trained checkpoint is never silently overwritten.
    """
    metadata_path = candidate_path.with_suffix(".json")
    if not metadata_path.is_file():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    try:
        return int(metadata.get("timesteps", -1)) == 0
    except (TypeError, ValueError):
        return False


def _orientation_summary(report: dict[str, Any]) -> dict[str, Any]:
    points = {"candidate_challenges": 0.0, "opponent_challenges": 0.0}
    games = {key: 0 for key in points}
    for member_sides in (report.get("orientations") or {}).values():
        if not isinstance(member_sides, dict):
            continue
        for side, payload in member_sides.items():
            if side not in points or not isinstance(payload, dict):
                continue
            n = int(payload.get("games") or 0)
            points[side] += float(payload.get("wins") or 0) + 0.5 * float(payload.get("draws") or 0)
            games[side] += n
    scores = {
        side: (points[side] / games[side] if games[side] else None)
        for side in points
    }
    difference = None
    if scores["candidate_challenges"] is not None and scores["opponent_challenges"] is not None:
        difference = abs(scores["candidate_challenges"] - scores["opponent_challenges"])
    return {"scores": scores, "games": games, "absolute_score_difference": difference}


def _stratum_gate(
    report: dict[str, Any],
    *,
    member_ids: Iterable[str],
    minimum_games: int,
    minimum_score: float,
) -> dict[str, Any]:
    strata = report.get("strata") or {}
    result: dict[str, Any] = {}
    for stratum in ("forced_switch", "endgame"):
        member_rows: dict[str, Any] = {}
        for member_id in member_ids:
            row = (strata.get(member_id) or {}).get(stratum) or {}
            games = int(row.get("games") or 0)
            score = _score_from_counts(row)
            member_rows[member_id] = {
                "games": games,
                "score": score,
                "pass": games >= minimum_games and score is not None and score >= minimum_score,
            }
        result[stratum] = member_rows
    return result


def _probe_gate(probe_dir: Path, candidate_id: str, *, max_joint_drop: float, max_slot_drop: float) -> dict[str, Any]:
    safe = _safe_id(candidate_id)
    history_path = probe_dir / safe / "history.jsonl"
    if not history_path.is_file():
        return {"available": False, "pass": False, "reason": "missing validation-probe history"}
    rows: list[dict[str, Any]] = []
    for line in history_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            value = json.loads(line)
            if isinstance(value, dict) and isinstance(value.get("metrics"), dict):
                rows.append(value)
    if len(rows) < 2:
        return {"available": False, "pass": False, "reason": "validation-probe history has fewer than two reports"}
    initial = rows[0]["metrics"]
    final = rows[-1]["metrics"]
    joint_drop = float(initial.get("joint_top1", 0.0)) - float(final.get("joint_top1", 0.0))
    slot_drop = float(initial.get("slot_top1", 0.0)) - float(final.get("slot_top1", 0.0))
    legal_rate = float(final.get("legal_rate", 0.0))
    return {
        "available": True,
        "pass": legal_rate >= 1.0 and joint_drop <= max_joint_drop and slot_drop <= max_slot_drop,
        "initial": initial,
        "final": final,
        "joint_drop": joint_drop,
        "slot_drop": slot_drop,
        "legal_rate": legal_rate,
    }


def summarize_evaluation(
    report: dict[str, Any],
    *,
    resolved: dict[str, Any],
) -> dict[str, Any]:
    """Extract the experiment gates from one frozen-holdout report."""
    evaluation = resolved["evaluation"]
    member_rows = report.get("members") or {}
    parent_id = "bc_v3a_parent"
    max_damage_id = "max_damage_pool"
    parent_score = _score_from_counts(member_rows.get(parent_id))
    max_damage_score = _score_from_counts(member_rows.get(max_damage_id))
    parent_ci_low = _ci_lower(member_rows.get(parent_id))
    max_damage_ci_low = _ci_lower(member_rows.get(max_damage_id))
    overall = report.get("promotion") or {}
    ci = overall.get("overall_score_confidence_interval_95") or [None, None]
    ci_low = float(ci[0]) if ci and ci[0] is not None else None
    orientation = _orientation_summary(report)
    orientation_by_member = {
        member_id: _orientation_summary({"orientations": {member_id: member_sides}})
        for member_id, member_sides in (report.get("orientations") or {}).items()
        if isinstance(member_sides, dict)
    }
    orientation_differences = [
        value["absolute_score_difference"]
        for value in orientation_by_member.values()
        if value["absolute_score_difference"] is not None
    ]
    max_orientation_difference = max(orientation_differences, default=None)
    no_progress = list(report.get("no_progress_violations") or [])
    state_cycle_violations = list(report.get("state_cycle_violations") or [])
    same_turn_violations = list(report.get("same_turn_violations") or [])
    wall_timeout_violations = list(report.get("wall_timeout_violations") or [])
    incomplete_evaluations = list(report.get("incomplete_evaluations") or [])
    evaluator_promotion = bool(overall.get("promoted", False))
    turn_limit_hits = sum(
        int(side_payload.get("turn_limit_hits") or 0)
        for member_sides in (report.get("orientations") or {}).values()
        if isinstance(member_sides, dict)
        for side_payload in member_sides.values()
        if isinstance(side_payload, dict)
    )
    strata = _stratum_gate(
        report,
        member_ids=(parent_id, max_damage_id),
        minimum_games=int(evaluation.get("minimum_stratum_games", 2)),
        minimum_score=float(evaluation.get("minimum_stratum_score", 0.5)),
    )
    strata_pass = all(
        row["pass"]
        for member_rows_for_stratum in strata.values()
        for row in member_rows_for_stratum.values()
    )
    gates = {
        "beats_v3a": (
            parent_score is not None
            and parent_score > float(evaluation.get("minimum_score_vs_v3a", 0.5))
            and parent_ci_low is not None
            and parent_ci_low > float(evaluation.get("minimum_member_ci_lower", 0.5))
        ),
        "beats_max_damage": (
            max_damage_score is not None
            and max_damage_score > float(evaluation.get("minimum_score_vs_max_damage", 0.5))
            and max_damage_ci_low is not None
            and max_damage_ci_low > float(evaluation.get("minimum_member_ci_lower", 0.5))
        ),
        "positive_overall_confidence": ci_low is not None and ci_low > float(evaluation.get("minimum_overall_ci_lower", 0.5)),
        "evaluator_promotion": evaluator_promotion,
        "no_turn_limit_hits": turn_limit_hits == 0,
        # Action-name no-progress is a diagnostic (Protect/setup can be
        # strategically correct). Exact state cycles and operational failures
        # remain hard gates below.
        "no_same_turn_violations": not same_turn_violations,
        "no_wall_timeouts": not wall_timeout_violations,
        "complete_evaluation": not incomplete_evaluations,
        # Use the aggregate paired orientation difference for the gate.  The
        # per-member maximum remains a useful diagnostic, but with small
        # batches one noisy opponent slice should not veto an otherwise
        # balanced candidate.
        "orientation_balance": (
            orientation["absolute_score_difference"] is not None
            and orientation["absolute_score_difference"]
            <= float(evaluation.get("max_orientation_score_difference", 0.15))
        ),
        "no_state_cycle_violations": not state_cycle_violations,
        "forced_switch_endgame": strata_pass,
    }
    substantive_ids = [
        member.member_id
        for member in resolved["manifest"].members
        if member.kind != "random"
    ]
    guardrail_ids = [
        member.member_id
        for member in resolved["manifest"].members
        if member.kind == "random"
    ]

    def _group_score(member_ids: list[str]) -> float | None:
        selected = [member_rows.get(member_id) for member_id in member_ids]
        selected = [row for row in selected if isinstance(row, dict)]
        games = sum(int(row.get("games") or 0) for row in selected)
        if games <= 0:
            return None
        points = sum(
            float(row.get("wins") or 0) + 0.5 * float(row.get("draws") or 0)
            for row in selected
        )
        return points / games

    return {
        "parent_score": parent_score,
        "max_damage_score": max_damage_score,
        "parent_ci_lower": parent_ci_low,
        "max_damage_ci_lower": max_damage_ci_low,
        "overall_score": overall.get("overall_win_rate"),
        "overall_score_ci_95": list(ci),
        "orientation": orientation,
        "orientation_by_member": orientation_by_member,
        "max_orientation_difference": max_orientation_difference,
        "orientation_gate_metric": "aggregate",
        "turn_limit_hits": turn_limit_hits,
        "no_progress_violations": len(no_progress),
        "no_progress_is_diagnostic": True,
        "state_cycle_violations": len(state_cycle_violations),
        "same_turn_violations": len(same_turn_violations),
        "wall_timeout_violations": len(wall_timeout_violations),
        "incomplete_evaluations": len(incomplete_evaluations),
        "evaluator_promotion": evaluator_promotion,
        "strata": strata,
        "substantive_opponents": {
            "member_ids": substantive_ids,
            "score": _group_score(substantive_ids),
        },
        "random_guardrails": {
            "member_ids": guardrail_ids,
            "score": _group_score(guardrail_ids),
        },
        "gates": gates,
        "all_gates_pass": all(gates.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--arms", default=None, help="Comma-separated arm IDs (default: all configured arms)")
    parser.add_argument("--seeds", default=None, help="Comma-separated seeds (default: all configured seeds)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--reward-mode",
        choices=("legacy_dense", "terminal_potential"),
        default=None,
        help="Override the config reward mode for a matched objective screen",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--allow-existing",
        action="store_true",
        help="Allow an existing candidate checkpoint in a run directory (use only for deliberate reruns)",
    )
    args = parser.parse_args()

    config_path = _resolve(args.config)
    config = _load_config(config_path)
    resolved = _validate_config(config)
    if args.reward_mode is not None:
        # Keep the rest of the reward signature (gamma/cycle/timeout settings)
        # identical while making objective-only comparisons reproducible from
        # one config.  Record the override in the plan below rather than
        # mutating the source JSON.
        resolved["reward"] = dict(resolved["reward"])
        resolved["reward"]["mode"] = args.reward_mode
    configured_arms = {str(arm["arm_id"]): arm for arm in resolved["arms"]}
    requested_arms = (
        tuple(part.strip() for part in args.arms.split(",") if part.strip())
        if args.arms
        else tuple(configured_arms)
    )
    unknown_arms = sorted(set(requested_arms) - set(configured_arms))
    if unknown_arms:
        raise SystemExit(f"unknown arm(s): {unknown_arms}")
    requested_seeds = _csv_ints(args.seeds) or resolved["seeds"]

    out_dir = _resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    schedule_paths: dict[int, Path] = {}
    for seed in requested_seeds:
        schedule_path = out_dir / "holdout_schedules" / f"seed_{seed}.json"
        if schedule_path.is_file():
            load_evaluation_schedule(
                schedule_path,
                resolved["manifest"],
                battles_per_member=int(resolved["evaluation"]["battles_per_member"]),
            )
        else:
            schedule = build_evaluation_schedule(
                resolved["manifest"],
                battles_per_member=int(resolved["evaluation"]["battles_per_member"]),
                seed=seed,
            )
            save_evaluation_schedule(schedule, schedule_path)
        schedule_paths[seed] = schedule_path
    plan: dict[str, Any] = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "planned" if args.dry_run else "running",
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "reward_mode_override": args.reward_mode,
        "population_manifest": str(resolved["manifest_path"]),
        "population_manifest_sha256": _sha256(resolved["manifest_path"]),
        "initial_bc_model": str(resolved["init_checkpoint"]),
        "initial_bc_model_sha256": _sha256(resolved["init_checkpoint"]),
        "typed_vocab": (
            str(resolved["typed_vocab"]) if resolved["typed_vocab"] is not None else None
        ),
        "typed_vocab_sha256": (
            _sha256(resolved["typed_vocab"])
            if resolved["typed_vocab"] is not None
            else None
        ),
        "mechanics_encoding": resolved["mechanics_encoding"],
        "learner_team": str(resolved["team_path"]),
        "learner_team_sha256": _sha256(resolved["team_path"]),
        "team_assignment": {
            "mode": (
                "symmetric_family_balanced"
                if resolved["team_corpus_path"] is not None
                else "fixed"
            ),
            "corpus": (
                str(resolved["team_corpus_path"])
                if resolved["team_corpus_path"] is not None
                else None
            ),
            "corpus_sha256": (
                _sha256(resolved["team_corpus_path"])
                if resolved["team_corpus_path"] is not None
                else None
            ),
            "split": resolved["team_split"] if resolved["team_corpus_path"] is not None else None,
            "avoid_same_family": (
                not resolved["allow_same_family"]
                if resolved["team_corpus_path"] is not None
                else None
            ),
            "family_first_sampling": (
                resolved["team_corpus"].family_first_sampling
                if resolved["team_corpus"] is not None
                else None
            ),
            "balance_opponent_policy_types": resolved["balance_opponent_policy_types"],
        },
        "deployment_target": resolved["deployment_target"],
        "simulator": {
            "pin": str(resolved["simulator"]["pin_path"]),
            "pin_sha256": resolved["simulator"]["pin_sha256"],
            "repository": resolved["simulator"]["repository"],
            "commit": resolved["simulator"]["commit"],
            "package_version": resolved["simulator"]["package_version"],
            "dist_sha256": resolved["simulator"]["dist_sha256"],
        },
        "authoritative_regulation": AUTHORITATIVE_REGULATION,
        "arms": list(requested_arms),
        "seeds": list(requested_seeds),
        "timesteps_per_run": resolved["timesteps"],
        "optimizer_updates_per_run": resolved["timesteps"] // int(resolved["ppo"]["n_steps"]),
        "timesteps_divisible_by_n_steps": resolved["timesteps"] % int(resolved["ppo"]["n_steps"]) == 0,
        "ppo_compute_signature": resolved["ppo"],
        "reward_signature": resolved["reward"],
        "holdout_schedules": {
            str(seed): {
                "path": str(path),
                "sha256": json.loads(path.read_text(encoding="utf-8")).get("sha256"),
            }
            for seed, path in schedule_paths.items()
        },
        "runs": [],
    }
    for arm_id in requested_arms:
        arm = configured_arms[arm_id]
        for seed in requested_seeds:
            run_dir = out_dir / _safe_id(arm_id) / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            train_command = _training_command(
                resolved=resolved, arm=arm, seed=seed, run_dir=run_dir, device=args.device
            )
            eval_command, holdout_id, eval_report_path = _evaluation_command(
                resolved=resolved,
                seed=seed,
                arm=arm,
                run_dir=run_dir,
                device=args.device,
                schedule_path=schedule_paths[seed],
            )
            initializer_eval_command, initializer_holdout_id, initializer_report_path = (
                _evaluation_command(
                    resolved=resolved,
                    seed=seed,
                    arm=arm,
                    run_dir=run_dir,
                    device=args.device,
                    schedule_path=schedule_paths[seed],
                    checkpoint_name="candidate_init.zip",
                    holdout_suffix="initializer_holdout",
                    payoffs_name="initializer_holdout_payoffs.json",
                )
            )
            candidate_path = run_dir / "candidate.zip"
            if candidate_path.is_file() and not args.allow_existing and not args.dry_run:
                if _is_retryable_zero_step_artifact(candidate_path):
                    print(
                        f"[population-self-play] retrying zero-step startup artifact: {candidate_path}",
                        flush=True,
                    )
                else:
                    raise SystemExit(
                        f"existing candidate checkpoint would be overwritten: {candidate_path}; "
                        "choose a new --out-dir or pass --allow-existing"
                    )
            run_record: dict[str, Any] = {
                "arm_id": arm_id,
                "sampler": arm["sampler"],
                "fixed_opponent_id": arm.get("fixed_opponent_id"),
                "seed": seed,
                "run_dir": str(run_dir),
                "candidate_id": f"population_{_safe_id(arm_id)}_s{seed}",
                "training_command": train_command,
                "evaluation_command": eval_command,
                "initializer_evaluation_command": initializer_eval_command,
                "holdout_candidate_id": holdout_id,
                "initializer_holdout_candidate_id": initializer_holdout_id,
                "candidate": str(candidate_path),
                "holdout_report": str(eval_report_path),
                "initializer_holdout_report": str(initializer_report_path),
                "holdout_schedule": str(schedule_paths[seed]),
                "status": "planned",
            }
            plan["runs"].append(run_record)
            plan_path = out_dir / "population_self_play_plan.json"
            plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
            if args.dry_run:
                continue
            try:
                _run(train_command, cwd=ROOT, dry_run=False, log_path=run_dir / "training.log")
                if not candidate_path.is_file():
                    raise RuntimeError(f"training completed without candidate checkpoint: {candidate_path}")
                _run(eval_command, cwd=ROOT, dry_run=False, log_path=run_dir / "holdout.log")
                if not eval_report_path.is_file():
                    raise RuntimeError(f"evaluation completed without report: {eval_report_path}")
                report = json.loads(eval_report_path.read_text(encoding="utf-8"))
                run_record["candidate_sha256"] = _sha256(candidate_path)
                initializer_path = run_dir / "candidate_init.zip"
                parity_path = run_dir / "candidate_init.parity.json"
                if not initializer_path.is_file():
                    raise RuntimeError(
                        f"training completed without zero-update initializer: {initializer_path}"
                    )
                run_record["initializer"] = {
                    "path": str(initializer_path),
                    "sha256": _sha256(initializer_path),
                    "parity": (
                        json.loads(parity_path.read_text(encoding="utf-8"))
                        if parity_path.is_file()
                        else None
                    ),
                }
                _run(
                    initializer_eval_command,
                    cwd=ROOT,
                    dry_run=False,
                    log_path=run_dir / "initializer_holdout.log",
                )
                if not initializer_report_path.is_file():
                    raise RuntimeError(
                        "initializer evaluation completed without report: "
                        f"{initializer_report_path}"
                    )
                initializer_report = json.loads(
                    initializer_report_path.read_text(encoding="utf-8")
                )
                run_record["evaluation"] = summarize_evaluation(report, resolved=resolved)
                evaluation_config = resolved["evaluation"]
                run_record["paired_initializer_comparison"] = paired_initializer_comparison(
                    report,
                    initializer_report,
                    seed=seed,
                    bootstrap_replicates=int(
                        evaluation_config.get("paired_bootstrap_replicates", 2000)
                    ),
                    minimum_delta_lower=float(
                        evaluation_config.get("minimum_initializer_delta_lower", 0.0)
                    ),
                    minimum_probability=float(
                        evaluation_config.get("minimum_initializer_probability", 0.5)
                    ),
                )
                run_record["probe"] = _probe_gate(
                    run_dir / "probes",
                    run_record["candidate_id"],
                    max_joint_drop=float(resolved["evaluation"].get("max_probe_joint_drop", 0.15)),
                    max_slot_drop=float(resolved["evaluation"].get("max_probe_slot_drop", 0.15)),
                )
                run_record["promotion_candidate"] = bool(
                    run_record["evaluation"]["all_gates_pass"]
                    and run_record["probe"]["pass"]
                    and run_record["paired_initializer_comparison"]["pass"]
                )
                runtime_manifest = run_dir / "training_manifest.json"
                if runtime_manifest.is_file():
                    runtime = LeagueManifest.load(runtime_manifest)
                    initial_ids = {item.member_id for item in resolved["manifest"].members}
                    run_record["frozen_snapshot_ids"] = [
                        member.member_id
                        for member in runtime.members
                        if member.member_id not in initial_ids
                    ]
                run_record["status"] = "completed"
            except Exception as exc:
                run_record["status"] = "failed"
                run_record["error"] = str(exc)
                plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
                raise
            plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    arm_summaries: dict[str, Any] = {}
    for arm_id in requested_arms:
        rows = [row for row in plan["runs"] if row["arm_id"] == arm_id]
        completed = [row for row in rows if row.get("status") == "completed"]
        promotion_results = [
            bool(row.get("promotion_candidate"))
            for row in completed
            if "promotion_candidate" in row
        ]
        arm_summaries[arm_id] = {
            "seed_count": len(rows),
            "completed_count": len(completed),
            "promotion_candidate_by_seed": promotion_results,
            "consistently_positive": bool(promotion_results) and all(promotion_results),
            "eligible_for_100k_extension": bool(promotion_results) and all(promotion_results),
            "note": (
                "Extend only when every configured seed passes the frozen-holdout, "
                "validation-probe, and paired-initializer gates."
            ),
        }
    plan["arm_summaries"] = arm_summaries
    plan["status"] = "planned" if args.dry_run else "completed"
    plan_path = out_dir / "population_self_play_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(plan_path), "status": plan["status"], "runs": len(plan["runs"])}, indent=2))


if __name__ == "__main__":
    main()
