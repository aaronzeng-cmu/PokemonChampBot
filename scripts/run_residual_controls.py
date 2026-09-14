#!/usr/bin/env python3
"""Run matched flat controls for the semantic-residual screen.

The residual screen already trained semantic arms from the recovered typed-flat
checkpoint.  This runner fills the missing causal control: for each seed it
trains a non-semantic, slot-1-conditioned flat model for the identical update
budget and objective, then compares it with both the full residual checkpoint
and that same checkpoint with ``alpha`` set to zero at evaluation time.

All comparisons are made with the deployed legal joint decoder.  Replay-level
paired bootstrap intervals are retained so a small residual effect is not
mistaken for ordinary continuation of the flat policy.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_ma_ablation import (  # noqa: E402
    _aggregate,
    _ordered_indices,
    _paired_bootstrap,
)
from src.core.model.transformer_bot import load_model
from src.core.training.data_contract import build_feature_contract
from src.core.training.mmap_dataset import DoublesMmapStore, build_chunked_dataset
from src.doubles.battle.joint_action_scorer import (
    score_additive_legal_joint_actions,
    score_autoregressive_legal_joint_actions,
)
from src.doubles.data.action_space_spec import ACTION_PASS, ACTION_UNKNOWN
from src.doubles.data.log_action_mask import _apply_joint_turn_constraints
from src.doubles.data.semantic_action import semantic_candidate_feature_tensors


def _csv(value: str, *, cast):
    values = [cast(item.strip()) for item in value.split(",") if item.strip()]
    if not values:
        raise ValueError("comma-separated value cannot be empty")
    return values


def _run(command: list[str], *, dry_run: bool) -> float | None:
    print("Running:", " ".join(command), flush=True)
    if dry_run:
        return None
    started = time.perf_counter()
    subprocess.run(command, cwd=ROOT, check=True)
    return max(0.0, time.perf_counter() - started)


def _semantic_batch(
    tokens: list[torch.Tensor],
    rosters: list[list[str]],
    vocab_path: Path,
    device: str,
) -> tuple[torch.Tensor, ...]:
    values0 = [
        semantic_candidate_feature_tensors(
            row,
            actor_slot=0,
            vocab_path=vocab_path,
            roster_species=rosters[pos],
        )
        for pos, row in enumerate(tokens)
    ]
    values1 = [
        semantic_candidate_feature_tensors(
            row,
            actor_slot=1,
            vocab_path=vocab_path,
            roster_species=rosters[pos],
        )
        for pos, row in enumerate(tokens)
    ]
    f0, s0, m0 = zip(*values0)
    f1, s1, m1 = zip(*values1)
    return (
        torch.from_numpy(np.stack(f0)).to(device),
        torch.from_numpy(np.stack(s0)).to(device),
        torch.from_numpy(np.stack(m0)).to(device),
        torch.from_numpy(np.stack(f1)).to(device),
        torch.from_numpy(np.stack(s1)).to(device),
        torch.from_numpy(np.stack(m1)).to(device),
    )


def _empty_row() -> dict[str, int]:
    return {
        "slot_hits": 0,
        "joint_hits": 0,
        "valid_slots": 0,
        "valid_joint_samples": 0,
    }


def _add_prediction(
    result: dict[str, dict[str, int]],
    key: str,
    pred: tuple[int, int],
    y0: int,
    y1: int,
) -> None:
    row = result.setdefault(key, _empty_row())
    valid0 = y0 != ACTION_UNKNOWN
    valid1 = y1 != ACTION_UNKNOWN
    row["valid_slots"] += int(valid0) + int(valid1)
    row["slot_hits"] += int(valid0 and pred[0] == y0)
    row["slot_hits"] += int(valid1 and pred[1] == y1)
    if valid0 and valid1:
        row["valid_joint_samples"] += 1
        row["joint_hits"] += int(pred == (y0, y1))


def _select_pair(
    logits0: torch.Tensor,
    conditional_logits1: torch.Tensor,
    mask0: torch.Tensor,
    mask1: torch.Tensor,
    *,
    force_switch: bool,
) -> tuple[int, int]:
    selected = score_autoregressive_legal_joint_actions(
        logits0,
        lambda a0: conditional_logits1[a0],
        mask0,
        lambda a0: torch.as_tensor(
            _apply_joint_turn_constraints(
                mask1.detach().cpu().numpy(),
                a0=a0,
                force_switch=force_switch,
            ),
            dtype=torch.bool,
            device=logits0.device,
        ),
    )
    return selected.actions


@torch.inference_mode()
def _score_flat(
    model_path: Path,
    mmap_dir: Path,
    indices: np.ndarray,
    *,
    batch_size: int,
    device: str,
    typed_vocab: Path | None,
    mechanics_encoding: bool,
) -> dict[str, dict[str, int]]:
    """Score a flat checkpoint and return counts grouped by replay ID."""
    ordered = _ordered_indices(mmap_dir, indices)
    dataset = build_chunked_dataset(mmap_dir, ordered)
    store = DoublesMmapStore(mmap_dir)
    rows = [store.get(int(index)) for index in ordered]
    replay_ids = [str(row["meta"].get("replay_id", "")) for row in rows]
    sample_kinds = [str((row["meta"] or {}).get("sample_kind", "turn")) for row in rows]
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model = load_model(
        model_path,
        device=device,
        expected_contract=build_feature_contract(
            typed_vocab_path=typed_vocab,
            mechanics_encoding=mechanics_encoding,
        ),
    )
    if model.config.semantic_actions:
        raise ValueError(f"Expected a flat checkpoint, got semantic model: {model_path}")
    result: dict[str, dict[str, int]] = {}
    cursor = 0
    for batch in loader:
        xb, y0, y1, mask0, mask1 = [value.to(device) for value in batch]
        pooled = model.encode_state(xb)
        logits0 = model.slot0_logits_from_pooled(pooled)
        conditional_logits1 = model.all_conditioned_slot1_logits(pooled)
        for local in range(len(xb)):
            force_switch = sample_kinds[cursor + local] == "force_switch"
            pred = _select_pair(
                logits0[local],
                conditional_logits1[local],
                mask0[local],
                mask1[local],
                force_switch=force_switch,
            )
            _add_prediction(
                result,
                replay_ids[cursor + local],
                pred,
                int(y0[local].item()),
                int(y1[local].item()),
            )
        cursor += len(xb)
    return result


@torch.inference_mode()
def _score_residual(
    model_path: Path,
    mmap_dir: Path,
    indices: np.ndarray,
    *,
    batch_size: int,
    device: str,
    typed_vocab: Path,
    mechanics_encoding: bool,
    zero_alpha: bool,
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, int]], dict[str, float]]:
    """Score residual-on/off policies and collect semantic contribution stats.

    Returns ``(policy_counts, changed_counts, contribution_summary)``.  The
    first element is grouped replay-level deployed accuracy.  ``changed`` has
    one row per replay with slot/joint decision changes.  Contribution RMS is
    computed over the final logits, with a relative ratio against flat logits.
    """
    ordered = _ordered_indices(mmap_dir, indices)
    dataset = build_chunked_dataset(mmap_dir, ordered)
    store = DoublesMmapStore(mmap_dir)
    rows = [store.get(int(index)) for index in ordered]
    replay_ids = [str(row["meta"].get("replay_id", "")) for row in rows]
    sample_kinds = [str((row["meta"] or {}).get("sample_kind", "turn")) for row in rows]
    rosters = [list((row["meta"] or {}).get("roster_species") or []) for row in rows]
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model = load_model(
        model_path,
        device=device,
        expected_contract=build_feature_contract(
            typed_vocab_path=typed_vocab,
            mechanics_encoding=mechanics_encoding,
        ),
    )
    if not (model.config.semantic_actions and model.config.semantic_residual):
        raise ValueError(f"Expected a semantic residual checkpoint: {model_path}")
    if model.semantic_residual_alpha is None:
        raise ValueError("Residual checkpoint has no semantic_residual_alpha parameter")

    alpha_original = model.semantic_residual_alpha.detach().clone()
    if zero_alpha:
        model.semantic_residual_alpha.data.zero_()

    result: dict[str, dict[str, int]] = {}
    changed: dict[str, dict[str, int]] = {}
    flat_sq = 0.0
    contribution_sq = 0.0
    contribution_count = 0
    cursor = 0
    try:
        for batch in loader:
            xb, y0, y1, mask0, mask1 = [value.to(device) for value in batch]
            token_rows = [row.cpu() for row in batch[0]]
            f0, s0, m0, f1, s1, m1 = _semantic_batch(
                token_rows,
                rosters[cursor : cursor + len(xb)],
                typed_vocab,
                device,
            )
            pooled = model.encode_state(xb)
            slot0_condition = y0.masked_fill(y0 == ACTION_UNKNOWN, ACTION_PASS)
            logits0, _ = model(
                xb,
                slot0_actions=slot0_condition,
                semantic_features0=f0,
                semantic_features1=f1,
                semantic_species_ids0=s0,
                semantic_move_ids0=m0,
                semantic_species_ids1=s1,
                semantic_move_ids1=m1,
            )
            conditional_logits1 = model.all_conditioned_policy_slot1_logits(
                pooled,
                f1,
                species_ids1=s1,
                move_ids1=m1,
            )

            # A residual checkpoint retains the flat path in its state dict.
            # Evaluate that path once with alpha=0, then restore the learned
            # coefficient for the requested full/zero policy.
            current_alpha = model.semantic_residual_alpha.detach().clone()
            model.semantic_residual_alpha.data.zero_()
            flat_logits0, _ = model(
                xb,
                slot0_actions=slot0_condition,
                semantic_features0=f0,
                semantic_features1=f1,
                semantic_species_ids0=s0,
                semantic_move_ids0=m0,
                semantic_species_ids1=s1,
                semantic_move_ids1=m1,
            )
            flat_conditional1 = model.all_conditioned_policy_slot1_logits(
                pooled,
                f1,
                species_ids1=s1,
                move_ids1=m1,
            )
            if not zero_alpha:
                model.semantic_residual_alpha.data.copy_(current_alpha)
            for local in range(len(xb)):
                force_switch = sample_kinds[cursor + local] == "force_switch"
                full_pred = _select_pair(
                    logits0[local] if not zero_alpha else flat_logits0[local],
                    conditional_logits1[local] if not zero_alpha else flat_conditional1[local],
                    mask0[local],
                    mask1[local],
                    force_switch=force_switch,
                )
                flat_pred = _select_pair(
                    flat_logits0[local],
                    flat_conditional1[local],
                    mask0[local],
                    mask1[local],
                    force_switch=force_switch,
                )
                key = replay_ids[cursor + local]
                _add_prediction(result, key, full_pred, int(y0[local]), int(y1[local]))
                changed_row = changed.setdefault(
                    key,
                    {"decisions": 0, "slot0_decisions": 0, "slot1_decisions": 0},
                )
                changed_row["decisions"] += int(full_pred != flat_pred)
                changed_row["slot0_decisions"] += int(full_pred[0] != flat_pred[0])
                changed_row["slot1_decisions"] += int(full_pred[1] != flat_pred[1])

                delta0 = logits0[local] - flat_logits0[local]
                delta1 = conditional_logits1[local] - flat_conditional1[local]
                flat_sq += float(flat_logits0[local].square().sum().item())
                flat_sq += float(flat_conditional1[local].square().sum().item())
                contribution_sq += float(delta0.square().sum().item())
                contribution_sq += float(delta1.square().sum().item())
                contribution_count += int(delta0.numel() + delta1.numel())
            cursor += len(xb)
    finally:
        model.semantic_residual_alpha.data.copy_(alpha_original)

    contribution_rms = float(np.sqrt(contribution_sq / max(1, contribution_count)))
    flat_rms = float(np.sqrt(flat_sq / max(1, contribution_count)))
    return result, changed, {
        "semantic_logit_contribution_rms": contribution_rms,
        "flat_logit_rms": flat_rms,
        "semantic_logit_contribution_relative_rms": contribution_rms / max(flat_rms, 1e-12),
        "semantic_alpha": float(alpha_original.item()),
    }


def _train_command(
    *,
    manifest: Path,
    source: str,
    seed: int,
    epochs: int,
    max_updates: int,
    batch_size: int,
    lr: float,
    illegal_mass_weight: float,
    out: Path,
    log_dir: Path,
    checkpoint_dir: Path,
    flat_init: Path,
    typed_vocab: Path,
    mechanics_encoding: bool,
    device: str,
) -> list[str]:
    command = [
        sys.executable,
        "scripts/train_bc.py",
        "--measurement-manifest",
        str(manifest),
        "--measurement-source",
        source,
        "--typed-vocab",
        str(typed_vocab),
        "--slot1-conditioned",
        "--init-model",
        str(flat_init),
        "--illegal-mass-weight",
        str(illegal_mass_weight),
        "--illegal-rank-weight",
        "0.0",
        "--illegal-rank-margin",
        "0.0",
        "--seed",
        str(seed),
        "--epochs",
        str(epochs),
        "--patience",
        str(epochs + 1),
        "--max-updates",
        str(max_updates),
        "--batch-size",
        str(batch_size),
        "--lr",
        str(lr),
        "--out",
        str(out),
        "--checkpoint-dir",
        str(checkpoint_dir),
        "--training-log-dir",
        str(log_dir),
        "--device",
        device,
        "--skip-post-eval",
    ]
    command.append("--mechanics-encoding" if mechanics_encoding else "--no-mechanics-encoding")
    return command


def _load_summary(log_dir: Path) -> dict:
    path = log_dir / "train_summary_latest.json"
    if not path.is_file():
        raise SystemExit(f"Training summary was not written: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flat-init", type=Path, required=True)
    parser.add_argument("--residual-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/measurements/reg_mb_typed_v3/manifest.json"))
    parser.add_argument("--source", default="reg_mb_typed_v3")
    parser.add_argument("--typed-vocab", type=Path, default=Path("config/datasets/reg_mb_typed_vocab_v2.json"))
    parser.add_argument("--seeds", default="20260827,20260828")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--max-updates", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--illegal-mass-weight", type=float, default=0.0)
    parser.add_argument("--mechanics-encoding", dest="mechanics_encoding", action="store_true", default=True)
    parser.add_argument("--no-mechanics-encoding", dest="mechanics_encoding", action="store_false")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, default=Path("models/experiments/residual_matched_controls_7m_v1"))
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        seeds = _csv(args.seeds, cast=int)
    except ValueError as exc:
        parser.error(str(exc))
    if not seeds or args.epochs <= 0 or args.max_updates <= 0 or args.batch_size <= 0 or args.lr <= 0:
        parser.error("seeds/epochs/max-updates/batch-size/lr must be positive")
    if args.illegal_mass_weight < 0 or args.bootstrap_samples <= 0:
        parser.error("illegal-mass-weight/bootstrap-samples must be non-negative/positive")

    flat_init = args.flat_init.resolve()
    residual_dir = args.residual_dir.resolve()
    manifest = args.manifest.resolve()
    typed_vocab = args.typed_vocab.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mmap_dir, _, _ = __import__("src.core.training.replay_splits", fromlist=["load_split_indices"]).load_split_indices(
        manifest, args.source, "train"
    )
    _, val_idx, _ = __import__("src.core.training.replay_splits", fromlist=["load_split_indices"]).load_split_indices(
        manifest, args.source, "validation"
    )
    if not args.dry_run:
        for label, path in (("flat checkpoint", flat_init), ("manifest", manifest), ("typed vocabulary", typed_vocab)):
            if not path.is_file():
                raise SystemExit(f"Missing {label}: {path}")
        control = load_model(
            flat_init,
            device="cpu",
            expected_contract=build_feature_contract(
                typed_vocab_path=typed_vocab,
                mechanics_encoding=args.mechanics_encoding,
            ),
        )
        if control.config.semantic_actions:
            raise SystemExit("--flat-init must be a non-semantic recovered flat checkpoint")

    all_results: list[dict] = []
    commands: list[list[str]] = []
    for seed in seeds:
        flat_checkpoint = out_dir / f"matched_flat_s{seed}.pt"
        log_dir = out_dir / "logs" / f"matched_flat_s{seed}"
        checkpoint_dir = out_dir / "checkpoints" / f"matched_flat_s{seed}"
        train = _train_command(
            manifest=manifest,
            source=args.source,
            seed=seed,
            epochs=args.epochs,
            max_updates=args.max_updates,
            batch_size=args.batch_size,
            lr=args.lr,
            illegal_mass_weight=args.illegal_mass_weight,
            out=flat_checkpoint,
            log_dir=log_dir,
            checkpoint_dir=checkpoint_dir,
            flat_init=flat_init,
            typed_vocab=typed_vocab,
            mechanics_encoding=args.mechanics_encoding,
            device=args.device,
        )
        commands.append(train)
        summary_path = log_dir / "train_summary_latest.json"
        if not args.dry_run and flat_checkpoint.is_file() and summary_path.is_file():
            print(f"Reusing completed matched-flat control: {flat_checkpoint}", flush=True)
            train_seconds = None
        else:
            train_seconds = _run(train, dry_run=args.dry_run)
        residual_checkpoint = residual_dir / f"residual_w0_s{seed}.pt"
        if not args.dry_run and not residual_checkpoint.is_file():
            raise SystemExit(f"Missing existing weight-0 residual checkpoint: {residual_checkpoint}")
        if args.dry_run:
            continue

        flat_rows = _score_flat(
            flat_checkpoint,
            mmap_dir,
            val_idx,
            batch_size=args.batch_size,
            device=args.device,
            typed_vocab=typed_vocab,
            mechanics_encoding=args.mechanics_encoding,
        )
        residual_rows, changed_rows, contribution = _score_residual(
            residual_checkpoint,
            mmap_dir,
            val_idx,
            batch_size=args.batch_size,
            device=args.device,
            typed_vocab=typed_vocab,
            mechanics_encoding=args.mechanics_encoding,
            zero_alpha=False,
        )
        alpha_zero_rows, _, _ = _score_residual(
            residual_checkpoint,
            mmap_dir,
            val_idx,
            batch_size=args.batch_size,
            device=args.device,
            typed_vocab=typed_vocab,
            mechanics_encoding=args.mechanics_encoding,
            zero_alpha=True,
        )
        summary = _load_summary(log_dir)
        common = {
            "seed": seed,
            "max_updates": args.max_updates,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "illegal_mass_weight": args.illegal_mass_weight,
            "illegal_rank_weight": 0.0,
            "illegal_rank_margin": 0.0,
            "slot1_conditioned": True,
            "mechanics_encoding": args.mechanics_encoding,
            "objective": "legal_choice_nll + illegal_mass_weight * illegal_mass_nll + illegal_rank_weight * illegal_rank_loss",
            "optimizer": {"name": "AdamW", "weight_decay": 1e-4},
            "validation_replays": len(flat_rows),
        }
        flat_result = {
            **common,
            "arm": "matched_flat",
            "checkpoint": str(flat_checkpoint),
            "validation_slot_top1": _aggregate(flat_rows, "slot_hits"),
            "validation_joint_top1": _aggregate(flat_rows, "joint_hits"),
            "training_seconds": (
                summary.get("training_seconds")
                if train_seconds is None
                else train_seconds
            ),
            "optimizer_updates_actual": summary.get("optimizer_updates"),
            "examples_per_second": summary.get("examples_per_second"),
        }
        all_results.append(flat_result)
        residual_result = {
            **common,
            "arm": "residual_full",
            "checkpoint": str(residual_checkpoint),
            "validation_slot_top1": _aggregate(residual_rows, "slot_hits"),
            "validation_joint_top1": _aggregate(residual_rows, "joint_hits"),
            "semantic_residual_alpha": contribution["semantic_alpha"],
            "semantic_logit_contribution_rms": contribution["semantic_logit_contribution_rms"],
            "flat_logit_rms": contribution["flat_logit_rms"],
            "semantic_logit_contribution_relative_rms": contribution["semantic_logit_contribution_relative_rms"],
            "decisions_changed_vs_alpha_zero": int(sum(row["decisions"] for row in changed_rows.values())),
            "slot0_decisions_changed_vs_alpha_zero": int(sum(row["slot0_decisions"] for row in changed_rows.values())),
            "slot1_decisions_changed_vs_alpha_zero": int(sum(row["slot1_decisions"] for row in changed_rows.values())),
        }
        alpha_zero_result = {
            **common,
            "arm": "residual_alpha_zero",
            "checkpoint": str(residual_checkpoint),
            "validation_slot_top1": _aggregate(alpha_zero_rows, "slot_hits"),
            "validation_joint_top1": _aggregate(alpha_zero_rows, "joint_hits"),
            "semantic_residual_alpha": 0.0,
        }
        residual_result["paired_bootstrap_vs_matched_flat"] = {
            "slot_top1": _paired_bootstrap(flat_rows, residual_rows, metric="slot_hits", seed=seed + 101, samples=args.bootstrap_samples),
            "joint_top1": _paired_bootstrap(flat_rows, residual_rows, metric="joint_hits", seed=seed + 103, samples=args.bootstrap_samples),
        }
        alpha_zero_result["paired_bootstrap_vs_matched_flat"] = {
            "slot_top1": _paired_bootstrap(flat_rows, alpha_zero_rows, metric="slot_hits", seed=seed + 107, samples=args.bootstrap_samples),
            "joint_top1": _paired_bootstrap(flat_rows, alpha_zero_rows, metric="joint_hits", seed=seed + 109, samples=args.bootstrap_samples),
        }
        all_results.extend((residual_result, alpha_zero_result))

    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "measurement_manifest": str(manifest),
        "authoritative_source": args.source,
        "flat_init": str(flat_init),
        "residual_dir": str(residual_dir),
        "seeds": seeds,
        "matched_budget": {
            "epochs": args.epochs,
            "max_updates": args.max_updates,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
        },
        "objective": {
            "name": "legal_choice_nll + illegal_mass_weight * illegal_mass_nll + illegal_rank_weight * illegal_rank_loss",
            "illegal_mass_weight": args.illegal_mass_weight,
            "illegal_rank_weight": 0.0,
            "illegal_rank_margin": 0.0,
        },
        "optimizer": {"name": "AdamW", "weight_decay": 1e-4},
        "slot1_conditioned": True,
        "mechanics_encoding": args.mechanics_encoding,
        "comparison_note": "All arms start from the recovered checkpoint and use deployed legal autoregressive joint-MAP decoding. residual_alpha_zero is a post-hoc alpha=0 evaluation of the existing residual checkpoint.",
        "commands": commands,
        "results": all_results,
        "dry_run": args.dry_run,
    }
    output = out_dir / "residual_matched_controls_report.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
