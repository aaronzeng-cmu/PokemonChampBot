#!/usr/bin/env python3
"""Run a compute-matched MB/legacy-MA mixing study.

The runner keeps MB validation fixed, defines each MA ratio relative to MB
rows, and records replay-level paired bootstrap intervals.  It intentionally
does not hide the expensive training commands: every checkpoint and summary
retains the exact seed, update budget, corpus lineage, and sampling recipe.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.model.transformer_bot import load_model
from src.core.training.data_contract import build_feature_contract
from src.core.training.mmap_dataset import DoublesMmapStore, build_chunked_dataset
from src.core.training.replay_splits import load_split_indices
from src.doubles.data.action_space_spec import ACTION_PASS, ACTION_UNKNOWN
from src.doubles.data.log_action_mask import _apply_joint_turn_constraints
from src.doubles.data.semantic_action import semantic_candidate_feature_tensors
from src.doubles.battle.joint_action_scorer import (
    score_additive_legal_joint_actions,
    score_autoregressive_legal_joint_actions,
)


def _ordered_indices(mmap_dir: Path, indices: np.ndarray) -> np.ndarray:
    root = json.loads((mmap_dir / "manifest.json").read_text(encoding="utf-8"))
    chunks = root.get("chunks") or []
    values = np.asarray(indices, dtype=np.int64)
    if not chunks or not isinstance(chunks[0], dict):
        return values.copy()
    output: list[np.ndarray] = []
    offset = 0
    for chunk in chunks:
        n = int(chunk["samples"])
        selected = values[(values >= offset) & (values < offset + n)]
        if selected.size:
            output.append(selected)
        offset += n
    return np.concatenate(output) if output else np.zeros(0, dtype=np.int64)


def _semantic_batch(tokens, rosters, vocab_path, device):
    features0, species0, moves0 = zip(
        *[
            semantic_candidate_feature_tensors(
                row,
                actor_slot=0,
                vocab_path=vocab_path,
                roster_species=rosters[pos],
            )
            for pos, row in enumerate(tokens)
        ]
    )
    features1, species1, moves1 = zip(
        *[
            semantic_candidate_feature_tensors(
                row,
                actor_slot=1,
                vocab_path=vocab_path,
                roster_species=rosters[pos],
            )
            for pos, row in enumerate(tokens)
        ]
    )
    return (
        torch.from_numpy(np.stack(features0)).to(device),
        torch.from_numpy(np.stack(species0)).to(device),
        torch.from_numpy(np.stack(moves0)).to(device),
        torch.from_numpy(np.stack(features1)).to(device),
        torch.from_numpy(np.stack(species1)).to(device),
        torch.from_numpy(np.stack(moves1)).to(device),
    )


@torch.inference_mode()
def _score_replays(
    model_path: Path,
    mmap_dir: Path,
    indices: np.ndarray,
    *,
    batch_size: int,
    device: str,
    typed_vocab: Path | None,
    mechanics_encoding: bool,
) -> dict[str, dict[str, int]]:
    """Return additive slot/joint counts grouped by replay ID."""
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
    result: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "slot_hits": 0,
            "joint_hits": 0,
            "valid_slots": 0,
            "valid_joint_samples": 0,
        }
    )
    cursor = 0
    for batch in loader:
        if model.config.semantic_actions:
            xb, y0, y1, mask0, mask1 = [batch[i].to(device) for i in range(5)]
            features0, species0, moves0, features1, species1, moves1 = _semantic_batch(
                xb.cpu(), rosters[cursor : cursor + len(xb)], typed_vocab, device
            )
        else:
            xb, y0, y1, mask0, mask1 = [value.to(device) for value in batch]
        slot0_condition = y0.masked_fill(y0 == ACTION_UNKNOWN, ACTION_PASS)
        kwargs = {}
        if model.config.semantic_actions:
            kwargs = {
                "semantic_features0": features0,
                "semantic_features1": features1,
                "semantic_species_ids0": species0,
                "semantic_move_ids0": moves0,
                "semantic_species_ids1": species1,
                "semantic_move_ids1": moves1,
            }
        logits0, logits1 = model(
            xb,
            slot0_actions=(
                slot0_condition
                if model.config.slot1_conditioned or model.config.semantic_actions
                else None
            ),
            **kwargs,
        )
        conditional_logits1 = None
        if model.config.semantic_actions:
            conditional_logits1 = model.all_conditioned_policy_slot1_logits(
                model.encode_state(xb),
                features1,
                species_ids1=species1,
                move_ids1=moves1,
            )
        elif model.config.slot1_conditioned:
            conditional_logits1 = model.all_conditioned_slot1_logits(
                model.encode_state(xb)
            )
        for local in range(len(xb)):
            key = replay_ids[cursor + local]
            valid0 = int(y0[local].item()) != ACTION_UNKNOWN
            valid1 = int(y1[local].item()) != ACTION_UNKNOWN
            force_switch = sample_kinds[cursor + local] == "force_switch"

            def slot1_mask(a0: int, *, local: int = local) -> torch.Tensor:
                return torch.as_tensor(
                    _apply_joint_turn_constraints(
                        mask1[local].cpu().numpy(),
                        a0=a0,
                        force_switch=force_switch,
                    ),
                    dtype=torch.bool,
                    device=logits0.device,
                )

            if conditional_logits1 is not None:
                selected = score_autoregressive_legal_joint_actions(
                    logits0[local],
                    lambda a0, local=local: conditional_logits1[local, a0],
                    mask0[local],
                    slot1_mask,
                )
            else:
                selected = score_additive_legal_joint_actions(
                    logits0[local],
                    logits1[local],
                    mask0[local],
                    slot1_mask,
                )
            pred0, pred1 = selected.actions
            row = result[key]
            row["valid_slots"] += int(valid0) + int(valid1)
            row["slot_hits"] += int(valid0 and pred0 == int(y0[local]))
            row["slot_hits"] += int(valid1 and pred1 == int(y1[local]))
            if valid0 and valid1:
                row["valid_joint_samples"] += 1
                row["joint_hits"] += int(
                    pred0 == int(y0[local])
                    and pred1 == int(y1[local])
                )
        cursor += len(xb)
    return dict(result)


def _aggregate(rows: dict[str, dict[str, int]], metric: str) -> float:
    numerator = sum(int(row[metric]) for row in rows.values())
    denominator_key = "valid_joint_samples" if metric == "joint_hits" else "valid_slots"
    denominator = sum(int(row[denominator_key]) for row in rows.values())
    return numerator / max(1, denominator)


def _paired_bootstrap(
    baseline: dict[str, dict[str, int]],
    candidate: dict[str, dict[str, int]],
    *,
    metric: str,
    seed: int,
    samples: int = 2000,
) -> dict[str, float | int]:
    replays = sorted(set(baseline) & set(candidate))
    if not replays:
        return {"replays": 0, "samples": samples, "delta": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    rng = np.random.default_rng(seed)
    base_values = np.asarray([baseline[key] for key in replays], dtype=object)
    cand_values = np.asarray([candidate[key] for key in replays], dtype=object)
    deltas = np.empty(samples, dtype=np.float64)
    for draw in range(samples):
        picked = rng.integers(0, len(replays), size=len(replays))
        base = [base_values[index] for index in picked]
        cand = [cand_values[index] for index in picked]
        deltas[draw] = _aggregate({str(i): row for i, row in enumerate(cand)}, metric) - _aggregate(
            {str(i): row for i, row in enumerate(base)}, metric
        )
    observed = _aggregate(candidate, metric) - _aggregate(baseline, metric)
    low, high = np.quantile(deltas, [0.025, 0.975])
    return {
        "replays": len(replays),
        "samples": samples,
        "delta": float(observed),
        "ci95_low": float(low),
        "ci95_high": float(high),
    }


def _train_command(
    *,
    manifest: Path,
    source: str,
    ma_source: str,
    ratio: float | None,
    seed: int,
    epochs: int,
    max_updates: int,
    batch_size: int,
    lr: float,
    illegal_mass_weight: float,
    illegal_rank_weight: float,
    illegal_rank_margin: float,
    pretrain_fraction: float,
    out: Path,
    log_dir: Path,
    checkpoint_dir: Path,
    typed_vocab: Path | None,
    mechanics_encoding: bool,
    semantic_actions: bool,
    semantic_residual: bool,
    init_model: Path | None,
    device: str,
) -> list[str]:
    command = [
        sys.executable,
        "scripts/train_bc.py",
        "--measurement-manifest",
        str(manifest),
        "--measurement-source",
        source,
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
        "--illegal-mass-weight",
        str(illegal_mass_weight),
        "--illegal-rank-weight",
        str(illegal_rank_weight),
        "--illegal-rank-margin",
        str(illegal_rank_margin),
        "--pretrain-fraction",
        str(pretrain_fraction),
        # MA comparisons must use the causal slot-B decoder.  The old runner
        # omitted this flag and silently compared independent flat heads.
        "--slot1-conditioned",
        "--seed",
        str(seed),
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
    if ratio is not None:
        command.extend(["--pretrain-source", ma_source, "--pretrain-ratio", str(ratio)])
    if typed_vocab is not None:
        command.extend(["--typed-vocab", str(typed_vocab)])
    if mechanics_encoding:
        command.append("--mechanics-encoding")
    if semantic_actions:
        command.append("--semantic-actions")
    if semantic_residual:
        command.append("--semantic-residual")
    if init_model is not None:
        command.extend(["--init-model", str(init_model)])
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/measurements/reg_mb_v2_with_legacy/manifest.json"))
    parser.add_argument("--source", default="reg_mb")
    parser.add_argument("--ma-source", default="reg_ma_legacy")
    parser.add_argument("--ratios", default="0.1,0.5,1.0", help="MA/MB row ratios")
    parser.add_argument("--seeds", default="20260827,20260828")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-updates", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--illegal-mass-weight",
        type=float,
        default=1.0,
        help="Doubles objective weight on the illegal-mass NLL term",
    )
    parser.add_argument(
        "--illegal-rank-weight",
        type=float,
        default=0.0,
        help="Doubles objective weight on the legal-over-illegal ranking term",
    )
    parser.add_argument(
        "--illegal-rank-margin",
        type=float,
        default=0.0,
        help="Desired legal-over-illegal logit margin when ranking loss is enabled",
    )
    parser.add_argument(
        "--pretrain-fraction",
        type=float,
        default=1.0,
        help="Replay-grouped fraction of the legacy MA source",
    )
    parser.add_argument("--typed-vocab", type=Path, default=None)
    parser.add_argument("--mechanics-encoding", action="store_true")
    parser.add_argument(
        "--semantic-actions",
        action="store_true",
        help=(
            "Use the candidate-centric semantic autoregressive policy. Omit "
            "for the flat autoregressive control; both variants condition slot B."
        ),
    )
    parser.add_argument(
        "--semantic-residual",
        action="store_true",
        help="Add semantic logits as a zero-initialized residual to flat heads",
    )
    parser.add_argument(
        "--init-model",
        type=Path,
        default=None,
        help="Optional recovered flat checkpoint used to warm-start every recipe",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, default=Path("models/experiments/ma_ablation_v2"))
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    ratios = [float(value) for value in args.ratios.split(",") if value.strip()]
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    if args.epochs <= 0 or args.batch_size <= 0 or not seeds:
        parser.error("epochs/batch-size must be positive and --seeds cannot be empty")
    if args.illegal_mass_weight < 0 or args.illegal_rank_weight < 0:
        parser.error("illegal objective weights must be non-negative")
    if not 0.0 < args.pretrain_fraction <= 1.0:
        parser.error("--pretrain-fraction must be in (0, 1]")
    if any(ratio <= 0 for ratio in ratios):
        parser.error("--ratios must contain positive values")
    if args.semantic_actions and args.typed_vocab is None:
        parser.error(
            "--semantic-actions requires --typed-vocab so the MA comparison "
            "uses real species/move identities"
        )
    if args.semantic_residual and not args.semantic_actions:
        parser.error("--semantic-residual requires --semantic-actions")
    manifest = args.manifest.resolve()
    mmap_dir, train_idx, _ = load_split_indices(manifest, args.source, "train")
    _, val_idx, _ = load_split_indices(manifest, args.source, "validation")
    default_updates = args.max_updates or args.epochs * math.ceil(len(train_idx) / args.batch_size)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_results: list[dict] = []
    for seed in seeds:
        candidates: dict[str, dict] = {}
        recipes: list[tuple[str, float | None]] = [("mb_only", None)] + [
            (f"mb_plus_ma_{ratio:g}", ratio) for ratio in ratios
        ]
        for label, ratio in recipes:
            stem = f"{label}_s{seed}"
            out = args.out_dir / f"{stem}.pt"
            log_dir = args.out_dir / "logs" / stem
            checkpoint_dir = args.out_dir / "checkpoints" / stem
            command = _train_command(
                manifest=manifest,
                source=args.source,
                ma_source=args.ma_source,
                ratio=ratio,
                seed=seed,
                epochs=args.epochs,
                max_updates=default_updates,
                batch_size=args.batch_size,
                lr=args.lr,
                illegal_mass_weight=args.illegal_mass_weight,
                illegal_rank_weight=args.illegal_rank_weight,
                illegal_rank_margin=args.illegal_rank_margin,
                pretrain_fraction=args.pretrain_fraction,
                out=out,
                log_dir=log_dir,
                checkpoint_dir=checkpoint_dir,
                typed_vocab=args.typed_vocab.resolve() if args.typed_vocab else None,
                mechanics_encoding=args.mechanics_encoding,
                semantic_actions=args.semantic_actions,
                semantic_residual=args.semantic_residual,
                init_model=args.init_model.resolve() if args.init_model else None,
                device=args.device,
            )
            if args.dry_run:
                print(" ".join(command), flush=True)
                continue
            subprocess.run(command, cwd=ROOT, check=True)
            summary_path = log_dir / "train_summary_latest.json"
            if not summary_path.is_file():
                raise SystemExit(f"Training summary was not written: {summary_path}")
            train_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            replay_rows = _score_replays(
                out,
                mmap_dir,
                val_idx,
                batch_size=args.batch_size,
                device=args.device,
                typed_vocab=args.typed_vocab.resolve() if args.typed_vocab else None,
                mechanics_encoding=args.mechanics_encoding,
            )
            candidates[label] = replay_rows
            all_results.append(
                {
                    "seed": seed,
                    "label": label,
                    "ma_ratio": ratio,
                    "max_updates": default_updates,
                    "learning_rate": args.lr,
                    "illegal_mass_weight": args.illegal_mass_weight,
                    "illegal_rank_weight": args.illegal_rank_weight,
                    "illegal_rank_margin": args.illegal_rank_margin,
                    "objective": (
                        "legal_choice_nll + illegal_mass_weight * illegal_mass_nll + "
                        "illegal_rank_weight * illegal_rank_loss"
                    ),
                    "optimizer": {"name": "AdamW", "weight_decay": 1e-4},
                    "checkpoint": str(out),
                    "validation_replays": len(replay_rows),
                    "validation_slot_top1": _aggregate(replay_rows, "slot_hits"),
                    "validation_joint_top1": _aggregate(replay_rows, "joint_hits"),
                    "validation_decoder": (
                        "semantic_residual_autoregressive_joint_map"
                        if args.semantic_actions and args.semantic_residual
                        else "semantic_autoregressive_joint_map"
                        if args.semantic_actions
                        else "autoregressive_joint_map"
                    ),
                    "slot1_conditioned": True,
                    "semantic_actions": args.semantic_actions,
                    "semantic_residual": args.semantic_residual,
                    "init_model": str(args.init_model.resolve()) if args.init_model else None,
                    "pretrain_mode": "joint",
                    "pretrain_fraction": args.pretrain_fraction,
                    "training_summary": {
                        "path": str(summary_path),
                        "optimizer_updates": train_summary.get("optimizer_updates"),
                        "optimizer_examples": train_summary.get("optimizer_examples"),
                        "training_seconds": train_summary.get("training_seconds"),
                        "examples_per_second": train_summary.get("examples_per_second"),
                        "best_val_loss": train_summary.get("best_val_loss"),
                    },
                }
            )
        if not args.dry_run and "mb_only" in candidates:
            baseline = candidates["mb_only"]
            for label, ratio in recipes[1:]:
                if label not in candidates:
                    continue
                all_results[-1].setdefault("paired_bootstrap", {})
                # Attach intervals to the matching result row rather than
                # emitting a second, easy-to-misread table.
                target = next(
                    row
                    for row in reversed(all_results)
                    if row["seed"] == seed and row["label"] == label
                )
                target["paired_bootstrap"] = {
                    "slot_top1": _paired_bootstrap(
                        baseline,
                        candidates[label],
                        metric="slot_hits",
                        seed=seed + 17,
                        samples=args.bootstrap_samples,
                    ),
                    "joint_top1": _paired_bootstrap(
                        baseline,
                        candidates[label],
                        metric="joint_hits",
                        seed=seed + 31,
                        samples=args.bootstrap_samples,
                    ),
                }
    report = {
        "schema_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "measurement_manifest": str(manifest),
        "authoritative_source": args.source,
        "legacy_source": args.ma_source,
        "ratios_relative_to_mb_rows": ratios,
        "seeds": seeds,
        "matched_budget": {
            "epochs": args.epochs,
            "max_updates": default_updates,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
        },
        "objective": {
            "name": (
                "legal_choice_nll + illegal_mass_weight * illegal_mass_nll + "
                "illegal_rank_weight * illegal_rank_loss"
            ),
            "illegal_mass_weight": args.illegal_mass_weight,
            "illegal_rank_weight": args.illegal_rank_weight,
            "illegal_rank_margin": args.illegal_rank_margin,
        },
        "optimizer": {"name": "AdamW", "weight_decay": 1e-4},
        "pretrain_mode": "joint",
        "pretrain_fraction": args.pretrain_fraction,
        "slot1_conditioned": True,
        "semantic_actions": args.semantic_actions,
        "semantic_residual": args.semantic_residual,
        "init_model": str(args.init_model.resolve()) if args.init_model else None,
        "validation_split": "authoritative MB validation",
        "validation_metric_note": (
            "Rows are scored with deployed legal joint-MAP decoding and exact "
            "slot-B conditioning; teacher-forced slot metrics are not used as "
            "the MA comparison gate."
        ),
        "results": all_results,
        "dry_run": args.dry_run,
    }
    out = args.out_dir / "ma_ablation_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
