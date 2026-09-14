#!/usr/bin/env python3
"""Train a small twin-Q head on simulator counterfactual artifacts.

This is deliberately separate from replay transition training: every target is
an observed return for a canonical action at a self-contained source state.
The objective combines Huber regression with a within-source pairwise ranking
loss. Censored rows are ignored as labels, never converted to zero.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_transition_value import _TransitionValueHeads, _cpu_state_dict, _sha256_file  # noqa: E402
from src.core.data.typed_vocab import load_typed_vocab, vocab_fingerprint  # noqa: E402
from src.core.model.transformer_bot import load_model  # noqa: E402
from src.core.training.data_contract import (  # noqa: E402
    assert_contract_compatible,
    build_feature_contract,
    contract_fingerprint,
)
from src.doubles.data.semantic_action import (  # noqa: E402
    SEMANTIC_ACTION_SCHEMA_VERSION,
    semantic_candidate_from_tokens,
)
from src.doubles.rl.state_fork_collector import (  # noqa: E402
    aggregate_rollouts,
    assert_artifact_simulator_pin,
    load_jsonl,
    SimulatorPin,
)


ENCODER_MODES = ("frozen", "partial", "joint")


def configure_encoder_trainability(model: torch.nn.Module, mode: str) -> list[str]:
    """Freeze/configure the Q state encoder for a representation arm.

    ``partial`` exposes only the final Transformer block.  The model is put
    in evaluation mode first so dropout in frozen blocks cannot introduce
    stochastic features; the final block is then explicitly put in training
    mode.  Candidate semantic/action embeddings live in the Q heads and are
    trainable in every arm.
    """

    mode = str(mode).strip().casefold()
    if mode not in ENCODER_MODES:
        raise ValueError(f"encoder mode must be one of {ENCODER_MODES}, got {mode!r}")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if mode == "joint":
        for parameter in model.parameters():
            parameter.requires_grad_(True)
    elif mode == "partial":
        layers = getattr(getattr(model, "encoder", None), "layers", None)
        if layers is None or len(layers) == 0:
            raise ValueError("partial encoder mode requires a Transformer encoder with layers")
        for parameter in layers[-1].parameters():
            parameter.requires_grad_(True)
    # Frozen layers must remain deterministic even when partial/joint training
    # is active.  Joint intentionally uses normal model.train() behavior.
    model.eval()
    if mode == "joint":
        model.train()
    elif mode == "partial":
        layers[-1].train()
    return [name for name, parameter in model.named_parameters() if parameter.requires_grad]


def _groups(path: Path) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in aggregate_rollouts(load_jsonl(path)):
        if row.get("return_mean") is not None:
            grouped[str(row["source_state_hash"])].append(row)
    return dict(grouped)


def _candidate_tensors(source: dict, rows: list[dict], typed_vocab: Path, device: str):
    tokens = torch.as_tensor(source["tokens"], dtype=torch.long, device=device)
    if tokens.ndim == 3 and tokens.shape[0] > 1 and tokens.shape[1] == 13:
        tokens = tokens.reshape(1, -1, tokens.shape[-1])
    roster = list(source.get("roster_species") or [])
    features0, features1 = [], []
    species0, species1, move0, move1, returns = [], [], [], [], []
    for row in rows:
        action = row.get("candidate") or row.get("action")
        if not isinstance(action, dict):
            raise ValueError("fork-supervised training requires candidate records with canonical IDs")
        pair = (int(action.get("slot0", action.get("action_slot0"))), int(action.get("slot1", action.get("action_slot1"))))
        c0 = semantic_candidate_from_tokens(tokens, pair[0], actor_slot=0, vocab_path=typed_vocab, roster_species=roster)
        c1 = semantic_candidate_from_tokens(tokens, pair[1], actor_slot=1, vocab_path=typed_vocab, roster_species=roster)
        features0.append(c0.features)
        features1.append(c1.features)
        species0.append(c0.species_vocab_id)
        species1.append(c1.species_vocab_id)
        move0.append(c0.move_vocab_id)
        move1.append(c1.move_vocab_id)
        returns.append(float(row["return_mean"]))
    return (
        tokens,
        torch.from_numpy(np.stack(features0)).to(device),
        torch.from_numpy(np.stack(features1)).to(device),
        torch.tensor(species0, dtype=torch.long, device=device),
        torch.tensor(move0, dtype=torch.long, device=device),
        torch.tensor(species1, dtype=torch.long, device=device),
        torch.tensor(move1, dtype=torch.long, device=device),
        torch.tensor(returns, dtype=torch.float32, device=device),
    )


def _ranking_loss(predicted: torch.Tensor, observed: torch.Tensor, margin: float = 0.05) -> torch.Tensor:
    terms = []
    for left in range(len(observed)):
        for right in range(left + 1, len(observed)):
            delta = observed[left] - observed[right]
            if abs(float(delta.detach().item())) <= 1e-8:
                continue
            sign = 1.0 if delta > 0 else -1.0
            terms.append(torch.relu(torch.as_tensor(margin, device=predicted.device) - sign * (predicted[left] - predicted[right])))
    return torch.stack(terms).mean() if terms else predicted.sum() * 0.0


def _twin_q(
    heads: _TransitionValueHeads,
    pooled: torch.Tensor,
    features0: torch.Tensor,
    features1: torch.Tensor,
    *,
    species0: torch.Tensor,
    move0: torch.Tensor,
    species1: torch.Tensor,
    move1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    encoded0 = heads.action_encoder(features0, species_ids=species0, move_ids=move0)
    encoded1 = heads.action_encoder(features1, species_ids=species1, move_ids=move1)
    joined = torch.cat([pooled.expand(encoded0.shape[0], -1), encoded0, encoded1], dim=1)
    return heads.q1(joined).squeeze(1), heads.q2(joined).squeeze(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--forks", type=Path, required=True)
    parser.add_argument("--typed-vocab", type=Path, required=True)
    parser.add_argument(
        "--policy-registry",
        type=Path,
        default=None,
        help="Optional scheduler-bound registry to verify against row provenance",
    )
    parser.add_argument("--simulator-pin", type=Path, default=None)
    parser.add_argument("--heads-out", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-updates", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--ranking-weight", type=float, default=1.0)
    parser.add_argument("--ranking-margin", type=float, default=0.05)
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=0,
        help="Stop after this many non-improving epoch losses (0 disables early stopping)",
    )
    parser.add_argument(
        "--early-stop-min-delta",
        type=float,
        default=1e-4,
        help="Minimum epoch-loss improvement required to reset early-stop patience",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-encoder", action="store_true")
    parser.add_argument(
        "--encoder-mode",
        choices=ENCODER_MODES,
        default=None,
        help="State-encoder arm: frozen (default), partial final block, or joint; --train-encoder aliases joint",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs <= 0 or args.max_updates <= 0:
        raise SystemExit("--epochs and --max-updates must be positive")
    if args.ranking_weight < 0:
        raise SystemExit("--ranking-weight must be non-negative")
    if args.early_stop_patience < 0 or args.early_stop_min_delta < 0:
        raise SystemExit("early-stop patience and min-delta must be non-negative")
    if args.train_encoder and args.encoder_mode not in (None, "joint"):
        raise SystemExit("--train-encoder is only compatible with --encoder-mode joint")
    encoder_mode = str(args.encoder_mode or ("joint" if args.train_encoder else "frozen"))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    forks_path = args.forks.resolve()
    typed_vocab = args.typed_vocab.resolve()
    raw_samples = load_jsonl(forks_path)
    registry_path = args.policy_registry.resolve() if args.policy_registry else None
    registry_hash = _sha256_file(registry_path) if registry_path is not None else None
    if registry_path is not None:
        from src.doubles.rl.policy_registry import PolicyRegistry

        registry = PolicyRegistry.from_file(registry_path, root=Path(__file__).resolve().parents[1], require_files=True)
        if registry.team_binding_mode != "scheduler_bound":
            raise SystemExit("counterfactual Q training requires a scheduler-bound policy registry")
        expected_target_policy_id = registry.target_policy_id
    else:
        expected_target_policy_id = None
    row_registry_hashes = {
        str((sample.team_provenance or {}).get("policy_registry_sha256"))
        for sample in raw_samples
        if sample.team_provenance
        and (sample.team_provenance or {}).get("policy_registry_sha256")
    }
    if registry_hash is not None and row_registry_hashes and row_registry_hashes != {registry_hash}:
        raise SystemExit(
            "counterfactual row registry hash does not match --policy-registry: "
            f"rows={sorted(row_registry_hashes)}, registry={registry_hash}"
        )
    row_target_policy_ids = {
        str(sample.agent_policy_id)
        for sample in raw_samples
        if sample.agent_policy_id
    }
    if expected_target_policy_id is not None and row_target_policy_ids and row_target_policy_ids != {expected_target_policy_id}:
        raise SystemExit(
            "counterfactual row target policy does not match --policy-registry: "
            f"rows={sorted(row_target_policy_ids)}, registry={expected_target_policy_id}"
        )
    if args.simulator_pin is not None:
        assert_artifact_simulator_pin(raw_samples, SimulatorPin.from_file(args.simulator_pin.resolve()))
    aggregated = aggregate_rollouts(raw_samples)
    groups = defaultdict(list)
    for row in aggregated:
        if row.get("return_mean") is not None:
            groups[str(row["source_state_hash"])].append(row)
    groups = dict(groups)
    if not groups:
        raise SystemExit("No terminal, non-censored counterfactual labels are available")
    sources = [
        row.get("source") for row in aggregated
        if isinstance(row.get("source"), dict)
    ]
    contracts = [source.get("feature_contract") for source in sources if source.get("feature_contract")]
    expected_contract = contracts[0] if contracts else None
    for contract in contracts[1:]:
        assert_contract_compatible(expected_contract, contract, context="counterfactual sources")
    requested_contract = build_feature_contract(
        typed_vocab_path=typed_vocab,
        mechanics_encoding=bool((expected_contract or {}).get("mechanics_encoding", False)),
    )
    if expected_contract:
        assert_contract_compatible(expected_contract, requested_contract, context="counterfactual source")
    model = load_model(args.model.resolve(), device=args.device, expected_contract=expected_contract)
    tables = load_typed_vocab(str(typed_vocab))
    species_vocab_size = max(tables.get("species", {}).values(), default=0) + 1
    move_vocab_size = max(tables.get("move", {}).values(), default=0) + 1
    heads = _TransitionValueHeads(
        model.config.d_model,
        model.config.action_size,
        species_vocab_size=species_vocab_size,
        move_vocab_size=move_vocab_size,
    ).to(args.device)
    trainable_model_names = configure_encoder_trainability(model, encoder_mode)
    parameters = list(heads.parameters()) + [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if not parameters:
        raise RuntimeError("counterfactual Q has no trainable parameters")
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=1e-4)
    updates = 0
    loss_history: list[float] = []
    epoch_losses: list[float] = []
    best_epoch_loss: float | None = None
    stale_epochs = 0
    stop_reason = "max_updates"
    source_keys = sorted(groups)
    epochs_completed = 0
    for _epoch in range(args.epochs):
        epoch_loss_values: list[float] = []
        for source_hash in source_keys:
            rows = groups[source_hash]
            source = next((row.get("source") for row in rows if isinstance(row.get("source"), dict)), None)
            if source is None or source.get("tokens") is None:
                raise ValueError(f"Source {source_hash} has no serialized observation tokens")
            tokens, f0, f1, s0, m0, s1, m1, target = _candidate_tensors(source, rows, typed_vocab, args.device)
            context = torch.enable_grad() if encoder_mode != "frozen" else torch.no_grad()
            with context:
                pooled = model.encode_state(tokens.unsqueeze(0) if tokens.ndim == 2 else tokens)
                if pooled.shape[0] != 1:
                    pooled = pooled[-1:]
            q1, q2 = _twin_q(
                heads, pooled, f0, f1,
                species0=s0, move0=m0, species1=s1, move1=m1,
            )
            # Train both twins against the same measured return while
            # ranking uses their conservative minimum.
            q_min = torch.minimum(q1, q2)
            regression = nn.functional.smooth_l1_loss(q1, target) + nn.functional.smooth_l1_loss(q2, target)
            ranking = _ranking_loss(q_min, target, margin=args.ranking_margin)
            loss = regression + float(args.ranking_weight) * ranking
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            heads.update_target(0.01)
            updates += 1
            loss_history.append(float(loss.detach().item()))
            epoch_loss_values.append(float(loss.detach().item()))
            if updates >= args.max_updates:
                break
        epochs_completed += 1
        epoch_loss = float(sum(epoch_loss_values) / len(epoch_loss_values)) if epoch_loss_values else None
        if epoch_loss is not None:
            epoch_losses.append(epoch_loss)
            if best_epoch_loss is None or epoch_loss < best_epoch_loss - args.early_stop_min_delta:
                best_epoch_loss = epoch_loss
                stale_epochs = 0
            else:
                stale_epochs += 1
        if updates >= args.max_updates:
            stop_reason = "max_updates"
            break
        if args.early_stop_patience and stale_epochs >= args.early_stop_patience:
            stop_reason = "early_stop_training_loss"
            break
    else:
        stop_reason = "epochs"
    heads.eval()
    model.eval()
    simulator_commits = sorted({
        str(row.get("simulator_commit", ""))
        for row in aggregated if row.get("simulator_commit")
    })
    simulator_dist_hashes = sorted({
        str(row.get("simulator_dist_sha256", ""))
        for row in aggregated if row.get("simulator_dist_sha256")
    })
    opponent_policy_ids = sorted({
        str(policy_id)
        for row in aggregated
        for policy_id in (row.get("opponent_policy_ids") or [])
        if str(policy_id).strip()
    })
    registry_hashes = sorted({
        str((sample.team_provenance or {}).get("policy_registry_sha256"))
        for sample in raw_samples
        if sample.team_provenance
        and (sample.team_provenance or {}).get("policy_registry_sha256")
    })
    corpus_manifest_hashes = sorted({
        str((sample.team_provenance or {}).get("corpus_manifest_sha256"))
        for sample in raw_samples
        if sample.team_provenance
        and (sample.team_provenance or {}).get("corpus_manifest_sha256")
    })
    target_policy_ids = sorted({
        str(sample.agent_policy_id)
        for sample in raw_samples
        if sample.agent_policy_id
    })
    artifact = {
        "schema_version": 2,
        "heads": _cpu_state_dict(heads),
        "model_state_dict": _cpu_state_dict(model) if encoder_mode != "frozen" else None,
        "train_encoder": bool(encoder_mode == "joint"),
        "encoder_mode": encoder_mode,
        "trainable_model_parameter_names": trainable_model_names,
        "trainable_model_parameter_count": int(sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )),
        "semantic_action_embeddings_trainable": True,
        "source_model": str(args.model.resolve()),
        "model_checkpoint_sha256": _sha256_file(args.model.resolve()),
        "forks": str(forks_path),
        "simulator_pin": str(args.simulator_pin.resolve()) if args.simulator_pin else None,
        "policy_registry": str(registry_path) if registry_path is not None else None,
        "typed_vocab": str(typed_vocab),
        "typed_vocab_sha256": vocab_fingerprint(typed_vocab),
        "feature_contract": expected_contract or requested_contract,
        "feature_contract_sha256": contract_fingerprint(expected_contract or requested_contract),
        "semantic_action_schema_version": SEMANTIC_ACTION_SCHEMA_VERSION,
        "simulator_commits": simulator_commits,
        "simulator_dist_sha256": simulator_dist_hashes,
        "objective": {
            "regression": "smooth_l1 twin-Q",
            "ranking": "within-source pairwise hinge",
            "ranking_weight": args.ranking_weight,
            "ranking_margin": args.ranking_margin,
            "authoritative_target": "terminal_win_rate",
            "target_field": "return_mean",
            "censored_rows": "excluded_from_labels",
            "shaped_auxiliary": "hp_difference_diagnostic_only",
            "opponent_policy_aggregation": "pooled_terminal_returns_over_recorded_strata",
        },
        "opponent_policy_ids": opponent_policy_ids,
        "policy_registry_sha256": registry_hashes,
        "corpus_manifest_sha256": corpus_manifest_hashes,
        "target_policy_ids": target_policy_ids,
        "updates": updates,
        "epochs_completed": epochs_completed,
        "epoch_losses": epoch_losses,
        "stop_reason": stop_reason,
        "early_stop_patience": args.early_stop_patience,
        "early_stop_min_delta": args.early_stop_min_delta,
        "seed": args.seed,
    }
    args.heads_out.resolve().parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, args.heads_out.resolve())
    report = {
        "schema_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": str(args.model.resolve()),
        "heads": str(args.heads_out.resolve()),
        "forks": str(forks_path),
        "source_groups": len(groups),
        "terminal_action_groups": sum(len(rows) for rows in groups.values()),
        "updates": updates,
        "epochs_completed": epochs_completed,
        "epoch_losses": epoch_losses,
        "stop_reason": stop_reason,
        "early_stop_patience": args.early_stop_patience,
        "early_stop_min_delta": args.early_stop_min_delta,
        "train_encoder": bool(encoder_mode == "joint"),
        "encoder_mode": encoder_mode,
        "trainable_model_parameter_names": trainable_model_names,
        "trainable_model_parameter_count": int(sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )),
        "semantic_action_embeddings_trainable": True,
        "seed": args.seed,
        "mean_loss": float(sum(loss_history) / len(loss_history)) if loss_history else None,
        "simulator_commits": simulator_commits,
        "simulator_dist_sha256": simulator_dist_hashes,
        "opponent_policy_ids": opponent_policy_ids,
        "policy_registry_sha256": registry_hashes,
        "corpus_manifest_sha256": corpus_manifest_hashes,
        "target_policy_ids": target_policy_ids,
        "label_contract": {
            "authoritative": "terminal_win_rate",
            "terminal_return_values": [-1.0, 1.0],
            "censored_excluded": True,
            "shaped_auxiliary": "hp_difference_diagnostic_only",
        },
        "status": "trained",
    }
    args.out.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.out.resolve().write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
