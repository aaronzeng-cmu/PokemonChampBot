#!/usr/bin/env python3
"""Train and measure an IQL-style transition-aware value/Q diagnostic.

This is intentionally an offline research artifact. It pairs consecutive
same-side replay states and trains twin Q(s,a) heads
with a target value network, an expectile V(s) head, and dense mechanics
auxiliary targets. Replay outcomes remain the only reward signal for Q/V, so
the report explicitly separates outcome fit from transition/auxiliary
consistency; no head is wired into live inference. The encoder is trained
jointly with the mechanics auxiliary by default; ``--freeze-encoder`` restores
the historical frozen diagnostic.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.model.transformer_bot import load_model
from src.core.training.mmap_dataset import DoublesMmapStore, build_chunked_dataset
from src.core.training.replay_splits import load_split_indices
from src.core.training.data_contract import (
    assert_contract_compatible,
    build_feature_contract,
    contract_fingerprint,
)
from src.doubles.data.semantic_action import (
    SEMANTIC_ACTION_SCHEMA_VERSION,
    SEMANTIC_FEATURE_DIM,
    SemanticActionEncoder,
    semantic_candidate_from_tokens,
)
from src.core.data.typed_vocab import load_typed_vocab
from src.doubles.data.mechanics_targets import (
    AUXILIARY_TARGET_DIM,
    MECHANICS_TARGET_SCHEMA_VERSION,
    MechanicsAuxiliaryHead,
    auxiliary_loss,
    transition_auxiliary_targets,
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cpu_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    """Copy a module state to CPU for portable transition artifacts."""
    return {
        key: value.detach().cpu().clone()
        for key, value in module.state_dict().items()
    }


def _outcomes(raw_logs: Path) -> dict[str, tuple[str, int]]:
    out: dict[str, tuple[str, int]] = {}
    for path in raw_logs.rglob("*.log"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        replay = path.stem
        players = {
            m.group(1): m.group(2).strip()
            for m in re.finditer(r"\|player\|(p[12])\|([^|]+)", text)
        }
        winner = next(
            (m.group(1).strip() for m in re.finditer(r"\|win\|([^|]+)", text)),
            "",
        )
        side = next((s for s, name in players.items() if name == winner), "")
        turns = [int(m.group(1)) for m in re.finditer(r"\|turn\|(\d+)", text)]
        if side:
            out[replay] = (side, max(turns, default=1))
    return out


def _pair_indices_with_gaps(
    store: DoublesMmapStore, indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pair each state with the next strictly-later turn for that replay side.

    Force-switch and turn rows can share a turn, so same-turn rows are skipped.
    The final observed row is marked terminal and paired with itself; this keeps
    the dataset rectangular while preventing a fabricated next state.
    """
    groups: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for raw_idx in np.asarray(indices, dtype=np.int64):
        idx = int(raw_idx)
        meta = store.get(idx)["meta"]
        key = (str(meta.get("replay_id", "")), str(meta.get("side", "")))
        groups.setdefault(key, []).append((int(meta.get("turn", 1)), idx))

    current: list[int] = []
    following: list[int] = []
    terminal: list[bool] = []
    gaps: list[int] = []
    for rows in groups.values():
        rows.sort(key=lambda row: (row[0], row[1]))
        for pos, (turn, idx) in enumerate(rows):
            next_idx = idx
            is_terminal = True
            gap = 0
            for next_turn, candidate in rows[pos + 1 :]:
                if next_turn > turn:
                    next_idx = candidate
                    is_terminal = False
                    gap = int(next_turn - turn)
                    break
            current.append(idx)
            following.append(next_idx)
            terminal.append(is_terminal)
            gaps.append(gap)
    order = np.argsort(np.asarray(current, dtype=np.int64), kind="stable")
    return (
        np.asarray(current, dtype=np.int64)[order],
        np.asarray(following, dtype=np.int64)[order],
        np.asarray(terminal, dtype=np.bool_)[order],
        np.asarray(gaps, dtype=np.int64)[order],
    )


def _pair_indices(
    store: DoublesMmapStore,
    indices: np.ndarray,
    *,
    include_gaps: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Pair states, optionally returning the exact turn gap.

    The three-array return remains for existing audit callers.  Transition
    training requests ``include_gaps=True`` so skipped turns receive one
    discount factor per elapsed turn.
    """
    result = _pair_indices_with_gaps(store, indices)
    return result if include_gaps else result[:3]


def _outcome_targets(
    store: DoublesMmapStore,
    indices: np.ndarray,
    outcomes: dict[str, tuple[str, int]],
    gamma: float,
) -> np.ndarray:
    targets = np.zeros(len(indices), dtype=np.float32)
    for pos, raw_idx in enumerate(indices):
        meta = store.get(int(raw_idx))["meta"]
        winner, terminal_turn = outcomes.get(
            str(meta.get("replay_id", "")), ("", int(meta.get("turn", 1)))
        )
        sign = 1.0 if winner == meta.get("side") else -1.0 if winner in {"p1", "p2"} else 0.0
        delta = max(0, terminal_turn - int(meta.get("turn", 1)))
        targets[pos] = sign * (gamma**delta)
    return targets


class _TransitionRows(Dataset):
    def __init__(
        self,
        current: Dataset,
        following: Dataset,
        terminal: torch.Tensor,
        gaps: torch.Tensor,
        outcomes: torch.Tensor,
        *,
        semantic_vocab_path: Path | None = None,
        roster_species: list[list[str]] | None = None,
    ) -> None:
        self.current = current
        self.following = following
        self.terminal = terminal
        self.gaps = gaps
        self.outcomes = outcomes
        self.semantic_vocab_path = semantic_vocab_path
        self.roster_species = roster_species or [[] for _ in range(len(current))]

    def __len__(self) -> int:
        return len(self.current)

    def __getitem__(self, index: int):
        x, y0, y1, m0, m1 = self.current[index]
        next_x, _, _, _, _ = self.following[index]
        # Resolve the canonical flat labels against the current token frame.
        # With the typed corpus this recovers the actual move/species IDs; on a
        # legacy corpus the vector still retains kind/slot/target/gimmick
        # structure and marks identity/mechanics as unknown.
        f0 = semantic_candidate_from_tokens(
            x,
            int(y0),
            actor_slot=0,
            vocab_path=self.semantic_vocab_path,
            roster_species=self.roster_species[index],
        )
        f1 = semantic_candidate_from_tokens(
            x,
            int(y1),
            actor_slot=1,
            vocab_path=self.semantic_vocab_path,
            roster_species=self.roster_species[index],
        )
        aux_targets, aux_mask = transition_auxiliary_targets(
            x,
            next_x,
            terminal=bool(self.terminal[index].item()),
        )
        return (
            x,
            next_x,
            y0,
            y1,
            torch.from_numpy(f0.features),
            torch.from_numpy(f1.features),
            torch.tensor(f0.species_vocab_id, dtype=torch.long),
            torch.tensor(f0.move_vocab_id, dtype=torch.long),
            torch.tensor(f1.species_vocab_id, dtype=torch.long),
            torch.tensor(f1.move_vocab_id, dtype=torch.long),
            m0,
            m1,
            self.terminal[index],
            self.gaps[index],
            self.outcomes[index],
            torch.from_numpy(aux_targets),
            torch.from_numpy(aux_mask),
        )


class _TransitionValueHeads(nn.Module):
    def __init__(
        self,
        dim: int,
        action_size: int,
        *,
        species_vocab_size: int = 4096,
        move_vocab_size: int = 4096,
    ) -> None:
        super().__init__()
        self.v = nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Linear(256, 1))
        self.v_target = copy.deepcopy(self.v)
        for parameter in self.v_target.parameters():
            parameter.requires_grad_(False)
        # Both slots share one mechanics-aware encoder.  This prevents the Q
        # head from learning a separate arbitrary embedding for each flat
        # action index and gives policy/search a common candidate language.
        self.action_encoder = SemanticActionEncoder(
            output_dim=64,
            species_vocab_size=species_vocab_size,
            move_vocab_size=move_vocab_size,
        )
        self.q1 = nn.Sequential(
            nn.Linear(dim + 128, 256), nn.GELU(), nn.Linear(256, 1)
        )
        self.q2 = nn.Sequential(
            nn.Linear(dim + 128, 256), nn.GELU(), nn.Linear(256, 1)
        )
        self.auxiliary = MechanicsAuxiliaryHead(dim)

    @torch.no_grad()
    def update_target(self, tau: float) -> None:
        for target, source in zip(self.v_target.parameters(), self.v.parameters()):
            target.mul_(1.0 - tau).add_(source, alpha=tau)


@dataclass(frozen=True)
class _Split:
    dataset: Dataset
    rows: int
    terminal_rows: int


def _build_split(
    store: DoublesMmapStore,
    mmap_dir: Path,
    indices: np.ndarray,
    outcomes: dict[str, tuple[str, int]],
    gamma: float,
    *,
    semantic_vocab_path: Path | None = None,
) -> _Split:
    current, following, terminal, gaps = _pair_indices(
        store, indices, include_gaps=True
    )
    current_ds = build_chunked_dataset(mmap_dir, current)
    following_ds = build_chunked_dataset(mmap_dir, following)
    outcome = torch.from_numpy(_outcome_targets(store, current, outcomes, gamma))
    rosters = [
        list((store.get(int(index)).get("meta") or {}).get("roster_species") or [])
        for index in current
    ]
    return _Split(
        _TransitionRows(
            current_ds,
            following_ds,
            torch.from_numpy(terminal),
            torch.from_numpy(gaps),
            outcome,
            semantic_vocab_path=semantic_vocab_path,
            roster_species=rosters,
        ),
        len(current),
        int(terminal.sum()),
    )


def _batch_loss(
    heads: _TransitionValueHeads,
    model,
    batch,
    device: str,
    gamma: float,
    expectile: float,
    auxiliary_weight: float,
    train_encoder: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    (
        x,
        next_x,
        y0,
        y1,
        f0,
        f1,
        species0,
        move0,
        species1,
        move1,
        _m0,
        _m1,
        terminal,
        gaps,
        outcome,
        aux_targets,
        aux_mask,
    ) = [value.to(device) for value in batch]
    context = torch.enable_grad() if train_encoder else torch.no_grad()
    with context:
        pooled = model.encode_state(x)
        next_pooled = model.encode_state(next_x)
    v = heads.v(pooled).squeeze(1)
    next_v = heads.v_target(next_pooled).squeeze(1)
    action_features = torch.cat(
        [
            heads.action_encoder(f0, species_ids=species0, move_ids=move0),
            heads.action_encoder(f1, species_ids=species1, move_ids=move1),
        ],
        dim=1,
    )
    q1 = heads.q1(
        torch.cat([pooled, action_features], dim=1)
    ).squeeze(1)
    q2 = heads.q2(torch.cat([pooled, action_features], dim=1)).squeeze(1)
    discount = torch.pow(
        torch.as_tensor(float(gamma), device=next_v.device), gaps.float()
    )
    td_target = torch.where(terminal, outcome, discount * next_v.detach())
    q_loss = nn.functional.smooth_l1_loss(q1, td_target) + nn.functional.smooth_l1_loss(q2, td_target)
    # IQL's expectile value fit uses the lower twin-Q estimate and does not
    # query an unseen action during training.  The policy can later use
    # exp((min(Q)-V)/temperature) as an AWAC-style weight.
    q_min = torch.minimum(q1.detach(), q2.detach())
    advantage = q_min - v
    weight = torch.where(advantage > 0, expectile, 1.0 - expectile)
    v_loss = (weight * advantage.square()).mean()
    aux_output = heads.auxiliary(pooled)
    aux_loss, aux_metrics = auxiliary_loss(aux_output, aux_targets, aux_mask)
    loss = q_loss + v_loss + float(auxiliary_weight) * aux_loss
    metrics = {
        "loss": float(loss.detach().item()),
        "v_mse": float(((v - outcome) ** 2).mean().item()),
        "q_td_mse": float((((q1 + q2) / 2 - td_target) ** 2).mean().item()),
        "q_twin_gap": float((q1 - q2).abs().mean().item()),
        "advantage_mean": float(advantage.mean().item()),
        "advantage_positive_rate": float((advantage > 0).float().mean().item()),
        **aux_metrics,
    }
    return loss, metrics


def _evaluate(
    heads,
    model,
    loader,
    device: str,
    gamma: float,
    expectile: float,
) -> dict[str, float]:
    heads.eval()
    sums = {"v_mse": 0.0, "q_outcome_mse": 0.0, "q_td_mse": 0.0, "n": 0}
    with torch.no_grad():
        for batch in loader:
            (
                x,
                next_x,
                y0,
                y1,
                f0,
                f1,
                species0,
                move0,
                species1,
                move1,
                m0,
                m1,
                terminal,
                gaps,
                outcome,
                aux_targets,
                aux_mask,
            ) = [value.to(device) for value in batch]
            pooled = model.encode_state(x)
            next_pooled = model.encode_state(next_x)
            v = heads.v(pooled).squeeze(1)
            next_v = heads.v_target(next_pooled).squeeze(1)
            action_features = torch.cat(
                [
                    heads.action_encoder(f0, species_ids=species0, move_ids=move0),
                    heads.action_encoder(f1, species_ids=species1, move_ids=move1),
                ],
                dim=1,
            )
            q1 = heads.q1(torch.cat([pooled, action_features], dim=1)).squeeze(1)
            q2 = heads.q2(torch.cat([pooled, action_features], dim=1)).squeeze(1)
            q = torch.minimum(q1, q2)
            discount = torch.pow(
                torch.as_tensor(float(gamma), device=next_v.device), gaps.float()
            )
            td_target = torch.where(terminal, outcome, discount * next_v)
            n = len(x)
            sums["v_mse"] += float(((v - outcome) ** 2).sum().item())
            sums["q_outcome_mse"] += float(((q - outcome) ** 2).sum().item())
            sums["q_td_mse"] += float(((q - td_target) ** 2).sum().item())
            sums.setdefault("q_twin_gap", 0.0)
            sums["q_twin_gap"] += float((q1 - q2).abs().sum().item())
            sums.setdefault("advantage_mean", 0.0)
            sums["advantage_mean"] += float((q - v).sum().item())
            sums.setdefault("advantage_positive_rate", 0.0)
            sums["advantage_positive_rate"] += float((q > v).float().sum().item())
            aux_output = heads.auxiliary(pooled)
            _, aux_metrics = auxiliary_loss(aux_output, aux_targets, aux_mask)
            for key, value in aux_metrics.items():
                sums.setdefault(key, 0.0)
                sums[key] += value * n
            sums["n"] += n
    n = max(1, sums["n"])
    return {key: value / n for key, value in sums.items() if key != "n"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    # Keep the default research command runnable with the strict lineage
    # checks: this migrated checkpoint carries the legacy-ID MB feature
    # contract, while the v2 manifest is the authoritative MB source.
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(
            "models/experiments/contract_migrated/"
            "bc_reg_mb_policy_v3a_pos_w1_5_contract.pt"
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/measurements/reg_mb_v2/manifest.json"),
    )
    parser.add_argument("--raw-logs", type=Path, default=Path("data/raw_logs/reg_mb"))
    parser.add_argument("--source", default="reg_mb")
    parser.add_argument(
        "--typed-vocab",
        type=Path,
        default=None,
        help="Typed vocabulary for resolving move/species identities in candidates",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument(
        "--expectile",
        type=float,
        default=0.7,
        help="IQL expectile tau for the value head",
    )
    parser.add_argument(
        "--target-tau",
        type=float,
        default=0.01,
        help="Polyak update rate for the target value network",
    )
    parser.add_argument(
        "--auxiliary-weight",
        type=float,
        default=0.25,
        help="Weight for dense next-HP/damage/faint auxiliary targets",
    )
    encoder_group = parser.add_mutually_exclusive_group()
    encoder_group.add_argument(
        "--train-encoder",
        dest="train_encoder",
        action="store_true",
        default=True,
        help="Jointly update the BC encoder with Q/V and mechanics auxiliaries (default)",
    )
    encoder_group.add_argument(
        "--freeze-encoder",
        dest="train_encoder",
        action="store_false",
        help="Keep the BC encoder frozen for a legacy diagnostic comparison",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/measurements/reg_mb_v2/reports/transition_value_v2.json"),
    )
    parser.add_argument(
        "--heads-out",
        type=Path,
        default=Path("models/experiments/transition_value_v2_heads.pt"),
    )
    args = parser.parse_args()
    if not 0.0 < args.gamma <= 1.0:
        parser.error("--gamma must be in (0, 1]")
    if not 0.5 < args.expectile < 1.0:
        parser.error("--expectile must be in (0.5, 1)")
    if not 0.0 < args.target_tau <= 1.0:
        parser.error("--target-tau must be in (0, 1]")
    if args.auxiliary_weight < 0.0:
        parser.error("--auxiliary-weight must be non-negative")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mmap_dir, train_idx, source = load_split_indices(args.manifest.resolve(), args.source, "train")
    _, val_idx, val_source = load_split_indices(args.manifest.resolve(), args.source, "validation")
    if args.typed_vocab is not None:
        import os

        os.environ["POKEMON_TYPED_VOCAB"] = str(args.typed_vocab.resolve())
    semantic_vocab_path = args.typed_vocab.resolve() if args.typed_vocab else None
    source_contract = (source.get("report") or {}).get("feature_contract")
    if source_contract:
        requested_contract = build_feature_contract(
            typed_vocab_path=semantic_vocab_path,
            mechanics_encoding=bool(source_contract.get("mechanics_encoding", False)),
        )
        assert_contract_compatible(
            source_contract,
            requested_contract,
            context=f"transition source {args.source}",
        )
    store = DoublesMmapStore(mmap_dir)
    outcomes = _outcomes(args.raw_logs)
    train_split = _build_split(
        store, mmap_dir, train_idx, outcomes, args.gamma, semantic_vocab_path=semantic_vocab_path
    )
    val_split = _build_split(
        store, mmap_dir, val_idx, outcomes, args.gamma, semantic_vocab_path=semantic_vocab_path
    )
    train_loader = DataLoader(train_split.dataset, batch_size=args.batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_split.dataset, batch_size=args.batch_size, shuffle=False, pin_memory=True)

    model = load_model(
        args.model,
        device=device,
        expected_contract=(source.get("report") or {}).get("feature_contract"),
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    species_vocab_size = move_vocab_size = 4096
    if semantic_vocab_path is not None:
        tables = load_typed_vocab(str(semantic_vocab_path))
        species_vocab_size = max(tables.get("species", {}).values(), default=0) + 1
        move_vocab_size = max(tables.get("move", {}).values(), default=0) + 1
    heads = _TransitionValueHeads(
        model.config.d_model,
        model.config.action_size,
        species_vocab_size=species_vocab_size,
        move_vocab_size=move_vocab_size,
    ).to(device)
    if args.train_encoder:
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        model.train()
        opt = torch.optim.AdamW(
            [*heads.parameters(), *model.parameters()], lr=args.lr, weight_decay=1e-4
        )
    else:
        opt = torch.optim.AdamW(heads.parameters(), lr=args.lr, weight_decay=1e-4)
    history: list[dict[str, float]] = []
    for epoch in range(1, args.epochs + 1):
        heads.train()
        if args.train_encoder:
            model.train()
        totals = {
            "loss": 0.0,
            "v_mse": 0.0,
            "q_td_mse": 0.0,
            "q_twin_gap": 0.0,
            "advantage_mean": 0.0,
            "advantage_positive_rate": 0.0,
            "auxiliary_loss": 0.0,
            "n": 0,
        }
        for batch in train_loader:
            loss, metrics = _batch_loss(
                heads,
                model,
                batch,
                device,
                args.gamma,
                args.expectile,
                args.auxiliary_weight,
                train_encoder=args.train_encoder,
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            heads.update_target(args.target_tau)
            n = len(batch[0])
            for key in (
                "loss",
                "v_mse",
                "q_td_mse",
                "q_twin_gap",
                "advantage_mean",
                "advantage_positive_rate",
                "auxiliary_loss",
            ):
                totals[key] += metrics[key] * n
            totals["n"] += n
        train_metrics = {key: value / max(1, totals["n"]) for key, value in totals.items() if key != "n"}
        if args.train_encoder:
            model.eval()
        val_metrics = _evaluate(
            heads, model, val_loader, device, args.gamma, args.expectile
        )
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in train_metrics.items()}, **{f"validation_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        print(json.dumps(row), flush=True)

    args.heads_out.parent.mkdir(parents=True, exist_ok=True)
    # The encoder is part of the learned critic whenever ``--train-encoder``
    # is enabled.  Persist a CPU copy alongside the Q/V heads; otherwise the
    # ranking evaluator would silently pair trained heads with the original
    # frozen BC representation.
    trained_model_state = _cpu_state_dict(model)
    torch.save(
        {
            "schema_version": 2,
            "model": str(args.model),
            "model_checkpoint_sha256": _sha256_file(args.model.resolve()),
            "model_config": model.config.__dict__,
            "model_state_dict": trained_model_state,
            "model_state_saved": True,
            "model_state_device": "cpu",
            "semantic_action_schema_version": SEMANTIC_ACTION_SCHEMA_VERSION,
            "semantic_feature_dim": SEMANTIC_FEATURE_DIM,
            "mechanics_target_schema_version": MECHANICS_TARGET_SCHEMA_VERSION,
            "auxiliary_target_dim": AUXILIARY_TARGET_DIM,
            "auxiliary_weight": args.auxiliary_weight,
            "typed_vocab": str(semantic_vocab_path) if semantic_vocab_path else None,
            "species_vocab_size": species_vocab_size,
            "move_vocab_size": move_vocab_size,
            "heads": heads.state_dict(),
            "gamma": args.gamma,
            "expectile": args.expectile,
            "target_tau": args.target_tau,
            "train_encoder": args.train_encoder,
            "target": "terminal_outcome_or_gamma_next_value",
            "action_representation": "semantic_candidate_v3_categorical_embeddings",
            "feature_contract": source_contract,
            "feature_contract_sha256": contract_fingerprint(source_contract)
            if source_contract
            else None,
            "dataset_fingerprint_sha256": (source.get("report") or {}).get(
                "dataset_fingerprint_sha256",
                (source.get("report") or {}).get("metadata_fingerprint_sha256"),
            ),
            "measurement_manifest": str(args.manifest.resolve()),
            "measurement_source": args.source,
        },
        args.heads_out,
    )
    report = {
        "schema_version": 2,
        "model": str(args.model),
        "heads": str(args.heads_out),
        "encoder_frozen": not args.train_encoder,
        "train_encoder": args.train_encoder,
        "gamma": args.gamma,
        "expectile": args.expectile,
        "target_tau": args.target_tau,
        "train_rows": train_split.rows,
        "validation_rows": val_split.rows,
        "train_terminal_rows": train_split.terminal_rows,
        "validation_terminal_rows": val_split.terminal_rows,
        "outcome_replays": len(outcomes),
        "semantic_action_schema_version": SEMANTIC_ACTION_SCHEMA_VERSION,
        "semantic_feature_dim": SEMANTIC_FEATURE_DIM,
        "mechanics_target_schema_version": MECHANICS_TARGET_SCHEMA_VERSION,
        "auxiliary_target_dim": AUXILIARY_TARGET_DIM,
        "auxiliary_weight": args.auxiliary_weight,
        "typed_vocab": str(semantic_vocab_path) if semantic_vocab_path else None,
        "feature_contract": source_contract,
        "feature_contract_sha256": contract_fingerprint(source_contract)
        if source_contract
        else None,
        "dataset_fingerprint_sha256": (source.get("report") or {}).get(
            "dataset_fingerprint_sha256",
            (source.get("report") or {}).get("metadata_fingerprint_sha256"),
        ),
        "measurement_manifest": str(args.manifest.resolve()),
        "measurement_source": args.source,
        "history": history,
        "deployment_status": "diagnostic_only",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
