"""Reproducible train-only supervision for doubles behavior cloning.

The measurement split answers *which* rows may be used.  This module answers
how often each training row is sampled, without changing validation or test.
Sampling is balanced per replay, then tilted within a replay toward higher
rated players and winners.  Reviewed live corrections can be mixed in as a
small, explicitly bounded hard-example slice.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import TensorDataset

from src.core.training.replay_splits import iter_mmap_metadata

SUPERVISION_SCHEMA_VERSION = 1
_PLAYER_ID_RE = re.compile(r"[^a-z0-9]+")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _player_id(value: str) -> str:
    return _PLAYER_ID_RE.sub("", value.casefold())


@dataclass(frozen=True)
class ReplaySupervision:
    players: dict[str, str]
    ratings: dict[str, int]
    winner_side: str | None
    tied: bool


def parse_replay_supervision(path: Path) -> ReplaySupervision:
    """Read player ratings and result from one Pokemon Showdown replay log."""
    players: dict[str, str] = {}
    ratings: dict[str, int] = {}
    winner_name: str | None = None
    tied = False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.split("|")
        if len(fields) >= 4 and fields[1] == "player" and fields[2] in {"p1", "p2"}:
            side, name = fields[2], fields[3]
            # Post-battle cleanup may emit ``|player|p2|``.  Never let it erase
            # the complete opening record.
            if name:
                players[side] = name
            if len(fields) >= 6 and fields[5]:
                try:
                    ratings[side] = int(fields[5])
                except ValueError:
                    pass
        elif len(fields) >= 3 and fields[1] == "win":
            winner_name = fields[2]
        elif len(fields) >= 2 and fields[1] == "tie":
            tied = True

    winner_id = _player_id(winner_name or "")
    winner_side = next(
        (side for side, name in players.items() if _player_id(name) == winner_id),
        None,
    )
    return ReplaySupervision(players, ratings, winner_side, tied)


def _rating_multiplier(
    rating: int | None, *, floor: int, ceiling: int, max_weight: float
) -> float:
    if rating is None or max_weight == 1.0:
        return 1.0
    progress = np.clip((rating - floor) / max(1, ceiling - floor), 0.0, 1.0)
    # A geometric ramp is bounded and treats the parameter as an interpretable
    # maximum ratio rather than an additive score.
    return float(math.exp(math.log(max_weight) * float(progress)))


def dataset_index_order(mmap_dir: Path, selected: np.ndarray) -> np.ndarray:
    """Return global indices in the same order as ``build_chunked_dataset``."""
    root = json.loads((mmap_dir / "manifest.json").read_text(encoding="utf-8"))
    chunks = root.get("chunks") or []
    if not chunks or not isinstance(chunks[0], dict):
        return np.asarray(selected, dtype=np.int64)
    ordered: list[np.ndarray] = []
    offset = 0
    for chunk in chunks:
        count = int(chunk["samples"])
        mask = (selected >= offset) & (selected < offset + count)
        ordered.append(np.asarray(selected[mask], dtype=np.int64))
        offset += count
    return np.concatenate(ordered) if ordered else np.empty(0, dtype=np.int64)


def build_replay_sampling_weights(
    mmap_dir: Path,
    indices: np.ndarray,
    raw_logs_dir: Path,
    *,
    replay_balanced: bool = True,
    rating_floor: int = 1350,
    rating_ceiling: int = 1800,
    rating_max_weight: float = 1.5,
    winner_weight: float = 1.25,
    loser_weight: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Build weights aligned to the chunked training dataset.

    Every replay receives equal total probability mass.  Rating/outcome factors
    only allocate that mass among the replay's rows, preventing long battles
    from dominating merely because they produce more adjacent positions.
    """
    if rating_ceiling <= rating_floor:
        raise ValueError("rating_ceiling must be greater than rating_floor")
    if rating_max_weight < 1.0:
        raise ValueError("rating_max_weight must be at least 1")
    if winner_weight <= 0 or loser_weight <= 0:
        raise ValueError("outcome weights must be positive")

    ordered = dataset_index_order(mmap_dir, np.asarray(indices, dtype=np.int64))
    wanted = set(int(value) for value in ordered)
    rows_by_index: dict[int, dict] = {}
    for global_index, row in iter_mmap_metadata(mmap_dir):
        if global_index in wanted:
            rows_by_index[global_index] = row
    if len(rows_by_index) != len(ordered):
        raise ValueError(
            f"Missing metadata for {len(ordered) - len(rows_by_index)} selected row(s)"
        )

    replay_positions: dict[str, list[int]] = defaultdict(list)
    for position, global_index in enumerate(ordered):
        replay_id = str(rows_by_index[int(global_index)].get("replay_id", ""))
        if not replay_id:
            raise ValueError(f"Selected row {global_index} has no replay_id")
        replay_positions[replay_id].append(position)

    raw = np.ones(len(ordered), dtype=np.float64)
    missing_logs: list[str] = []
    missing_ratings = 0
    unknown_results = 0
    result_counts: Counter[str] = Counter()
    rating_values: list[int] = []
    for replay_id, positions in replay_positions.items():
        log_path = raw_logs_dir / f"{replay_id}.log"
        record = parse_replay_supervision(log_path) if log_path.is_file() else None
        if record is None:
            missing_logs.append(replay_id)
        for position in positions:
            side = str(rows_by_index[int(ordered[position])].get("side", ""))
            rating = record.ratings.get(side) if record else None
            if rating is None:
                missing_ratings += 1
            else:
                rating_values.append(rating)
            factor = _rating_multiplier(
                rating,
                floor=rating_floor,
                ceiling=rating_ceiling,
                max_weight=rating_max_weight,
            )
            if record and record.tied:
                result = "tie"
            elif record and record.winner_side:
                result = "win" if side == record.winner_side else "loss"
                factor *= winner_weight if result == "win" else loser_weight
            else:
                result = "unknown"
                unknown_results += 1
            result_counts[result] += 1
            raw[position] = factor

        if replay_balanced:
            replay_total = float(raw[positions].sum())
            if replay_total <= 0:
                raise ValueError(f"Replay {replay_id} has no positive sampling mass")
            raw[positions] /= replay_total

    # Mean one keeps the scale readable; WeightedRandomSampler only uses ratios.
    weights = raw * (len(raw) / float(raw.sum()))
    replay_totals = [float(weights[pos].sum()) for pos in replay_positions.values()]
    probabilities = weights / weights.sum()
    effective_n = float(1.0 / np.square(probabilities).sum())
    report = {
        "schema_version": SUPERVISION_SCHEMA_VERSION,
        "samples": len(ordered),
        "replays": len(replay_positions),
        "parameters": {
            "replay_balanced": replay_balanced,
            "rating_floor": rating_floor,
            "rating_ceiling": rating_ceiling,
            "rating_max_weight": rating_max_weight,
            "winner_weight": winner_weight,
            "loser_weight": loser_weight,
        },
        "coverage": {
            "missing_logs": len(missing_logs),
            "missing_ratings": missing_ratings,
            "unknown_results": unknown_results,
            "result_rows": dict(sorted(result_counts.items())),
        },
        "ratings": {
            "count": len(rating_values),
            "min": min(rating_values) if rating_values else None,
            "median": float(np.median(rating_values)) if rating_values else None,
            "max": max(rating_values) if rating_values else None,
        },
        "weights": {
            "min": float(weights.min()),
            "mean": float(weights.mean()),
            "max": float(weights.max()),
            "effective_sample_size": effective_n,
            "replay_total_min": min(replay_totals),
            "replay_total_max": max(replay_totals),
        },
    }
    return ordered, weights, report


def load_reviewed_hard_examples(path: Path) -> tuple[TensorDataset | None, dict]:
    """Load exact, legal reviewer corrections from a live-review JSONL file."""
    if not path.is_file():
        return None, {"rows": 0, "accepted": 0, "reason": "file_missing"}
    tokens: list[torch.Tensor] = []
    y0s: list[int] = []
    y1s: list[int] = []
    masks0: list[torch.Tensor] = []
    masks1: list[torch.Tensor] = []
    seen: set[str] = set()
    rejected: Counter[str] = Counter()
    total_rows = 0

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        total_rows += 1
        row = json.loads(raw_line)
        if not row.get("train_ready"):
            rejected["not_train_ready"] += 1
            continue
        decision_id = str(row.get("decision_id", ""))
        if not decision_id or decision_id in seen:
            rejected["missing_or_duplicate_id"] += 1
            continue
        review = row.get("review") or {}
        correction = review.get("corrected_actions") or {}
        model_input = row.get("model_input") or {}
        if review.get("label") != "bad" or "ca0" not in correction or "ca1" not in correction:
            rejected["not_a_correction"] += 1
            continue
        try:
            token = torch.as_tensor(model_input["token_ids"], dtype=torch.long)
            mask0 = torch.as_tensor(model_input["slot_a_mask"], dtype=torch.bool)
            mask1 = torch.as_tensor(model_input["slot_b_mask"], dtype=torch.bool)
            y0, y1 = int(correction["ca0"]), int(correction["ca1"])
        except (KeyError, TypeError, ValueError):
            rejected["malformed_payload"] += 1
            continue
        if token.ndim != 2 or mask0.ndim != 1 or mask1.shape != mask0.shape:
            rejected["bad_shape"] += 1
            continue
        if not (0 <= y0 < len(mask0) and 0 <= y1 < len(mask1)):
            rejected["action_out_of_range"] += 1
            continue
        if not bool(mask0[y0]) or not bool(mask1[y1]):
            rejected["corrected_action_illegal"] += 1
            continue
        seen.add(decision_id)
        tokens.append(token)
        y0s.append(y0)
        y1s.append(y1)
        masks0.append(mask0)
        masks1.append(mask1)

    report = {
        "rows": total_rows,
        "accepted": len(tokens),
        "rejected": dict(sorted(rejected.items())),
        "sha256": sha256_file(path),
    }
    if not tokens:
        return None, report
    dataset = TensorDataset(
        torch.stack(tokens),
        torch.tensor(y0s, dtype=torch.long),
        torch.tensor(y1s, dtype=torch.long),
        torch.stack(masks0),
        torch.stack(masks1),
    )
    return dataset, report


def combine_sampling_weights(
    replay_weights: Iterable[float], hard_example_count: int, hard_example_fraction: float
) -> np.ndarray:
    """Combine replay and hard-example masses at an explicit target fraction."""
    if not 0.0 <= hard_example_fraction < 1.0:
        raise ValueError("hard_example_fraction must be in [0, 1)")
    main = np.asarray(list(replay_weights), dtype=np.float64)
    if main.size == 0 or (main <= 0).any():
        raise ValueError("replay weights must be non-empty and positive")
    if hard_example_count <= 0:
        return main / main.sum()
    main_mass = (1.0 - hard_example_fraction) * main / main.sum()
    hard_mass = np.full(
        hard_example_count,
        hard_example_fraction / hard_example_count,
        dtype=np.float64,
    )
    return np.concatenate((main_mass, hard_mass))
