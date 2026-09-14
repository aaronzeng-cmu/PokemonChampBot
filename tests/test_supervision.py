from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.core.training.supervision import (
    build_replay_sampling_weights,
    combine_sampling_weights,
    load_reviewed_hard_examples,
    parse_replay_supervision,
)


def _write_metadata(root: Path, rows: list[dict]) -> None:
    chunk = root / "chunks" / "chunk_0000"
    chunk.mkdir(parents=True)
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "format": "doubles",
                "samples": len(rows),
                "chunks": [{"dir": "chunks/chunk_0000", "samples": len(rows)}],
            }
        ),
        encoding="utf-8",
    )
    (chunk / "manifest.json").write_text(
        json.dumps({"format": "doubles", "samples": len(rows)}), encoding="utf-8"
    )
    (chunk / "meta.json").write_text(json.dumps(rows), encoding="utf-8")


def test_replay_parser_preserves_opening_player_record(tmp_path: Path) -> None:
    path = tmp_path / "battle.log"
    path.write_text(
        "|player|p1|Expert One|1|1800\n"
        "|player|p2|Other|2|1400\n"
        "|win|Expert One\n"
        "|player|p1|\n",
        encoding="utf-8",
    )
    parsed = parse_replay_supervision(path)
    assert parsed.players["p1"] == "Expert One"
    assert parsed.ratings == {"p1": 1800, "p2": 1400}
    assert parsed.winner_side == "p1"


def test_sampling_balances_replays_then_tilts_within_replay(tmp_path: Path) -> None:
    replay_a = "gen9championsvgc2026regmb-1"
    replay_b = "gen9championsvgc2026regmb-2"
    rows = [
        {"replay_id": replay_a, "side": "p1"},
        {"replay_id": replay_a, "side": "p2"},
        {"replay_id": replay_b, "side": "p1"},
        {"replay_id": replay_b, "side": "p2"},
        {"replay_id": replay_b, "side": "p1"},
        {"replay_id": replay_b, "side": "p2"},
    ]
    mmap_dir = tmp_path / "mmap"
    _write_metadata(mmap_dir, rows)
    logs = tmp_path / "logs"
    logs.mkdir()
    for replay in (replay_a, replay_b):
        (logs / f"{replay}.log").write_text(
            "|player|p1|Strong|1|1800\n"
            "|player|p2|Weak|2|1350\n"
            "|win|Strong\n",
            encoding="utf-8",
        )

    order, weights, report = build_replay_sampling_weights(
        mmap_dir, np.arange(len(rows)), logs
    )
    assert order.tolist() == list(range(len(rows)))
    assert weights[:2].sum() == pytest.approx(weights[2:].sum())
    assert weights[0] > weights[1]
    assert weights[2] > weights[3]
    assert report["coverage"]["missing_logs"] == 0
    assert report["weights"]["replay_total_min"] == pytest.approx(
        report["weights"]["replay_total_max"]
    )


def test_quality_only_weights_do_not_equalize_replay_lengths(tmp_path: Path) -> None:
    replay_a = "gen9championsvgc2026regmb-1"
    replay_b = "gen9championsvgc2026regmb-2"
    rows = [
        {"replay_id": replay_a, "side": "p1"},
        {"replay_id": replay_a, "side": "p2"},
        {"replay_id": replay_b, "side": "p1"},
        {"replay_id": replay_b, "side": "p2"},
        {"replay_id": replay_b, "side": "p1"},
        {"replay_id": replay_b, "side": "p2"},
    ]
    mmap_dir = tmp_path / "mmap"
    _write_metadata(mmap_dir, rows)
    logs = tmp_path / "logs"
    logs.mkdir()
    for replay in (replay_a, replay_b):
        (logs / f"{replay}.log").write_text(
            "|player|p1|Strong|1|1800\n"
            "|player|p2|Weak|2|1350\n"
            "|win|Strong\n",
            encoding="utf-8",
        )

    _, weights, report = build_replay_sampling_weights(
        mmap_dir,
        np.arange(len(rows)),
        logs,
        replay_balanced=False,
    )
    assert weights[2:].sum() == pytest.approx(2 * weights[:2].sum())
    assert report["parameters"]["replay_balanced"] is False


def test_loads_only_legal_exact_live_corrections(tmp_path: Path) -> None:
    path = tmp_path / "review.jsonl"
    rows = [
        {
            "decision_id": "session/battle/decision_1",
            "train_ready": True,
            "model_input": {
                "token_ids": [[1, 2], [3, 4]],
                "slot_a_mask": [0, 1, 0],
                "slot_b_mask": [1, 0, 1],
            },
            "review": {
                "label": "bad",
                "corrected_actions": {"ca0": 1, "ca1": 2},
            },
        },
        {
            "decision_id": "session/battle/decision_2",
            "train_ready": True,
            "model_input": {
                "token_ids": [[1, 2], [3, 4]],
                "slot_a_mask": [0, 1, 0],
                "slot_b_mask": [1, 0, 1],
            },
            "review": {
                "label": "bad",
                "corrected_actions": {"ca0": 0, "ca1": 2},
            },
        },
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    dataset, report = load_reviewed_hard_examples(path)
    assert dataset is not None
    assert len(dataset) == 1
    assert report["rejected"] == {"corrected_action_illegal": 1}

    mixed = combine_sampling_weights([1.0, 1.0], len(dataset), 0.2)
    assert mixed[:2].sum() == pytest.approx(0.8)
    assert mixed[2:].sum() == pytest.approx(0.2)
