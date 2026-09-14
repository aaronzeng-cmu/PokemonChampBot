from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.core.training.replay_splits import (
    build_replay_grouped_splits,
    canonical_regulation,
    fraction_indices_by_replay,
    load_split_indices,
    replay_regulation,
    stable_replay_split,
)
from src.core.training.mmap_dataset import save_mmap_dataset
from config.regulation import REGULATION


def _write_fake_mmap(root: Path, replay_ids: list[str]) -> Path:
    chunk = root / "chunks" / "chunk_0000"
    chunk.mkdir(parents=True)
    rows = [
        {
            "replay_id": replay_id,
            "turn": index // 2 + 1,
            "side": "p1" if index % 2 == 0 else "p2",
            "sample_kind": "turn",
        }
        for index, replay_id in enumerate(replay_ids)
    ]
    chunk_manifest = {
        "format": "doubles",
        "samples": len(rows),
        "name": "chunk_0000",
        "has_meta": True,
    }
    (chunk / "manifest.json").write_text(json.dumps(chunk_manifest), encoding="utf-8")
    (chunk / "meta.json").write_text(json.dumps(rows), encoding="utf-8")
    np.save(chunk / "token_ids.npy", np.zeros((len(rows), 39, 25), dtype=np.int64))
    np.save(chunk / "action_slot0.npy", np.zeros(len(rows), dtype=np.int64))
    np.save(chunk / "action_slot1.npy", np.zeros(len(rows), dtype=np.int64))
    np.save(chunk / "mask_slot0.npy", np.ones((len(rows), 107), dtype=np.bool_))
    np.save(chunk / "mask_slot1.npy", np.ones((len(rows), 107), dtype=np.bool_))
    root_manifest = {
        "format": "doubles",
        "samples": len(rows),
        "chunks": [{"dir": "chunks/chunk_0000", "samples": len(rows)}],
    }
    (root / "manifest.json").write_text(json.dumps(root_manifest), encoding="utf-8")
    return root


def test_regulation_normalization_and_extraction() -> None:
    assert canonical_regulation("MB") == "reg_mb"
    assert canonical_regulation("MC") == "reg_mc"
    assert canonical_regulation("regma") == "reg_ma"
    assert replay_regulation("gen9championsvgc2026regmb-123") == "reg_mb"
    assert replay_regulation("gen9championsvgc2026regmc-123") == "reg_mc"
    assert replay_regulation(f"{REGULATION.doubles_format}-123") == REGULATION.slug
    assert replay_regulation("not-a-regulation") is None


def test_replay_grouping_has_no_cross_split_leakage(tmp_path: Path) -> None:
    replay_ids = []
    for replay in range(100):
        replay_ids.extend([f"gen9championsvgc2026regmb-{replay}"] * 4)
    mmap_dir = _write_fake_mmap(tmp_path / "mmap", replay_ids)
    arrays, report = build_replay_grouped_splits(
        mmap_dir,
        regulation="reg_mb",
        fractions={"train": 0.8, "validation": 0.1, "test": 0.1},
        seed=20260823,
    )

    row_split = {
        int(index): split for split, indices in arrays.items() for index in indices
    }
    replay_splits: dict[str, set[str]] = {}
    for index, replay_id in enumerate(replay_ids):
        replay_splits.setdefault(replay_id, set()).add(row_split[index])
    assert all(len(splits) == 1 for splits in replay_splits.values())
    assert report["replay_overlap_count"] == 0
    assert not any(report["index_overlap_counts"].values())
    assert all(report["splits"][name]["samples"] > 0 for name in arrays)


def test_stable_assignment_does_not_reshuffle_when_dataset_grows() -> None:
    fractions = {"train": 0.8, "validation": 0.1, "test": 0.1}
    before = {
        replay_id: stable_replay_split(replay_id, fractions, seed=7)
        for replay_id in ("regmb-1", "regmb-2", "regmb-3")
    }
    _ = stable_replay_split("regmb-new", fractions, seed=7)
    after = {
        replay_id: stable_replay_split(replay_id, fractions, seed=7)
        for replay_id in before
    }
    assert after == before


def test_legacy_source_can_be_pretrain_only(tmp_path: Path) -> None:
    ids = ["gen9championsvgc2026regma-1"] * 3 + [
        "gen9championsvgc2026regmb-2"
    ]
    mmap_dir = _write_fake_mmap(tmp_path / "mixed", ids)
    arrays, report = build_replay_grouped_splits(
        mmap_dir,
        regulation="reg_ma",
        fractions={"pretrain": 1.0},
        seed=1,
    )
    assert arrays["pretrain"].tolist() == [0, 1, 2]
    assert report["excluded_samples"] == 1
    assert set(arrays) == {"pretrain"}


def test_loader_rejects_changed_lineage(tmp_path: Path) -> None:
    mmap_dir = _write_fake_mmap(
        tmp_path / "mmap", ["gen9championsvgc2026regmb-1"]
    )
    arrays, report = build_replay_grouped_splits(
        mmap_dir, regulation="reg_mb", fractions={"train": 1.0}, seed=1
    )
    measurement_dir = tmp_path / "measurement"
    measurement_dir.mkdir()
    np.savez_compressed(measurement_dir / "indices.npz", **arrays)
    manifest = {
        "sources": [
            {
                "name": "reg_mb",
                "mmap_dir": "../mmap",
                "index_file": "indices.npz",
                "report": report,
            }
        ]
    }
    manifest_path = measurement_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    _, loaded, _ = load_split_indices(manifest_path, "reg_mb", "train")
    assert loaded.tolist() == [0]

    meta_path = mmap_dir / "chunks" / "chunk_0000" / "meta.json"
    rows = json.loads(meta_path.read_text(encoding="utf-8"))
    rows[0]["turn"] = 99
    meta_path.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="lineage mismatch"):
        load_split_indices(manifest_path, "reg_mb", "train")


def test_loader_rejects_stale_feature_contract_hash(tmp_path: Path) -> None:
    mmap_dir = _write_fake_mmap(
        tmp_path / "mmap", ["gen9championsvgc2026regmb-1"]
    )
    arrays, report = build_replay_grouped_splits(
        mmap_dir, regulation="reg_mb", fractions={"train": 1.0}, seed=1
    )
    report["feature_contract"] = {"observation_schema_version": 2}
    report["feature_contract_sha256"] = "stale"
    measurement_dir = tmp_path / "measurement"
    measurement_dir.mkdir()
    np.savez_compressed(measurement_dir / "indices.npz", **arrays)
    manifest_path = measurement_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "sources": [
                    {
                        "name": "reg_mb",
                        "mmap_dir": "../mmap",
                        "index_file": "indices.npz",
                        "report": report,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Feature-contract hash mismatch"):
        load_split_indices(manifest_path, "reg_mb", "train")


def test_fraction_indices_keeps_whole_replay_groups(tmp_path: Path) -> None:
    replay_ids = [f"gen9championsvgc2026regmb-{i}" for i in range(10) for _ in range(4)]
    mmap_dir = _write_fake_mmap(tmp_path / "mmap", replay_ids)
    indices = np.arange(len(replay_ids), dtype=np.int64)
    selected = fraction_indices_by_replay(mmap_dir, indices, 0.3, seed=7)
    selected_ids = {replay_ids[int(index)] for index in selected}
    assert len(selected_ids) >= 1
    assert len(selected) % 4 == 0
    assert all(replay_ids[int(index)] in selected_ids for index in selected)


def test_flat_mmap_dataset_is_lineage_fingerprintable(tmp_path: Path) -> None:
    root = tmp_path / "flat"
    rows = [
        {"replay_id": f"gen9championsvgc2026regmb-{i}", "turn": 1, "side": "p1"}
        for i in range(2)
    ]
    save_mmap_dataset(
        {
            "token_ids": np.zeros((2, 39, 25), dtype=np.int64),
            "action_slot0": np.zeros(2, dtype=np.int64),
            "action_slot1": np.zeros(2, dtype=np.int64),
            "mask_slot0": np.ones((2, 107), dtype=np.bool_),
            "mask_slot1": np.ones((2, 107), dtype=np.bool_),
            "meta": rows,
        },
        root,
    )
    arrays, report = build_replay_grouped_splits(
        root, regulation="reg_mb", fractions={"train": 1.0}, seed=4
    )
    assert arrays["train"].tolist() == [0, 1]
    assert len(report["metadata_fingerprint_sha256"]) == 64
