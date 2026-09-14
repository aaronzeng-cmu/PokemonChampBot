"""Deterministic, replay-grouped dataset splits with lineage checks.

One replay produces many highly correlated samples (both players, adjacent turns,
and forced-switch records). Splitting individual rows therefore leaks battle
state into validation and test. This module assigns the replay ID once using a
stable hash and puts every row from that replay in the same split.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator, Mapping

import numpy as np

from src.core.training.data_contract import assert_contract_compatible, contract_fingerprint

SPLIT_SCHEMA_VERSION = 2
_REGULATION_RE = re.compile(r"reg([a-z0-9]+)-", re.IGNORECASE)


def canonical_regulation(value: str) -> str:
    value = value.strip().lower().replace("-", "_")
    if value.startswith("reg_"):
        return value
    if value.startswith("reg"):
        return f"reg_{value[3:].lstrip('_')}"
    return f"reg_{value}"


def replay_regulation(replay_id: str) -> str | None:
    match = _REGULATION_RE.search(replay_id)
    return canonical_regulation(match.group(1)) if match else None


def _chunk_entries(mmap_dir: Path) -> list[tuple[Path, int]]:
    root = json.loads((mmap_dir / "manifest.json").read_text(encoding="utf-8"))
    chunks = root.get("chunks") or []
    if chunks and isinstance(chunks[0], dict):
        return [(mmap_dir / item["dir"], int(item["samples"])) for item in chunks]
    # ``save_mmap_dataset`` stores arrays directly under the root. Treat that
    # layout as one chunk so lineage checks also work for small flat corpora.
    if all(
        (mmap_dir / f"{name}.npy").is_file()
        for name in (
            "token_ids",
            "action_slot0",
            "action_slot1",
            "mask_slot0",
            "mask_slot1",
        )
    ):
        return [(mmap_dir, int(root.get("samples", 0)))]
    raise ValueError(f"Replay-grouped splitting requires chunk metadata: {mmap_dir}")


def iter_mmap_metadata(mmap_dir: Path) -> Iterator[tuple[int, dict]]:
    """Yield ``(global_index, metadata_row)`` while validating chunk lengths."""
    offset = 0
    for chunk_dir, expected in _chunk_entries(mmap_dir):
        meta_path = chunk_dir / "meta.json"
        if not meta_path.is_file():
            raise ValueError(f"Missing replay metadata: {meta_path}")
        rows = json.loads(meta_path.read_text(encoding="utf-8"))
        if len(rows) != expected:
            raise ValueError(
                f"Metadata length mismatch in {chunk_dir}: {len(rows)} != {expected}"
            )
        for local_index, row in enumerate(rows):
            yield offset + local_index, row
        offset += expected


def metadata_fingerprint(mmap_dir: Path) -> str:
    """Fingerprint manifests, replay metadata, and every mmap array."""
    digest = hashlib.sha256()
    paths = [mmap_dir / "manifest.json"]
    for chunk_dir, _ in _chunk_entries(mmap_dir):
        if chunk_dir != mmap_dir:
            paths.append(chunk_dir / "manifest.json")
        paths.extend(
            [
                chunk_dir / "meta.json",
                *(chunk_dir / f"{name}.npy" for name in (
                    "token_ids",
                    "action_slot0",
                    "action_slot1",
                    "mask_slot0",
                    "mask_slot1",
                )),
            ]
        )
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Missing dataset lineage file: {path}")
        digest.update(path.relative_to(mmap_dir).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def fraction_indices_by_replay(
    mmap_dir: Path,
    indices: np.ndarray,
    fraction: float,
    *,
    seed: int,
    salt: str = "fraction",
) -> np.ndarray:
    """Select a deterministic fraction of complete replay groups.

    Selecting the first N rows is order-dependent and can overrepresent the
    earliest files.  This helper ranks replay IDs by a stable hash and keeps
    whole groups until the requested row budget is reached, preserving the
    original row order in the result.
    """
    if not 0.0 < float(fraction) <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    values = np.asarray(indices, dtype=np.int64)
    if fraction >= 1.0 or len(values) <= 1:
        return values.copy()
    groups: dict[str, list[int]] = defaultdict(list)
    wanted = set(int(idx) for idx in values)
    metadata = {
        row_idx: row
        for row_idx, row in iter_mmap_metadata(mmap_dir)
        if row_idx in wanted
    }
    for idx in values:
        row = metadata.get(int(idx))
        if row is None:
            raise ValueError(f"Sample {int(idx)} is outside the dataset metadata")
        replay_id = str(row.get("replay_id", ""))
        if not replay_id:
            raise ValueError(f"Sample {int(idx)} has no replay_id")
        groups[replay_id].append(int(idx))
    target = max(1, int(round(len(values) * float(fraction))))
    ranked = sorted(
        groups.items(),
        key=lambda item: hashlib.sha256(
            f"{seed}:{salt}:{item[0]}".encode("utf-8")
        ).digest(),
    )
    selected: set[int] = set()
    count = 0
    for _replay_id, rows in ranked:
        selected.update(rows)
        count += len(rows)
        if count >= target:
            break
    return np.asarray([int(idx) for idx in values if int(idx) in selected], dtype=np.int64)


def stable_replay_split(
    replay_id: str, fractions: Mapping[str, float], *, seed: int
) -> str:
    """Assign a replay independently, so adding data never reshuffles old IDs."""
    if not fractions:
        raise ValueError("At least one split fraction is required")
    total = float(sum(fractions.values()))
    if total <= 0 or any(float(value) < 0 for value in fractions.values()):
        raise ValueError(f"Invalid split fractions: {dict(fractions)}")
    raw = hashlib.sha256(f"{seed}:{replay_id}".encode("utf-8")).digest()[:8]
    point = int.from_bytes(raw, "big") / 2**64
    cumulative = 0.0
    last_name = ""
    for name, fraction in fractions.items():
        last_name = name
        cumulative += float(fraction) / total
        if point < cumulative:
            return name
    return last_name


def build_replay_grouped_splits(
    mmap_dir: Path,
    *,
    regulation: str,
    fractions: Mapping[str, float],
    seed: int,
) -> tuple[dict[str, np.ndarray], dict]:
    """Build global row-index splits filtered to exactly one regulation."""
    regulation = canonical_regulation(regulation)
    indices: dict[str, list[int]] = {name: [] for name in fractions}
    replay_to_split: dict[str, str] = {}
    replay_sample_counts: Counter[str] = Counter()
    sample_kinds: dict[str, Counter[str]] = defaultdict(Counter)
    excluded_samples = 0
    unknown_regulation_samples = 0

    for global_index, row in iter_mmap_metadata(mmap_dir):
        replay_id = str(row.get("replay_id", ""))
        if not replay_id:
            raise ValueError(f"Sample {global_index} has no replay_id")
        row_regulation = replay_regulation(replay_id)
        if row_regulation is None:
            unknown_regulation_samples += 1
            excluded_samples += 1
            continue
        if row_regulation != regulation:
            excluded_samples += 1
            continue
        split = replay_to_split.setdefault(
            replay_id, stable_replay_split(replay_id, fractions, seed=seed)
        )
        indices[split].append(global_index)
        replay_sample_counts[replay_id] += 1
        sample_kinds[split][str(row.get("sample_kind", "unknown"))] += 1

    replay_counts = Counter(replay_to_split.values())
    arrays = {name: np.asarray(values, dtype=np.int64) for name, values in indices.items()}
    sets = {name: set(values.tolist()) for name, values in arrays.items()}
    overlaps = {
        f"{left}__{right}": len(sets[left] & sets[right])
        for i, left in enumerate(sets)
        for right in list(sets)[i + 1 :]
    }
    if any(overlaps.values()):
        raise AssertionError(f"Split index overlap detected: {overlaps}")

    dataset_fingerprint = metadata_fingerprint(mmap_dir)
    feature_contract = json.loads(
        (mmap_dir / "manifest.json").read_text(encoding="utf-8")
    ).get("feature_contract")
    report = {
        "schema_version": SPLIT_SCHEMA_VERSION,
        "regulation": regulation,
        "seed": seed,
        "fractions": {name: float(value) for name, value in fractions.items()},
        "metadata_fingerprint_sha256": dataset_fingerprint,
        "dataset_fingerprint_sha256": dataset_fingerprint,
        "feature_contract": feature_contract,
        "included_samples": int(sum(len(values) for values in arrays.values())),
        "included_replays": len(replay_to_split),
        "excluded_samples": excluded_samples,
        "unknown_regulation_samples": unknown_regulation_samples,
        "splits": {
            name: {
                "samples": int(len(arrays[name])),
                "replays": int(replay_counts[name]),
                "sample_kinds": dict(sorted(sample_kinds[name].items())),
            }
            for name in arrays
        },
        "index_overlap_counts": overlaps,
        "replay_overlap_count": 0,
    }
    report["feature_contract_sha256"] = (
        contract_fingerprint(feature_contract)
        if feature_contract
        else None
    )
    return arrays, report


def load_split_indices(
    measurement_manifest: Path, source_name: str, split_name: str, *, verify: bool = True
) -> tuple[Path, np.ndarray, dict]:
    """Load a named source split and optionally verify its current lineage."""
    manifest = json.loads(measurement_manifest.read_text(encoding="utf-8"))
    source = next(
        (item for item in manifest.get("sources", []) if item.get("name") == source_name),
        None,
    )
    if source is None:
        raise KeyError(f"Unknown measurement source {source_name!r}")
    root = measurement_manifest.parent
    mmap_dir = (root / source["mmap_dir"]).resolve()
    index_path = (root / source["index_file"]).resolve()
    with np.load(index_path) as archive:
        if split_name not in archive.files:
            raise KeyError(f"Source {source_name!r} has no split {split_name!r}")
        indices = np.asarray(archive[split_name], dtype=np.int64)
    if verify:
        actual = metadata_fingerprint(mmap_dir)
        expected = source["report"]["metadata_fingerprint_sha256"]
        if actual != expected:
            raise ValueError(
                f"Dataset lineage mismatch for {source_name}: {actual} != {expected}. "
                "Rebuild the measurement manifest."
            )
        report = source.get("report") or {}
        recorded_contract = report.get("feature_contract")
        recorded_contract_hash = report.get("feature_contract_sha256")
        if recorded_contract and recorded_contract_hash:
            actual_contract_hash = contract_fingerprint(recorded_contract)
            if recorded_contract_hash != actual_contract_hash:
                raise ValueError(
                    f"Feature-contract hash mismatch for {source_name}: "
                    f"{recorded_contract_hash} != {actual_contract_hash}"
                )
        root_manifest = json.loads(
            (mmap_dir / "manifest.json").read_text(encoding="utf-8")
        )
        root_contract = root_manifest.get("feature_contract")
        root_contract_hash = root_manifest.get("feature_contract_sha256")
        if (
            root_contract
            and root_contract_hash
            and root_contract_hash != contract_fingerprint(root_contract)
        ):
            raise ValueError(
                f"Feature-contract hash mismatch in dataset manifest for {source_name}"
            )
        if recorded_contract and root_contract:
            assert_contract_compatible(
                recorded_contract,
                root_contract,
                context=f"dataset manifest for {source_name}",
            )
    return mmap_dir, indices, source
