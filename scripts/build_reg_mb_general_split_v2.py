#!/usr/bin/env python3
"""Build a deterministic family- and team-balanced Regulation MB split.

The original general-team corpus used a family-grouped team-count split.  That
is leakage-safe, but a very large family can consume most of the training
teams while rare families are pushed almost entirely into validation/holdout.
This tool keeps each roster family intact and assigns families to fixed
team-count *and* family-count targets.  It writes a new corpus root, leaving
the v1 corpus untouched for auditability.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.teams.team_corpus import (  # noqa: E402
    SPLITS,
    TeamCorpus,
    load_team_corpus,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_key(family_id: str, *, corpus_id: str) -> str:
    return hashlib.sha256(f"{corpus_id}|{family_id}".encode("utf-8")).hexdigest()


def _targets(total_teams: int, total_families: int) -> tuple[dict[str, int], dict[str, int]]:
    team = {
        "train": max(1, round(total_teams * 2 / 3)),
        "validation": max(1, round(total_teams / 6)),
    }
    team["holdout"] = max(1, total_teams - team["train"] - team["validation"])
    family = {
        "train": max(1, round(total_families * 2 / 3)),
        "validation": max(1, round(total_families / 6)),
    }
    family["holdout"] = max(
        1, total_families - family["train"] - family["validation"]
    )
    return team, family


def _objective(
    counts: dict[str, int],
    family_counts: dict[str, int],
    team_targets: dict[str, int],
    family_targets: dict[str, int],
) -> float:
    # Family counts are normally exact by construction.  Keep the term here
    # so the objective remains safe if the assignment strategy is changed.
    team_scale = max(1, sum(team_targets.values()))
    family_scale = max(1, sum(family_targets.values()))
    return sum(
        ((counts[split] - team_targets[split]) / team_scale) ** 2
        + 4.0 * ((family_counts[split] - family_targets[split]) / family_scale) ** 2
        for split in SPLITS
    )


def assign_families(
    family_sizes: dict[str, int],
    *,
    corpus_id: str,
) -> tuple[dict[str, str], dict[str, int], dict[str, int], dict[str, int], dict[str, int]]:
    """Assign whole families with deterministic family/team balancing.

    Families are first placed greedily by decreasing size while respecting
    exact family-count capacities.  A deterministic pairwise-swap pass then
    improves team-count error without ever moving a family across more than
    one split or changing family counts.
    """

    total_teams = sum(family_sizes.values())
    team_targets, family_targets = _targets(total_teams, len(family_sizes))
    split_order = {split: index for index, split in enumerate(SPLITS)}
    family_items = list(family_sizes.items())

    def _assign_once(rng: random.Random, restart: int) -> tuple[dict[str, str], dict[str, int]]:
        counts = {split: 0 for split in SPLITS}
        family_counts = {split: 0 for split in SPLITS}
        assignments: dict[str, str] = {}
        if restart == 0:
            ordered = sorted(
                family_items,
                key=lambda row: (-row[1], _stable_key(row[0], corpus_id=corpus_id)),
            )
        else:
            # Deterministic multi-start search avoids making the result depend
            # on the original v1 split while retaining reproducible bytes.
            ordered = sorted(
                family_items,
                key=lambda row: (rng.random(), _stable_key(row[0], corpus_id=corpus_id)),
            )
        for family_id, size in ordered:
            candidates = [
                split
                for split in SPLITS
                if family_counts[split] < family_targets[split]
            ]
            if not candidates:
                raise RuntimeError("family assignment exhausted all split capacities")
            scored = []
            for candidate in candidates:
                trial_counts = {
                    name: counts[name] + (size if name == candidate else 0)
                    for name in SPLITS
                }
                trial_families = {
                    name: family_counts[name] + (1 if name == candidate else 0)
                    for name in SPLITS
                }
                scored.append(
                    (
                        _objective(
                            trial_counts,
                            trial_families,
                            team_targets,
                            family_targets,
                        ),
                        rng.random(),
                        split_order[candidate],
                        candidate,
                    )
                )
            candidate = min(scored)[-1]
            assignments[family_id] = candidate
            counts[candidate] += size
            family_counts[candidate] += 1
        return assignments, counts

    best: tuple[float, dict[str, str], dict[str, int]] | None = None
    # A few restarts are enough for this 252-family corpus and keep generation
    # comfortably sub-second on a normal developer machine.
    for restart in range(24):
        rng = random.Random(20260830 + restart)
        assignments, counts = _assign_once(rng, restart)
        family_counts = {split: sum(assigned == split for assigned in assignments.values()) for split in SPLITS}
        members_by_split: dict[str, list[str]] = {
            split: [family for family, assigned in assignments.items() if assigned == split]
            for split in SPLITS
        }
        # Swap families until no deterministic improving move remains.  Family
        # capacities stay fixed, so this pass cannot introduce split leakage.
        while True:
            current = _objective(counts, family_counts, team_targets, family_targets)
            best_swap: tuple[float, str, str, str, str] | None = None
            for left_index, left in enumerate(SPLITS):
                for right in SPLITS[left_index + 1 :]:
                    for left_family in members_by_split[left]:
                        for right_family in members_by_split[right]:
                            left_size = family_sizes[left_family]
                            right_size = family_sizes[right_family]
                            trial_counts = dict(counts)
                            trial_counts[left] += right_size - left_size
                            trial_counts[right] += left_size - right_size
                            score = _objective(
                                trial_counts,
                                family_counts,
                                team_targets,
                                family_targets,
                            )
                            key = (score, left, right, left_family, right_family)
                            if score + 1e-12 < current and (best_swap is None or key < best_swap):
                                best_swap = key
            if best_swap is None:
                break
            _, left, right, left_family, right_family = best_swap
            left_size = family_sizes[left_family]
            right_size = family_sizes[right_family]
            assignments[left_family], assignments[right_family] = right, left
            members_by_split[left].remove(left_family)
            members_by_split[right].remove(right_family)
            members_by_split[left].append(right_family)
            members_by_split[right].append(left_family)
            counts[left] += right_size - left_size
            counts[right] += left_size - right_size
        score = _objective(counts, family_counts, team_targets, family_targets)
        if best is None or (score, tuple(counts[s] for s in SPLITS)) < (
            best[0], tuple(best[2][s] for s in SPLITS)
        ):
            best = (score, dict(assignments), dict(counts))

    if best is None:
        raise RuntimeError("failed to assign roster families")
    _, assignments, counts = best
    family_counts = {split: sum(assigned == split for assigned in assignments.values()) for split in SPLITS}
    return assignments, counts, family_counts, team_targets, family_targets


def _copy_corpus(
    source_manifest: Path,
    destination_root: Path,
    corpus: TeamCorpus,
    assignments: dict[str, str],
    *,
    counts: dict[str, int],
    family_counts: dict[str, int],
    team_targets: dict[str, int],
    family_targets: dict[str, int],
) -> Path:
    if destination_root.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing split-v2 corpus: {destination_root}"
        )
    destination_root.mkdir(parents=True)
    for split in SPLITS:
        (destination_root / split).mkdir()

    raw_manifest = json.loads(source_manifest.read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = []
    for entry in sorted(corpus.entries, key=lambda item: item.team_id):
        split = assignments[entry.family_id]
        relative = Path(split) / f"{entry.team_id}.txt"
        target = destination_root / relative
        shutil.copyfile(entry.path, target)
        row = dict(next(item for item in raw_manifest["teams"] if item["team_id"] == entry.team_id))
        row["split"] = split
        row["file"] = relative.as_posix()
        row["sha256"] = _sha256(target)
        entries.append(row)

    # Preserve source audit artifacts without coupling the new manifest to any
    # mutable v1 files.
    source_sources = source_manifest.parent / "sources"
    if source_sources.is_dir():
        shutil.copytree(source_sources, destination_root / "sources")

    source_hash = _sha256(source_manifest)
    raw_manifest.update(
        {
            "schema_version": 2,
            "corpus_id": "reg_mb_general_v2",
            "split_policy": {
                "group_key": "family_id",
                "method": "family-count-and-team-count-balanced deterministic assignment",
                "source_manifest_sha256": source_hash,
                "target_team_counts": team_targets,
                "target_family_counts": family_targets,
                "achieved_team_counts": counts,
                "achieved_family_counts": family_counts,
                "family_first_sampling": True,
            },
            "teams": entries,
            "derived_from": {
                "manifest": str(source_manifest.resolve()),
                "manifest_sha256": source_hash,
                "source_corpus_id": corpus.corpus_id,
            },
        }
    )
    destination_manifest = destination_root / "manifest.json"
    destination_manifest.write_text(
        json.dumps(raw_manifest, indent=2) + "\n", encoding="utf-8"
    )
    return destination_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=ROOT / "teams" / "reg_mb_general" / "manifest.json",
    )
    parser.add_argument(
        "--destination-root",
        type=Path,
        default=ROOT / "teams" / "reg_mb_general_v2",
    )
    args = parser.parse_args()
    source_manifest = args.source_manifest.resolve()
    destination_root = args.destination_root.resolve()
    corpus = load_team_corpus(
        source_manifest,
        require_nonempty=True,
        require_showdown_verified=True,
    )
    family_sizes = Counter(entry.family_id for entry in corpus.entries)
    assignments, counts, family_counts, team_targets, family_targets = assign_families(
        dict(family_sizes), corpus_id=corpus.corpus_id
    )
    manifest_path = _copy_corpus(
        source_manifest,
        destination_root,
        corpus,
        assignments,
        counts=counts,
        family_counts=family_counts,
        team_targets=team_targets,
        family_targets=family_targets,
    )
    rebuilt = load_team_corpus(
        manifest_path,
        require_nonempty=True,
        require_showdown_verified=True,
    )
    print(
        json.dumps(
            {
                **rebuilt.summary(),
                "manifest_sha256": _sha256(manifest_path),
                "team_counts": counts,
                "family_counts": family_counts,
                "target_team_counts": team_targets,
                "target_family_counts": family_targets,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
