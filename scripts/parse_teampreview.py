#!/usr/bin/env python3
"""Extract team-preview samples (six shown -> leads + brought set)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from poke_env.data import to_id_str
from tqdm import tqdm

from config.settings import (
    PREVIEW_DATASET_PATH,
    PROCESSED_DATA_DIR,
    RAW_LOGS_DIR,
    SINGLES_PREVIEW_DATASET_PATH,
    SINGLES_RAW_LOGS_DIR,
)
from src.core.data.log_tracker import _species_name
from src.core.data.perspective import hash_token
from src.core.data.roster_profile import (
    BROUGHT_BY_FORMAT,
    build_match_rosters,
    roster_species_key,
)
from src.doubles.data.replay_parser import parse_log_lines


def _lead_species(lines: list[str], side: str, *, format: str) -> set[str]:
    leads: set[str] = set()
    for line in lines:
        if line.startswith("|turn|"):
            break
        if not (line.startswith("|switch|") or line.startswith("|drag|")):
            continue
        parts = line.split("|")
        if len(parts) < 4 or not parts[2].startswith(side):
            continue
        label = parts[3].split(":")[-1].strip().split(",")[0]
        leads.add(roster_species_key(to_id_str(label)))
    expected = 1 if format == "singles" else 2
    return set(list(leads)[:expected])


def _team_order(lines: list[str], side: str) -> list[str]:
    order: list[str] = []
    for line in lines:
        if not line.startswith(f"|poke|{side}|"):
            continue
        parts = line.split("|")
        if len(parts) >= 4:
            order.append(roster_species_key(_species_name(parts[3])))
    return order


def parse_preview_sample(
    path: Path,
    *,
    side: str = "p1",
    format: str = "doubles",
    regulation: str | None = None,
) -> dict | None:
    """Parse one side of a replay; callers may safely include both perspectives."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = parse_log_lines(text)
    rosters = build_match_rosters(lines)

    opp_side = "p2" if side == "p1" else "p1"
    our_order = _team_order(lines, side)
    opp_order = _team_order(lines, opp_side)
    if len(our_order) != 6 or len(opp_order) != 6:
        return None

    expected_brought = BROUGHT_BY_FORMAT.get(format, 4)
    our_brought = {
        roster_species_key(entry.species)
        for entry in rosters.for_side(side).entries.values()
        if entry.brought
    }
    if len(our_brought) != expected_brought:
        return None

    our_leads = _lead_species(lines, side, format=format)
    expected_leads = 1 if format == "singles" else 2
    if len(our_leads) != expected_leads or not our_leads.issubset(our_brought):
        return None

    leads = np.zeros(6, dtype=np.float32)
    brought = np.zeros(6, dtype=np.float32)
    for index, species in enumerate(our_order):
        leads[index] = float(species in our_leads)
        brought[index] = float(species in our_brought)

    return {
        "species_ids": np.asarray(
            [hash_token(species) for species in our_order + opp_order],
            dtype=np.int64,
        ),
        "leads": leads,
        "brought": brought,
        "replay_id": path.stem,
        "side": side,
        "format": format,
        "regulation": regulation,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build preview_dataset.pt")
    parser.add_argument("--format", choices=("doubles", "singles"), default="doubles")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--perspectives",
        choices=("p1", "both"),
        default="both",
        help="Use both player perspectives (recommended) or legacy p1-only parsing.",
    )
    parser.add_argument(
        "--regulation",
        default=None,
        help="Authoritative source label stored in dataset metadata (for example reg_mb).",
    )
    args = parser.parse_args()

    if args.format == "singles":
        input_dir = args.input or SINGLES_RAW_LOGS_DIR
        out_path = args.out or SINGLES_PREVIEW_DATASET_PATH
        summary_name = "singles_preview_parse_summary.json"
    else:
        input_dir = args.input or RAW_LOGS_DIR
        out_path = args.out or PREVIEW_DATASET_PATH
        summary_name = "preview_parse_summary.json"

    paths = sorted(input_dir.rglob("*.log"))
    if not paths:
        raise SystemExit(f"No .log files under {input_dir}")

    sides = ("p1", "p2") if args.perspectives == "both" else ("p1",)
    rows: list[dict] = []
    skipped = 0
    for path in tqdm(paths, desc=f"Parsing {args.format} preview", unit="log"):
        for side in sides:
            row = parse_preview_sample(
                path,
                side=side,
                format=args.format,
                regulation=args.regulation,
            )
            if row is None:
                skipped += 1
            else:
                rows.append(row)

    if not rows:
        raise SystemExit("No valid preview samples")

    dataset = {
        "species_ids": torch.tensor(
            np.stack([row["species_ids"] for row in rows]), dtype=torch.long
        ),
        "leads": torch.tensor(
            np.stack([row["leads"] for row in rows]), dtype=torch.float32
        ),
        "brought": torch.tensor(
            np.stack([row["brought"] for row in rows]), dtype=torch.float32
        ),
        "meta": [
            {
                "replay_id": row["replay_id"],
                "side": row["side"],
                "format": row["format"],
                "regulation": row["regulation"],
            }
            for row in rows
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, out_path, pickle_protocol=4)

    summary = {
        "format": args.format,
        "regulation": args.regulation,
        "perspectives": args.perspectives,
        "files": len(paths),
        "attempted_samples": len(paths) * len(sides),
        "samples": len(rows),
        "skipped": skipped,
        "out": str(out_path),
    }
    summary_path = PROCESSED_DATA_DIR / summary_name
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
