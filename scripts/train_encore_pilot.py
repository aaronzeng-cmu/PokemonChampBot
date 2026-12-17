"""Short matched continuations to test the Encore curriculum without touching deployment."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_md_v3_datasets import packed_family_hash
from scripts.eval_doubles_status_matchups import PANEL_PATH, load_panel
from scripts.evaluate_md_team_pool import _load_own_team_entry
from scripts.selfplay_slot_v2_train import DEFAULT_CONFIG, train
from src.doubles.selfplay.common import fresh_output, require, strict_json
from src.doubles.selfplay.pikapro_env import load_pikapro
from src.doubles.selfplay.provenance import file_hash, write_json
from src.doubles.selfplay.status_training import EncoreCurriculum


def training_roster():
    pilots, opponents, sources = load_panel(strict_json(PANEL_PATH))
    pk = load_pikapro()
    excluded = {team["family_id"] for team in opponents}
    excluded.update(_load_own_team_entry(path, pk)["family_id"] for path in pilots.values())
    data = strict_json(sources[0])
    keep = {}
    for i, (team, meta) in enumerate(zip(data["packed_teams"], data["team_metadata"], strict=True)):
        family = packed_family_hash(team)
        if family not in excluded and meta["family_id"] not in excluded:
            keep[i] = len(keep)
    result = {key: [data[key][i] for i in keep] for key in ("packed_teams", "team_metadata")}
    for key in ("md_indices", "carryover_indices", "md_exact_indices", "md_published_indices", "md_inferred_indices"):
        result[key] = [keep[i] for i in data[key] if i in keep]
    return result, sorted(excluded), file_hash(sources[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026121210)
    args = parser.parse_args()
    require(args.rounds >= 2 and not args.rounds % 2, "Use paired self-play and league rounds")
    out = fresh_output(args.out)
    parent = args.parent.resolve()
    roster, excluded, source_hash = training_roster()
    path = out / "training_roster.json"
    write_json(path, roster)
    pool = EncoreCurriculum([t.split("]") for t in roster["packed_teams"]], roster["team_metadata"])
    families = {key: len(value) for key, value in pool.pools.items()}
    print("Training families", families, flush=True)
    base = dict(DEFAULT_CONFIG, seed=args.seed, width=256, cond_dim=64, status_version=1,
                ppo_rounds=args.rounds, critic_warmup_rounds=0, games_per_round=256,
                ppo_lr=1e-5, ppo_lr_min=2e-6, entropy_coef_start=0.002, entropy_coef_end=0.0005,
                target_kl=0.025, snapshot_every=64, checkpoint_every=16, max_snapshots=32,
                roster_path=str(path), md_team_sample_prob=0.9, md_published_sample_prob=0.7,
                md_exact_boost=2.0)
    arms = {name: dict(base, specialist_fraction=frac, encore_curriculum=bool(frac))
            for name, frac in (("control", 0.0), ("targeted", 0.10))}
    write_json(out / "protocol.json", dict(parent_sha256=file_hash(parent), excluded_families=excluded,
               source_sha256=source_hash, roster_sha256=file_hash(path), training_families=families, arms=arms))
    for name, cfg in arms.items():
        summary = strict_json(train(out / name, cfg, transfer_from=parent))
        require(summary["status"] == "complete", f"{name} stopped early")
        print(name, summary["cursor"], summary["model_sha256"], flush=True)


if __name__ == "__main__":
    main()
