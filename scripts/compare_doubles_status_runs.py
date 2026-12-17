"""Compare matched status_dev and status_avoid panels for the four pilots and v3."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_doubles_status_matchups import PANEL_PATH, SIGNATURE, summarize
from scripts.train_doubles_status_ablation import ARMS
from src.doubles.selfplay.common import require, strict_json
from src.doubles.selfplay.provenance import file_hash, write_json


def paired(left, right):
    """Keep both seats, sheets, teams and seeds together for each specialist family."""
    groups = {}
    for key, game in left.items():
        if game["group"] in SIGNATURE:
            groups.setdefault(game["opponent"], []).append(game["score"] - right[key]["score"])
    require(len(groups) == 6 and len({len(v) for v in groups.values()}) == 1,
            "Expected six equally represented specialist families")
    effects = [100 * np.mean(values) for values in groups.values()]
    # All 6**6 ordered family bootstrap samples, without Monte Carlo noise.
    means = np.mean(list(product(effects, repeat=len(effects))), axis=1)
    return {"specialist_gain_pp": round(float(np.mean(effects)), 2),
            "family_bootstrap_95_pp": np.percentile(means, [2.5, 97.5]).round(2).tolist()}


def read_games(path, reference, expected, avoid):
    report = strict_json(path / "report.json")
    rows = strict_json(path / "games.json")
    for field in ("engine_dist_sha256", "model_sha256", "checkpoint_sha256", "seeds", "source_sha256",
                  "panel_sha256", "sampling", "format", "repeats"):
        require(report[field] == reference[field], f"Unmatched {field} at {path}")
    require(report.get("avoid_signature", False) == avoid, f"Wrong condition at {path}")
    require(not report.get("unexpected_signature_exposure") and
            (avoid or not report["specialists_without_observed_exposure"]), f"Exposure check failed at {path}")
    require(all(g["terminal"] and not g["rejections"] and not g["unknown_names"]
                and g["cts_privacy_verified"] for g in rows) and summarize(rows) == report["total"],
            f"Invalid results at {path}")
    games = {(r["group"], r["opponent"], r["own_team"], r["sheet_mode"], r["learner_side"], r["repeat"]): r
             for r in rows}
    require(len(games) == len(rows) and games.keys() == expected, f"Unmatched games at {path}")
    return games


def compare(runs):
    panel = strict_json(PANEL_PATH)
    reference = strict_json(runs / "v3/status_dev/report.json")
    require(reference["panel_sha256"] == file_hash(PANEL_PATH) and reference["repeats"] == panel["repeats"],
            "Expected the full development panel")
    families = [row["family_id"] for row in reference["by_opponent"].values()]
    require(len(families) == len(set(families)), "Repeated opponent family")
    expected = {(o["group"], o["team_id"], team, sheet, side, repeat)
                for o, team, sheet, side, repeat in product(panel["opponents"], panel["own_teams"],
                                                            ("cts", "ots"), (0, 1), range(panel["repeats"]))}
    specialist = {key for key in expected if key[0] in SIGNATURE}
    regression = next(o["team_id"] for o in panel["opponents"] if o.get("leads") == ["Sableye", "Charizard"])
    results, games = {}, {}
    for name in ("v3", *ARMS):
        folder = runs / name
        book = strict_json(folder / "casebook.json")
        model = book["model_param_sha256"]
        if name == "v3":
            require(model == reference["model_sha256"], "Reference casebook and panel disagree")
        checkpoint = reference["checkpoint_sha256"] if name == "v3" else file_hash(folder / "final.pt")
        spec = dict(reference, model_sha256=model, checkpoint_sha256=checkpoint)
        main = read_games(folder / "status_dev", spec, expected, False)
        control = read_games(folder / "status_avoid", spec, specialist, True)
        games[name] = main
        counts = Counter()
        if name != "v3":
            summary = strict_json(folder / "summary.json")
            require(summary["status"] == "complete" and summary["model_sha256"] == model, f"Wrong model for {name}")
            cfg = summary["config"]
            require((cfg["status_version"], cfg["specialist_fraction"]) == ARMS[name]
                    and cfg["transfer_parent"]["checkpoint_sha256"] == reference["checkpoint_sha256"]
                    and summary["cursor"]["games"] == cfg["ppo_rounds"] * cfg["games_per_round"],
                    f"Mismatched arm, parent or game budget for {name}")
            with (folder / "metrics.jsonl").open(encoding="utf-8") as handle:
                for line in handle:
                    counts.update(json.loads(line).get("specialists", {}))

        def wins(keys):
            return {"games": len(keys), "wins": sum(main[k]["winner"] == "learner" for k in keys),
                    "wins_avoiding_signature": sum(control[k]["winner"] == "learner" for k in keys)
                    if keys <= specialist else None}

        case = next(row for key, row in book["cases"].items() if "protect_into_revealed_encore" in key)
        results[name] = {
            "model_sha256": model, "training_exposure": dict(counts),
            "total": summarize(list(main.values())), "specialists": wins(specialist),
            "by_group": {g: wins({k for k in expected if k[0] == g}) for g in (*SIGNATURE, "ordinary")},
            "by_team": {team: wins({k for k in expected if k[2] == team}) for team in panel["own_teams"]},
            "sableye_charizard": {team: wins({k for k in expected if k[1] == regression and k[2] == team})
                                  for team in panel["own_teams"]},
            "protect_revealed": case["checks"]["bad"],
            "protect_hidden": case["variant:encore_not_revealed"]["bad"],
        }
    a, b, c, d = ARMS
    pairs = [(arm, "v3") for arm in ARMS] + [(b, a), (d, c), (c, a), (d, b)]
    return {"panel_sha256": reference["panel_sha256"], "engine_commit": reference["engine_commit"],
            "development_only": True, "runs": results,
            "comparisons": {f"{x} minus {y}": paired(games[x], games[y]) for x, y in pairs}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    write_json(args.out, compare(args.runs))
