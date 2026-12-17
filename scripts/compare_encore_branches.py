"""Rebuild the offline decision comparisons and matched Showdown scorecard."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.compare_doubles_status_runs import PANEL_PATH, SIGNATURE, paired, read_games
from src.doubles.selfplay.common import require, strict_json
from src.doubles.selfplay.provenance import file_hash, write_json


def comparisons(rows):
    results = {}
    for phase, options in (("opening", ["attack", "protect", "fakeout", "switch"]), ("response", ["switch"])):
        for opponent in ("all", "sableye", "whimsicott"):
            for setup in (("all", "protect", "fakeout") if phase == "response" else ("all",)):
                subset = [r for r in rows if r["phase"] == phase and (opponent == "all" or r["opponent"] == opponent)
                          and (setup == "all" or r["setup"] == setup)]
                base = "parent" if phase == "opening" else "stay"
                for option in options:
                    matches = [r for r in subset if option in r["choices"]]
                    if not matches:
                        continue
                    key = "/".join((phase, opponent, setup, option + "_vs_" + base))
                    result = results[key] = {"decisions": len(matches)}
                    for mode in ("attack", "encore"):
                        def points(row, name):
                            return row["scores"][mode][str(row["choices"][name])]
                        pairs = [(a, b) for r in matches for a, b in zip(points(r, option), points(r, base), strict=True)]
                        result[mode] = dict(games_per_choice=len(pairs), option=sum(a for a, b in pairs),
                                            baseline=sum(b for a, b in pairs), better=sum(a > b for a, b in pairs),
                                            worse=sum(a < b for a, b in pairs))
    return results


def compare(root, runs, previous):
    meta = strict_json(root / "data/rollouts.json")
    rows = meta.pop("rows")
    config = strict_json(root / "pilot/protocol.json")
    require(config["rollouts_sha256"] == file_hash(root / "data/rollouts.json")
            and config["parent_sha256"] == meta["parent_sha256"], "Stale rollouts")
    config["validation"] = config.pop("curves")[config["selected_epoch"] - 1]
    card = dict(data=meta, fit=config, comparisons=comparisons(rows), policies={})
    panel = strict_json(PANEL_PATH)
    reference = strict_json(runs / "v3/status_dev/report.json")
    require(reference["panel_sha256"] == file_hash(PANEL_PATH), "Stale panel")
    expected = {(o["group"], o["team_id"], team, sheet, side, repeat)
                for o, team, sheet, side, repeat in product(panel["opponents"], panel["own_teams"],
                                                            ("cts", "ots"), (0, 1), range(panel["repeats"]))}
    special = {k for k in expected if k[0] in SIGNATURE}
    enemy = next(o["team_id"] for o in panel["opponents"] if o.get("leads") == ["Sableye", "Charizard"])
    scores = {}
    folders = {"v3": runs / "v3", "D_combined": runs / "D_combined", "targeted": previous / "pilot/targeted",
               "uniform": root / "pilot/uniform", "outcome": root / "pilot/outcome"}
    for name, path in folders.items():
        book = strict_json(path / "casebook.json")
        sha = book["model_param_sha256"]
        if name == "v3":
            require(sha == reference["model_sha256"], "Reference mismatch")
        if name == "D_combined":
            require(sha == meta["parent_sha256"], "Wrong parent")
        if name in config["validation"]:
            summary = strict_json(path / "summary.json")
            require(sha == summary["model_sha256"] and summary["metrics"] == config["validation"][name],
                    "Wrong branch checkpoint")
        checkpoint = reference["checkpoint_sha256"] if name == "v3" else file_hash(path / "final.pt")
        spec = dict(reference, model_sha256=sha, checkpoint_sha256=checkpoint)
        games = scores[name] = read_games(path / "status_dev", spec, expected, False)
        avoid = read_games(path / "status_avoid", spec, special, True)
        critical = {k for k in expected if k[1:3] == (enemy, "alternate_switch_team")}
        trace_dir = root if name in config["validation"] else previous
        audit = strict_json(trace_dir / f"{name}_Sableye.json")
        trace = {x["game_id"]: x for x in audit["games"]}
        require(audit["model_sha256"] == sha and audit["opponent"] == enemy and len(critical) == 24
                and all(trace[games[k]["game_id"]]["winner"] == games[k]["winner"] for k in critical),
                "Replay mismatch")
        first = [trace[games[k]["game_id"]]["first"] for k in critical]
        locks = [x for x in first if x and x["response"]["turn"] == 2]
        card["policies"][name] = dict(
            model_sha256=sha, wins=sum(g["score"] for g in games.values()),
            by_group={group: sum(g["score"] for k, g in games.items() if k[0] == group)
                      for group in sorted({k[0] for k in expected})},
            protect_revealed=next(v["checks"]["bad"] for k, v in book["cases"].items()
                                  if "protect_into_revealed_encore" in k),
            regression=dict(wins=sum(games[k]["score"] for k in critical),
                            wins_avoiding_encore=sum(avoid[k]["score"] for k in critical),
                            turn_two_locks=len(locks),
                            switch_available=sum(x["response"]["switch_available"] for x in locks),
                            max_switch_probability=max((x["response"]["switch_probability"] for x in locks),
                                                       default=None),
                            selected=dict(sorted(Counter(x["response"]["selected"] for x in locks).items()))))
    card["paired_specialists"] = {n: paired(scores["outcome"], g) for n, g in scores.items() if n != "outcome"}
    return card


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("build/encore_branches"))
    parser.add_argument("--previous", type=Path, default=Path("build/encore_dec12"))
    parser.add_argument("--runs", type=Path, default=Path("cluster_artifacts/status_results/runs"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, compare(args.root, args.runs, args.previous))
