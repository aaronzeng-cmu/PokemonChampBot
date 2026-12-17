"""Replay matched Encore games and link the first lock to the learner's earlier choice."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION
from scripts.eval_doubles_status_matchups import PANEL_PATH, StatusPilot, StatusTrace, active_members, load_panel
from scripts.qualify_md_checkpoint import load_model
from scripts.selfplay_md_zero_shot_eval import MDJointHeuristic, _play_one_game
from src.cv_bridge.switch_live_advisor import DEFAULT_CHECKPOINT
from src.doubles.selfplay.common import require, showdown_engine_root, strict_json
from src.doubles.selfplay.md_channel_session import champions_vgc_columns, load_champions_dex, to_id
from src.doubles.selfplay.native_slot_policy import SlotObservation
from src.doubles.selfplay.provenance import file_hash, write_json
from src.doubles.selfplay.slot_v2_search import SearchBridge


class FirstEncore:
    def __init__(self, side):
        self.side = side
        self.last = {}
        self.pending = {}
        self.first = None

    def decision(self, channel, request, indices, probabilities, chosen):
        # Snapshot the actual policy's known moves BEFORE either player acts.
        foes = channel.view.all_active_pokemons[2:]
        seen = [sorted(mon.moves) if mon else [] for mon in foes]
        for slot, options in enumerate(request["slots"]):
            by_code = {o["code"]: o.get("move_id") or o["kind"] for o in options}
            mass = Counter()
            selected = None
            for idx, pair in zip(indices, request["legal_pairs"], strict=True):
                if not channel.mask[idx]:
                    continue
                move = by_code[pair[slot]]
                mass[move] += float(probabilities[idx])
                if idx == chosen:
                    selected = move
            require(selected is not None, "Chosen action missing from the actor's menu")
            self.pending[slot] = dict(selected=selected, probability=round(mass[selected], 5),
                                      switch_available="switch" in mass, switch_probability=mass["switch"],
                                      foe_moves=seen,
                                      encore_visible=any("encore" in moves for moves in seen))

    def step(self, views, choices, result):
        if self.first or not result["accepted"]:
            return
        view = views[self.side]
        obs = view["observation"]
        current = {}
        if view["request"]["phase"] == "move" and choices[self.side]:
            for slot, mon in enumerate(active_members(obs, "ally")):
                if mon:
                    current[mon["id"]] = dict(self.pending[slot], species=mon["species"], turn=obs["turn"])
        for event in result["events"][self.side]:
            fields = event["fields"]
            if not fields or not fields[0].startswith(("ally0:", "ally1:")):
                continue
            name = fields[0].split(":", 1)[1]
            tag = event["type"]
            if tag in ("switch", "drag", "faint"):
                self.last.pop(name, None)
            elif tag == "move" and not any(f.startswith("[from]") for f in fields[2:]):
                self.last[name] = dict(current.get(name, {}), executed=to_id(fields[1]))
            elif tag == "-start" and fields[1] == "Encore":
                require(name in self.last and name in current, f"Unmatched Encore on {name}")
                self.first = {"setup": self.last[name], "response": current[name]}
                return


def replay(folder, opponent, out):
    report = strict_json(folder / "status_dev/report.json")
    require(report["panel_sha256"] == file_hash(PANEL_PATH), "Panel changed")
    paths, opponents, _ = load_panel(strict_json(PANEL_PATH))
    enemy = next(t for t in opponents if t["group"] == "encore" and t["leads"][0] == opponent)
    checkpoint = folder / "final.pt" if folder.name != "v3" else DEFAULT_CHECKPOINT
    layout = SlotObservation.from_columns(champions_vgc_columns())
    model, sha = load_model(checkpoint, layout, "cpu")
    require(sha == report["model_sha256"], "Wrong checkpoint")
    pilot = StatusPilot(MDJointHeuristic(load_champions_dex()), enemy["group"], enemy["leads"])
    records = []
    with SearchBridge(showdown_engine_root()) as bridge:
        for prior in strict_json(folder / "status_dev/games.json"):
            if prior["opponent"] != enemy["team_id"]:
                continue
            team, side = prior["own_team"], prior["learner_side"]
            own = {"team_id": team, "runtime_team": paths[team].read_text(encoding="utf-8")}
            pair = (own, enemy) if side == 0 else (enemy, own)
            audit, trace = FirstEncore(side), StatusTrace(side)

            def observe(*args):
                audit.step(*args)
                trace(*args)

            game = _play_one_game(bridge, prior["game_id"], REGULATION.doubles_format, prior["sheet_mode"],
                                  *pair, side, *report["seeds"][prior["repeat"]], model, layout, "cpu",
                                  pilot, observe_step=observe, observe_decision=audit.decision)
            require(game["winner"] == prior["winner"] and not game["rejections"]
                    and dict(trace.counts) == prior["status"]
                    and bool(audit.first) == bool(trace.counts["encore_locks"]), f"Replay diverged: {prior['game_id']}")
            records.append(dict(game_id=prior["game_id"], team=team, sheet=prior["sheet_mode"],
                                winner=game["winner"], first=audit.first))
    require(len(records) == report["by_opponent"][enemy["team_id"]]["scheduled"], "Incomplete replay")
    write_json(out, dict(model_sha256=sha, opponent=enemy["team_id"], games=records))
    print(folder.name, opponent, len(records), "games,", sum(bool(r["first"]) for r in records), "locked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--opponent", default="Sableye")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    replay(args.run, args.opponent, args.out)
