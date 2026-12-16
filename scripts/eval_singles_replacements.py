"""Replay the Dec 13 Singles replacement with paired, closed-sheet terminal rollouts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION
from src.doubles.selfplay.common import require
from src.doubles.selfplay.pikapro_env import load_pikapro
from src.doubles.selfplay.provenance import file_hash, write_json
from src.singles.selfplay.native_singles_showdown import load_native_singles_checkpoint

FORMAT = REGULATION.singles_format
FIXTURE = ROOT / "tests/fixtures/switch_advisor/dec13_replacements.json"
SETUP = json.loads(FIXTURE.read_text(encoding="utf-8"))
TEAM = FIXTURE.with_name(SETUP["team"])
OURS = TEAM.read_text(encoding="utf-8")
ENTRIES = ("salamence", "gholdengo")
MODELS = [ROOT / f"build/singles_tranche4_8m_seed{i}/final.pt" for i in range(2)]


def opponent(build, screen, *, flamethrower=False):
    item, nature, points, _ = SETUP["primarina"][build]
    lead_item, _ = SETUP["screens"][screen]
    lead = f"Regieleki||{lead_item}|Transistor|Reflect,Thunderbolt,Agility,VoltSwitch|Timid|,,,32,2,32|N|||50|"
    foe = f"Primarina||{item}|Torrent|EnergyBall,Moonblast,SparklingAria,AquaJet|{nature}|{points}||||50|"
    backs = SETUP["backs"]
    # The roster baseline carries Magma Storm. At 5:15 the recording reveals Flamethrower.
    heatran = backs["heatran"].replace("MagmaStorm", "Flamethrower") if flamethrower else backs["heatran"]
    return "]".join([backs["garchomp"], backs["meowscarada"], heatran, lead, foe, backs["golisopod"]])


def advance(battle, commands):
    for side, cmd in enumerate(commands):
        if cmd is not None:
            battle.submit(side, cmd)


def position(pk, build, screen, back, hp, *, flamethrower=False):
    """Use legal prefixes selected for public HP and a turn-four crit, before drawing any rollout seeds."""
    opp = opponent(build, screen, flamethrower=flamethrower)
    last = [mon.split("|")[0].lower() for mon in opp.split("]")].index(back) + 1
    prefix_seed = SETUP["primarina"][build][3][hp - 77]
    b = pk.Battle(FORMAT, (OURS, opp), seed=prefix_seed)
    for cmds in [("team 513", f"team 45{last}"), ("move 1", SETUP["screens"][screen][1]),
                 ("move 3", "move 2"), (None, "switch 2"), ("move 2", "move 1"), ("move 2", "move 1")]:
        advance(b, cmds)
    lines = b.log("p1", 0)
    require(b.turn == 4 and b.request_kind(0) == "force_switch" and b.request_kind(1) == "wait",
            "Opening did not reach the forced replacement")
    require("|-crit|p1a: Primarina" in lines[lines.index("|turn|4"):] and
            all(f"|-damage|p2a: Primarina|{p}/100" in lines for p in (70, 41)), "Public HP or crit changed")
    require(("|-sidestart|p2: p2|Reflect" in lines) == (screen != "none"), "Wrong Reflect state")
    require(not any(b.view(0).opponent_active_pokemon.boosts.values()), "Unexpected stat change")
    parties = [json.loads(b.request_json(i))["side"]["pokemon"] for i in (0, 1)]
    require([m["condition"] for m in parties[0]] == ["0 fnt", "170/170", "194/194"], "Own HP mismatch")
    require(parties[1][0]["condition"] == f"{hp}/187" and parties[1][2]["ident"].lower() == f"p2: {back}",
            "Wrong opposing HP or reserve")
    return b


def observe(battle, side, layout):
    """Only the player's own sheet, private request and player-visible battle lines enter inference."""
    from pikapro.rl import ChannelSession

    player = f"p{side + 1}"
    ch = ChannelSession(FORMAT, masks="joint", username=player, team=battle.teams()[side])
    ch.feed_many(battle.log(player, 0))
    ch.feed("|request|" + battle.request_json(side))
    require(ch.needs_action and not ch.error and not ch.unknown_names and ch.mask.any(),
            f"Invalid player channel on T{battle.turn}: {ch.error}")
    return ch, layout.encode(np.asarray(ch.obs, dtype=np.float32), ch.view), ch.mask.copy()


@torch.inference_mode()
def rollout(parent, models, layout, seats, seeds):
    """Pair on the same pre-switch RNG seed. Neither policy sees the other's pending command."""
    games = []
    for seed in seeds:
        for slot, entry in enumerate(ENTRIES, start=2):
            b = parent.fork(seed)
            b.submit(0, f"switch {slot}")
            require(b.turn == 5 and b.view(0).active_pokemon.species == entry, "Wrong replacement")
            games.append(b)
    traces = [[] for _ in games]
    for _ in range(100):
        active = [i for i, b in enumerate(games) if not b.over]
        if not active:
            break
        pending = defaultdict(list)
        commands = [[None, None] for _ in games]
        for i in active:
            for side, model in enumerate(seats):
                if games[i].request_kind(side) not in ("", None, "wait"):
                    pending[model].append((i, side, *observe(games[i], side, layout)))
        for model, requests in pending.items():
            obs, masks = (torch.from_numpy(np.stack([r[k] for r in requests])) for k in (3, 4))
            actions = models[model](obs, masks)[0].argmax(dim=1).tolist()
            for (i, side, ch, _, mask), action in zip(requests, actions, strict=True):
                require(mask[action], "Illegal model selection")
                commands[i][side] = ch.choice(action).removeprefix("/choose ")
        for i in active:
            require(any(commands[i]), "No player requested")
            traces[i].append([games[i].turn, *commands[i]])
            advance(games[i], commands[i])
    results = []
    for b, trace in zip(games, traces, strict=True):
        require(b.over, "Nonterminal branch at request cap")
        lines = b.log("p1", 0)
        start = lines.index("|turn|5")
        end = lines.index("|turn|6") if "|turn|6" in lines else len(lines)
        results.append(dict(score=0.5 if b.winner is None else int(b.winner == 0), turn=b.turn,
                            ko="|faint|p2a: Primarina" in lines[start:end],
                            lost_entry=any(line.startswith("|faint|p1a:") for line in lines[start:end]),
                            commands=trace))
    return [dict(seed=seed, **dict(zip(ENTRIES, results[2*i:2*i+2], strict=True))) for i, seed in enumerate(seeds)]


def summarize(rows):
    require(rows, "No matched pairs")
    # Every cell reuses the same chance draws. Resample whole draws, never individual games.
    by_seed = defaultdict(list)
    for r in rows:
        by_seed[r["seed"]].append(r["gholdengo"]["score"] - r["salamence"]["score"])
    require(len({len(v) for v in by_seed.values()}) == 1, "Unbalanced draw groups")
    diffs = np.array([np.mean(group) for group in by_seed.values()])
    sample = np.random.default_rng(13).choice(diffs, (2000, len(diffs))).mean(axis=1)
    summary = {"pairs": len(rows), "draws": len(diffs), "gholdengo_minus_salamence": float(diffs.mean()),
               "draw_interval": np.quantile(sample, [0.025, 0.975]).tolist()}
    for entry in ENTRIES:
        scores = [r[entry] for r in rows]
        summary[entry] = {key: float(np.mean([s[key] for s in scores])) for key in ("score", "ko", "lost_entry")}
        summary[entry]["ties"] = sum(s["score"] == 0.5 for s in scores)
        summary[entry]["opening"] = dict(Counter(" vs ".join(s["commands"][0][1:]) for s in scores))
    return summary


def report(rows):
    main = [r for r in rows if r["build"] != "no_vest_control" and r["screen"] != "none"]
    groups = {"vest_reflect": main,
              "no_reflect": [r for r in rows if r["build"] != "no_vest_control" and r["screen"] == "none"],
              "no_vest_reflect": [r for r in rows if r["build"] == "no_vest_control" and r["screen"] != "none"],
              "bulky_heatran": [r for r in main if r["back"] == "heatran" and r["build"] == "bulky"]}
    for key in ("build", "screen", "back", "hp", "pilot", "opponent"):
        for value in sorted({r[key] for r in main}):
            groups[f"{key}={value}"] = [r for r in main if r[key] == value]
    return {name: summarize(group) for name, group in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--observed-heatran", action="store_true",
                        help="Condition on the revealed Air Balloon Heatran with Flamethrower as last opponent")
    args = parser.parse_args()
    require(args.draws >= 2, "Need at least two paired draws")
    torch.set_num_threads(1)
    pk = load_pikapro()
    loaded = [load_native_singles_checkpoint(p, FORMAT) for p in MODELS]
    models = [m[0] for m in loaded]
    layout = loaded[0][1]
    require(loaded[1][1] == layout, "Model layouts differ")
    require(not pk.validate(OURS, FORMAT), "Invalid cartridge team")
    seeds = random.Random(args.seed).sample(range(1 << 30), args.draws)
    backs = ["heatran"] if args.observed_heatran else SETUP["backs"]
    args.out.mkdir(parents=True, exist_ok=False)
    rows, roots = [], {}
    with (args.out / "pairs.jsonl").open("w", encoding="utf-8") as out:
        for build, screen in product(SETUP["primarina"], SETUP["screens"]):
            require(not pk.validate(opponent(build, screen, flamethrower=args.observed_heatran), FORMAT),
                    "Invalid opposing team")
            for back, hp in product(backs, (77, 78)):
                parent = position(pk, build, screen, back, hp, flamethrower=args.observed_heatran)
                _, obs, mask = observe(parent, 0, layout)
                previous = roots.setdefault(screen, (obs, mask))
                require(np.array_equal(previous[0], obs) and np.array_equal(previous[1], mask),
                        "Opponent's hidden set changed the replacement input")
                for pilot, opp in product(range(2), repeat=2):
                    for result in rollout(parent, models, layout, (pilot, opp), seeds):
                        row = dict(build=build, screen=screen, back=back, hp=hp, pilot=pilot, opponent=opp, **result)
                        out.write(json.dumps(row) + "\n")
                        rows.append(row)
            print(build, screen, len(rows), "pairs", flush=True)
    scores = report(rows)
    write_json(args.out / "report.json", dict(format=FORMAT, pikapro=pk.__version__, seed=args.seed,
               observed_heatran=args.observed_heatran, draws=args.draws,
               models=[m[3]["model_sha256"] for m in loaded], fixture_sha256=file_hash(FIXTURE),
               team_sha256=file_hash(TEAM), games=2*len(rows), groups=scores))
    print(json.dumps(scores["vest_reflect"], indent=2))


if __name__ == "__main__":
    main()
