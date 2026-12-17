"""Run mirrored Doubles development games against status specialists on pinned Showdown."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION
from scripts.qualify_md_checkpoint import load_model
from scripts.selfplay_md_zero_shot_eval import MDJointHeuristic, _play_one_game
from src.cv_bridge.switch_live_advisor import DEFAULT_CHECKPOINT
from src.doubles.selfplay.common import fresh_output, showdown_engine_root, showdown_manifest, strict_json
from src.doubles.selfplay.md_channel_session import champions_vgc_columns, load_champions_dex, to_id
from src.doubles.selfplay.native_slot_policy import SlotObservation
from src.doubles.selfplay.provenance import file_hash, write_json
from src.doubles.selfplay.slot_v2_search import SearchBridge

PANEL_PATH = ROOT / "config/selfplay/doubles_status_dev_v1.json"
PROTECT_MOVES = {"protect", "detect", "spikyshield", "kingsshield", "banefulbunker", "silktrap", "obstruct"}
PIVOT_MOVES = {"uturn", "voltswitch", "flipturn", "partingshot", "chillyreception"}
LOCKS = {"encore", "disable"}
EXPOSURE = {"encore": "encore_locks", "disable": "disable_move_locks", "perish_trap": "perish_trapped_slot_turns"}
SIGNATURE = {"encore": "encore", "disable": "disable", "perish_trap": "perishsong"}


def active_members(observation, side):
    public = observation["public"]
    return [public["creatures"].get(key, {}) for key in public["active"][side]]


def last_move(mon):
    for event in reversed(mon.get("move_history", [])):
        if event["appearance"] == mon.get("appearance") and not any(
            part.startswith("[from]") for part in event["evidence"][2:]
        ):
            return event["move"]
    return ""


def perish_count(mon):
    return mon.get("volatiles", {}).get("perishsong", {}).get("remaining_range", [None])[0]


def living(member):
    return bool(member["brought"] and member["hp"]["hp"] > 0)


def living_reserves(observation):
    return [mon for mon in observation["own"] if living(mon) and mon["active_slot"] is None]


class StatusPilot:
    """Apply a status tactic, then use the existing heuristic to choose among tied legal orders."""

    def __init__(self, heuristic, group, leads, *, avoid_signature=False):
        self.heuristic = heuristic
        self.group = group
        self.leads = tuple(to_id(name) for name in leads)
        self.avoid_signature = avoid_signature

    def __call__(self, channel, request, commands, view):
        decision, observation = view["request"], view["observation"]
        if decision["phase"] == "preview":
            slots = {to_id(mon["set"]["species"]): mon["roster_id"] for mon in observation["own"]}
            leads = [slots[species] for species in self.leads]
            pool = [cmd for cmd, order in zip(commands, decision["preview_orders"], strict=True) if order[:2] == leads]
        elif decision["phase"] == "move":
            allies = active_members(observation, "ally")
            foes = active_members(observation, "foe")
            own_slots = {mon["active_slot"]: mon for mon in observation["own"]}
            bench = living_reserves(observation)
            scores = [
                {
                    option["code"]: self.tactic(option, own_slots.get(slot, {}), allies[slot], foes, observation, bench)
                    for option in slot_options
                }
                for slot, slot_options in enumerate(decision["slots"])
            ]
            priorities = [scores[0][a] + scores[1][b] for a, b in decision["legal_pairs"]]
            best = max(priorities)
            pool = [cmd for cmd, score in zip(commands, priorities, strict=True) if score == best]
        else:
            pool = commands
        return self.heuristic.choose_command(channel, request, pool)

    def tactic(self, option, own, actor, foes, observation, bench):
        kind, move = option["kind"], option.get("move_id", "")
        if self.avoid_signature and move == SIGNATURE[self.group]:
            return -1000
        ability = to_id(own.get("ability", ""))
        count = perish_count(actor)
        if self.group == "perish_trap":
            if count == 1:
                if kind == "switch":
                    return 100
                if move in PIVOT_MOVES and bench:
                    return 30
            if kind == "switch" and ability == "shadowtag" and any(perish_count(foe) for foe in foes):
                return -20
            if move in PROTECT_MOVES and count == 2 and ability == "shadowtag" and last_move(actor) not in PROTECT_MOVES:
                return 15
            if move == "perishsong" and bench and count is None and any(
                foe and not foe["hp"]["fainted"] and "Ghost" not in (foe["types"] or [])
                and perish_count(foe) is None and foe["ability"].get("value") != "soundproof"
                for foe in foes
            ):
                if option["mechanic"] == "mega" and to_id(own["set"]["item"]) == "gengarite":
                    return 60
                if ability == "shadowtag" or any(
                    mon["active_slot"] is not None and to_id(mon["ability"]) == "shadowtag"
                    for mon in observation["own"]
                ):
                    return 50
            return 0

        target = option.get("target", 0)
        if move != self.group or target not in (1, 2):
            return 0
        foe = foes[target - 1]
        if not foe or foe["hp"]["fainted"] or move in foe["volatiles"]:
            return 0
        if ability == "prankster" and (
            "Dark" in (foe["types"] or [])
            or any(m.get("ability", {}).get("value") in {"armortail", "dazzling", "queenlymajesty"} for m in foes)
        ):
            return -1
        previous = last_move(foe)
        data = self.heuristic.dex["moves"].get(previous, {})
        if self.group == "encore":
            if previous in PROTECT_MOVES or previous == "fakeout":
                return 24
            return 12 if data.get("category") == "Status" else -1
        if previous and "encore" in foe["volatiles"]:
            return 24
        return 12 if data.get("basePower", 0) > 0 and previous != "struggle" else -1


class StatusTrace:
    """Score public lock events and Perish KOs using the preceding engine requests."""

    def __init__(self, side):
        self.side = side
        self.counts = Counter()
        self.direct_switch_windows = set()
        self.count_one_choices = {}
        self.lost_turns = set()

    def __call__(self, views, _choices, step):
        if not step["accepted"]:
            return
        view = views[self.side]
        observation = view["observation"]
        phase = view["request"]["phase"]
        creatures = observation["public"]["creatures"]
        live = [mon for mon in observation["own"] if living(mon)]
        if phase == "move":
            live_bench = living_reserves(observation)
            for slot, mon in enumerate(active_members(observation, "ally")):
                remaining = perish_count(mon)
                if remaining not in (1, 2, 3):
                    continue
                self.counts["perish_slot_turns"] += 1
                menu = observation["own_menu"][slot] or {}
                self.counts["perish_trapped_slot_turns"] += int(bool(menu.get("trapped")))
                switch_codes = {action["code"] for action in view["request"]["slots"][slot] if action["kind"] == "switch"}
                has_switch = any(pair[slot] in switch_codes for pair in view["request"]["legal_pairs"])
                confirmed_switch = has_switch and not menu.get("maybeTrapped")
                episode = (mon["id"], mon["appearance"])
                if confirmed_switch:
                    self.direct_switch_windows.add(episode)
                if remaining == 1:
                    if confirmed_switch:
                        evidence = "legal_switch_at_one"
                    elif episode in self.direct_switch_windows:
                        evidence = "legal_switch_earlier"
                    elif has_switch:
                        evidence = "uncertain_switch"
                    else:
                        evidence = "no_switch_with_bench" if live_bench else "no_living_bench"
                    self.count_one_choices[observation["turn"], mon["id"]] = evidence

        locks = {mon["id"]: LOCKS.intersection(mon["volatiles"]) for label, mon in creatures.items() if label.startswith("ally:")}
        last_actor = None
        perish_kos = set()
        for event in step["events"][self.side]:
            tag, fields = event["type"], event["fields"]
            if not fields:
                continue
            if tag == "move":
                last_actor = fields[0]
            if not fields[0].startswith(("ally0:", "ally1:")):
                continue
            name = fields[0].split(":", 1)[1]
            effect = to_id(fields[1].removeprefix("move: ")) if len(fields) > 1 else ""
            active_locks = locks.setdefault(name, set())
            if tag in {"switch", "drag", "faint"}:
                active_locks.clear()
            elif tag == "-start" and effect in LOCKS:
                active_locks.add(effect)
                self.counts[f"{effect}_locks"] += 1
                if effect == "disable" and not any(field.startswith("[from] ability:") for field in fields[2:]):
                    self.counts["disable_move_locks"] += 1
            elif tag == "-end" and effect in LOCKS:
                active_locks.discard(effect)
            elif tag == "-start" and effect == "perish0":
                evidence = self.count_one_choices.get((event["turn"], name), "unclassified")
                self.counts[f"perish_ko_{evidence}"] += 1
                perish_kos.add(name)
            elif tag == "cant" and effect in LOCKS:
                self.lost_turns.add(event["turn"])
                self.counts["lock_cant_actions"] += 1
            elif tag == "move" and effect == "struggle" and active_locks:
                self.lost_turns.add(event["turn"])
                self.counts["lock_struggle_actions"] += 1
            elif tag == "-fail" and fields[0] == last_actor and "encore" in active_locks:
                self.lost_turns.add(event["turn"])
                self.counts["encored_failed_moves"] += 1
        if (
            step["views"][self.side]["request"]["phase"] == "terminal"
            and step["rewards"][self.side] < 0
            and live and all(mon["roster_id"] in perish_kos for mon in live)
            and all("revivalblessing" not in map(to_id, mon["set"]["moves"]) for mon in live)
            and living_reserves(views[1 - self.side]["observation"])
        ):
            self.counts["forced_losses_at_count_one"] += 1
        self.counts["lock_turns_lost"] = len(self.lost_turns)


def load_panel(panel):
    root = ROOT / "data" / REGULATION.slug
    specialist_path = root / f"{REGULATION.compact}_{panel['specialist_roster']}.json"
    ordinary_path = root / f"{REGULATION.compact}_{panel['ordinary_roster']}.json"
    roster, ordinary = strict_json(specialist_path), strict_json(ordinary_path)
    if any(source["format_id"] != REGULATION.doubles_format for source in (roster, ordinary)):
        raise ValueError("Panel sources must match the configured Doubles format")
    teams = {row["team_id"]: row for row in ordinary["teams"]}
    teams.update({
        row["team_id"]: {**row, "runtime_team": roster["packed_teams"][i]}
        for i, row in enumerate(roster["team_metadata"])
    })
    opponents = [{**teams[opponent["team_id"]], **opponent} for opponent in panel["opponents"]]
    if len({opponent["family_id"] for opponent in opponents}) != len(opponents):
        raise ValueError("Panel contains repeated opponent families")
    if {opponent["group"] for opponent in opponents} != {*EXPOSURE, "ordinary"}:
        raise ValueError("Panel requires Encore, Disable, Perish Trap, and ordinary opponents")
    pilots = {label: ROOT / path for label, path in panel["own_teams"].items()}
    return pilots, opponents, [specialist_path, ordinary_path]


def summarize(games):
    scores = Counter(game.get("winner", "technical_failure") for game in games)
    counts = Counter()
    for game in games:
        counts.update(game.get("status", {}))
    counts["perish_kos"] = sum(value for key, value in counts.items() if key.startswith("perish_ko_"))
    counts.setdefault("forced_losses_at_count_one", 0)
    completed = sum(scores[outcome] for outcome in ("learner", "opponent", "draw"))
    return {
        "scheduled": len(games),
        "wins": scores["learner"], "losses": scores["opponent"], "draws": scores["draw"],
        "score": (scores["learner"] + 0.5 * scores["draw"]) / completed if completed else None,
        "technical_failures": len(games) - completed,
        "engine_rejections": sum(game.get("rejections", 0) for game in games),
        "status": dict(sorted(counts.items())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=PANEL_PATH)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--repeats", type=int, help="Override the panel repeat count for smoke tests")
    parser.add_argument("--avoid-signature", action="store_true",
                        help="Replay specialist matchups with the opposing pilot avoiding its signature move")
    args = parser.parse_args()
    out = fresh_output(args.out)
    panel = strict_json(args.panel)
    repeats = panel["repeats"] if args.repeats is None else args.repeats
    if panel["schema"] != "doubles-status-dev-v1" or repeats < 1:
        parser.error("Expected a doubles-status-dev-v1 panel and at least one repeat")
    engine = showdown_engine_root()
    pin = strict_json(showdown_manifest())
    engine_hash = file_hash(engine / "dist/sim/index.js")
    if engine_hash != pin["dist_sha256"]:
        raise ValueError("Simulator build does not match the pinned hash")
    pilots, opponents, sources = load_panel(panel)
    if args.avoid_signature:
        opponents = [team for team in opponents if team["group"] in SIGNATURE]
    own_teams = {key: {"team_id": key, "runtime_team": path.read_text(encoding="utf-8")}
                 for key, path in pilots.items()}
    torch.set_num_threads(1)
    layout = SlotObservation.from_columns(champions_vgc_columns())
    model, model_hash = load_model(args.checkpoint, layout, "cpu")
    heuristic = MDJointHeuristic(load_champions_dex())
    rng = np.random.default_rng(panel["seed"])
    seeds = [(rng.integers(0, 65536, size=4).tolist(), int(rng.integers(0, 2**31))) for _ in range(repeats)]
    games = []
    by_opponent = {}
    print(f"Evaluating {len(own_teams) * len(opponents) * repeats * 4} games on {pin['commit'][:7]}", flush=True)
    with SearchBridge(engine) as bridge:
        for opponent in opponents:
            group, team_id = opponent["group"], opponent["team_id"]
            pilot = heuristic if group == "ordinary" else StatusPilot(
                heuristic, group, opponent["leads"], avoid_signature=args.avoid_signature)
            matches = []
            for own, mode, side, repeat in product(own_teams.values(), ("cts", "ots"), (0, 1), range(repeats)):
                gid = f"{team_id}-{own['team_id']}-{mode}-{side}-{repeat}"
                sim_seed, policy_seed = seeds[repeat]
                teams = (own, opponent) if side == 0 else (opponent, own)
                trace = StatusTrace(side)
                try:
                    game = _play_one_game(
                        bridge, gid, REGULATION.doubles_format, mode, *teams, side, sim_seed,
                        policy_seed, model, layout, "cpu", pilot, observe_step=trace,
                    )
                except (RuntimeError, ValueError, TimeoutError) as error:
                    game = {"game_id": gid, "winner": "technical_failure", "error": str(error)}
                    try:
                        bridge.call({"op": "close", "id": gid})
                    except ValueError as close_error:
                        if "Unknown env id" not in str(close_error):
                            raise
                game.pop("log", None)
                game.pop("decision_ms", None)
                game.update(own_team=own["team_id"], opponent=team_id, group=group,
                            sheet_mode=mode, learner_side=side, repeat=repeat, status=dict(trace.counts))
                games.append(game)
                matches.append(game)
            summary = summarize(matches)
            by_opponent[team_id] = {"group": group, "family_id": opponent["family_id"], **summary}
            print(f"{group} {team_id}: {summary['wins']}W {summary['losses']}L {summary['draws']}D, "
                  f"{summary['technical_failures']} technical failures", flush=True)

    sections = sorted({game["group"] for game in games})
    unexercised = [team_id for team_id, result in by_opponent.items()
                   if result["group"] in EXPOSURE and not result["status"].get(EXPOSURE[result["group"]])]
    effects = {**EXPOSURE, "perish_trap": "perish_slot_turns"}
    unexpected = [team_id for team_id, result in by_opponent.items()
                  if args.avoid_signature and result["status"].get(effects[result["group"]])]
    summary = {
        "schema": "doubles-status-dev-result-v1",
        "format": REGULATION.doubles_format,
        "engine_commit": pin["commit"], "engine_dist_sha256": engine_hash,
        "panel_sha256": file_hash(args.panel), "repeats": repeats,
        "model_sha256": model_hash, "checkpoint_sha256": file_hash(args.checkpoint),
        "sampling": "release_multinomial_cpu",
        "avoid_signature": args.avoid_signature,
        "unexpected_signature_exposure": unexpected,
        "source_sha256": {path.relative_to(ROOT).as_posix(): file_hash(path) for path in (*sources, *pilots.values())},
        "seeds": seeds,
        "total": summarize(games),
        "by_group": {group: summarize([game for game in games if game["group"] == group]) for group in sections},
        "by_group_and_sheet": {
            group: {mode: summarize([game for game in games if game["group"] == group and game["sheet_mode"] == mode])
                    for mode in ("cts", "ots")} for group in sections
        },
        "by_group_and_own_team": {
            group: {team: summarize([game for game in games if game["group"] == group and game["own_team"] == team])
                    for team in own_teams} for group in sections
        },
        "by_opponent": by_opponent,
        "specialists_without_observed_exposure": unexercised,
    }
    out.mkdir(parents=True)
    write_json(out / "report.json", summary)
    write_json(out / "games.json", games)
    print(f"Report: {out / 'report.json'}", flush=True)
    exposure_failure = unexpected if args.avoid_signature else unexercised
    return int(bool(summary["total"]["technical_failures"] or summary["total"]["engine_rejections"] or exposure_failure))


if __name__ == "__main__":
    raise SystemExit(main())
