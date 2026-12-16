"""Paired terminal rollouts of legal Raichu choices. Offline only, no live policy changes."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import os
import random
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_md_v3_datasets import packed_family_hash
from scripts.qualify_md_checkpoint import load_model
from scripts.train_encore_pilot import training_roster
from src.doubles.selfplay.common import fresh_output, require, seed_runtime
from src.doubles.selfplay.fork_search import BattleSeat
from src.doubles.selfplay.md_channel_session import champions_vgc_columns
from src.doubles.selfplay.native_slot_policy import SlotObservation
from src.doubles.selfplay.pikapro_env import FORMAT
from src.doubles.selfplay.provenance import file_hash, write_json
from src.doubles.selfplay.status_training import EncoreCurriculum

ATTACK = {"sableye": "foulplay", "whimsicott": "moonblast"}
SETUP = ("protect", "fakeout")
MODES = ("attack", "encore")


@dataclass
class Decision:
    ch: object
    obs: np.ndarray
    mask: np.ndarray
    logp: np.ndarray

    def best(self, actions):
        return max(actions, key=self.logp.__getitem__)


@torch.inference_mode()
def decisions(model, seats):
    """Each policy gets its own player channel. Read both before submitting any choice."""
    inputs, positions = [], []
    result = [[None, None] for _ in seats]
    for i, seat in enumerate(seats):
        for side in range(2):
            if seat.battle.over or seat.battle.request_kind(side) in (None, "", "wait"):
                continue
            ch = seat.channel(side)
            require(ch.needs_action and ch.mask.any(), "Empty policy request")
            inputs.append((ch, model.layout.encode_channel(ch), ch.mask.copy()))
            positions.append((i, side))
    device = next(model.parameters()).device
    for start in range(0, len(inputs), 128):
        part = inputs[start:start + 128]
        obs, masks = (torch.as_tensor(np.stack([row[k] for row in part]), device=device) for k in (1, 2))
        logs = model(obs, masks)[0].cpu().numpy()
        for (i, side), record, lp in zip(positions[start:start + len(part)], part, logs, strict=True):
            result[i][side] = Decision(*record, lp)
    return result


def options(dec, focus, table):
    """Index legal joint actions by the other slot's code and this slot's move and target."""
    space = dec.ch.view.space
    moves = {m.slot: name for name, m in dec.ch.view.all_active_pokemons[focus].moves.items()}
    for action in np.flatnonzero(dec.mask[:space.joint_size]):
        codes = divmod(int(action), space.slot_size)
        code = codes[focus]
        if code >= space.switch_base:
            move = "switch" if code < space.pass_index else "pass"
            target = 0
        else:
            move = moves.get(table["move_slot"][code], "unknown")
            target = int(table["target"][code])
        yield int(action), codes[1 - focus], move, target


def alternatives(dec, focus, table, phase):
    """Hold the partner's most probable joint play fixed. Include even vanishingly rare switches."""
    best = int(dec.logp.argmax())
    partner = divmod(best, dec.ch.view.space.slot_size)[1 - focus]
    groups = {"parent": [best]}
    moves = dec.ch.view.all_active_pokemons[focus].moves
    for action, other, move, target in options(dec, focus, table):
        if other != partner:
            continue
        if move == "switch":
            groups[f"switch_{action}"] = [action]
        elif phase == "opening" and target in (0, 1, 2):
            if move not in SETUP and (move not in moves or not moves[move].base_power):
                continue
            label = move if move in SETUP else "attack"
            groups.setdefault(label, []).append(action)
        elif phase == "response" and move != "pass":
            groups.setdefault("stay", []).append(action)
    switches = [v[0] for k, v in groups.items() if k.startswith("switch_")]
    if switches:
        groups["switch"] = switches
    return {name: dec.best(actions) for name, actions in groups.items()}


def replies(dec, focus, target, species, table):
    """Compare a damaging move and Encore aimed at the same slot, with identical partner orders."""
    by_move = {"attack": {}, "encore": {}}
    for action, other, move, aim in options(dec, focus, table):
        if aim == target + 1 and move in (ATTACK[species], "encore"):
            mode = "encore" if move == "encore" else "attack"
            by_move[mode][other] = action
    common = by_move["attack"].keys() & by_move["encore"].keys()
    if not common:
        return {}
    partner = max(common, key=lambda k: dec.logp[by_move["attack"][k]])
    return {mode: by_move[mode][partner] for mode in MODES}


def two_active(dec, focus, name):
    return (dec is not None and dec.ch.request_kind == "move"
            and dec.ch.view.all_active_pokemons[focus] is not None
            and dec.ch.view.all_active_pokemons[focus].species in ({name, "raichumegax", "raichumegay"} if name == "raichu" else {name}))


def submit(seat, commands):
    for side, command in enumerate(commands):
        if command is not None:
            seat.battle.submit(side, command)


def submit_continuation(model, seat, orders, counts, scripted_side=None):
    """A hidden restriction such as Imprison may be disclosed only after submission.

    Re-evaluate that player alone on the revised request. Never change a scripted
    comparison order or resubmit the other player's already accepted action.
    """
    for side, order in enumerate(orders):
        if order is None:
            continue
        attempted = set()
        while True:
            attempted.add(order)
            try:
                seat.battle.submit(side, order)
                break
            except ValueError as exc:
                if side == scripted_side or not str(exc).startswith("[Unavailable choice]"):
                    raise
                ch = seat.channel(side)
                if not ch.needs_action or not ch.mask.any():
                    raise
                with torch.inference_mode():
                    device = next(model.parameters()).device
                    obs = torch.as_tensor(model.layout.encode_channel(ch)[None, :], device=device)
                    mask = torch.as_tensor(ch.mask[None, :], device=device)
                    logp = model(obs, mask)[0]
                    order = str(ch.choice(int(logp[0].argmax())))
                if order in attempted:
                    raise
                counts["unavailable_retries"] += 1


def commands(seat, side, ours, theirs):
    actions = (ours, theirs) if side == 0 else (theirs, ours)
    return [seat.command(i, action) for i, action in enumerate(actions)]


def families():
    roster, excluded, roster_hash = training_roster()
    pools = EncoreCurriculum([s.split("]") for s in roster["packed_teams"]], roster["team_metadata"]).pools
    source = {"raichu": pools["raichu"]}
    for species, attack in ATTACK.items():
        valid = [[(team, lead) for team, lead in group if attack in team[lead].split("|")[4].lower().split(",")]
                 for group in pools[species]]
        source[species] = [group for group in valid if group]
    # Split by the entire six-species family across both roles, even if a family occurs in two pools.
    def family(entry, kind):
        team = entry if kind == "raichu" else entry[0]
        return packed_family_hash("]".join(team))

    split = {"train": {}, "validation": {}}
    assigned = {}
    for kind in ("sableye", "whimsicott", "raichu"):
        for ix, group in enumerate(source[kind]):
            key = family(group[0], kind)
            bucket = assigned.setdefault(key, "validation" if ix % 4 == 0 else "train")
            split[bucket].setdefault(kind, {})[key] = group
        require(all(x.get(kind) for x in split.values()), f"Not enough families for {kind}")
    require(not set(excluded).intersection(assigned), "Development family in branch data")
    return split, roster_hash, excluded


def start(pools, index, rng):
    import pikapro as pk

    # Balance sheet mode, player seat and Raichu slot. Use other families for validation.
    split = "validation" if index % 5 == 0 else "train"
    species = "whimsicott" if (index // 8) % 3 == 2 else "sableye"
    side, focus, ots = index % 2, (index // 2) % 2, bool((index // 4) % 2)
    foe_slot = rng.randrange(2)

    def sample(kind):
        options = pools[split][kind]
        family = rng.choice(sorted(options))
        return family, rng.choice(options[family])

    own_family, team = sample("raichu")
    foe_family, (foes, lead) = sample(species)
    raichu = next(i for i, raw in enumerate(team) if (raw.split("|")[1] or raw.split("|")[0]).lower() == "raichu")
    teams = ["]".join(team), "]".join(foes)]
    if side:
        teams.reverse()
    seed = rng.randrange(1 << 30)
    seat = BattleSeat(pk.Battle(FORMAT, tuple(teams), seed=seed), tuple(teams), ots=ots)

    def preview(mon, pos):
        picks = rng.sample([i for i in range(6) if i != mon], 3)
        picks.insert(pos, mon)
        return "team " + "".join(str(i + 1) for i in picks)

    seat.battle.submit(side, preview(raichu, focus))
    seat.battle.submit(1 - side, preview(lead, foe_slot))
    return seat, dict(index=index, split=split, side=side, slot=focus, foe_slot=foe_slot,
                      opponent=species, own_family=own_family, foe_family=foe_family, ots=ots, seed=seed)


def eligible(pair, meta, table):
    side, slot = meta["side"], meta["slot"]
    own, foe = pair[side], pair[1 - side]
    if not two_active(own, slot, "raichu") or not two_active(foe, meta["foe_slot"], meta["opponent"]):
        return {}
    return replies(foe, meta["foe_slot"], slot, meta["opponent"], table)


def last_move(pair, meta):
    key = f"p{meta['side'] + 1}{'ab'[meta['slot']]}"
    return pair[meta["side"]].ch.public_status.slots[key].last


def greedy(pair):
    return [None if dec is None else str(dec.ch.choice(int(dec.logp.argmax()))) for dec in pair]


def roots(model, items, table, rng, counts):
    waiting = []
    for (seat, meta), pair in zip(items, decisions(model, [item[0] for item in items]), strict=True):
        counters = eligible(pair, meta, table)
        if not counters:
            counts["missing_opening"] += 1
            continue
        side = meta["side"]
        dec = pair[side]
        choices = alternatives(dec, meta["slot"], table, "opening")
        yield seat, dict(meta, phase="opening", choices=choices), dec, counters
        setup = SETUP[(meta["index"] // 8 + meta["slot"] + side + int(meta["ots"])) % 2]
        if setup not in choices:
            counts["missing_setup"] += 1
            continue
        child = seat.fork(rng.randrange(1 << 30))
        submit(child, commands(seat, side, choices[setup], counters["attack"]))
        waiting.append((child, dict(meta, phase="response", setup=setup)))
    # Finish replacement requests after the scripted first turn.
    for _ in range(8):
        if not waiting:
            break
        pending, waiting = waiting, []
        for (seat, meta), pair in zip(pending, decisions(model, [x[0] for x in pending]), strict=True):
            if not seat.battle.over and any(d and d.ch.request_kind == "switch" for d in pair):
                submit(seat, greedy(pair))
                waiting.append((seat, meta))
                continue
            counters = eligible(pair, meta, table)
            if seat.battle.turn != 2 or not counters or last_move(pair, meta) != meta["setup"]:
                counts["missing_response"] += 1
                continue
            dec = pair[meta["side"]]
            choices = alternatives(dec, meta["slot"], table, "response")
            if "switch" not in choices or "stay" not in choices:
                counts["no_response_choice"] += 1
                continue
            yield seat, dict(meta, choices=choices), dec, counters
    counts["pending_replacement"] += len(waiting)


def rollout(model, batch, table, draws, rng, counts):
    """One common fork seed per draw. Drop an entire comparison if any game cannot finish."""
    jobs, rejected = [], set()
    for i, (seat, meta, dec, counters) in enumerate(batch):
        meta["scores"] = {mode: {a: [None] * draws for a in sorted(set(meta["choices"].values()))} for mode in MODES}
        meta["seeds"] = [rng.randrange(1 << 30) for _ in range(draws)]
        for mode in MODES:
            reply = counters["attack" if meta["phase"] == "opening" else mode]
            for action in meta["scores"][mode]:
                cmd = commands(seat, meta["side"], action, reply)
                for draw, seed in enumerate(meta["seeds"]):
                    child = seat.fork(seed)
                    try:
                        submit(child, cmd)
                        jobs.append((i, mode, action, child, draw))
                    except ValueError:
                        rejected.add(i)
                        counts["submission_errors"] += 1
    anchors = {}
    for _ in range(100):
        pending = []
        for i, mode, action, seat, draw in jobs:
            meta = batch[i][1]
            if seat.battle.over:
                winner = seat.battle.winner
                score = 0.5 if winner is None else float(winner == meta["side"])
                meta["scores"][mode][action][draw] = score
                counts["finished_games"] += 1
            else:
                pending.append((i, mode, action, seat, draw))
        if not pending:
            break
        jobs = []
        for job, pair in zip(pending, decisions(model, [j[3] for j in pending]), strict=True):
            i, mode, action, seat, draw = job
            meta = batch[i][1]
            side = meta["side"]
            if seat.battle.turn >= 3 and pair[side] and pair[side].ch.request_kind == "move":
                anchors.setdefault(i, (pair[side].obs, pair[side].mask))
            reply = None
            if meta["phase"] == "opening" and seat.battle.turn == 2:
                counters = eligible(pair, meta, table)
                if counters:
                    use_lock = mode == "encore" and last_move(pair, meta) in SETUP
                    reply = counters["encore" if use_lock else "attack"]
                    counts["turn_two_encore_orders"] += int(use_lock)
            cmd = greedy(pair)
            if reply is not None:
                cmd[1 - side] = seat.command(1 - side, reply)
            try:
                submit_continuation(model, seat, cmd, counts, scripted_side=1 - side if reply is not None else None)
                jobs.append(job)
            except ValueError:
                rejected.add(i)
                counts["submission_errors"] += 1
    else:
        rejected.update(j[0] for j in jobs)
        counts["timeout"] += len(jobs)
    counts["discarded_roots"] += len(rejected)
    for i, (_, meta, dec, _) in enumerate(batch):
        if i not in rejected:
            require(all(None not in v for group in meta["scores"].values() for v in group.values()), "Incomplete pair")
            yield meta, dec.obs, dec.mask, anchors.get(i)


def main():
    import pikapro.rl as rl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--starts", type=int, default=120)
    parser.add_argument("--draws", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=2026121211)
    args = parser.parse_args()
    require(args.starts > 0 and args.draws > 0, "Positive starts and draws required")
    out = fresh_output(args.out)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed_runtime(args.seed)
    rng = random.Random(args.seed)
    pools, source, excluded = families()
    model, sha = load_model(args.parent, SlotObservation.from_columns(champions_vgc_columns()), args.device)
    table = rl.action_table(FORMAT)
    rows, observations, masks, anchors, anchor_ids = [], [], [], [], []
    counts = Counter()
    for offset in range(0, args.starts, 8):
        items = [start(pools, i, rng) for i in range(offset, min(offset + 8, args.starts))]
        batch = list(roots(model, items, table, rng, counts))
        for meta, obs, mask, anchor in rollout(model, batch, table, args.draws, rng, counts):
            if anchor:
                anchors.append(anchor)
                anchor_ids.append(len(rows))
            rows.append(meta)
            observations.append(obs)
            masks.append(mask)
        print(offset + len(items), len(rows), dict(counts), flush=True)
    require(rows and anchors, "No complete games with anchors")
    out.mkdir(parents=True)
    np.savez_compressed(out / "inputs.npz", obs=observations, mask=masks, anchor_ids=anchor_ids,
                        anchor_obs=[x[0] for x in anchors], anchor_mask=[x[1] for x in anchors])
    write_json(out / "rollouts.json", dict(parent_sha256=sha, roster_sha256=source, excluded=excluded,
               inputs_sha256=file_hash(out / "inputs.npz"), starts=args.starts, draws=args.draws, seed=args.seed,
               counts=dict(counts), rows=rows))


if __name__ == "__main__":
    main()
