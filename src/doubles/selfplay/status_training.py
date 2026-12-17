"""Replay accepted VecEnv choices to recover the public events consumed by step()."""
from collections import Counter
import json

import numpy as np

from .public_status import PROTECTION, PublicStatus, move_id


class RecordedHistory:
    def __init__(self, record, game_format):
        import pikapro

        self.battle = pikapro.Battle(game_format, record["teams"], seed=record["seed"], log=True)
        self.choice_cursor = 0
        self.event_cursor = self.battle.event_count
        self.public = PublicStatus()
        self.exposure = Counter()
        self.first_encore = {}

    def advance(self, record):
        choices = record["choices"]
        for side, choice in choices[self.choice_cursor:]:
            self.battle.submit(side, choice)
        self.choice_cursor = len(choices)
        for line in self.battle.log("spectator", self.event_cursor):
            self.public.feed(line)
            if line.startswith("|-start|"):
                effect = move_id(line.split("|")[3].removeprefix("move: "))
                if effect in ("encore", "disable", "perish3"):
                    self.exposure[(line[8:10], effect)] += 1
                if effect == "encore":
                    self.first_encore.setdefault(line[8:10], (self.public.turn, self.public.slots[line[8:11]].encored))
        self.event_cursor = self.battle.event_count

    def features(self, view, side, mask):
        role = f"p{side + 1}"
        if view.turn != self.battle.turn or self.battle.over or view.player_role != role:
            raise RuntimeError("Public event replay diverged from the vector environment")
        menu = json.loads(self.battle.request_json(side)).get("active", [])
        return self.public.encode(view, role, menu, mask)


def specialist_pool(roster):
    """Use training sets only. Lead the user of each tactic, keeping the other picks flexible."""
    pools = {move: [] for move in ("encore", "disable", "perishsong")}
    for team in roster:
        for slot, packed in enumerate(team):
            fields = packed.split("|")
            moves = {move_id(m) for m in fields[4].split(",")}
            for move in pools.keys() & moves:
                if move == "perishsong" and move_id(fields[2]) != "gengarite":
                    continue
                pools[move].append((team, slot))
    if not all(pools.values()):
        raise ValueError("Training roster needs Encore, Disable and Gengarite Perish Song specialists")
    return pools


def assign_specialists(pairs, learner_sides, pools, fraction, seed):
    """League rounds comprise half the games. Match the requested overall fraction in expectation."""
    rng = np.random.default_rng(seed)
    count = int(len(pairs) * 2 * fraction + rng.random())
    specialists = {}
    for lane in rng.choice(len(pairs), size=count, replace=False):
        move = str(rng.choice(list(pools)))
        team, lead = pools[move][rng.integers(len(pools[move]))]
        order = [lead, *rng.permutation([i for i in range(6) if i != lead])]
        side = 1 - int(learner_sides[lane])
        pair = list(pairs[lane])
        pair[side] = "]".join(team[i] for i in order)
        pairs[lane] = tuple(pair)
        specialists[int(lane)] = (side, move)
    return specialists


class EncoreCurriculum:
    """Sample training families uniformly within each stratum. Never constrain the learner."""

    def __init__(self, roster, metadata):
        strata = {k: {} for k in ("sableye", "whimsicott", "other", "raichu", "registeel")}
        for team, row in zip(roster, metadata, strict=True):
            family = row["family_id"]
            fake_out = False
            registeel = False
            for i, mon in enumerate(team):
                fields = mon.split("|")
                species = move_id(fields[1] or fields[0])
                moves = {move_id(m) for m in fields[4].split(",")}
                fake_out |= "fakeout" in moves
                registeel |= species == "registeel" and "irondefense" in moves
                if species == "raichu" and {"fakeout", "protect"} <= moves:
                    strata["raichu"].setdefault(family, []).append(team)
                if "encore" not in moves:
                    continue
                kind = species if species in ("sableye", "whimsicott") else "other"
                if kind != "other" and move_id(fields[3]) != "prankster":
                    continue
                strata[kind].setdefault(family, []).append((team, i))
            if registeel and fake_out:
                strata["registeel"].setdefault(family, []).append(team)
        if not all(strata.values()):
            raise ValueError("Empty Encore training stratum")
        self.pools = {key: list(groups.values()) for key, groups in strata.items()}

    def assign(self, pairs, learner_sides, fraction, seed):
        rng = np.random.default_rng(seed)
        count = int(len(pairs) * 2 * fraction + rng.random())
        specialists = {}

        def pick(kind):
            families = self.pools[kind]
            family = families[rng.integers(len(families))]
            return family[rng.integers(len(family))]

        for lane in rng.choice(len(pairs), size=count, replace=False):
            opponent = rng.choice(["sableye", "sableye", "whimsicott", "other"])
            learner = rng.choice(["raichu", "raichu", "registeel", "ordinary"])
            team, lead = pick(opponent)
            order = [lead, *rng.permutation([i for i in range(6) if i != lead])]
            side = 1 - int(learner_sides[lane])
            pair = list(pairs[lane])
            pair[side] = "]".join(team[i] for i in order)
            if learner != "ordinary":
                own = pick(learner)
                pair[1 - side] = "]".join(own[i] for i in rng.permutation(6))
            pairs[lane] = tuple(pair)
            specialists[int(lane)] = (side, "encore")
        return specialists


def specialist_mask(view, history, side, tactic, legal, table):
    """Restrict only the scripted opponent. Its frozen anchor breaks ties within the legal pairs."""
    space = view.space
    result = legal.copy()
    if view.teampreview:
        orders = np.asarray(table["preview_orders"])
        result[space.joint_size:] &= (orders[:, :2] == 0).any(axis=1)
        return result
    if not legal[:space.joint_size].any():
        return result
    scores = np.zeros((2, space.slot_size), dtype=np.int16)
    actors = view.all_active_pokemons
    for i, actor in enumerate(actors[:2]):
        if actor is None:
            continue
        state = history.slots[f"p{side+1}{'ab'[i]}"]
        if state.perish == 1:
            scores[i, space.switch_base:space.pass_index] = 100
            continue
        for name, move in actor.moves.items():
            if move.slot not in range(4):
                continue
            actions = (table["move_slot"][:space.slot_size] == move.slot) & (table["kind"][:space.slot_size] == 0)
            if tactic == "perishsong" and state.perish == 2 and name in PROTECTION:
                scores[i, actions] = 20
            if name != tactic:
                continue
            if tactic == "perishsong":
                if not state.perish and any(p for p in view.team.values() if not p.active and not p.fainted):
                    scores[i, actions] = 40 + table["gimmick"][:space.slot_size][actions]
                continue
            for target, foe in enumerate(actors[2:]):
                if foe is None or foe.fainted:
                    continue
                other = history.slots[f"p{2-side}{'ab'[target]}"]
                if not other.last or tactic in other.effects:
                    continue
                if actor.ability == "prankster" and "dark" in foe.types:
                    continue
                if tactic == "encore" and other.last not in PROTECTION | {"fakeout", "irondefense", "calmmind", "trickroom"}:
                    continue
                aimed = actions & (table["target"][:space.slot_size] == target + 1)
                scores[i, aimed] = 40 if other.encored else 20
    priorities = (scores[0, :, None] + scores[1, None, :]).ravel()
    allowed = result[:space.joint_size]
    allowed &= priorities == priorities[allowed].max()
    return result
