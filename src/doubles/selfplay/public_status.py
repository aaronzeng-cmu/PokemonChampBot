"""Public move history for doubles, shared by training and player channels."""
from dataclasses import dataclass, field
import re

import numpy as np


PROTECTION = frozenset({"protect", "detect", "spikyshield", "kingsshield", "banefulbunker",
                        "silktrap", "burningbulwark", "obstruct", "endure"})
EFFECTS = ("encore", "disable", "taunt", "substitute", "yawn", "confusion", "leechseed", "torment")
MOVE_FIELDS = ("last", "encored", "disabled", "protect", "fakeout", "encore", "disable", "perishsong", "pivot")
MEMBER_FIELDS = ("perish3", "perish2", "perish1", "protect_chain", "trapped", "maybe_trapped",
                 "switch_available", "encore_remaining", "disable_remaining", *EFFECTS)
STATUS_WIDTH = len(MEMBER_FIELDS) + 4 * len(MOVE_FIELDS)
PIVOTS = frozenset({"uturn", "voltswitch", "flipturn", "partingshot", "chillyreception"})


def move_id(text):
    return re.sub("[^a-z0-9]", "", text.lower())


@dataclass
class ActiveHistory:
    last: str = ""
    last_turn: int = -1
    protect_chain: int = 0
    protected_turn: int = -1
    perish: int = 0
    effects: dict[str, int] = field(default_factory=dict)
    encored: str = ""
    disabled: str = ""

    def used(self, move, turn):
        self.last, self.last_turn = move, turn
        if move not in PROTECTION:
            self.protect_chain = 0

    def remaining(self, effect, turn, duration):
        # Nominal public duration. End events take precedence over the estimate.
        start = self.effects.get(effect)
        return max(0, duration - (turn - start)) / duration if start is not None else 0.


class PublicStatus:
    def __init__(self):
        self.turn = 0
        self.slots = {side + slot: ActiveHistory() for side in ("p1", "p2") for slot in "ab"}

    def feed(self, line):
        if not line.startswith(("|turn|", "|move|", "|switch|", "|drag|", "|faint|", "|swap|",
                                "|-start|", "|-end|", "|-singleturn|", "|-fail|", "|-activate|")):
            return
        fields = line.split("|")
        if len(fields) < 3:
            return
        tag, key = fields[1], fields[2][:3]
        if tag == "turn" and fields[2].isdigit():
            self.turn = int(fields[2])
            for mon in self.slots.values():
                if mon.protected_turn < self.turn - 1:
                    mon.protect_chain = 0
            return
        if key not in self.slots:
            return
        if tag in ("switch", "drag", "faint"):
            self.slots[key] = ActiveHistory()
            return
        if len(fields) < 4:
            return
        mon = self.slots[key]
        effect = move_id(fields[3].removeprefix("move: "))
        if tag == "swap":
            other = key[:2] + ("b" if key[2] == "a" else "a")
            self.slots[key], self.slots[other] = self.slots[other], mon
        elif tag == "move" and not any(f.startswith("[from]") for f in fields[4:]):
            mon.used(effect, self.turn)
        elif tag == "-singleturn" and effect in PROTECTION and mon.protected_turn != self.turn:
            mon.protect_chain += 1
            mon.protected_turn = self.turn
        elif tag == "-fail" and mon.last in PROTECTION:
            mon.protect_chain = 0
        elif tag == "-start":
            if effect in ("perish3", "perish2", "perish1", "perish0"):
                mon.perish = int(effect[-1])
            elif effect in EFFECTS:
                mon.effects[effect] = self.turn
                if effect == "encore":
                    mon.encored = mon.last
                if effect == "disable":
                    mon.disabled = move_id(fields[4]) if len(fields) > 4 else mon.last
        elif tag == "-end":
            mon.effects.pop(effect, None)
            if effect == "encore":
                mon.encored = ""
            elif effect == "disable":
                mon.disabled = ""
            elif effect == "perishsong":
                mon.perish = 0

    def encode(self, view, side, menu, mask):
        features = np.zeros((12, STATUS_WIDTH), dtype=np.float32)
        foe = "p2" if side == "p1" else "p1"
        space = view.space
        joint = mask[:space.slot_size ** 2].reshape(space.slot_size, space.slot_size)
        for i, pokemon in enumerate(view.all_active_pokemons):
            if pokemon is None:
                continue
            own = i < 2
            mon = self.slots[(side if own else foe) + "ab"[i % 2]]
            row = features[pokemon.row + (0 if own else 6)]
            entry = (menu[i] or {}) if own and i < len(menu) else {}
            switch = False
            if own:
                switches = slice(space.switch_base, space.pass_index)
                switch = (joint[switches, :] if i == 0 else joint[:, switches]).any()
            row[:len(MEMBER_FIELDS)] = (
                mon.perish == 3, mon.perish == 2, mon.perish == 1, min(3, mon.protect_chain) / 3,
                bool(entry.get("trapped")), bool(entry.get("maybeTrapped")), switch,
                mon.remaining("encore", self.turn, 3), mon.remaining("disable", self.turn, 4),
                *(name in mon.effects for name in EFFECTS),
            )
            moves = row[len(MEMBER_FIELDS):].reshape(4, len(MOVE_FIELDS))
            for name, move in pokemon.moves.items():
                if 0 <= move.slot < 4:
                    mid = move_id(name)
                    moves[move.slot] = (mid == mon.last, mid == mon.encored, mid == mon.disabled,
                                        mid in PROTECTION, mid == "fakeout", mid == "encore",
                                        mid == "disable", mid == "perishsong", mid in PIVOTS)
        return features.ravel()
