"""Versioned, request-slot semantic actions. No live or policy imports."""
from __future__ import annotations

from dataclasses import dataclass

CODEC_ID = "request-slot-v2"
CODEC_SIZE = 147
MECHANICS = ("none", "mega", "zmove", "dynamax", "tera", "megax", "megay")


@dataclass(frozen=True)
class SemanticAction:
    kind: str
    actor_slot: int
    roster_id: str | None = None
    move_slot: int | None = None
    target: int = 0
    mechanic: str = "none"

    def encode(self) -> int:
        if type(self.actor_slot) is not int or self.actor_slot not in (0, 1):
            raise ValueError("Actor slot must be 0 or 1")
        if self.kind == "pass":
            return 0
        if self.kind == "switch" and self.roster_id in tuple(f"r{i}" for i in range(6)):
            return 1 + int(self.roster_id[1:])
        if (self.kind == "move" and type(self.move_slot) is int and self.move_slot in (1, 2, 3, 4)
                and type(self.target) is int and self.target in (-2, -1, 0, 1, 2) and self.mechanic in MECHANICS):
            return 7 + MECHANICS.index(self.mechanic) * 20 + (self.move_slot - 1) * 5 + self.target + 2
        raise ValueError("Unencodable semantic action")

    @classmethod
    def decode(cls, code: int, actor_slot: int) -> "SemanticAction":
        if type(code) is not int or not 0 <= code < CODEC_SIZE or type(actor_slot) is not int or actor_slot not in (0, 1):
            raise ValueError("Invalid code or actor slot")
        if code == 0:
            return cls("pass", actor_slot)
        if code < 7:
            return cls("switch", actor_slot, roster_id=f"r{code - 1}")
        block, offset = divmod(code - 7, 20)
        move, target = divmod(offset, 5)
        return cls("move", actor_slot, move_slot=move + 1, target=target - 2, mechanic=MECHANICS[block])

    def remap_slots(self, *, ally: tuple[int, int] = (0, 1), foe: tuple[int, int] = (0, 1)) -> "SemanticAction":
        """Explicit relative target remapping, independent of p1/p2 labels."""
        if sorted(ally) != [0, 1] or sorted(foe) != [0, 1]:
            raise ValueError("Slot remapping must be a permutation")
        from dataclasses import replace
        target = self.target
        if target < 0:
            target = -(ally[-target - 1] + 1)
        elif target > 0:
            target = foe[target - 1] + 1
        return replace(self, actor_slot=ally[self.actor_slot], target=target)

    def remap_roster(self, permutation: tuple[int, ...]) -> "SemanticAction":
        if sorted(permutation) != list(range(6)):
            raise ValueError("Roster remapping must be a six-member permutation")
        from dataclasses import replace
        return replace(self, roster_id=f"r{permutation[int(self.roster_id[1:])]}" if self.roster_id else None)
