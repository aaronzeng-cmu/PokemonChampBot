"""Opponent held items the battle gives away: Assault Vest and Choice Band / Specs / Scarf.

The game never names an Assault Vest or a Choice item, so the Battle Helper assumes one from its candidate sets
(a matched public team or in-game usage). This module turns what the battle log and the HP bars do show into
two kinds of evidence:

* Rule-outs (logic only): a status move rules out Assault Vest; two different moves on different turns of one
  stay on the field rule out every Choice item.
* Inferences (engine ranges): a special hit doing less than any item-less build can take means Assault Vest; a
  hit on us doing more than 1.3x any item-less build can deal means Choice Band or Specs; moving before one of
  ours that no item-less Speed can outrun (same priority, no Trick Room) means Choice Scarf.

``OppItemEvidence`` lives on ``SwitchBattleMemory`` (one per battle). It records parsed log events per turn and
an HP mark at each published TURN_DECISION; ``evaluate`` checks every finished turn (between two marks) with a
``RangeProvider`` the damage bridge backs with the Showdown engine. Checks skip any turn they cannot attribute
cleanly (crits, Helping Hand, recoil, unknown heals, boosts or field changing mid-turn, ambiguous targets).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Protocol

from src.battle_helper.dex import to_id

CHOICE_ITEMS: tuple[str, ...] = ("choiceband", "choicespecs", "choicescarf")
ITEM_NAMES: Mapping[str, str] = {
    "assaultvest": "Assault Vest",
    "choiceband": "Choice Band",
    "choicespecs": "Choice Specs",
    "choicescarf": "Choice Scarf",
}

# Moves that call or copy another move: what follows is not a choice of the user.
_CALLING_MOVES = frozenset({
    "sleeptalk", "metronome", "copycat", "mefirst", "assist", "naturepower", "mirrormove", "instruct", "struggle",
})
# The user loses or gains HP from its own move; its HP change is not just the hit it took.
_SELF_HP_MOVES = frozenset({
    "woodhammer", "flareblitz", "bravebird", "doubleedge", "wavecrash", "headsmash", "volttackle", "wildcharge",
    "takedown", "submission", "chloroblast", "steelbeam", "mindblown", "highjumpkick", "jumpkick", "supercellslam",
    "lightofruin", "struggle", "leechlife", "drainpunch", "gigadrain", "hornleech", "drainingkiss",
    "paraboliccharge", "oblivionwing", "bitterblade", "matchagotcha", "absorb", "megadrain", "dreameater",
    "explosion", "selfdestruct", "mistyexplosion", "finalgambit", "painsplit", "curse", "substitute", "bellydrum",
    "filletaway", "clangoroussoul", "shedtail", "recover", "roost", "slackoff", "softboiled", "moonlight",
    "morningsun", "synthesis", "shoreup", "strengthsap", "lifedew", "junglehealing", "lunarblessing",
})
# Damage that depends on something other than the attacking stat the item boosts, or is fixed.
_ATYPICAL_DAMAGE_MOVES = frozenset({
    "bodypress", "foulplay", "seismictoss", "nightshade", "superfang", "ruination", "endeavor", "finalgambit",
    "counter", "mirrorcoat", "metalburst", "comeuppance", "psywave", "naturesmadness", "guardianofalola",
})
_SPREAD_TARGETS = frozenset({"allAdjacentFoes", "allAdjacent", "all"})
_HITS_ALLY_TARGETS = frozenset({"allAdjacent", "all"})
# Possible abilities that move a Pokemon out of its Speed order or bracket.
_ORDER_ABILITIES = frozenset({"quickdraw", "stall", "myceliummight"})
# Possible partner abilities that cut damage to its ally.
_ALLY_GUARD_ABILITIES = frozenset({"friendguard"})
# Attack boosts that only switch on under conditions a static calc does not see.
_CONDITIONAL_OFFENSE_ABILITIES = frozenset({
    "analytic", "flashfire", "supremeoverlord", "toxicboost", "flareboost", "guts", "solarpower", "sandforce",
    "protosynthesis", "quarkdrive", "defeatist", "stakeout", "rivalry", "sniper", "orichalcumpulse",
    "hadronengine", "slowstart", "plus", "minus", "battery", "powerspot", "steelyspirit", "aurabreak",
})

_HP_ERR_PCT = 1.0          # one displayed percentage reading can be off by one point
_GRASSY_HEAL_PCT = (5.5, 6.25)  # floor(maxHP / 16) as a percent of a 160-210 HP maximum
_CHOICE_MARGIN = 1.3       # Life Orb, Normal Gem; type boosters and Expert Belt are 1.2
_MAX_TURN_GAP_S = 140.0    # two marks further apart than this probably span a missed turn


@dataclass(frozen=True)
class SetSpec:
    """A synthetic opposing set for one engine query."""

    species: str
    points: Mapping[str, int]
    nature: str
    item: str
    ability: str | None


@dataclass(frozen=True)
class DamageRange:
    min_hp: int
    max_hp: int
    target_max_hp: int

    @property
    def min_pct(self) -> float:
        return 100.0 * self.min_hp / self.target_max_hp if self.target_max_hp else 0.0

    @property
    def max_pct(self) -> float:
        return 100.0 * self.max_hp / self.target_max_hp if self.target_max_hp else 0.0


class RangeProvider(Protocol):
    def damage(self, attacker_eid: str, target_eid: str, move_id: str, spread_hit: bool,
               opp_eid: str, spec: SetSpec) -> DamageRange | None: ...

    def speeds(self, opp_eid: str, spec: SetSpec) -> Mapping[str, int] | None: ...


@dataclass(frozen=True)
class TurnMark:
    turn: int
    t_s: float
    opp_hp: Mapping[str, int]
    opp_exact: Mapping[str, bool]
    own_hp: Mapping[str, tuple[int, int]]
    opp_on_field: tuple[str | None, str | None]
    own_on_field: tuple[str | None, str | None]
    opp_boosts: Mapping[str, Mapping[str, int]]
    own_boosts: Mapping[str, Mapping[str, int]]
    opp_status: Mapping[str, str]
    own_status: Mapping[str, str]
    weather: str | None
    terrain: str | None
    trick_room: bool
    own_side: frozenset[str]
    opp_side: frozenset[str]
    opp_mega: str | None

    def key(self) -> tuple:
        return (
            self.turn,
            tuple(sorted(self.opp_hp.items())),
            tuple(sorted((k, v) for k, v in self.own_hp.items())),
            self.opp_on_field,
            self.own_on_field,
        )


@dataclass
class ItemInference:
    item_id: str
    turn: int
    reason: str

    @property
    def item(self) -> str:
        return ITEM_NAMES.get(self.item_id, self.item_id)


@dataclass
class OppItemEvidence:
    """Per-battle opponent item evidence (see module docstring)."""

    events: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    marks: dict[int, TurnMark] = field(default_factory=dict)
    stint_moves: dict[str, dict[int, set[str]]] = field(default_factory=dict)
    ruled_out: dict[str, dict[str, str]] = field(default_factory=dict)
    inferred: dict[str, ItemInference] = field(default_factory=dict)
    _evaluated: dict[int, tuple] = field(default_factory=dict)
    _turn_results: dict[int, list[tuple[str, str, str]]] = field(default_factory=dict)
    _conflicts: set[str] = field(default_factory=set)
    _item_changed: set[str] = field(default_factory=set)

    # ---------------------------------------------------------------- input

    def on_log(self, t_s: float, text: str, mem: Any) -> None:
        """Parse one new battle-log line into this turn's events and apply the logical rule-outs."""
        low = (text or "").lower()
        if not low.strip():
            return
        turn = int(getattr(mem, "turn", 0) or 0)
        evs = self.events.setdefault(turn, [])
        opp_side = "opposing" in low

        def add(kind: str, **kw: Any) -> None:
            evs.append({"k": kind, "t": t_s, **kw})

        used = mem._opp_move_use(text) if opp_side else mem._own_move_use(text)
        if used is not None:
            sp, mv = used
            side = "opp" if opp_side else "own"
            if not any(e["k"] == "move" and e["side"] == side and e["sp"] == sp and e["move"] == mv for e in evs):
                add("move", side=side, sp=sp, move=mv)
                if side == "opp":
                    self._note_opp_move(sp, mv, turn, mem)
            return

        def subject(side_hint: bool | None = None) -> tuple[str, str | None]:
            is_opp = opp_side if side_hint is None else side_hint
            return ("opp", _find_opp(mem, low)) if is_opp else ("own", _find_own(mem, low))

        if "critical hit" in low:
            side, sp = subject()
            add("crit", side=side if sp else None, sp=sp)
        elif "effective on" in low:
            side, sp = subject()
            add("target", side=side, sp=sp)
        elif "protected itself" in low:
            side, sp = subject()
            add("protect", side=side, sp=sp)
        elif "avoided the attack" in low:
            side, sp = subject()
            add("miss", side=side, sp=sp)
        elif "doesn't affect" in low or "doesnt affect" in low or "does not affect" in low:
            side, sp = subject()
            add("miss", side=side, sp=sp)
        elif "ready to help" in low:
            # "<helper> is ready to help <partner>": the partner is on the helper's side.
            tail = low.split("help", 1)[-1]
            sp = _find_opp(mem, tail) if opp_side else _find_own(mem, tail)
            add("helping_hand", side="opp" if opp_side else "own", sp=sp)
        elif re.search(r"\b(?:hp|health)\b.*\brestored\b|\brestored\b.*\bhp\b|regained health", low):
            side, sp = subject()
            add("heal", side=side, sp=sp)
        elif any(w in low for w in ("recoil", "lost some of its hp", "hurt by", "buffeted", "pelted", "energy drained",
                                    "was seeded", "sapped", "is hurt", "was hurt", "damaged by")):
            side, sp = subject()
            add("chip", side=side, sp=sp)
        elif re.search(r"\b[ft]ainted", low):
            side, sp = subject()
            add("faint", side=side, sp=sp)
            if side == "opp" and sp:
                self.on_opp_left(sp)
        elif "sent out" in low:
            sp = _find_opp(mem, low.split("sent out", 1)[-1])
            add("switch", side="opp", sp=sp)
        elif any(w in low for w in ("went back", "withdrew", "come back")):
            side, sp = subject()
            add("switch", side=side, sp=sp)
            if side == "opp" and sp:
                self.on_opp_left(sp)
        elif re.match(r"\s*go[l1!,\s]", low) and not opp_side:
            add("switch", side="own", sp=_find_own(mem, low))
        elif any(w in low for w in ("knocked off", "obtained", "switched items", "stole", "flung", "was stolen")):
            side, sp = subject()
            add("item_change", side=side, sp=sp)
            if side == "opp" and sp:
                self._item_changed.add(sp)
                self.inferred.pop(sp, None)
        elif any(w in low for w in ("quick claw", "custap", "faster than normal", "moved first", "kind offer",
                                    "postponed", "dancer", "move later", "moves later")):
            add("order", side="opp" if opp_side else "own")

    def on_popup(self, t_s: float, text: str, is_opp: bool, mem: Any) -> None:
        low = (text or "").lower()
        if not low:
            return
        norm = to_id(low)
        item = next((iid for iid in getattr(mem, "item_names_by_id", {}) if len(iid) >= 5 and iid in norm), None)
        if item is None:
            return
        sp = _find_opp(mem, low) if is_opp else _find_own(mem, low)
        self.events.setdefault(int(getattr(mem, "turn", 0) or 0), []).append(
            {"k": "item_popup", "t": t_s, "side": "opp" if is_opp else "own", "sp": sp, "item": item}
        )

    def on_opp_left(self, sp: str) -> None:
        """An opponent left the field: its next stay starts a fresh Choice lock."""
        self.stint_moves.pop(sp, None)

    def mark(self, mem: Any, t_s: float | None = None) -> None:
        """Record the board a TURN_DECISION was published on (the start of that turn, the end of the last)."""
        turn = int(getattr(mem, "turn", 0) or 0)
        if turn <= 0:
            return
        if hasattr(mem, "opp_slots"):
            opp_on = tuple(s.species_id if s.has_occupant else None for s in mem.opp_slots[:2])
            own_on = tuple(s.species_id if s.has_occupant else None for s in mem.own_slots[:2])
        else:
            opp_on = tuple((list(mem.opp_actives) + [None, None])[:2])
            own_on = tuple((list(mem.own_actives) + [None, None])[:2])
        self.marks[turn] = TurnMark(
            turn=turn,
            t_s=float(t_s if t_s is not None else getattr(mem, "_last_decision_t_s", 0.0) or 0.0),
            opp_hp=dict(mem.opp_hp),
            opp_exact=dict(getattr(mem, "opp_hp_exact", {})),
            own_hp=dict(mem.own_hp),
            opp_on_field=opp_on,  # type: ignore[arg-type]
            own_on_field=own_on,  # type: ignore[arg-type]
            opp_boosts={k: dict(v) for k, v in mem.opp_boosts.items()},
            own_boosts={k: dict(v) for k, v in mem.own_boosts.items()},
            opp_status=dict(getattr(mem, "opp_status", {})),
            own_status=dict(getattr(mem, "own_status", {})),
            weather=mem.weather,
            terrain=mem.terrain,
            trick_room=bool(mem.trick_room),
            own_side=frozenset(mem.own_side_conditions),
            opp_side=frozenset(getattr(mem, "opp_side_conditions", set())),
            opp_mega=getattr(mem, "opp_mega_species", None),
        )

    # ---------------------------------------------------------------- output

    def inferred_item(self, sp: str) -> ItemInference | None:
        inf = self.inferred.get(sp)
        if inf is None or inf.item_id in self.ruled_out.get(sp, {}):
            return None
        return inf

    def ruled_out_items(self) -> dict[str, dict[str, str]]:
        return {sp: dict(v) for sp, v in self.ruled_out.items() if v}

    def choice_locked_move(self, sp: str) -> str | None:
        """The move an opponent with an inferred Choice item is locked into this stay, if seen."""
        inf = self.inferred_item(sp)
        if inf is None or inf.item_id not in CHOICE_ITEMS:
            return None
        stint = self.stint_moves.get(sp) or {}
        if not stint:
            return None
        last_turn = max(stint)
        moves = stint[last_turn] - _CALLING_MOVES
        return next(iter(moves)) if len(moves) == 1 else None

    def public_for(self, sp: str, move_names: Mapping[str, str]) -> dict[str, Any]:
        inf = self.inferred_item(sp)
        locked = self.choice_locked_move(sp)
        return {
            "item_inferred": {"item": inf.item, "reason": inf.reason, "turn": inf.turn} if inf else None,
            "items_ruled_out": sorted(ITEM_NAMES.get(i, i) for i in self.ruled_out.get(sp, {})),
            "choice_locked_move": move_names.get(locked, locked) if locked else None,
        }

    def state_key(self) -> tuple:
        return (
            tuple(sorted((sp, inf.item_id) for sp, inf in self.inferred.items() if self.inferred_item(sp))),
            tuple(sorted((sp, tuple(sorted(v))) for sp, v in self.ruled_out.items())),
        )

    # ---------------------------------------------------------------- logic

    def _rule_out(self, sp: str, item_id: str, reason: str) -> bool:
        bucket = self.ruled_out.setdefault(sp, {})
        if item_id in bucket:
            return False
        bucket[item_id] = reason
        return True

    def _note_opp_move(self, sp: str, mv: str, turn: int, mem: Any) -> None:
        moves = mem.dex.get("moves", {})
        info = moves.get(mv) or {}
        name = str(info.get("name") or mv)
        added: list[str] = []
        if info.get("category") == "Status" and self._rule_out(sp, "assaultvest", f"used {name}"):
            added.append("Assault Vest")
        stint = self.stint_moves.setdefault(sp, {})
        stint.setdefault(turn, set()).add(mv)
        if sp not in self._item_changed:
            # One move per turn: a second move read on the same turn is an OCR misread or a called move.
            per_turn = [next(iter(ms)) for ms in stint.values() if len(ms) == 1]
            distinct = list(dict.fromkeys(m for m in per_turn if m not in _CALLING_MOVES))
            if len(distinct) >= 2 and not any(ms & _CALLING_MOVES for ms in stint.values()):
                a, b = (str((moves.get(m) or {}).get("name") or m) for m in distinct[:2])
                for it in CHOICE_ITEMS:
                    if self._rule_out(sp, it, f"used {a} and {b} without switching out"):
                        if "Choice items" not in added:
                            added.append("Choice items")
        inf = self.inferred.get(sp)
        if inf is not None and inf.item_id in self.ruled_out.get(sp, {}):
            self.inferred.pop(sp, None)
            mem._add_event(0.0 if not hasattr(mem, "_last_decision_t_s") else mem._last_decision_t_s, "item",
                           f"Opp {_disp(mem, sp)}: {inf.item} dropped ({self.ruled_out[sp][inf.item_id]})")
        if added:
            mem._add_event(getattr(mem, "_last_decision_t_s", 0.0), "item",
                           f"Opp {_disp(mem, sp)}: not {' / '.join(added)} ({name})")

    # ---------------------------------------------------------------- engine checks

    def evaluate(self, mem: Any, provider: RangeProvider) -> list[str]:
        """Check every finished turn whose marks changed and rebuild the inferences; return what changed.

        A turn's result is replaced when either of its marks is re-taken (a decision revised once HP settled), so
        an inference from an unsettled first reading does not outlive the corrected one."""
        changed = False
        for turn in sorted(self.marks):
            nxt = self.marks.get(turn + 1)
            if nxt is None:
                continue
            key = (self.marks[turn].key(), nxt.key())
            if self._evaluated.get(turn) == key:
                continue
            self._evaluated[turn] = key
            self._turn_results[turn] = list(self._check_turn(turn, self.marks[turn], nxt, mem, provider))
            changed = True
        if not changed:
            return []
        before = dict(self.inferred)
        found: dict[str, list[ItemInference]] = {}
        for turn in sorted(self._turn_results):
            for sp, item_id, reason in self._turn_results[turn]:
                if item_id not in self.ruled_out.get(sp, {}) and sp not in self._item_changed:
                    found.setdefault(sp, []).append(ItemInference(item_id, turn, reason))
        out: list[str] = []
        self.inferred = {}
        for sp, infs in found.items():
            if len({i.item_id for i in infs}) > 1:
                # Two items cannot both explain one Pokemon: keep neither.
                if sp not in self._conflicts:
                    self._conflicts.add(sp)
                    out.append(f"Opp {_disp(mem, sp)}: {' vs '.join(sorted({i.item for i in infs}))} conflict, item unknown")
                continue
            self.inferred[sp] = infs[0]
            if sp not in before or before[sp].item_id != infs[0].item_id:
                out.append(f"Opp {_disp(mem, sp)}: {infs[0].item} inferred ({infs[0].reason})")
        for sp, inf in before.items():
            if sp not in self.inferred and sp not in self._conflicts:
                out.append(f"Opp {_disp(mem, sp)}: {inf.item} no longer inferred")
        return out

    def _check_turn(self, turn: int, m0: TurnMark, m1: TurnMark, mem: Any,
                    provider: RangeProvider) -> Iterable[tuple[str, str, str]]:
        evs = self.events.get(turn, [])
        if not evs or (m1.t_s - m0.t_s) > _MAX_TURN_GAP_S:
            return []
        order_ok = not any(e["k"] == "order" for e in evs)
        moves = [i for i, e in enumerate(evs) if e["k"] == "move"]
        per_mon: dict[tuple[str, str], set[str]] = {}
        for i in moves:
            per_mon.setdefault((evs[i]["side"], evs[i]["sp"]), set()).add(evs[i]["move"])
        if any(len(v) > 1 for v in per_mon.values()):
            return []  # a mon "moved" twice: a misread or two turns merged
        dex_moves = mem.dex.get("moves", {})
        results: list[tuple[str, str, str]] = []
        results.extend(self._check_av(evs, moves, m0, m1, mem, dex_moves, provider))
        results.extend(self._check_choice_damage(evs, moves, m0, m1, mem, dex_moves, provider))
        if order_ok:
            results.extend(self._check_scarf(evs, moves, m0, m1, mem, dex_moves, provider))
        return results

    # -- shared helpers

    @staticmethod
    def _stable(m0: TurnMark, m1: TurnMark) -> bool:
        return (m0.weather == m1.weather and m0.terrain == m1.terrain and m0.trick_room == m1.trick_room
                and m0.own_side == m1.own_side and m0.opp_side == m1.opp_side)

    @staticmethod
    def _named(evs: list[dict], kinds: Iterable[str], side: str, sp: str) -> bool:
        ks = set(kinds)
        return any(e["k"] in ks and e.get("side") == side and e.get("sp") == sp for e in evs)

    @staticmethod
    def _crit_after(evs: list[dict], i: int) -> bool:
        for e in evs[i + 1:]:
            if e["k"] == "move":
                return False
            if e["k"] == "crit":
                return True
        return False

    @staticmethod
    def _follow_ups(evs: list[dict], i: int) -> list[dict]:
        out = []
        for e in evs[i + 1:]:
            if e["k"] == "move":
                break
            out.append(e)
        return out

    def _targets(self, evs: list[dict], i: int, target_side: str, on_field: list[str],
                 dex_moves: Mapping[str, Any], lost_hp: Iterable[str] = ()) -> list[str] | None:
        """Pokemon on ``target_side`` hit by move event ``i``; None when a single target cannot be told.

        A neutral single-target hit prints no target line; then the target is the one Pokemon on that side that
        lost HP this turn, if exactly one did (two such moves then both land on it and the check skips)."""
        e = evs[i]
        info = dex_moves.get(e["move"]) or {}
        tgt = str(info.get("target") or "normal")
        follow = self._follow_ups(evs, i)
        blocked = {f.get("sp") for f in follow if f["k"] in ("protect", "miss") and f.get("side") == target_side}
        if tgt in _SPREAD_TARGETS:
            return [sp for sp in on_field if sp not in blocked]
        if tgt not in ("normal", "any", "adjacentFoe", "randomNormal"):
            return []
        named = [f.get("sp") for f in follow if f["k"] in ("target", "protect", "miss") and f.get("side") == target_side
                 and f.get("sp")]
        if named:
            sp = named[0]
            return [] if sp in blocked else [sp]
        if len(on_field) == 1:
            return on_field
        lost = [sp for sp in on_field if sp in set(lost_hp)]
        return lost if len(lost) == 1 else None

    def _spread_opts(self, info: Mapping[str, Any], on_field: list[str], evs: list[dict], side: str) -> list[bool]:
        """Spread-damage cases for a hit: reduced when it had two targets; both when a target fainted mid-turn."""
        if str(info.get("target")) not in _SPREAD_TARGETS or len(on_field) < 2:
            return [False]
        if any(self._named(evs, ("faint", "switch"), side, sp) for sp in on_field):
            return [True, False]
        return [True]

    def _possible_abilities(self, mem: Any, sp: str, revealed: Mapping[str, str]) -> list[str | None]:
        if sp in revealed:
            return [None]  # the snapshot carries the revealed ability
        abil = (mem.dex.get("species", {}).get(sp) or {}).get("abilities") or []
        vals = list(abil.values()) if isinstance(abil, dict) else list(abil)
        return [to_id(str(a)) for a in vals if a] or [None]

    # -- Assault Vest

    def _check_av(self, evs, moves, m0, m1, mem, dex_moves, provider):
        if not self._stable(m0, m1):
            return []
        opp0 = [sp for sp in m0.opp_on_field if sp]
        own0 = [sp for sp in m0.own_on_field if sp]
        revealed_ab = getattr(mem, "opp_revealed_ability", {})
        opp_lost = {sp for sp in opp0 if int(m1.opp_hp.get(sp, 100)) < int(m0.opp_hp.get(sp, 100))
                    or self._named(evs, ("faint",), "opp", sp)}
        out = []
        for x in opp0:
            if x not in m1.opp_on_field or x in getattr(mem, "opp_revealed_item", {}) or x in self._item_changed:
                continue
            if _is_mega_of(mem, m0.opp_mega or m1.opp_mega, x) or "assaultvest" in self.ruled_out.get(x, {}):
                continue
            if not (m0.opp_exact.get(x, True) and m1.opp_exact.get(x, True)):
                continue
            if self._named(evs, ("switch", "faint", "item_change", "chip"), "opp", x):
                continue
            if (m0.opp_boosts.get(x) or {}).get("spd", 0) != (m1.opp_boosts.get(x) or {}).get("spd", 0):
                continue
            partner = next((p for p in opp0 if p != x), None)
            if partner and any(a in _ALLY_GUARD_ABILITIES for a in self._possible_abilities(mem, partner, revealed_ab)):
                continue
            hits, unclear = [], False
            for i in moves:
                e = evs[i]
                info = dex_moves.get(e["move"]) or {}
                if e["side"] == "opp":
                    if e["sp"] == x and e["move"] in _SELF_HP_MOVES:
                        unclear = True
                    if e["sp"] != x and str(info.get("target")) in _HITS_ALLY_TARGETS and info.get("category") != "Status":
                        unclear = True
                    continue
                if info.get("category") in (None, "Status"):
                    continue
                tg = self._targets(evs, i, "opp", opp0, dex_moves, opp_lost)
                if tg is None:
                    unclear = True
                elif x in tg:
                    hits.append((i, info, tg))
            if unclear or len(hits) != 1:
                continue
            i, info, tg = hits[0]
            a = evs[i]["sp"]
            if info.get("category") != "Special" or evs[i]["move"] in _ATYPICAL_DAMAGE_MOVES or self._crit_after(evs, i):
                continue
            if a not in own0 or a not in m1.own_on_field or self._named(evs, ("switch", "helping_hand"), "own", a):
                continue
            if (m0.own_boosts.get(a) or {}).get("spa", 0) != (m1.own_boosts.get(a) or {}).get("spa", 0):
                continue
            heal = self._heal_pct(evs, "opp", x, m0, m1, mem)
            if heal is None:
                continue
            h0, h1 = int(m0.opp_hp.get(x, 100)), int(m1.opp_hp.get(x, 100))
            err = (0.0 if h0 >= 100 else _HP_ERR_PCT) + _HP_ERR_PCT
            obs_lo, obs_hi = h0 - h1 + heal[0] - err, h0 - h1 + heal[1] + err
            if obs_hi <= 0:
                continue
            spread_opts = self._spread_opts(info, opp0, evs, "opp")
            sp_name = _species_name(mem, x)
            mv = evs[i]["move"]
            bulky = {"hp": 32, "spd": 32}
            ranges = _envelope(
                provider, self._possible_abilities(mem, x, revealed_ab), spread_opts,
                lambda ab, sh, pts, nat, item: provider.damage(
                    f"us:{a}", f"them:{x}", mv, sh, f"them:{x}", SetSpec(sp_name, pts, nat, item, ab)),
                {"noitem": (bulky, "Calm", ""), "av_bulky": (bulky, "Calm", "Assault Vest"),
                 "av_frail": ({}, "Naive", "Assault Vest")},
            )
            if ranges is None:
                continue
            noitem_min = ranges["noitem"][0]
            av_lo, av_hi = ranges["av_bulky"][0], ranges["av_frail"][1]
            mv_name = str(info.get("name") or mv)
            if obs_lo > av_hi + 0.5:
                if self._rule_out(x, "assaultvest", f"took ~{h0 - h1:.0f}% from {mv_name}, more than Assault Vest allows"):
                    mem._add_event(m1.t_s, "item", f"Opp {_disp(mem, x)}: not Assault Vest ({mv_name} did too much)")
                continue
            if obs_hi < noitem_min - 0.5 and obs_hi >= av_lo - 1.0:
                out.append((x, "assaultvest",
                            f"T{m0.turn} {mv_name} did ~{h0 - h1 + (heal[0] + heal[1]) / 2:.0f}%, "
                            f"no item-less build takes under {noitem_min:.0f}%"))
        return out

    def _heal_pct(self, evs, side, sp, m0, m1, mem) -> tuple[float, float] | None:
        """End-of-turn healing folded back into the damage, as a percent range; None for an unknown source.

        OCR drops lines, so a Grassy Terrain heal is assumed for a grounded Pokemon left below full HP even when
        its line was not read. Any heal beyond Grassy Terrain and a seen Leftovers popup is an unknown source."""
        heals = sum(1 for e in evs if e["k"] == "heal" and e.get("side") == side and e.get("sp") == sp)
        pops = [e for e in evs if e["k"] == "item_popup" and e.get("side") == side and e.get("sp") == sp]
        if any(p.get("item") != "leftovers" for p in pops):
            return None
        end_hp = m1.opp_hp.get(sp, 100) if side == "opp" else 0
        grassy = int("grassy" in str(m0.terrain or "").lower() and _grounded(mem, sp) and end_hp < 100)
        known = grassy + len(pops)
        if heals > known:
            return None
        return (known * _GRASSY_HEAL_PCT[0], known * _GRASSY_HEAL_PCT[1])

    # -- Choice Band / Specs

    def _check_choice_damage(self, evs, moves, m0, m1, mem, dex_moves, provider):
        if not self._stable(m0, m1):
            return []
        opp0 = [sp for sp in m0.opp_on_field if sp]
        own0 = [sp for sp in m0.own_on_field if sp]
        revealed_ab = getattr(mem, "opp_revealed_ability", {})
        own_specs = getattr(mem, "own_by_id", {})
        own_lost = {sp for sp in own0 if m1.own_hp.get(sp, (0, 0))[0] < m0.own_hp.get(sp, (0, 0))[0]}
        hits_on: dict[str, list[int]] = {}
        unclear_own: set[str] = set()
        for i in moves:
            e = evs[i]
            info = dex_moves.get(e["move"]) or {}
            if info.get("category") in (None, "Status"):
                continue
            if e["side"] == "own":
                if str(info.get("target")) in _HITS_ALLY_TARGETS:
                    unclear_own.update(sp for sp in own0 if sp != e["sp"])
                if e["move"] in _SELF_HP_MOVES:
                    unclear_own.add(e["sp"])
                continue
            tg = self._targets(evs, i, "own", own0, dex_moves, own_lost)
            if tg is None:
                unclear_own.update(own0)
                continue
            for y in tg:
                hits_on.setdefault(y, []).append(i)
        out = []
        for y, idxs in hits_on.items():
            if len(idxs) != 1 or y in unclear_own or y not in own_specs:
                continue
            i = idxs[0]
            x, mv = evs[i]["sp"], evs[i]["move"]
            info = dex_moves.get(mv) or {}
            cat = info.get("category")
            if mv in _ATYPICAL_DAMAGE_MOVES or self._crit_after(evs, i) or x not in m1.opp_on_field:
                continue
            item_id = "choiceband" if cat == "Physical" else "choicespecs"
            if (item_id in self.ruled_out.get(x, {}) or x in getattr(mem, "opp_revealed_item", {})
                    or x in self._item_changed or _is_mega_of(mem, m0.opp_mega or m1.opp_mega, x)):
                continue
            if self._named(evs, ("switch", "helping_hand"), "opp", x) or self._named(evs, ("switch", "chip"), "own", y):
                continue
            stat = "atk" if cat == "Physical" else "spa"
            if (m0.opp_boosts.get(x) or {}).get(stat, 0) != (m1.opp_boosts.get(x) or {}).get(stat, 0):
                continue
            if (m0.own_boosts.get(y) or {}) != (m1.own_boosts.get(y) or {}):
                continue
            if cat == "Physical" and m0.opp_status.get(x) != m1.opp_status.get(x):
                continue
            abilities = self._possible_abilities(mem, x, revealed_ab)
            if any(ab in _CONDITIONAL_OFFENSE_ABILITIES for ab in abilities if ab):
                continue
            partner = next((p for p in opp0 if p != x), None)
            if partner and any(ab in _CONDITIONAL_OFFENSE_ABILITIES for ab in self._possible_abilities(mem, partner, revealed_ab) if ab):
                continue
            cur0, mx = m0.own_hp.get(y, (0, 0))
            cur1, _ = m1.own_hp.get(y, (0, 0))
            heal = self._own_heal_hp(evs, y, mx, m0, mem)
            if heal is None or mx <= 0:
                continue
            fainted = cur1 <= 0 or self._named(evs, ("faint",), "own", y)
            dmg_lo, dmg_hi = cur0 - cur1 + heal[0] - 1, cur0 - cur1 + heal[1] + 1
            if dmg_lo <= 0:
                continue
            spread_opts = self._spread_opts(info, own0, evs, "own")
            sp_name = _species_name(mem, x)
            boost_nat, drop_nat = ("Adamant", "Modest") if stat == "atk" else ("Modest", "Adamant")
            choice = ITEM_NAMES[item_id]
            ranges = _envelope(
                provider, abilities, spread_opts,
                lambda ab, sh, pts, nat, item: provider.damage(
                    f"them:{x}", f"us:{y}", mv, sh, f"them:{x}", SetSpec(sp_name, pts, nat, item, ab)),
                {"noitem": ({stat: 32}, boost_nat, ""), "choice_weak": ({}, drop_nat, choice),
                 "choice_strong": ({stat: 32}, boost_nat, choice)},
                in_hp=True,
            )
            if ranges is None or not ranges["noitem"][1]:
                continue
            noitem_max = int(ranges["noitem"][1])
            choice_lo, choice_hi = ranges["choice_weak"][0], ranges["choice_strong"][1]
            if dmg_lo <= _CHOICE_MARGIN * noitem_max:
                continue
            if not fainted and (dmg_hi < choice_lo or dmg_lo > choice_hi):
                continue
            mv_name = str(info.get("name") or mv)
            own_name = own_specs[y].species
            out.append((x, item_id,
                        f"T{m0.turn} {mv_name} did {'at least ' if fainted else ''}{cur0 - cur1 + heal[0]} HP to "
                        f"{own_name}, over {_CHOICE_MARGIN:g}x the {noitem_max} HP any item-less build deals"))
        return out

    @staticmethod
    def _own_heal_hp(evs, y, mx, m0, mem) -> tuple[int, int] | None:
        """Our healing this turn in HP: (heals read, heals possible). None for an unknown source (a berry)."""
        heals = sum(1 for e in evs if e["k"] == "heal" and e.get("side") == "own" and e.get("sp") == y)
        pops = [e for e in evs if e["k"] == "item_popup" and e.get("side") == "own" and e.get("sp") == y]
        if any(p.get("item") != "leftovers" for p in pops):
            return None
        spec = getattr(mem, "own_by_id", {}).get(y)
        has_lefties = to_id(getattr(spec, "item", "") or "") == "leftovers" and y not in getattr(mem, "own_consumed_items", {})
        possible = int("grassy" in str(m0.terrain or "").lower() and _grounded(mem, y)) + int(has_lefties)
        if heals > possible:
            return None
        return (mx // 16) * heals, (mx // 16) * possible

    # -- Choice Scarf

    def _check_scarf(self, evs, moves, m0, m1, mem, dex_moves, provider):
        if m0.trick_room or m1.trick_room or not self._stable(m0, m1):
            return []
        own_specs = getattr(mem, "own_by_id", {})
        revealed_ab = getattr(mem, "opp_revealed_ability", {})
        out = []
        done: set[str] = set()
        for pos, i in enumerate(moves):
            e = evs[i]
            if e["side"] != "opp" or e["sp"] in done:
                continue
            x, mx_mv = e["sp"], e["move"]
            if ("choicescarf" in self.ruled_out.get(x, {}) or x in getattr(mem, "opp_revealed_item", {})
                    or x in self._item_changed or _is_mega_of(mem, m0.opp_mega or m1.opp_mega, x)):
                continue
            if x not in m0.opp_on_field or x not in m1.opp_on_field or self._named(evs, ("switch",), "opp", x):
                continue
            if (m0.opp_boosts.get(x) or {}).get("spe", 0) != (m1.opp_boosts.get(x) or {}).get("spe", 0):
                continue
            if m0.opp_status.get(x) != m1.opp_status.get(x):
                continue
            abilities = self._possible_abilities(mem, x, revealed_ab)
            if any(ab in _ORDER_ABILITIES for ab in abilities if ab):
                continue
            px = _priority(mx_mv, dex_moves, m0, abilities)
            if px is None:
                continue
            for j in moves[pos + 1:]:
                f = evs[j]
                if f["side"] != "own":
                    continue
                y = f["sp"]
                spec = own_specs.get(y)
                if spec is None or y not in m0.own_on_field or y not in m1.own_on_field:
                    continue
                if to_id(getattr(spec, "item", "") or "") in ("laggingtail", "fullincense", "quickclaw", "custapberry"):
                    continue
                if to_id(getattr(spec, "ability", "") or "") in _ORDER_ABILITIES:
                    continue
                if (m0.own_boosts.get(y) or {}).get("spe", 0) != (m1.own_boosts.get(y) or {}).get("spe", 0):
                    continue
                py = _priority(f["move"], dex_moves, m0, [to_id(getattr(spec, "ability", "") or "")])
                if py is None or py != px:
                    continue
                sp_name = _species_name(mem, x)
                x_max = y_spe = None
                for ab in abilities:
                    sp_map = provider.speeds(f"them:{x}", SetSpec(sp_name, {"spe": 32}, "Jolly", "", ab))
                    if not sp_map or f"them:{x}" not in sp_map or f"us:{y}" not in sp_map:
                        x_max = None
                        break
                    x_max = sp_map[f"them:{x}"] if x_max is None else max(x_max, sp_map[f"them:{x}"])
                    y_spe = sp_map[f"us:{y}"]
                if x_max is None or y_spe is None:
                    continue
                if x_max < y_spe <= int(x_max * 1.5):
                    mv_x = str((dex_moves.get(mx_mv) or {}).get("name") or mx_mv)
                    out.append((x, "choicescarf",
                                f"T{m0.turn} {mv_x} went before {spec.species} ({y_spe} Speed); "
                                f"item-less {sp_name} tops out at {x_max}"))
                    done.add(x)
                    break
        return out


# -------------------------------------------------------------------- helpers

def _envelope(provider: RangeProvider, abilities: list[str | None], spread_opts: list[bool], fn: Any,
              roles: Mapping[str, tuple[Mapping[str, int], str, str]], *, in_hp: bool = False,
              ) -> dict[str, tuple[float, float]] | None:
    """For each role (points, nature, item): the lowest min and highest max roll over abilities and spread cases.

    Percent of the target's maximum HP by default, HP with ``in_hp``. None if any query has no answer."""
    out: dict[str, tuple[float, float]] = {}
    for role, (pts, nat, item) in roles.items():
        lo = hi = None
        for ab in abilities:
            for sh in spread_opts:
                r = fn(ab, sh, dict(pts), nat, item)
                if r is None or not r.target_max_hp:
                    return None
                a, b = (r.min_hp, r.max_hp) if in_hp else (r.min_pct, r.max_pct)
                lo = a if lo is None else min(lo, a)
                hi = b if hi is None else max(hi, b)
        if lo is None or hi is None:
            return None
        out[role] = (lo, hi)
    return out


def _grounded(mem: Any, sp: str) -> bool:
    entry = mem.dex.get("species", {}).get(sp) or {}
    abil = entry.get("abilities") or []
    vals = {to_id(str(a)) for a in (abil.values() if isinstance(abil, dict) else abil)}
    return "Flying" not in (entry.get("types") or []) and "levitate" not in vals


def _priority(move_id: str, dex_moves: Mapping[str, Any], mark: TurnMark, abilities: list[str | None]) -> int | None:
    info = dex_moves.get(move_id) or {}
    pr = int(info.get("priority") or 0)
    if move_id == "grassyglide" and "grassy" in str(mark.terrain or "").lower():
        pr += 1
    cat = info.get("category")
    abil = {a for a in abilities if a}
    if "prankster" in abil and cat == "Status":
        return None
    if "galewings" in abil and info.get("type") == "Flying":
        return None
    if "triage" in abil:
        return None
    return pr


def _find_opp(mem: Any, low: str) -> str | None:
    pool = list(dict.fromkeys([s for s in list(getattr(mem, "opp_actives", [])) + list(getattr(mem, "enemy_team", []))
                               if s and s != "unknown"]))
    hits = [sp for sp in pool if mem._opp_matches_text(sp, low)]
    actives = [sp for sp in hits if sp in getattr(mem, "opp_actives", [])]
    return (actives or hits or [None])[0]


def _find_own(mem: Any, low: str) -> str | None:
    norm = to_id(low)
    pool = list(dict.fromkeys(list(getattr(mem, "own_actives", [])) + list(getattr(mem, "own_brought", []))))
    for sp in pool:
        if mem._species_in_text(sp, norm):
            return sp
    return None


def _species_name(mem: Any, sp: str) -> str:
    return str((mem.dex.get("species", {}).get(sp) or {}).get("name") or sp.title())


def _disp(mem: Any, sp: str) -> str:
    return _species_name(mem, sp)


def _is_mega_of(mem: Any, mega_sp: str | None, sp: str) -> bool:
    if not mega_sp:
        return False
    if mega_sp == sp:
        return False
    entry = mem.dex.get("species", {}).get(mega_sp) or {}
    base = to_id(str(entry.get("baseSpecies") or entry.get("changesFrom") or ""))
    return mega_sp.startswith(sp) or base == sp
