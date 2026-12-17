"""Pure-Python Showdown player-channel session compatible with pikapro Basic + SlotObservation.

Supports all Champions VGC formats (including Regulation M-C and Regulation M-D
``gen9championsvgc2026regmd`` / ``gen9championsvgc2026regmdbo3``) directly from a
pinned Showdown Dex snapshot (``data/reg_md/showdown_dex_fa76963.json``) with no
compiled Rust wheel or native VecEnv required at startup.

Contract parity with ``pikapro.rl.ChannelSession(masks='joint')``:
- ``obs``: float32 array of shape ``(1688,)`` matching ``pikapro-rl`` ``Basic``
- ``mask``: bool array of shape ``(2569,)`` (``47 * 47`` joint + ``360`` preview)
- ``view``: exposes ``all_active_pokemons``, ``team``, ``opponent_team``, ``space``
- ``choice(action)``: commits and returns Showdown choice wire text
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from itertools import permutations
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

from .public_status import PublicStatus


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DEX_PATH = ROOT / "data" / "reg_md" / "showdown_dex_fa76963.json"

ROSTER = 6
ACTIVE = 2
MAX_MOVES = 4
TARGETS = 5
GIMMICKS = 2  # 0 = none, 1 = mega
SLOT_SIZE = MAX_MOVES * GIMMICKS * TARGETS + ROSTER + 1  # 47
SWITCH_BASE = MAX_MOVES * GIMMICKS * TARGETS  # 40
PASS_INDEX = SWITCH_BASE + ROSTER  # 46
JOINT_SIZE = SLOT_SIZE * SLOT_SIZE  # 2209

STATUSES = ("brn", "frz", "par", "psn", "tox", "slp")
STATUS_IDX = {s: i for i, s in enumerate(STATUSES)}

BOOSTS = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")
BOOST_IDX = {b: i for i, b in enumerate(BOOSTS)}

TYPES = (
    "normal", "fire", "water", "electric", "grass", "ice", "fighting",
    "poison", "ground", "flying", "psychic", "bug", "rock", "ghost",
    "dragon", "dark", "steel", "fairy",
)
TYPE_IDX = {t: i for i, t in enumerate(TYPES)}

CATEGORIES = ("physical", "special", "status")
CAT_IDX = {c: i for i, c in enumerate(CATEGORIES)}

SIDE_CONDITIONS = (
    "reflect", "light_screen", "aurora_veil", "tailwind", "safeguard",
    "mist", "wide_guard", "quick_guard", "stealth_rock", "spikes",
    "toxic_spikes", "sticky_web", "fire_pledge", "grass_pledge", "water_pledge",
)
SIDE_COND_IDX = {c: i for i, c in enumerate(SIDE_CONDITIONS)}
SIDE_COND_MAX = {"spikes": 3, "toxic_spikes": 2}
SIDE_COND_ALIAS = {
    "reflect": "reflect",
    "lightscreen": "light_screen",
    "auroraveil": "aurora_veil",
    "tailwind": "tailwind",
    "safeguard": "safeguard",
    "mist": "mist",
    "wideguard": "wide_guard",
    "quickguard": "quick_guard",
    "stealthrock": "stealth_rock",
    "spikes": "spikes",
    "toxicspikes": "toxic_spikes",
    "stickyweb": "sticky_web",
    "firepledge": "fire_pledge",
    "grasspledge": "grass_pledge",
    "waterpledge": "water_pledge",
}

WEATHERS = ("sun", "rain", "sand", "snow", "harsh_sun", "heavy_rain", "strong_winds")
WEATHER_IDX = {w: i for i, w in enumerate(WEATHERS)}
WEATHER_ALIAS = {
    "sunnyday": "sun",
    "sun": "sun",
    "raindance": "rain",
    "rain": "rain",
    "sandstorm": "sand",
    "sand": "sand",
    "snow": "snow",
    "snowscape": "snow",
    "hail": "snow",
    "desolateland": "harsh_sun",
    "primordialsea": "heavy_rain",
    "deltastream": "strong_winds",
}

TERRAINS = ("electric", "grassy", "misty", "psychic")
TERRAIN_IDX = {t: i for i, t in enumerate(TERRAINS)}
TERRAIN_ALIAS = {
    "electricterrain": "electric",
    "grassyterrain": "grassy",
    "mistyterrain": "misty",
    "psychicterrain": "psychic",
}

PSEUDO_WEATHERS = ("trick_room", "gravity", "magic_room", "wonder_room")
PSEUDO_ALIAS = {
    "trickroom": "trick_room",
    "gravity": "gravity",
    "magicroom": "magic_room",
    "wonderroom": "wonder_room",
}

REQUESTS = ("wait", "team_preview", "move", "force_switch")

MOVE_WIDTH = 1 + 1 + len(TYPES) + len(CATEGORIES) + 1 + 1  # 25
MON_WIDTH = 4 + len(STATUSES) + len(BOOSTS) + len(TYPES) + 1 + MAX_MOVES * MOVE_WIDTH  # 136
SIDE_WIDTH = 3 + len(SIDE_CONDITIONS)  # 18
FIELD_WIDTH = len(WEATHERS) + len(TERRAINS) + len(PSEUDO_WEATHERS) + 1 + len(REQUESTS)  # 20
OBS_WIDTH = 2 * ROSTER * MON_WIDTH + 2 * SIDE_WIDTH + FIELD_WIDTH  # 1688

TARGET_CHOICE_REQUIRED = frozenset({
    "normal", "adjacentFoe", "adjacentAlly", "adjacentAllyOrSelf", "any",
})

NATURES: dict[str, tuple[str | None, str | None]] = {
    "lonely": ("atk", "def"), "brave": ("atk", "spe"), "adamant": ("atk", "spa"), "naughty": ("atk", "spd"),
    "bold": ("def", "atk"), "relaxed": ("def", "spe"), "impish": ("def", "spa"), "lax": ("def", "spd"),
    "timid": ("spe", "atk"), "hasty": ("spe", "def"), "jolly": ("spe", "spa"), "naive": ("spe", "spd"),
    "modest": ("spa", "atk"), "mild": ("spa", "def"), "quiet": ("spa", "spe"), "rash": ("spa", "spd"),
    "calm": ("spd", "atk"), "gentle": ("spd", "def"), "sassy": ("spd", "spe"), "careful": ("spd", "spa"),
}

SUPPORTED_FORMAT_PREFIXES = (
    "gen9championsvgc",
    "championsvgc",
)


def to_id(text: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text or "").lower())


def is_supported_champions_doubles_format(format_id: str) -> bool:
    fid = to_id(format_id)
    return any(fid.startswith(p) for p in SUPPORTED_FORMAT_PREFIXES)


@lru_cache(maxsize=4)
def load_champions_dex(dex_path: str | Path = DEFAULT_DEX_PATH) -> dict[str, Any]:
    path = Path(dex_path).resolve()
    raw = json.loads(path.read_text(encoding="utf-8"))
    # Build case-insensitive & alias lookup tables once.
    species = raw["species"]
    species_by_name = {v["name"].lower(): k for k, v in species.items()}
    moves = raw["moves"]
    moves_by_name = {v["name"].lower(): k for k, v in moves.items()}
    return {
        "path": str(path),
        "showdown_commit": raw.get("showdown_commit"),
        "species": species,
        "species_by_name": species_by_name,
        "moves": moves,
        "moves_by_name": moves_by_name,
        "abilities": raw.get("abilities", {}),
        "items": raw.get("items", {}),
    }


def champions_vgc_columns() -> list[str]:
    """Exact 1,688 Basic observation column names matching pikapro 0.2.0."""
    names: list[str] = []
    for who in ("own", "foe"):
        for row in range(ROSTER):
            p = f"{who}{row}"
            names.extend(f"{p}.{n}" for n in ("present", "active", "fainted", "hp"))
            names.extend(f"{p}.status_{n}" for n in STATUSES)
            names.extend(f"{p}.boost_{n}" for n in BOOSTS)
            names.extend(f"{p}.type_{t}" for t in TYPES)
            names.append(f"{p}.gimmick")
            for k in range(MAX_MOVES):
                m = f"{p}.move{k}"
                names.append(f"{m}_known")
                names.append(f"{m}_base_power")
                names.extend(f"{m}_type_{t}" for t in TYPES)
                names.extend(f"{m}_{c}" for c in CATEGORIES)
                names.append(f"{m}_pp")
                names.append(f"{m}_disabled")
    for who in ("own_side", "foe_side"):
        names.extend(f"{who}.{n}" for n in ("team_size", "fainted", "gimmick_used"))
        names.extend(f"{who}.{c}" for c in SIDE_CONDITIONS)
    names.extend(f"field.weather_{w}" for w in WEATHERS)
    names.extend(f"field.terrain_{t}" for t in TERRAINS)
    names.extend(f"field.{p}" for p in PSEUDO_WEATHERS)
    names.append("field.turn")
    names.extend(f"field.request_{r}" for r in REQUESTS)
    return names


class ChampionsActionSpace:
    """Drop-in mirror of pikapro.ActionSpace('championsvgc')."""

    def __init__(self, bring: int = 4):
        self.active = ACTIVE
        self.targets = TARGETS
        self.slot_size = SLOT_SIZE
        self.switch_base = SWITCH_BASE
        self.pass_index = PASS_INDEX
        self.joint_size = JOINT_SIZE
        self.bring = bring
        self.preview_orders: list[tuple[int, ...]] = list(permutations(range(ROSTER), bring))
        self.preview_size = len(self.preview_orders)
        self.size = self.joint_size + self.preview_size
        self._preview_rank = {order: i for i, order in enumerate(self.preview_orders)}

    def joint_index(self, slots: list[int] | tuple[int, int]) -> int:
        return int(slots[0]) * self.slot_size + int(slots[1])

    def split_joint(self, j: int) -> tuple[int, int]:
        return j // self.slot_size, j % self.slot_size

    def encode_move(self, move_idx: int, target_code: int = 0, mega: bool = False) -> int:
        g = 1 if mega else 0
        return (move_idx * GIMMICKS + g) * TARGETS + target_code

    def encode_switch(self, team_pos: int) -> int:
        return self.switch_base + team_pos

    def decode_slot(self, a: int) -> tuple[str, int, int, bool]:
        if a == self.pass_index:
            return ("pass", -1, -1, False)
        if a >= self.switch_base:
            return ("switch", a - self.switch_base, -1, False)
        target_code = a % TARGETS
        g = (a // TARGETS) % GIMMICKS
        move_idx = a // (TARGETS * GIMMICKS)
        return ("move", move_idx, target_code, g == 1)

    def format_slot(self, a: int) -> str:
        kind, idx, target_code, mega = self.decode_slot(a)
        if kind == "pass":
            return "pass"
        if kind == "switch":
            return f"switch {idx + 1}"
        parts = [f"move {idx + 1}"]
        if target_code == 1:
            parts.append("1")
        elif target_code == 2:
            parts.append("2")
        elif target_code == 3:
            parts.append("-1")
        elif target_code == 4:
            parts.append("-2")
        if mega:
            parts.append("mega")
        return " ".join(parts)

    def format_choice(self, action: int) -> str:
        if action >= self.joint_size:
            order = self.preview_orders[action - self.joint_size]
            return "team " + "".join(str(i + 1) for i in order)
        a0, a1 = self.split_joint(action)
        return f"{self.format_slot(a0)}, {self.format_slot(a1)}"

    def encode_command(self, command: str) -> int:
        """Encode a Showdown wire command string into its joint/preview action index."""
        text = command.strip()
        if text.startswith("/choose "):
            text = text[len("/choose "):].strip()
        if text.startswith("team "):
            digits = [int(ch) - 1 for ch in text[5:].strip() if ch.isdigit()]
            order = tuple(digits[: self.bring])
            return self.joint_size + self._preview_rank[order]
        parts = [p.strip() for p in text.split(",")]
        slots = []
        for p in parts[:2]:
            toks = p.split()
            if not toks or toks[0] == "pass":
                slots.append(self.pass_index)
            elif toks[0] == "switch":
                slots.append(self.encode_switch(int(toks[1]) - 1))
            elif toks[0] == "move":
                m_idx = int(toks[1]) - 1
                mega = "mega" in toks[2:]
                t_code = 0
                for tok in toks[2:]:
                    if tok in ("+1", "1"):
                        t_code = 1
                    elif tok in ("+2", "2"):
                        t_code = 2
                    elif tok == "-1":
                        t_code = 3
                    elif tok == "-2":
                        t_code = 4
                slots.append(self.encode_move(m_idx, t_code, mega=mega))
            else:
                raise ValueError(f"Unsupported slot command: {p!r}")
        while len(slots) < 2:
            slots.append(self.pass_index)
        return self.joint_index(slots)

    def pair_rules(self, min_switches: int, a0: int, a1: int) -> bool:
        sw0 = self.switch_base <= a0 < self.pass_index
        sw1 = self.switch_base <= a1 < self.pass_index
        if sw0 and a0 == a1:
            return False
        g0 = a0 < self.switch_base and ((a0 // TARGETS) % GIMMICKS) > 0
        g1 = a1 < self.switch_base and ((a1 // TARGETS) % GIMMICKS) > 0
        if g0 and g1:
            return False
        return (int(sw0) + int(sw1)) >= min_switches


def champions_vgc_action_table() -> dict[str, Any]:
    """Exact action_table('championsvgc') dict without needing native pikapro."""
    space = ChampionsActionSpace(bring=4)
    n_rows = space.slot_size + space.preview_size
    kind = np.full(n_rows, -1, dtype=np.int16)
    move_slot = np.full(n_rows, -1, dtype=np.int16)
    target = np.full(n_rows, -1, dtype=np.int16)
    gimmick = np.full(n_rows, -1, dtype=np.int16)
    switch = np.full(n_rows, -1, dtype=np.int16)
    preview = np.full(n_rows, -1, dtype=np.int16)
    for i in range(space.slot_size):
        k, idx, t_code, mega = space.decode_slot(i)
        if k == "move":
            kind[i] = 0
            move_slot[i] = idx
            target[i] = t_code
            gimmick[i] = 1 if mega else 0
        elif k == "switch":
            kind[i] = 1
            switch[i] = idx
        else:
            kind[i] = 2
    for p in range(space.preview_size):
        r = space.slot_size + p
        kind[r] = 3
        preview[r] = p
    return {
        "kind": kind,
        "move_slot": move_slot,
        "target": target,
        "gimmick": gimmick,
        "switch": switch,
        "preview": preview,
        "preview_orders": np.array(space.preview_orders, dtype=np.int16),
    }


def _stat_points_to_evs(sp: int) -> int:
    if sp <= 0:
        return 0
    return min(252, 4 + 8 * (sp - 1))


def _calc_stat(stat: str, base: int, iv: int, ev: int, level: int, nature_id: str) -> int:
    core = (2 * base + iv + ev // 4) * level // 100
    if stat == "hp":
        return 1 if base == 1 else (core + level + 10)
    val = core + 5
    plus, minus = NATURES.get(nature_id, (None, None))
    if stat == plus:
        return val * 11 // 10
    if stat == minus:
        return val * 9 // 10
    return val


def _champions_max_pp(mdata: dict[str, Any]) -> int:
    base = int(mdata.get("pp", 0))
    if base <= 0:
        return 0
    if mdata.get("noPPBoosts"):
        return base
    return (min(base, 20) // 5 + 1) * 4


def _parse_packed_team(packed: str, dex: dict[str, Any]) -> list[dict[str, Any]]:
    if not packed or not packed.strip():
        return []
    out: list[dict[str, Any]] = []
    for raw_mon in packed.strip().split("]"):
        if not raw_mon:
            continue
        fields = raw_mon.split("|")
        fields += [""] * max(0, 12 - len(fields))
        nick = fields[0]
        sp_raw = fields[1] or nick
        sp_id = _resolve_species_id(sp_raw, dex)
        item_id = to_id(fields[2])
        ability_id = to_id(fields[3])
        move_ids = [to_id(m) for m in fields[4].split(",") if m.strip()][:MAX_MOVES]
        nature_id = to_id(fields[5])
        evs_raw = [int(x) if x.strip().isdigit() else 0 for x in (fields[6].split(",") if fields[6] else [])]
        evs_raw += [0] * (6 - len(evs_raw))
        # Champions packed teams use SP (0..32, sum <= 66); convert SP -> EV equivalent.
        if max(evs_raw) <= 32 and sum(evs_raw) <= 66:
            evs = [_stat_points_to_evs(x) for x in evs_raw]
        else:
            evs = evs_raw
        ivs_raw = [int(x) if x.strip().isdigit() else 31 for x in (fields[8].split(",") if fields[8] else [])]
        ivs_raw += [31] * (6 - len(ivs_raw))
        level = int(fields[10]) if fields[10].strip().isdigit() else 50
        sp_data = dex["species"].get(sp_id) or {}
        bs = sp_data.get("baseStats") or {"hp": 80, "atk": 80, "def": 80, "spa": 80, "spd": 80, "spe": 80}
        stat_keys = ("hp", "atk", "def", "spa", "spd", "spe")
        stats = {
            k: _calc_stat(k, int(bs.get(k, 80)), ivs_raw[i], evs[i], level, nature_id)
            for i, k in enumerate(stat_keys)
        }
        out.append({
            "nick": nick or sp_data.get("name", sp_raw),
            "species_id": sp_id,
            "item_id": item_id,
            "ability_id": ability_id,
            "moves": move_ids,
            "nature_id": nature_id,
            "level": level,
            "stats": stats,
            "max_pp": [_champions_max_pp(dex["moves"].get(m) or {}) for m in move_ids],
            "last_pp": [_champions_max_pp(dex["moves"].get(m) or {}) for m in move_ids],
        })
    return out


def _resolve_species_id(name: str, dex: dict[str, Any]) -> str:
    clean = (name or "").strip()
    if clean.endswith("-*"):
        clean = clean[:-2]
    low = clean.lower()
    if low in dex["species_by_name"]:
        return dex["species_by_name"][low]
    sid = to_id(clean)
    if sid in dex["species"]:
        return sid
    if "-" in clean:
        base = clean.split("-", 1)[0]
        bsid = to_id(base)
        if bsid in dex["species"]:
            return bsid
    return sid


def _parse_details(text: str, dex: dict[str, Any]) -> tuple[str, int, bool, bool]:
    """Return (species_id, level, wildcard, known)."""
    parts = [p.strip() for p in (text or "").split(",")]
    raw_sp = parts[0] if parts else ""
    wildcard = raw_sp.endswith("-*")
    lookup = raw_sp[:-2] if wildcard else raw_sp
    sid = _resolve_species_id(lookup, dex)
    known = sid in dex["species"]
    level = 100
    for p in parts[1:]:
        if p.startswith("L") and p[1:].isdigit():
            level = int(p[1:])
    return sid, level, wildcard, known


def _parse_hp_status(text: str) -> tuple[int, int, str, bool]:
    """Parse Showdown condition 'hp/max status' or '0 fnt' -> (hp, max_hp, status, fainted)."""
    s = (text or "").strip()
    if not s:
        return 0, 0, "", False
    parts = s.split()
    hp_part = parts[0]
    status = parts[1] if len(parts) > 1 else ""
    fainted = status == "fnt" or hp_part == "0"
    if status == "fnt":
        status = ""
    if "/" in hp_part:
        a, b = hp_part.split("/", 1)
        # Strip Champions health-bar hint characters like [g], [y], [r] if any
        a_digits = re.sub(r"[^0-9]", "", a)
        b_digits = re.sub(r"[^0-9]", "", b)
        hp = int(a_digits) if a_digits else 0
        mx = int(b_digits) if b_digits else 0
        return hp, mx, status, fainted or (hp == 0)
    a_digits = re.sub(r"[^0-9]", "", hp_part)
    hp = int(a_digits) if a_digits else 0
    return hp, 0, status, fainted or (hp == 0)


def _parse_pos(ident: str) -> tuple[str | None, int | None, str]:
    """Parse 'p1a: Scovillain' or 'p2: Gengar' -> (side_str, slot_idx_or_None, nick)."""
    if ": " in ident:
        head, nick = ident.split(": ", 1)
    else:
        head, nick = ident, ""
    head = head.strip()
    if len(head) >= 2 and head[:2] in ("p1", "p2"):
        side = head[:2]
        slot = None
        if len(head) >= 3 and head[2] in ("a", "b", "c"):
            slot = ord(head[2]) - ord("a")
        return side, slot, nick
    return None, None, nick


@dataclass
class _MoveView:
    slot: int
    accuracy: float | bool
    priority: int


@dataclass
class _MonViewObj:
    row: int
    max_hp: int
    stats: dict[str, int]
    base_stats: dict[str, int]
    moves: dict[str, _MoveView]


@dataclass
class _BattleView:
    all_active_pokemons: list[_MonViewObj | None]
    team: dict[str, _MonViewObj]
    opponent_team: dict[str, _MonViewObj]
    space: ChampionsActionSpace


@dataclass
class _PublicMon:
    row: int
    species_id: str = ""
    details_species: str = ""
    nick: str = ""
    wildcard: bool = False
    hp: int = 100
    max_hp: int = 100
    hp_known: bool = False
    status: str = ""
    fainted: bool = False
    is_mega: bool = False
    terastallized: bool = False
    revealed: bool = False
    ability_id: str = ""
    item_id: str = ""
    sheet_moves: list[str] | None = None
    revealed_moves: list[str] = field(default_factory=list)
    pp_spent: dict[str, int] = field(default_factory=dict)


@dataclass
class _ActiveSlot:
    row: int | None = None
    hp: int = 0
    boosts: list[int] = field(default_factory=lambda: [0] * 7)
    type_override: list[str] | None = None
    added_type: str | None = None
    roosted: bool = False
    transformed_species: str | None = None
    ability_suppressed: bool = False
    neutralizing_gas: bool = False
    smack_down: bool = False
    ingrain: bool = False
    magnet_rise: bool = False


class ShowdownChannelSession:
    """Verified Champions VGC Showdown player-channel reader (M-C and M-D).

    Drop-in replacement for ``pikapro.rl.ChannelSession(format_id, masks='joint', ...)``.
    """

    def __init__(
        self,
        format_id: str,
        *,
        masks: str = "joint",
        switch_by: str = "row",
        username: str | None = None,
        team: str | None = None,
        dex_path: str | Path = DEFAULT_DEX_PATH,
    ):
        if not is_supported_champions_doubles_format(format_id):
            raise ValueError(f"Unsupported Showdown doubles format {format_id!r}")
        if masks != "joint":
            raise ValueError(f"Only masks='joint' is supported, got {masks!r}")
        if switch_by not in ("row", "position"):
            raise ValueError(f"Unsupported switch_by {switch_by!r}")

        self.format_id = format_id
        self.masks = masks
        self.switch_by = switch_by
        self.username = username
        self.dex = load_champions_dex(dex_path)
        self.space = ChampionsActionSpace(bring=4)
        self._team_parsed = _parse_packed_team(team, self.dex) if team else []

        # Track known side ('p1' or 'p2')
        self._me: str | None = None
        self.public_status = PublicStatus()
        self._players: dict[str, str] = {}

        # Protocol phase / state
        self._started: bool = False
        self._team_preview: bool = False
        self.turn: int = 0
        self.finished: bool = False
        self.winner: str | None = None
        self.error: str | None = None
        self.unknown_names: int = 0

        # Per-side public state keyed by 'p1' and 'p2'
        self._team_size: dict[str, int] = {"p1": 0, "p2": 0}
        self._mega_used: dict[str, bool] = {"p1": False, "p2": False}
        self._tera_used: dict[str, bool] = {"p1": False, "p2": False}
        self._side_conds: dict[str, dict[str, int]] = {"p1": {}, "p2": {}}
        self._public_mons: dict[str, list[_PublicMon]] = {"p1": [], "p2": []}
        self._active_slots: dict[str, list[_ActiveSlot]] = {
            "p1": [_ActiveSlot(), _ActiveSlot()],
            "p2": [_ActiveSlot(), _ActiveSlot()],
        }

        # Field state
        self._weather: str | None = None
        self._terrain: str | None = None
        self._pseudo: set[str] = set()

        # Own private state (from |request| + packed team)
        self._own_nick_to_row: dict[str, int] = {}
        self._own_max_hp: dict[int, int] = {
            i: int(tm["stats"]["hp"]) for i, tm in enumerate(self._team_parsed[:ROSTER])
        }
        self._own_last_pp: dict[int, dict[str, tuple[int, int]]] = {}
        self._request: dict[str, Any] | None = None
        self._request_kind: str = "none"
        self.needs_action: bool = False

        # |split| buffering: hold private/public pair until side is known
        self._split_target: str | None = None
        self._split_stage: int = 0  # 1 = expecting private line, 2 = expecting public line
        self._held: list[str] = []
        self._holding: bool = True

        # Cached observation / mask / view
        self._dirty: bool = True
        self._obs = np.zeros(OBS_WIDTH, dtype=np.float32)
        self._mask = np.zeros(self.space.size, dtype=bool)
        self._view: _BattleView | None = None

    @property
    def observation(self) -> dict[str, Any]:
        return {"columns": champions_vgc_columns(), "width": OBS_WIDTH}

    @property
    def mask_width(self) -> int:
        return self.space.size

    @property
    def request_kind(self) -> str:
        return self._request_kind

    @property
    def side(self) -> str | None:
        return self._me

    def feed_many(self, lines: list[str]) -> None:
        for line in lines:
            self.feed(line)

    def feed(self, line: str) -> None:
        if line is None:
            return
        # Handle |request| immediately even while holding (it also identifies self._me!)
        if line.startswith("|request|"):
            body = line[len("|request|"):].strip()
            if not body:
                return
            try:
                req = json.loads(body)
            except json.JSONDecodeError as exc:
                self.error = f"invalid request JSON: {exc}"
                return
            side_id = (req.get("side") or {}).get("id")
            if side_id in ("p1", "p2") and self._me is None:
                self._me = side_id
            if self._holding:
                self._holding = False
                held = self._held
                self._held = []
                for h in held:
                    self._process_line(h)
            self._apply_request(req)
            self._dirty = True
            return

        # Identify side early from |player| if username was supplied
        if line.startswith("|player|"):
            parts = line.split("|")
            if len(parts) >= 4 and parts[2] in ("p1", "p2") and parts[3]:
                self._players[parts[2]] = parts[3]
                if self.username and parts[3].strip().lower() == self.username.strip().lower():
                    self._me = parts[2]

        if self._holding:
            # Flush immediately if battle finishes before any request
            if line.startswith("|win|") or line.startswith("|tie"):
                self._holding = False
                held = self._held
                self._held = []
                for h in held:
                    self._process_line(h)
                self._process_line(line)
                self._dirty = True
                return
            self._held.append(line)
            return

        self._process_line(line)
        self._dirty = True

    def _process_line(self, line: str) -> None:
        # Handle Showdown |split|<player> pairs (line 1 = private for <player>, line 2 = public)
        if self._split_stage == 1:
            self._split_stage = 2
            if self._split_target == self._me:
                self._dispatch(line)
            return
        if self._split_stage == 2:
            target = self._split_target
            self._split_target = None
            self._split_stage = 0
            if target != self._me:
                self._dispatch(line)
            return

        if line.startswith("|split|"):
            parts = line.split("|")
            self._split_target = parts[2] if len(parts) > 2 else None
            self._split_stage = 1
            return

        self._dispatch(line)

    def _find_or_add_public_mon(
        self,
        side: str,
        species_id: str,
        nick: str,
        *,
        is_preview: bool = False,
        wildcard: bool = False,
    ) -> _PublicMon:
        mons = self._public_mons[side]
        if is_preview:
            m = _PublicMon(
                row=len(mons),
                species_id=species_id,
                details_species=species_id,
                nick=nick,
                wildcard=wildcard,
            )
            mons.append(m)
            return m

        # Match existing by exact nick if already revealed
        if nick:
            for m in mons:
                if m.nick and m.nick == nick and not m.fainted:
                    return m
            for m in mons:
                if m.nick and m.nick == nick:
                    return m

        # Match unrevealed preview mon by exact species or base species (for wildcards / formes)
        sp_base = (self.dex["species"].get(species_id) or {}).get("baseSpecies", species_id)
        for m in mons:
            if not m.revealed and m.species_id == species_id:
                return m
        for m in mons:
            m_base = (self.dex["species"].get(m.species_id) or {}).get("baseSpecies", m.species_id)
            if not m.revealed and (m_base == sp_base or (m.wildcard and m_base == sp_base)):
                return m

        # Fallback: any mon matching baseSpecies (e.g., Illusion or duplicate preview species)
        for m in mons:
            if m.species_id == species_id and not m.fainted:
                return m
        for m in mons:
            m_base = (self.dex["species"].get(m.species_id) or {}).get("baseSpecies", m.species_id)
            if m_base == sp_base and not m.fainted:
                return m

        m = _PublicMon(
            row=len(mons),
            species_id=species_id,
            details_species=species_id,
            nick=nick,
            wildcard=wildcard,
        )
        mons.append(m)
        return m

    def _single_ability(self, species_id: str) -> str:
        sp = self.dex["species"].get(species_id) or {}
        abs_list = sp.get("abilities") or []
        return abs_list[0] if len(abs_list) == 1 else ""

    def _slot_mon(self, side: str | None, slot: int | None) -> tuple[_ActiveSlot | None, _PublicMon | None]:
        if side not in ("p1", "p2") or slot is None or not (0 <= slot < ACTIVE):
            return None, None
        av = self._active_slots[side][slot]
        if av.row is None or av.row >= len(self._public_mons[side]):
            return av, None
        return av, self._public_mons[side][av.row]

    def _clear_turn_volatiles(self) -> None:
        for side in ("p1", "p2"):
            self._side_conds[side].pop("wide_guard", None)
            self._side_conds[side].pop("quick_guard", None)
            for av in self._active_slots[side]:
                av.roosted = False

    def _dispatch(self, line: str) -> None:
        if not line.startswith("|"):
            return
        self.public_status.feed(line)
        parts = line.split("|")
        tag = parts[1] if len(parts) > 1 else ""

        if tag == "player":
            if len(parts) >= 4 and parts[2] in ("p1", "p2") and parts[3]:
                self._players[parts[2]] = parts[3]
                if self.username and parts[3].strip().lower() == self.username.strip().lower():
                    self._me = parts[2]

        elif tag == "teamsize":
            if len(parts) >= 4 and parts[2] in ("p1", "p2") and parts[3].isdigit():
                self._team_size[parts[2]] = int(parts[3])

        elif tag == "poke":
            if len(parts) >= 4 and parts[2] in ("p1", "p2"):
                sid, _lvl, wildcard, known = _parse_details(parts[3], self.dex)
                if not known:
                    self.unknown_names += 1
                self._find_or_add_public_mon(parts[2], sid, "", is_preview=True, wildcard=wildcard)

        elif tag == "teampreview":
            self._team_preview = True

        elif tag == "showteam":
            if len(parts) >= 4 and parts[2] in ("p1", "p2"):
                side = parts[2]
                sheet_raw = "|".join(parts[3:])
                parsed = _parse_packed_team(sheet_raw, self.dex)
                mons = self._public_mons[side]
                # Align OTS entries to |poke| rows (same registration order in Showdown)
                for idx, entry in enumerate(parsed):
                    if idx < len(mons):
                        m = mons[idx]
                    else:
                        m = _PublicMon(row=len(mons), species_id=entry["species_id"], details_species=entry["species_id"])
                        mons.append(m)
                    if entry["species_id"] in self.dex["species"]:
                        m.species_id = entry["species_id"]
                        m.details_species = entry["species_id"]
                        m.wildcard = False
                    if entry["ability_id"]:
                        m.ability_id = entry["ability_id"]
                    if entry["item_id"]:
                        m.item_id = entry["item_id"]
                    m.sheet_moves = list(entry["moves"])

        elif tag == "start":
            self._started = True

        elif tag == "turn":
            if len(parts) >= 3 and parts[2].isdigit():
                self.turn = int(parts[2])
            self._clear_turn_volatiles()

        elif tag == "upkeep":
            self._clear_turn_volatiles()

        elif tag in ("switch", "drag"):
            if len(parts) >= 5:
                side, slot, nick = _parse_pos(parts[2])
                if side in ("p1", "p2") and slot is not None and 0 <= slot < ACTIVE:
                    sid, _lvl, wildcard, known = _parse_details(parts[3], self.dex)
                    if not known:
                        self.unknown_names += 1
                    hp, mx, status, fainted = _parse_hp_status(parts[4])
                    mon = self._find_or_add_public_mon(side, sid, nick, wildcard=wildcard)
                    # The same Pokemon cannot be active in two slots, so a switch-in that names a living Pokemon
                    # already active in the other slot is Illusion (Zoroark disguised as its active ally). Keep the
                    # real Pokemon's slot and record; this slot points at the same row until |replace| reveals it.
                    illusion = not fainted and any(
                        i != slot and other.row == mon.row and other.hp > 0
                        for i, other in enumerate(self._active_slots[side])
                    )
                    if not illusion:
                        mon.nick = nick or mon.nick
                        mon.species_id = sid
                        mon.details_species = sid
                        mon.wildcard = False
                        mon.revealed = True
                        mon.hp = hp
                        mon.max_hp = mx if mx > 0 else (100 if not fainted else mon.max_hp or 100)
                        mon.hp_known = True
                        mon.status = status
                        mon.fainted = fainted
                        sa = self._single_ability(sid)
                        if sa and not mon.ability_id:
                            mon.ability_id = sa
                    # Revert temporary forme of the outgoing occupant; clear any stale slot holding this same row
                    outgoing_av = self._active_slots[side][slot]
                    if outgoing_av.row is not None and outgoing_av.row != mon.row and outgoing_av.row < len(self._public_mons[side]):
                        out_mon = self._public_mons[side][outgoing_av.row]
                        out_mon.species_id = out_mon.details_species
                    for other_i, other_av in enumerate(self._active_slots[side]):
                        if other_i != slot and other_av.row == mon.row and not illusion:
                            self._active_slots[side][other_i] = _ActiveSlot()
                    av = _ActiveSlot(row=mon.row, hp=hp)
                    # Preserve boosts on Baton Pass if "[from] Baton Pass"
                    if any("Baton Pass" in p for p in parts[5:]):
                        av.boosts = list(self._active_slots[side][slot].boosts)
                    self._active_slots[side][slot] = av

        elif tag == "replace":
            # Illusion broke: update slot's mon identity
            if len(parts) >= 4:
                side, slot, nick = _parse_pos(parts[2])
                if side in ("p1", "p2") and slot is not None and 0 <= slot < ACTIVE:
                    sid, _lvl, _wc, known = _parse_details(parts[3], self.dex)
                    if not known:
                        self.unknown_names += 1
                    old_av = self._active_slots[side][slot]
                    mon = self._find_or_add_public_mon(side, sid, nick)
                    mon.nick = nick or mon.nick
                    mon.species_id = sid
                    mon.details_species = sid
                    mon.wildcard = False
                    mon.revealed = True
                    if len(parts) >= 5 and parts[4]:
                        hp, mx, status, fainted = _parse_hp_status(parts[4])
                        mon.hp = hp
                        mon.max_hp = mx if mx > 0 else mon.max_hp
                        mon.hp_known = True
                        mon.status = status
                        mon.fainted = fainted
                        old_av.hp = hp
                    old_av.row = mon.row

        elif tag == "swap":
            if len(parts) >= 4:
                side, slot, _ = _parse_pos(parts[2])
                if side in ("p1", "p2") and slot in (0, 1):
                    target_slot = int(parts[3]) if parts[3].isdigit() else (1 - slot)
                    if target_slot in (0, 1) and target_slot != slot:
                        slots = self._active_slots[side]
                        slots[slot], slots[target_slot] = slots[target_slot], slots[slot]

        elif tag == "detailschange":
            if len(parts) >= 4:
                side, slot, _ = _parse_pos(parts[2])
                av, mon = self._slot_mon(side, slot)
                if mon is not None:
                    sid, _lvl, _wc, known = _parse_details(parts[3], self.dex)
                    if not known:
                        self.unknown_names += 1
                    mon.species_id = sid
                    mon.details_species = sid
                    mon.wildcard = False
                    sa = self._single_ability(sid)
                    if sa:
                        mon.ability_id = sa
                if av is not None:
                    av.type_override = None
                    av.added_type = None

        elif tag == "-formechange":
            if len(parts) >= 4:
                side, slot, _ = _parse_pos(parts[2])
                av, mon = self._slot_mon(side, slot)
                if mon is not None:
                    sid, _lvl, _wc, known = _parse_details(parts[3], self.dex)
                    if not known:
                        self.unknown_names += 1
                    mon.species_id = sid
                    mon.wildcard = False
                if av is not None:
                    av.type_override = None
                    av.added_type = None

        elif tag == "-mega":
            if len(parts) >= 3:
                side, slot, _ = _parse_pos(parts[2])
                if side in ("p1", "p2"):
                    self._mega_used[side] = True
                _, mon = self._slot_mon(side, slot)
                if mon is not None:
                    mon.is_mega = True
                    if len(parts) >= 5 and parts[4]:
                        mon.item_id = to_id(parts[4])

        elif tag == "-terastallize":
            if len(parts) >= 4:
                side, slot, _ = _parse_pos(parts[2])
                if side in ("p1", "p2"):
                    self._tera_used[side] = True
                av, mon = self._slot_mon(side, slot)
                if mon is not None:
                    mon.terastallized = True
                if av is not None:
                    av.added_type = None

        elif tag == "-transform":
            if len(parts) >= 4:
                side, slot, _ = _parse_pos(parts[2])
                tside, tslot, _ = _parse_pos(parts[3])
                av, _ = self._slot_mon(side, slot)
                _, tmon = self._slot_mon(tside, tslot)
                if av is not None and tmon is not None:
                    av.transformed_species = tmon.species_id
                    av.type_override = None
                    av.added_type = None

        elif tag in ("-damage", "-heal", "-sethp"):
            if len(parts) >= 4:
                side, slot, _ = _parse_pos(parts[2])
                av, mon = self._slot_mon(side, slot)
                hp, mx, status, fainted = _parse_hp_status(parts[3])
                if mon is not None:
                    mon.hp = hp
                    if mx > 0:
                        mon.max_hp = mx
                    mon.hp_known = True
                    if status:
                        mon.status = status
                    if fainted:
                        mon.fainted = True
                        mon.status = ""
                if av is not None:
                    av.hp = hp

        elif tag == "faint":
            if len(parts) >= 3:
                side, slot, _ = _parse_pos(parts[2])
                av, mon = self._slot_mon(side, slot)
                if mon is not None:
                    mon.hp = 0
                    mon.fainted = True
                    mon.status = ""
                if av is not None:
                    av.hp = 0
                    av.boosts = [0] * 7
                    av.type_override = None
                    av.added_type = None
                    av.roosted = False
                    av.transformed_species = None
                    av.neutralizing_gas = False

        elif tag == "-status":
            if len(parts) >= 4:
                side, slot, _ = _parse_pos(parts[2])
                _, mon = self._slot_mon(side, slot)
                if mon is not None:
                    mon.status = parts[3].strip().lower()

        elif tag == "-curestatus":
            if len(parts) >= 3:
                side, slot, nick = _parse_pos(parts[2])
                _, mon = self._slot_mon(side, slot)
                if mon is not None:
                    mon.status = ""
                elif side in ("p1", "p2") and nick:
                    for m in self._public_mons[side]:
                        if m.nick == nick:
                            m.status = ""
                            break

        elif tag == "-cureteam":
            if len(parts) >= 3:
                side, _, _ = _parse_pos(parts[2])
                if side in ("p1", "p2"):
                    for m in self._public_mons[side]:
                        m.status = ""

        elif tag == "-boost":
            if len(parts) >= 5:
                side, slot, _ = _parse_pos(parts[2])
                av, _ = self._slot_mon(side, slot)
                b_idx = BOOST_IDX.get(parts[3].strip().lower())
                if av is not None and b_idx is not None:
                    amt = int(parts[4]) if parts[4].lstrip("-").isdigit() else 0
                    av.boosts[b_idx] = max(-6, min(6, av.boosts[b_idx] + amt))

        elif tag == "-unboost":
            if len(parts) >= 5:
                side, slot, _ = _parse_pos(parts[2])
                av, _ = self._slot_mon(side, slot)
                b_idx = BOOST_IDX.get(parts[3].strip().lower())
                if av is not None and b_idx is not None:
                    amt = int(parts[4]) if parts[4].lstrip("-").isdigit() else 0
                    av.boosts[b_idx] = max(-6, min(6, av.boosts[b_idx] - amt))

        elif tag == "-setboost":
            if len(parts) >= 5:
                side, slot, _ = _parse_pos(parts[2])
                av, _ = self._slot_mon(side, slot)
                b_idx = BOOST_IDX.get(parts[3].strip().lower())
                if av is not None and b_idx is not None:
                    amt = int(parts[4]) if parts[4].lstrip("-").isdigit() else 0
                    av.boosts[b_idx] = max(-6, min(6, amt))

        elif tag == "-clearboost":
            if len(parts) >= 3:
                side, slot, _ = _parse_pos(parts[2])
                av, _ = self._slot_mon(side, slot)
                if av is not None:
                    av.boosts = [0] * 7

        elif tag == "-clearallboost":
            for side in ("p1", "p2"):
                for av in self._active_slots[side]:
                    av.boosts = [0] * 7

        elif tag == "-clearpositiveboost":
            if len(parts) >= 3:
                side, slot, _ = _parse_pos(parts[2])
                av, _ = self._slot_mon(side, slot)
                if av is not None:
                    av.boosts = [min(0, b) for b in av.boosts]

        elif tag == "-clearnegativeboost":
            if len(parts) >= 3:
                side, slot, _ = _parse_pos(parts[2])
                av, _ = self._slot_mon(side, slot)
                if av is not None:
                    av.boosts = [max(0, b) for b in av.boosts]

        elif tag == "-invertboost":
            if len(parts) >= 3:
                side, slot, _ = _parse_pos(parts[2])
                av, _ = self._slot_mon(side, slot)
                if av is not None:
                    av.boosts = [-b for b in av.boosts]

        elif tag == "-copyboost":
            if len(parts) >= 4:
                side, slot, _ = _parse_pos(parts[2])
                tside, tslot, _ = _parse_pos(parts[3])
                av, _ = self._slot_mon(side, slot)
                tav, _ = self._slot_mon(tside, tslot)
                if av is not None and tav is not None:
                    av.boosts = list(tav.boosts)

        elif tag == "-swapboost":
            if len(parts) >= 4:
                side, slot, _ = _parse_pos(parts[2])
                tside, tslot, _ = _parse_pos(parts[3])
                av, _ = self._slot_mon(side, slot)
                tav, _ = self._slot_mon(tside, tslot)
                if av is not None and tav is not None:
                    if len(parts) >= 5 and parts[4] and not parts[4].startswith("["):
                        keys = [k.strip().lower() for k in parts[4].split(",")]
                        for k in keys:
                            if k in BOOST_IDX:
                                bi = BOOST_IDX[k]
                                av.boosts[bi], tav.boosts[bi] = tav.boosts[bi], av.boosts[bi]
                    else:
                        av.boosts, tav.boosts = tav.boosts, av.boosts

        elif tag == "-start":
            if len(parts) >= 4:
                side, slot, _ = _parse_pos(parts[2])
                av, _ = self._slot_mon(side, slot)
                eff = parts[3].strip()
                eff_id = to_id(eff.split(": ", 1)[-1])
                if av is not None:
                    if eff_id == "typechange" and len(parts) >= 5:
                        ts = [t.strip().lower() for t in parts[4].split("/") if t.strip().lower() in TYPE_IDX]
                        av.type_override = ts
                    elif eff_id == "typeadd" and len(parts) >= 5:
                        t = parts[4].strip().lower()
                        if t in TYPE_IDX:
                            av.added_type = t
                    elif eff_id == "smackdown":
                        av.smack_down = True
                    elif eff_id == "ingrain":
                        av.ingrain = True
                    elif eff_id == "magnetrise":
                        av.magnet_rise = True
                    elif eff_id == "gastroacid":
                        av.ability_suppressed = True

        elif tag == "-end":
            if len(parts) >= 4:
                side, slot, _ = _parse_pos(parts[2])
                av, _ = self._slot_mon(side, slot)
                eff = parts[3].strip()
                eff_id = to_id(eff.split(": ", 1)[-1])
                if av is not None:
                    if eff_id == "magnetrise":
                        av.magnet_rise = False
                    elif eff_id == "neutralizinggas":
                        av.neutralizing_gas = False

        elif tag == "-ability":
            if len(parts) >= 4:
                side, slot, _ = _parse_pos(parts[2])
                av, mon = self._slot_mon(side, slot)
                ab_id = to_id(parts[3])
                if mon is not None:
                    mon.ability_id = ab_id
                if av is not None and ab_id == "neutralizinggas":
                    av.neutralizing_gas = True

        elif tag == "move":
            if len(parts) >= 4:
                side, slot, _ = _parse_pos(parts[2])
                av, mon = self._slot_mon(side, slot)
                mid = to_id(parts[3])
                from_effect = any(p.startswith("[from]") for p in parts[4:])
                if av is not None and mid == "roost":
                    av.roosted = True
                if mon is not None and mid and mid != "struggle" and not from_effect:
                    if mid not in self.dex["moves"]:
                        self.unknown_names += 1
                    if mid not in mon.revealed_moves and len(mon.revealed_moves) < MAX_MOVES:
                        mon.revealed_moves.append(mid)
                    # PP deduction (1 normally; +1 per opposing active Pressure target)
                    cost = 1
                    if side in ("p1", "p2"):
                        foe_side = "p2" if side == "p1" else "p1"
                        mv_data = self.dex["moves"].get(mid) or {}
                        mv_tgt = mv_data.get("target", "normal")
                        if mv_tgt in ("allAdjacentFoes", "allAdjacent", "foeSide", "all"):
                            for fav in self._active_slots[foe_side]:
                                if fav.row is not None and fav.hp > 0:
                                    fmon = self._public_mons[foe_side][fav.row]
                                    if fmon.ability_id == "pressure" and not fav.ability_suppressed:
                                        cost += 1
                        elif len(parts) >= 5 and parts[4]:
                            tside, tslot, _ = _parse_pos(parts[4])
                            if tside == foe_side:
                                tav, tmon = self._slot_mon(tside, tslot)
                                if tav is not None and tmon is not None and tmon.ability_id == "pressure" and not tav.ability_suppressed:
                                    cost += 1
                    mon.pp_spent[mid] = mon.pp_spent.get(mid, 0) + cost

        elif tag == "-singleturn":
            if len(parts) >= 4:
                side, slot, _ = _parse_pos(parts[2])
                eff = to_id(parts[3].split(": ", 1)[-1])
                if side in ("p1", "p2"):
                    if eff == "wideguard":
                        self._side_conds[side]["wide_guard"] = 1
                    elif eff == "quickguard":
                        self._side_conds[side]["quick_guard"] = 1

        elif tag == "-sidestart":
            if len(parts) >= 4:
                side = parts[2][:2]
                cond_raw = parts[3].split(": ", 1)[-1]
                cond = SIDE_COND_ALIAS.get(to_id(cond_raw))
                if side in ("p1", "p2") and cond:
                    cur = self._side_conds[side].get(cond, 0)
                    cap = SIDE_COND_MAX.get(cond, 1)
                    self._side_conds[side][cond] = min(cap, cur + 1)

        elif tag == "-sideend":
            if len(parts) >= 4:
                side = parts[2][:2]
                cond_raw = parts[3].split(": ", 1)[-1]
                cond = SIDE_COND_ALIAS.get(to_id(cond_raw))
                if side in ("p1", "p2") and cond:
                    self._side_conds[side].pop(cond, None)

        elif tag == "-swapsideconditions":
            self._side_conds["p1"], self._side_conds["p2"] = (
                self._side_conds["p2"],
                self._side_conds["p1"],
            )

        elif tag == "-weather":
            if len(parts) >= 3:
                w_raw = parts[2].strip()
                if w_raw.lower() == "none":
                    self._weather = None
                else:
                    self._weather = WEATHER_ALIAS.get(to_id(w_raw))

        elif tag == "-fieldstart":
            if len(parts) >= 3:
                eff = to_id(parts[2].split(": ", 1)[-1])
                if eff in TERRAIN_ALIAS:
                    self._terrain = TERRAIN_ALIAS[eff]
                elif eff in PSEUDO_ALIAS:
                    self._pseudo.add(PSEUDO_ALIAS[eff])

        elif tag == "-fieldend":
            if len(parts) >= 3:
                eff = to_id(parts[2].split(": ", 1)[-1])
                if eff in TERRAIN_ALIAS and self._terrain == TERRAIN_ALIAS[eff]:
                    self._terrain = None
                elif eff in PSEUDO_ALIAS:
                    self._pseudo.discard(PSEUDO_ALIAS[eff])

        elif tag == "win":
            self.finished = True
            self.needs_action = False
            self.winner = parts[2].strip() if len(parts) >= 3 else None

        elif tag == "tie":
            self.finished = True
            self.needs_action = False
            self.winner = None

    def _apply_request(self, req: dict[str, Any]) -> None:
        self._request = req
        side = req.get("side") or {}
        mons = side.get("pokemon") or []

        # Establish stable own row mapping from the first request (team preview / turn 1)
        if not self._own_nick_to_row and mons:
            for i, p in enumerate(mons[:ROSTER]):
                _, _, nick = _parse_pos(p.get("ident", ""))
                self._own_nick_to_row[nick] = i

        # Validate unknown names in request against fa76963 dex
        for p in mons[:ROSTER]:
            sid, _lvl, _wc, known = _parse_details(p.get("details", ""), self.dex)
            if not known:
                self.unknown_names += 1
            for m in (p.get("moves") or [])[:MAX_MOVES]:
                mid = to_id(m)
                if mid and mid not in self.dex["moves"]:
                    self.unknown_names += 1
            for ab_field in ("ability", "baseAbility"):
                ab = to_id(p.get(ab_field, ""))
                if ab and ab not in self.dex["abilities"]:
                    self.unknown_names += 1
            it = to_id(p.get("item", ""))
            if it and it not in self.dex["items"]:
                self.unknown_names += 1

        # Record latest exact PP and max_hp per own mon
        for pos, p in enumerate(mons[:ROSTER]):
            row = self._own_row_for_entry(p, pos)
            _, mx, _, _ = _parse_hp_status(p.get("condition", "0 fnt"))
            if mx > 0:
                self._own_max_hp[row] = mx

        active_list = req.get("active") or []
        for slot_i, act in enumerate(active_list[:ACTIVE]):
            if not act or slot_i >= len(mons):
                continue
            row = self._own_row_for_entry(mons[slot_i], slot_i)
            pp_map = self._own_last_pp.setdefault(row, {})
            for mv in (act.get("moves") or [])[:MAX_MOVES]:
                mid = to_id(mv.get("id", ""))
                if mid and "pp" in mv and mv["pp"] is not None:
                    pp_map[mid] = (int(mv["pp"]), int(mv.get("maxpp") or 0))

        # Determine request kind & needs_action
        if req.get("wait"):
            self._request_kind = "wait"
            self.needs_action = False
        elif req.get("teamPreview"):
            self._request_kind = "teampreview"
            self.needs_action = True
        elif req.get("forceSwitch"):
            self._request_kind = "switch"
            self.needs_action = True
        elif req.get("active"):
            # Check automatic_move_choice (e.g., all active slots fainted or commanding)
            any_act = False
            for slot_i in range(ACTIVE):
                act = active_list[slot_i] if slot_i < len(active_list) else None
                mon = mons[slot_i] if slot_i < len(mons) else None
                if act is None or mon is None:
                    continue
                hp, _, _, fainted = _parse_hp_status(mon.get("condition", "0 fnt"))
                if hp > 0 and not fainted and not mon.get("commanding"):
                    any_act = True
                    break
            if any_act:
                self._request_kind = "move"
                self.needs_action = True
            else:
                self._request_kind = "wait"
                self.needs_action = False
        else:
            self._request_kind = "wait"
            self.needs_action = False

    def _own_row_for_entry(self, entry: dict[str, Any], fallback_pos: int) -> int:
        _, _, nick = _parse_pos(entry.get("ident", ""))
        if nick in self._own_nick_to_row:
            return self._own_nick_to_row[nick]
        # Fallback: match packed team by species if nick differs
        sid, _, _, _ = _parse_details(entry.get("details", ""), self.dex)
        for i, tm in enumerate(self._team_parsed[:ROSTER]):
            if tm["species_id"] == sid and i not in self._own_nick_to_row.values():
                self._own_nick_to_row[nick] = i
                return i
        row = min(fallback_pos, ROSTER - 1)
        self._own_nick_to_row[nick] = row
        return row

    def _mon_types(self, species_id: str, av: _ActiveSlot | None, *, wildcard: bool = False) -> list[str]:
        if wildcard:
            return []
        if av is not None and av.type_override is not None:
            types = list(av.type_override)
        else:
            sp_key = (av.transformed_species if (av is not None and av.transformed_species) else species_id)
            sp = self.dex["species"].get(sp_key) or {}
            types = [t.lower() for t in (sp.get("types") or ["Normal"])]
        if av is not None and av.roosted and "flying" in types:
            types = [t for t in types if t != "flying"] or ["normal"]
        if av is not None and av.added_type and av.added_type not in types:
            types.append(av.added_type)
        return types

    def _revealed_traps(self) -> list[bool]:
        """Mirror pikapro-rl session.rs revealed_traps() for maybeTrapped last active mon."""
        out = [False, False]
        if self._request is None or self._me not in ("p1", "p2"):
            return out
        foe_side = "p2" if self._me == "p1" else "p1"
        # Neutralizing Gas active anywhere suppresses trap certainty
        for s in ("p1", "p2"):
            for av in self._active_slots[s]:
                if av.row is not None and av.neutralizing_gas:
                    return out
        mons = (self._request.get("side") or {}).get("pokemon") or []
        active_list = self._request.get("active") or []
        for slot in range(ACTIVE):
            if slot >= len(active_list) or slot >= len(mons) or not active_list[slot]:
                continue
            act = active_list[slot]
            mon = mons[slot]
            if not act.get("maybeTrapped"):
                continue
            hp, _, _, fainted = _parse_hp_status(mon.get("condition", "0 fnt"))
            if hp == 0 or fainted:
                continue
            sid, _, _, _ = _parse_details(mon.get("details", ""), self.dex)
            av = self._active_slots[self._me][slot]
            types = self._mon_types(sid, av)
            item_id = to_id(mon.get("item", ""))
            ab_id = to_id(mon.get("ability", ""))
            if "ghost" in types or item_id == "shedshell" or ab_id == "runaway":
                continue
            ours_sup = av.ability_suppressed
            eff_item = "" if ("magic_room" in self._pseudo or (ab_id == "klutz" and not ours_sup)) else item_id
            levitate = ab_id in ("levitate", "eelevate") and not ours_sup
            if "gravity" in self._pseudo or av.ingrain or av.smack_down or eff_item == "ironball":
                grounded = True
            elif "flying" in types or levitate or av.magnet_rise or eff_item == "airballoon":
                grounded = False
            else:
                grounded = True
            for fav in self._active_slots[foe_side]:
                if fav.row is None or fav.hp <= 0 or fav.transformed_species or fav.ability_suppressed:
                    continue
                fmon = self._public_mons[foe_side][fav.row]
                if fmon.fainted:
                    continue
                if fmon.ability_id == "shadowtag" and ab_id != "shadowtag":
                    out[slot] = True
                    break
                if fmon.ability_id == "arenatrap" and grounded:
                    out[slot] = True
                    break
                if fmon.ability_id == "magnetpull" and "steel" in types:
                    out[slot] = True
                    break
        return out

    def _compute_mask(self) -> np.ndarray:
        mask = np.zeros(self.space.size, dtype=bool)
        if not self.needs_action or self._request is None:
            return mask
        req = self._request
        mons = (req.get("side") or {}).get("pokemon") or []
        team_len = min(len(mons), ROSTER)

        if self._request_kind == "teampreview":
            for k, order in enumerate(self.space.preview_orders):
                if all(i < team_len for i in order):
                    mask[self.space.joint_size + k] = True
            return mask

        def _alive(pos: int) -> bool:
            if pos >= len(mons):
                return False
            hp, _, _, fainted = _parse_hp_status(mons[pos].get("condition", "0 fnt"))
            return hp > 0 and not fainted

        def _sw_action(team_pos: int) -> int:
            if self.switch_by == "row":
                return self.space.encode_switch(self._own_row_for_entry(mons[team_pos], team_pos))
            return self.space.encode_switch(team_pos)

        bench = [i for i in range(ACTIVE, team_len) if _alive(i)]
        n_bench = len(bench)
        slot_actions: list[list[int]] = [[], []]
        min_switches = 0

        if self._request_kind == "switch":
            forced_flags = [bool(x) for x in (req.get("forceSwitch") or [])[:ACTIVE]]
            forced_flags += [False] * (ACTIVE - len(forced_flags))
            forced_count = sum(forced_flags)
            min_switches = min(forced_count, n_bench)
            for slot in range(ACTIVE):
                must = forced_flags[slot]
                if must and slot < len(mons) and mons[slot].get("reviving"):
                    for i in range(team_len):
                        if not _alive(i):
                            slot_actions[slot].append(_sw_action(i))
                    if n_bench < forced_count or not slot_actions[slot]:
                        slot_actions[slot].append(self.space.pass_index)
                elif must:
                    for i in bench:
                        slot_actions[slot].append(_sw_action(i))
                    if n_bench < forced_count or not slot_actions[slot]:
                        slot_actions[slot].append(self.space.pass_index)
                else:
                    slot_actions[slot].append(self.space.pass_index)

        elif self._request_kind == "move":
            active_list = req.get("active") or []
            shown_traps = self._revealed_traps()
            foe_side = "p2" if self._me == "p1" else "p1"
            foe_there = [
                (
                    self._active_slots[foe_side][f].row is not None
                    and self._active_slots[foe_side][f].hp > 0
                )
                for f in range(ACTIVE)
            ]

            for slot in range(ACTIVE):
                act = active_list[slot] if slot < len(active_list) else None
                if act is None or not _alive(slot):
                    slot_actions[slot].append(self.space.pass_index)
                    continue
                if mons[slot].get("commanding"):
                    slot_actions[slot].append(self.space.pass_index)
                    continue

                raw_moves = act.get("moves") or []
                # Check recharge / locked move / struggle
                special_locked = False
                is_struggle = False
                usable_moves: list[tuple[int, str]] = []
                for idx, mv in enumerate(raw_moves[:MAX_MOVES]):
                    mid = to_id(mv.get("id", ""))
                    if mid == "recharge":
                        special_locked = True
                        break
                    if mid == "struggle" and mv.get("pp") is None:
                        is_struggle = True
                        break
                    if mv.get("pp") is None:
                        special_locked = True
                        break
                    if not mv.get("disabled"):
                        tgt = mv.get("target") or (self.dex["moves"].get(mid) or {}).get("target", "normal")
                        usable_moves.append((idx, tgt))

                if special_locked:
                    slot_actions[slot].append(self.space.encode_move(0, 0, mega=False))
                    continue

                ally = 1 - slot
                has_ally = _alive(ally)
                can_mega = bool(act.get("canMegaEvo")) and bool(usable_moves) and not is_struggle

                def _push_move(m_idx: int, tgt_kind: str) -> None:
                    targets: list[int] = []
                    if tgt_kind in TARGET_CHOICE_REQUIRED:
                        if tgt_kind in ("normal", "adjacentFoe", "any"):
                            for f in range(ACTIVE):
                                if foe_there[f]:
                                    targets.append(1 + f)
                        if tgt_kind in ("normal", "any", "adjacentAlly", "adjacentAllyOrSelf") and (
                            has_ally or tgt_kind == "adjacentAlly"
                        ):
                            targets.append(3 + ally)
                        if tgt_kind == "adjacentAllyOrSelf":
                            targets.append(3 + slot)
                    else:
                        targets.append(0)
                    for t_code in targets:
                        slot_actions[slot].append(self.space.encode_move(m_idx, t_code, mega=False))
                        if can_mega:
                            slot_actions[slot].append(self.space.encode_move(m_idx, t_code, mega=True))

                if is_struggle or not usable_moves:
                    _push_move(0, "randomNormal")
                else:
                    for m_idx, tgt_kind in usable_moves:
                        _push_move(m_idx, tgt_kind)

                if not act.get("trapped") and not shown_traps[slot]:
                    for i in bench:
                        slot_actions[slot].append(_sw_action(i))

                if not slot_actions[slot]:
                    slot_actions[slot].append(self.space.pass_index)

        for a0 in slot_actions[0]:
            for a1 in slot_actions[1]:
                if self.space.pair_rules(min_switches, a0, a1):
                    mask[self.space.joint_index((a0, a1))] = True
        return mask

    def _encode_move_block(
        self,
        out: np.ndarray,
        offset: int,
        move_id: str,
        pp: int | None,
        max_pp: int | None,
        pp_spent: int,
        disabled: bool,
    ) -> None:
        mdata = self.dex["moves"].get(move_id)
        if not mdata:
            return
        out[offset] = 1.0
        out[offset + 1] = float(mdata.get("basePower", 0)) / 200.0
        t_idx = TYPE_IDX.get(str(mdata.get("type", "")).lower())
        if t_idx is not None:
            out[offset + 2 + t_idx] = 1.0
        c_idx = CAT_IDX.get(str(mdata.get("category", "")).lower())
        if c_idx is not None:
            out[offset + 2 + len(TYPES) + c_idx] = 1.0
        if pp is not None and max_pp is not None:
            pp_frac = (float(pp) / float(max_pp)) if max_pp > 0 else 0.0
        else:
            base_pp = _champions_max_pp(mdata)
            pp_frac = (float(max(0, base_pp - pp_spent)) / float(base_pp)) if base_pp > 0 else 0.0
        out[offset + MOVE_WIDTH - 2] = pp_frac
        out[offset + MOVE_WIDTH - 1] = 1.0 if disabled else 0.0

    def _rebuild(self) -> None:
        self._dirty = False
        obs = np.zeros(OBS_WIDTH, dtype=np.float32)
        me = self._me or "p1"
        foe = "p2" if me == "p1" else "p1"
        req = self._request
        own_req_mons = ((req.get("side") or {}).get("pokemon") or []) if req else []
        own_active_reqs = (req.get("active") or []) if req else []

        # Map own rows (0..5)
        own_row_to_req: dict[int, tuple[int, dict[str, Any]]] = {}
        for pos, entry in enumerate(own_req_mons[:ROSTER]):
            r = self._own_row_for_entry(entry, pos)
            own_row_to_req[r] = (pos, entry)

        own_active_view_objs: list[_MonViewObj | None] = [None, None]
        foe_active_view_objs: list[_MonViewObj | None] = [None, None]
        own_team_dict: dict[str, _MonViewObj] = {}
        foe_team_dict: dict[str, _MonViewObj] = {}

        # ---- Encode OWN 6 rows ----
        for row in range(ROSTER):
            base_off = row * MON_WIDTH
            req_pair = own_row_to_req.get(row)
            team_entry = self._team_parsed[row] if row < len(self._team_parsed) else None
            pub_mon = self._public_mons[me][row] if row < len(self._public_mons[me]) else None

            if req_pair is None and team_entry is None and pub_mon is None:
                continue

            obs[base_off + 0] = 1.0  # present

            slot_idx: int | None = None
            av: _ActiveSlot | None = None
            act_req: dict[str, Any] | None = None

            if req_pair is not None:
                pos, entry = req_pair
                hp, mx, status, fainted = _parse_hp_status(entry.get("condition", "0 fnt"))
                if mx == 0:
                    mx = self._own_max_hp.get(row, 0)
                is_active = bool(self._started and pos < ACTIVE and entry.get("active"))
                if is_active:
                    slot_idx = pos
                    av = self._active_slots[me][pos]
                    if pos < len(own_active_reqs):
                        act_req = own_active_reqs[pos]
                sid, _, _, _ = _parse_details(entry.get("details", ""), self.dex)
                # Use public forme if public matches same details species
                if pub_mon is not None and pub_mon.details_species == sid:
                    sid = pub_mon.species_id
                hp_frac = (float(hp) / float(mx)) if mx > 0 else 0.0
                is_fainted = (hp == 0 and mx > 0) or fainted
                is_gimmick = bool(entry.get("terastallized")) or bool(pub_mon and pub_mon.is_mega)
                move_ids = [to_id(m) for m in (entry.get("moves") or [])[:MAX_MOVES]]
                stats = {k: int((entry.get("stats") or {}).get(k, 0)) for k in ("atk", "def", "spa", "spd", "spe")}
                sp_bs = (self.dex["species"].get(sid) or {}).get("baseStats") or {}
                ident_key = entry.get("ident", f"{me}: row{row}")
                mv_views: dict[str, _MoveView] = {}
                for mi, mid in enumerate(move_ids):
                    md = self.dex["moves"].get(mid) or {}
                    acc_raw = md.get("accuracy", 100)
                    acc: float | bool = True if acc_raw is True else float(acc_raw) / 100.0
                    mv_views[mid] = _MoveView(slot=mi, accuracy=acc, priority=int(md.get("priority", 0)))
                mobj = _MonViewObj(row=row, max_hp=mx, stats=stats, base_stats=dict(sp_bs), moves=mv_views)
                own_team_dict[ident_key] = mobj
                if slot_idx is not None:
                    own_active_view_objs[slot_idx] = mobj
            else:
                # Left-out own mon after team preview
                is_active = False
                is_fainted = False
                status = ""
                sid = team_entry["species_id"] if team_entry else (pub_mon.species_id if pub_mon else "")
                hp_frac = 1.0
                is_gimmick = False
                move_ids = list(team_entry["moves"]) if team_entry else []

            obs[base_off + 1] = 1.0 if is_active else 0.0
            obs[base_off + 2] = 1.0 if is_fainted else 0.0
            obs[base_off + 3] = hp_frac
            if status in STATUS_IDX:
                obs[base_off + 4 + STATUS_IDX[status]] = 1.0
            if is_active and av is not None:
                for bi, bval in enumerate(av.boosts):
                    obs[base_off + 10 + bi] = float(bval) / 6.0
            for t in self._mon_types(sid, av if is_active else None):
                if t in TYPE_IDX:
                    obs[base_off + 17 + TYPE_IDX[t]] = 1.0
            obs[base_off + 35] = 1.0 if is_gimmick else 0.0

            # Moves (4 x 25)
            req_moves_list = None
            if act_req is not None:
                rm = act_req.get("moves") or []
                # Only use active request move PP list when it's a normal move list (not recharge/struggle/locked)
                if rm and all("pp" in x and x["pp"] is not None for x in rm):
                    req_moves_list = rm
            last_pp_map = self._own_last_pp.get(row, {})
            for mi, mid in enumerate(move_ids[:MAX_MOVES]):
                pp_val: int | None = None
                max_pp_val: int | None = None
                disabled = False
                if req_moves_list is not None and mi < len(req_moves_list) and to_id(req_moves_list[mi].get("id")) == mid:
                    pp_val = int(req_moves_list[mi]["pp"])
                    max_pp_val = int(req_moves_list[mi].get("maxpp") or 0)
                    disabled = bool(req_moves_list[mi].get("disabled"))
                elif mid in last_pp_map:
                    pp_val, max_pp_val = last_pp_map[mid]
                elif team_entry is not None and mi < len(team_entry["moves"]) and team_entry["moves"][mi] == mid:
                    pp_val = team_entry["last_pp"][mi]
                    max_pp_val = team_entry["max_pp"][mi]
                spent = pub_mon.pp_spent.get(mid, 0) if pub_mon else 0
                self._encode_move_block(
                    obs, base_off + 36 + mi * MOVE_WIDTH, mid, pp_val, max_pp_val, spent, disabled
                )

        # ---- Encode FOE 6 rows ----
        foe_mons = self._public_mons[foe]
        for row, fmon in enumerate(foe_mons[:ROSTER]):
            base_off = (ROSTER + row) * MON_WIDTH
            obs[base_off + 0] = 1.0  # present
            slot_idx = next(
                (s for s in range(ACTIVE) if self._active_slots[foe][s].row == row),
                None,
            )
            av = self._active_slots[foe][slot_idx] if slot_idx is not None else None
            is_active = slot_idx is not None
            obs[base_off + 1] = 1.0 if is_active else 0.0
            obs[base_off + 2] = 1.0 if fmon.fainted else 0.0
            hp_frac = (float(fmon.hp) / float(fmon.max_hp)) if (fmon.hp_known and fmon.max_hp > 0) else (0.0 if fmon.fainted else 1.0)
            obs[base_off + 3] = hp_frac
            if fmon.status in STATUS_IDX:
                obs[base_off + 4 + STATUS_IDX[fmon.status]] = 1.0
            if is_active and av is not None:
                for bi, bval in enumerate(av.boosts):
                    obs[base_off + 10 + bi] = float(bval) / 6.0
            for t in self._mon_types(fmon.species_id, av, wildcard=fmon.wildcard):
                if t in TYPE_IDX:
                    obs[base_off + 17 + TYPE_IDX[t]] = 1.0
            obs[base_off + 35] = 1.0 if (fmon.is_mega or fmon.terastallized) else 0.0

            # Moves: OTS sheet_moves if available, else revealed_moves
            f_moves = fmon.sheet_moves if fmon.sheet_moves is not None else fmon.revealed_moves
            mv_views = {}
            for mi, mid in enumerate(f_moves[:MAX_MOVES]):
                spent = fmon.pp_spent.get(mid, 0)
                self._encode_move_block(obs, base_off + 36 + mi * MOVE_WIDTH, mid, None, None, spent, False)
                md = self.dex["moves"].get(mid) or {}
                acc_raw = md.get("accuracy", 100)
                acc = True if acc_raw is True else float(acc_raw) / 100.0
                mv_views[mid] = _MoveView(slot=mi, accuracy=acc, priority=int(md.get("priority", 0)))

            sp_bs = (self.dex["species"].get(fmon.species_id) or {}).get("baseStats") or {}
            ident_key = f"{foe}: {fmon.nick or fmon.species_id or f'row{row}'}"
            mobj = _MonViewObj(row=row, max_hp=100, stats={}, base_stats=dict(sp_bs), moves=mv_views)
            foe_team_dict[ident_key] = mobj
            if slot_idx is not None:
                foe_active_view_objs[slot_idx] = mobj

        # ---- Encode SIDES (own_side, foe_side) ----
        side_base = 2 * ROSTER * MON_WIDTH
        for s_i, s_id in enumerate((me, foe)):
            off = side_base + s_i * SIDE_WIDTH
            size = min(self._team_size.get(s_id, 0), ROSTER)
            fainted_cnt = sum(1 for m in self._public_mons[s_id] if m.fainted)
            if s_i == 0:
                req_fnt = sum(1 for p in own_req_mons if _parse_hp_status(p.get("condition", "0 fnt"))[3])
                fainted_cnt = max(fainted_cnt, req_fnt)
            obs[off + 0] = float(size) / 6.0
            obs[off + 1] = (float(min(fainted_cnt, size)) / float(size)) if size > 0 else 0.0
            obs[off + 2] = 1.0 if (self._mega_used[s_id] or self._tera_used[s_id]) else 0.0
            for ci, cname in enumerate(SIDE_CONDITIONS):
                layers = self._side_conds[s_id].get(cname, 0)
                if layers > 0:
                    cap = SIDE_COND_MAX.get(cname, 1)
                    obs[off + 3 + ci] = float(min(layers, cap)) / float(cap)

        # ---- Encode FIELD ----
        f_off = side_base + 2 * SIDE_WIDTH
        if self._weather in WEATHER_IDX:
            obs[f_off + WEATHER_IDX[self._weather]] = 1.0
        at = f_off + len(WEATHERS)
        if self._terrain in TERRAIN_IDX:
            obs[at + TERRAIN_IDX[self._terrain]] = 1.0
        at += len(TERRAINS)
        for pi, pname in enumerate(PSEUDO_WEATHERS):
            if pname in self._pseudo:
                obs[at + pi] = 1.0
        at += len(PSEUDO_WEATHERS)
        obs[at] = float(min(self.turn, 100)) / 100.0
        at += 1
        req_idx = {"wait": 0, "none": 0, "teampreview": 1, "move": 2, "switch": 3}.get(self._request_kind, 0)
        obs[at + req_idx] = 1.0

        self._obs = obs
        self._mask = self._compute_mask()
        self._view = _BattleView(
            all_active_pokemons=own_active_view_objs + foe_active_view_objs,
            team=own_team_dict,
            opponent_team=foe_team_dict,
            space=self.space,
        )

    @property
    def obs(self) -> np.ndarray:
        if self._dirty:
            self._rebuild()
        return self._obs

    @property
    def mask(self) -> np.ndarray:
        if self._dirty:
            self._rebuild()
        return self._mask

    @property
    def status_menu(self):
        return (self._request or {}).get("active") or []

    @property
    def view(self) -> _BattleView:
        if self._dirty:
            self._rebuild()
        return self._view  # type: ignore[return-value]

    def choice(self, action: int) -> str:
        if self._dirty:
            self._rebuild()
        if not self.needs_action:
            raise ValueError("the request was answered: wait for the next one")
        if not (0 <= action < self.space.size) or not self._mask[action]:
            raise ValueError(f"illegal action index {action} for request {self._request_kind!r}")
        if action >= self.space.joint_size:
            cmd = self.space.format_choice(action)
        else:
            a0, a1 = self.space.split_joint(action)
            if self.switch_by == "row" and self._request is not None:
                mons = (self._request.get("side") or {}).get("pokemon") or []
                row_to_pos = {
                    self._own_row_for_entry(entry, pos): pos
                    for pos, entry in enumerate(mons[:ROSTER])
                }

                def _remap(slot_act: int) -> int:
                    if self.space.switch_base <= slot_act < self.space.pass_index:
                        r = slot_act - self.space.switch_base
                        if r not in row_to_pos:
                            raise ValueError(f"row {r} not in current side.pokemon")
                        return self.space.encode_switch(row_to_pos[r])
                    return slot_act

                a0, a1 = _remap(a0), _remap(a1)
            cmd = f"{self.space.format_slot(a0)}, {self.space.format_slot(a1)}"
        self.needs_action = False
        return cmd

    def encode_command(self, command: str) -> int:
        """Encode a Showdown wire command string into this session's action index."""
        text = command.strip()
        if text.startswith("/choose "):
            text = text[len("/choose "):].strip()
        if text.startswith("team "):
            return self.space.encode_command(text)
        parts = [p.strip() for p in text.split(",")]
        mons = ((self._request or {}).get("side") or {}).get("pokemon") or []
        slots: list[int] = []
        for p in parts[:2]:
            toks = p.split()
            if not toks or toks[0] == "pass":
                slots.append(self.space.pass_index)
            elif toks[0] == "switch":
                pos = int(toks[1]) - 1
                if self.switch_by == "row" and 0 <= pos < len(mons):
                    row = self._own_row_for_entry(mons[pos], pos)
                    slots.append(self.space.encode_switch(row))
                else:
                    slots.append(self.space.encode_switch(pos))
            elif toks[0] == "move":
                m_idx = int(toks[1]) - 1
                mega = "mega" in toks[2:]
                t_code = 0
                for tok in toks[2:]:
                    if tok in ("+1", "1"):
                        t_code = 1
                    elif tok in ("+2", "2"):
                        t_code = 2
                    elif tok == "-1":
                        t_code = 3
                    elif tok == "-2":
                        t_code = 4
                slots.append(self.space.encode_move(m_idx, t_code, mega=mega))
            else:
                raise ValueError(f"Unsupported slot command: {p!r}")
        while len(slots) < 2:
            slots.append(self.space.pass_index)
        return self.space.joint_index(slots)


def open_channel_session(
    format_id: str,
    *,
    masks: str = "joint",
    username: str | None = None,
    team: str | None = None,
    dex_path: str | Path = DEFAULT_DEX_PATH,
) -> ShowdownChannelSession:
    """Open a verified Champions VGC player-channel session for M-C, M-D, or future regs."""
    return ShowdownChannelSession(
        format_id,
        masks=masks,
        username=username,
        team=team,
        dex_path=dex_path,
    )

